!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install the necessary libraries
!pip install --upgrade transformers datasets bert_score accelerate evaluate sentence-transformers huggingface_hub fsspec

# Verify installations
!pip show torch torchvision transformers

import os
import torch
import numpy as np
from datasets import load_dataset
from bert_score import BERTScorer
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.pipelines import pipeline
from huggingface_hub import login
from tqdm import tqdm
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import pickle
import gc

# Disable tokenizer parallelism to prevent deadlocks
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Set Hugging Face token
HF_TOKEN = "REPLACE WITH YOUR HGGING FACE TOKEN"
login(token=HF_TOKEN)

# Set device to GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Free GPU memory
torch.cuda.empty_cache()
gc.collect()

# Load LLaMA 3.2 3B Instruct model and tokenizer
model_name = "meta-llama/Llama-3.2-3B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name, token=HF_TOKEN)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    token=HF_TOKEN,
    torch_dtype=torch.float16,
    device_map="auto"
)
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    device_map="auto",
    model_kwargs={"temperature": None, "top_p": None}
)

# Load SST-2 dataset
sst2 = load_dataset("glue", "sst2")

# Load mnli dataset
mnli = load_dataset("glue", "mnli")

# candidate pool and test set (paper's sizes: 44,000 train, 1,000 test)
def process_example_outside(ex, task):
    if task == "sst2":
        return (ex["sentence"], "positive" if ex["label"] == 1 else "negative")
    elif task == "mnli":
        return (f"Premise: {ex['premise']} Hypothesis: {ex['hypothesis']}",
                {0: "entailment", 1: "neutral", 2: "contradiction"}[ex["label"]])

def prepare_data(dataset, split, test_split, pool_size=44000, test_size=1000, task="sst2"):
    print(f"Preparing data for {task}...")
    train_data = dataset[split].shuffle(seed=42).select(range(min(pool_size, len(dataset[split]))))
    test_data = dataset[test_split].shuffle(seed=42).select(range(min(test_size, len(dataset[test_split]))))

    process_func = partial(process_example_outside, task=task)

    with ProcessPoolExecutor(max_workers=4) as executor:
        candidates = list(tqdm(executor.map(process_func, train_data),
                               total=len(train_data), desc=f"Processing {task} candidates (Parallel)"))
        tests = list(tqdm(executor.map(process_func, test_data),
                          total=len(test_data), desc=f"Processing {task} test data (Parallel)"))

    print(f"Prepared {len(candidates)} candidates and {len(tests)} test instances for {task}")
    return candidates, tests

sst2_candidates, sst2_tests = prepare_data(sst2, "train", "validation", task="sst2")

mnli_candidates, mnli_tests = prepare_data(mnli, "train", "validation_matched", task="mnli")

# Initialize BERTScorer
scorer = BERTScorer(model_type="microsoft/deberta-large-mnli", device=device, batch_size=32)

# Precompute BSR scores
def compute_bsr_chunk(test_texts, candidate_texts, chunk_idx, output_file):
    print(f"Starting BSR computation on {len(test_texts)} test examples vs {len(candidate_texts)} candidates")
    try:
        scores = []
        for test in tqdm(test_texts, desc=f"Chunk {chunk_idx}", leave=False):
            # Compute R(test, candidate_i) for all i
            _, R, _ = scorer.score(candidate_texts, [test] * len(candidate_texts), batch_size=32)
            scores.append(R.squeeze().cpu().numpy())

        R_matrix = np.stack(scores)  # Shape: [len(test_texts), len(candidate_texts)]

        with open(output_file, 'wb') as f:
            pickle.dump(R_matrix, f)
        print(f"Chunk {chunk_idx}: Started BSR computation on {len(test_texts)} test examples vs {len(candidate_texts)} candidates")
        return chunk_idx
    except Exception as e:
        print(f"Error in chunk {chunk_idx}: {e}")
        return None

# To compute in a single chunk, change chunk_size=44000
def precompute_bsr(tests, candidates, chunk_size=10000, task="sst2"):
    test_texts = [t[0] for t in tests]
    candidate_texts = [c[0] for c in candidates]
    n_chunks = (len(candidates) + chunk_size - 1) // chunk_size
    bsr_matrix = np.zeros((len(tests), len(candidates)), dtype=np.float16)

    for i in tqdm(range(n_chunks), desc=f"Precomputing BSR for {task}"):
        start = i * chunk_size
        end = min((i + 1) * chunk_size, len(candidates))
        chunk_cands = candidate_texts[start:end]
        output_file = f"bsr_chunk_{task}_{i}.pkl"

        chunk_idx = compute_bsr_chunk(test_texts, chunk_cands, i, output_file)

        if chunk_idx is not None:
            with open(output_file, 'rb') as f:
                chunk_bsr = pickle.load(f)
            bsr_matrix[:, start:start + chunk_bsr.shape[1]] = chunk_bsr.astype(np.float16)
            os.remove(output_file)

    return bsr_matrix

sst2_bsr_matrix = precompute_bsr(sst2_tests, sst2_candidates, task="sst2")

mnli_bsr_matrix = precompute_bsr(mnli_tests, mnli_candidates, task="mnli")

# SET-BSR Greedy Algorithm
def set_bsr_greedy(test_idx, bsr_matrix, k=8):
    selected = []
    remaining = list(range(bsr_matrix.shape[1]))
    current_coverage = np.zeros_like(bsr_matrix[test_idx])

    for _ in range(k):
        best_gain = -1
        best_candidate = None
        for idx in remaining:
            # Compute gain by adding this candidate
            temp_cov = np.maximum(current_coverage, bsr_matrix[test_idx, idx])
            gain = np.mean(temp_cov) - np.mean(current_coverage)
            if gain > best_gain:
                best_gain = gain
                best_candidate = idx
        if best_candidate is not None:
            selected.append(best_candidate)
            current_coverage = np.maximum(current_coverage, bsr_matrix[test_idx, best_candidate])
            remaining.remove(best_candidate)
        else:
            break

    return selected

# Construct prompt
def construct_prompt(test_input, demonstrations, task="sst2", max_demo_len=512):
    def trim(text):
        return text[:max_demo_len].replace("\n", " ").strip()

    if task == "sst2":
        prompt = "Classify the sentiment:\n\n"
        for demo_input, demo_label in demonstrations:
            prompt += f"Sentence: {trim(demo_input)}\nSentiment: {demo_label}\n\n"
        prompt += f"Sentence: {trim(test_input)}\nSentiment:"

    elif task == "mnli":
        prompt = "Classify relationship between premise and hypothesis:\n\n"
        for demo_input, demo_label in demonstrations:
            prompt += f"{trim(demo_input)}\nLabel: {demo_label}\n\n"
        prompt += f"{trim(test_input)}\nLabel:"

    return prompt

# Run ICL with batched inference
def run_icl(tests, candidates, bsr_matrix, task="sst2", k=8, batch_size=16):
    predictions = []
    true_labels = []

    with torch.no_grad():
        for i in tqdm(range(0, len(tests), batch_size), desc=f"Evaluating {task} (ICL)"):
            batch_tests = tests[i:i + batch_size]
            batch_indices = range(i, min(i + batch_size, len(tests)))

            # Select demonstrations
            selected_demos = [set_bsr_greedy(idx, bsr_matrix, k=k) for idx in batch_indices]
            batch_demos = [[candidates[j] for j in indices] for indices in selected_demos]

            # Construct prompts
            prompts = [construct_prompt(test[0], demos, task=task) for test, demos in zip(batch_tests, batch_demos)]

            # Batch inference
            try:
                outputs = pipe(
                    prompts,
                    max_new_tokens=10,
                    batch_size=batch_size,
                    pad_token_id=tokenizer.eos_token_id
                )
            except Exception as e:
                print(f"GPU memory error: {e}. Retrying sequentially...")
                outputs = [pipe(p, max_new_tokens=10, pad_token_id=tokenizer.eos_token_id) for p in prompts]

            # Extract predictions
            for output, test in zip(outputs, batch_tests):
                output_text = output[0]['generated_text'].lower()
                prediction_part = output_text.split("sentiment:")[-1].strip() if task == "sst2" else output_text.split("label:")[-1].strip()

                if task == "sst2":
                    pred = "positive" if "positive" in prediction_part else "negative"
                elif task == "mnli":
                    if "entailment" in prediction_part:
                        pred = "entailment"
                    elif "contradiction" in prediction_part:
                        pred = "contradiction"
                    else:
                        pred = "neutral"
                predictions.append(pred)
                true_labels.append(test[1])

            # Clear memory
            torch.cuda.empty_cache()
            gc.collect()

    # Compute accuracy
    accuracy = np.mean([pred == true for pred, true in zip(predictions, true_labels)])
    return accuracy

# Evaluate SST-2
print("Starting evaluation for SST-2...")
sst2_accuracy = run_icl(sst2_tests, sst2_candidates, sst2_bsr_matrix, task="sst2")
print(f"SST-2 Accuracy: {sst2_accuracy:.4f}")



print(f"SST-2 Accuracy: {sst2_accuracy:.4f}")

# Evaluate MNLI
print("\nStarting evaluation for MNLI...")
mnli_accuracy = run_icl(mnli_tests, mnli_candidates, mnli_bsr_matrix, task="mnli")

print(f"MNLI Accuracy: {mnli_accuracy:.4f}")