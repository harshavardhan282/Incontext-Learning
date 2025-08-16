# Coverage-based Example Selection for In-Context Learning (SET-BSR)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/release/python-3100/)

This repository provides an implementation of the methods described in the EMNLP 2023 paper:  
**Coverage-based Example Selection for In-Context Learning**  
by Shivanshu Gupta, Matt Gardner, and Sameer Singh.

The paper introduces a framework for selecting informative demonstrations for in-context learning (ICL) in large language models (LLMs). It proposes using BERTScore-Recall (BSR) to measure the coverage of salient aspects (e.g., reasoning patterns) in test inputs and extends it to a set-level metric (SET-BSR) for greedy selection of non-redundant example sets. This approach outperforms standard metrics like cosine similarity and BM25, especially on compositional tasks, and even surpasses trained methods without requiring task-specific or LLM-specific training.

This implementation focuses on classification tasks (SST-2 for sentiment analysis and MNLI for natural language inference) using the LLaMA-3.2-3B-Instruct model. It includes:
- Data loading and preparation from GLUE datasets.
- Precomputation of BSR matrices for efficient retrieval.
- Greedy SET-BSR algorithm for set-based example selection.
- Prompt construction and ICL evaluation with batched inference.
- Accuracy computation for both tasks.

Results from the code (with a reduced pool size of 4,000 and test size of 100):
- SST-2 Accuracy: ~88%
- MNLI Accuracy: ~58%

Extrapolated estimates for full paper settings (44,000 pool, 1,000 test) are ~90% for SST-2 and ~62% for MNLI, based on scaling trends in ICL performance.

The original paper evaluates on 15 datasets across 6 tasks (including semantic parsing, numerical reasoning, and more) with 7 LLMs, showing up to 17% gains over baselines on semantic parsing with Codex.

## Key Features
- **Training-Free**: No need for task-specific training; relies on pre-trained BERTScorer and LLMs.
- **Efficient Computation**: Uses chunked BSR precomputation and parallel processing for large pools.
- **Modular**: Easily adaptable to other datasets/tasks by modifying `prepare_data` and `construct_prompt`.
- **Dependencies**: Built with Hugging Face Transformers, Datasets, BERTScore, and PyTorch (CUDA support for GPU acceleration).

## Installation
1. Clone the repository:
2. Install dependencies (requires CUDA 11.8 for GPU):
3. Verify installations:
4. Set your Hugging Face token in the code (replace `HF_TOKEN`):
- Log in to Hugging Face and generate an access token with read permissions for gated models like LLaMA.

## Usage
1. **Run the Script**:
The main script (`main.py` or equivalent) handles everything from data loading to evaluation. Key sections:
- Load LLaMA-3.2-3B-Instruct and tokenizer.
- Prepare SST-2 and MNLI data (candidate pool and test sets).
- Precompute BSR matrices (chunked for memory efficiency).
- Select demonstrations using SET-BSR greedy algorithm.
- Construct prompts and run ICL with batched generation.
- Evaluate and print accuracies.
