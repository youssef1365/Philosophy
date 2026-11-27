# Qwen-3 Fine-Tuning on a Philosophical Corpus

## Overview

This university research project explores the adaptation of a Qwen-3 language model to a specialized philosophical corpus composed of philosophical works from different authors.

The project follows a two-stage training approach. First, **Continued Pretraining (CPT)** is performed on the raw philosophical texts to familiarize the model with philosophical vocabulary, terminology, concepts, and writing styles.

The second stage consists of **Supervised Fine-Tuning (SFT)** using structured training examples derived from the corpus. This stage aims to improve the model's ability to engage in philosophical conversations, explain concepts, and respond to philosophy-related questions.

The objective is to investigate how domain-specific training can improve a pretrained language model's understanding of philosophical texts and its ability to generate relevant philosophical responses.

## Features

- Domain adaptation of a pretrained Qwen-3 language model using a specialized philosophical corpus.
- Two-stage training pipeline combining continued pretraining and supervised fine-tuning.
- Multilingual philosophical text processing and dataset preparation.
- Evaluation of the model's performance before and after domain-specific training.

## Technologies Used

- **Language:** Python
- **Base Model:** Qwen-3
- **Framework:** PyTorch, Hugging Face Transformers
- **Libraries:** Hugging Face Datasets, Tokenizers, TRL, Accelerate

## Getting Started

### Prerequisites

- Python 3.10+
- Git
- CUDA-compatible GPU recommended for training
- Access to the selected Qwen-3 model checkpoint
- Sufficient storage for the corpus, tokenized datasets, and model checkpoints

### Installation

```bash
git clone <repository-url>
cd <project-directory>

pip install -r requirements.txt
```

### Data pipeline
Responsible for producing reliable training data.

Raw corpus → Audit → Clean → Filter → Deduplicate → Split → Tokenize → Dataset

<<<<<<< HEAD
=======

>>>>>>> 40cbecd (data preparation (data set downloaded cleaned))
### Model pipeline
Responsible for learning and validating the model.

Base model → Baseline → Pilot → CPT → Evaluation → SPT → Evaluation → Final model

<<<<<<< HEAD
# Project Pipeline

1 - Define the objective and requirements
2 - Audit and assess the raw corpus
3 - Build the data processing pipeline
4 - Filter, clean, and deduplicate
5 - Split datasets and prevent leakage
6 - Select the model and tokenizer
7 - Prepare tokenized training data
8 - Establish baselines and training configuration
9 - Run pilot training experiments
10 - Train the model and monitor
11 - Evaluate, analyze, and iterate
=======

# Project Pipeline

1 - Define the objective and requirements

2 - Audit and assess the raw corpus

3 - Build the data processing pipeline

4 - Filter, clean, and deduplicate

5 - Split datasets and prevent leakage

6 - Select the model and tokenizer

7 - Prepare tokenized training data

8 - Establish baselines and training configuration

9 - Run pilot training experiments

10 - Train the model and monitor

11 - Evaluate, analyze, and iterate
>>>>>>> 40cbecd (data preparation (data set downloaded cleaned))
