<div align="center">

# 🏛️ Philosophy Language Model

**Adapting a pretrained language model to the philosophical texts of Plato, Aristotle, Hume, Kant and Nietzsche**

*Continued pretraining (CPT) · Tokenizer vocabulary extension · Supervised fine-tuning (SFT)*

![Base model](https://img.shields.io/badge/Base-Qwen3.5--0.8B--Base-blue)
![Method](https://img.shields.io/badge/Method-LoRA-8A2BE2)
![Python](https://img.shields.io/badge/Python-PyTorch-3776AB?logo=python&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗_Transformers-PEFT-FFD21E)
![GPU](https://img.shields.io/badge/Trained_on-RTX_4050_Laptop_6GB-76B900?logo=nvidia&logoColor=white)

</div>

A research project exploring the adaptation of pretrained language models to philosophical texts through continued pretraining (CPT), tokenizer vocabulary extension, and supervised fine-tuning (SFT).

The project uses a philosophical corpus containing works by Plato, Aristotle, David Hume, Immanuel Kant, and Friedrich Nietzsche. The final training pipeline adapts **Qwen3.5-0.8B-Base**, preserving its pretrained knowledge while specializing it toward philosophical language and discussion.

---

## ⚡ At a Glance

| | |
|---|---|
| **Base model** | `Qwen/Qwen3.5-0.8B-Base` |
| **Corpus** | 5 authors · 48,099 paragraphs · 3,816,200 words · 428,813 cleaned records |
| **Tokenizer** | Original Qwen tokenizer + up to 2,000 added philosophical terms |
| **Adaptation** | LoRA (r = 16, α = 32) for both CPT and SFT |
| **Hardware** | NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM |
| **Result (Base → SFT)** | Perplexity **32.91 → 20.12** (−38.86%) · Top-1 **35.51% → 39.11%** |

```mermaid
flowchart LR
    A["📚 Corpus<br/>construction"] --> B["🧹 Cleaning &<br/>deduplication"]
    B --> C["🔤 Tokenizer<br/>extension"]
    C --> D["🧬 New-token<br/>embedding init"]
    D --> E["📖 CPT<br/>(LoRA)"]
    E --> F["💬 SFT<br/>(LoRA)"]
    F --> G["📊 Evaluation<br/>Base · CPT · SFT"]
```

---

## 📑 Table of Contents

| # | Section | # | Section |
|---|---|---|---|
| 1 | [Introduction](#1-introduction) | 10 | [Continued Pretraining](#10-continued-pretraining) |
| 2 | [Research Objectives](#2-research-objectives) | 11 | [Supervised Fine-Tuning](#11-supervised-fine-tuning) |
| 3 | [Project Development and Modelling](#3-project-development-and-modelling) | 12 | [Training Environment and Hardware](#12-training-environment-and-hardware) |
| 4 | [Philosophical Corpus Construction](#4-philosophical-corpus-construction) | 13 | [Evaluation Methodology](#13-evaluation-methodology) |
| 5 | [Data Exploration and Preprocessing](#5-data-exploration-and-preprocessing) | 14 | [Quantitative Results](#14-quantitative-results) |
| 6 | [Dataset Preparation](#6-dataset-preparation) | 15 | [Limitations](#15-limitations) |
| 7 | [Base Model Selection](#7-base-model-selection) | 16 | [Project Structure](#16-project-structure) |
| 8 | [Tokenizer Selection and Vocabulary Extension](#8-tokenizer-selection-and-vocabulary-extension) | 17 | [Technologies](#17-technologies) |
| 9 | [Model Architecture and Mathematical Foundations](#9-model-architecture-and-mathematical-foundations) | | [Conclusion](#-conclusion) |

---

# 1. Introduction

Large language models are pretrained on extensive collections of text and learn general linguistic patterns, factual associations, and contextual representations. However, their general-purpose training does not necessarily provide sufficient specialization for a particular academic domain.

Philosophy presents a particularly interesting challenge. Its texts contain specialized terminology, complex sentence structures, abstract concepts, and arguments that often depend on distinctions developed across entire philosophical traditions.

This project investigates whether a pretrained language model can be adapted to philosophical material through two complementary training stages:

| Stage | Purpose |
|---|---|
| **Continued Pretraining (CPT)** | Adapting the model to the vocabulary, terminology, and linguistic characteristics of philosophical texts. |
| **Supervised Fine-Tuning (SFT)** | Teaching the model to respond to philosophical questions and produce structured, relevant answers. |

The final approach uses a pretrained Qwen model rather than training a language model entirely from random initialization.

---

# 2. Research Objectives

The main objectives are:

- Construct a clean philosophical corpus from selected philosophical works.
- Analyze and prepare the corpus for language-model training.
- Extend the existing tokenizer with frequently occurring philosophical terminology.
- Preserve the pretrained knowledge of the selected base model.
- Adapt the model through continued pretraining.
- Improve its ability to answer philosophical questions through supervised fine-tuning.
- Evaluate the resulting model quantitatively and qualitatively.

> [!NOTE]
> The project follows the principle of **domain adaptation**: specialize an existing language model instead of attempting to reproduce general language understanding from scratch.

---

# 3. Project Development and Modelling

## 3.1 Initial modelling approach

The project initially explored implementing a decoder-only Transformer language model.

The custom model configuration in `my_model/config.py` defines the following parameters:

| Parameter | Value |
|---|---:|
| Vocabulary size | 252,038 |
| Context length | 1,024 |
| Embedding dimension | 768 |
| Transformer layers | 12 |
| Attention heads | 12 |
| Dropout | 0.1 |
| Bias | True |
| RoPE theta | 1,000,000 |

> [!IMPORTANT]
> This configuration belongs to the custom model implementation. It describes a separate modelling experiment and is **not** the architecture configuration of the final Qwen3.5 model.

The initial approach exposed an important limitation: training a randomly initialized model requires learning general linguistic representations before it can specialize in philosophical content.

The project therefore moved toward a pretrained-model strategy.

## 3.2 Final modelling approach

The final pipeline uses:

**Qwen3.5-0.8B-Base**

Rather than initializing all model parameters randomly, the project loads pretrained weights and adapts the model using parameter-efficient fine-tuning.

This preserves the base model's existing language representations while allowing its parameters to specialize in philosophical material.

The final pipeline consists of:

1. Constructing and cleaning the philosophical corpus.
2. Extending the tokenizer vocabulary.
3. Initializing embeddings for newly introduced tokens.
4. Performing continued pretraining with LoRA.
5. Performing supervised fine-tuning using philosophical instruction data.
6. Evaluating the base, CPT, and SFT models.

---

# 4. Philosophical Corpus Construction

## 4.1 Source material

The corpus was constructed from five major philosophical authors:

| Author | Paragraphs | Words |
|---|---:|---:|
| Plato | 15,873 | 628,002 |
| Aristotle | 3,843 | 375,489 |
| David Hume | 15,176 | 1,715,681 |
| Immanuel Kant | 3,915 | 530,314 |
| Friedrich Nietzsche | 9,292 | 566,714 |
| **Total** | **48,099** | **3,816,200** |

The original source files were:

- `plato.txt`
- `aristotle.txt`
- `hume.txt`
- `kant.txt`
- `nietzsche.txt`

These texts provide material from different philosophical traditions, including ancient Greek philosophy, empiricism, German idealism, and nineteenth-century philosophy.

## 4.2 Corpus reconstruction

The original material was not immediately suitable for language-model training. The project therefore included a reconstruction stage to recover and organize the philosophical text into usable records.

An important part of this process involved matching reconstructed text against sentence-level source data.

The matching rate improved from **74.1% to 89.71%** during development.

This stage aimed to improve the correspondence between the reconstructed material and its original philosophical sources.

The resulting corpus was subsequently used as the basis for preprocessing and dataset preparation.

---

# 5. Data Exploration and Preprocessing

The preprocessing stage aimed to produce a consistent corpus suitable for tokenizer analysis and language-model training.

The main operations included:

- Removing duplicate records.
- Eliminating invalid or empty records.
- Cleaning the textual content.
- Normalizing text for subsequent processing.
- Preparing the corpus in JSON Lines format.

## 5.1 Duplicate removal

Duplicate records can cause the model to encounter the same material repeatedly, potentially introducing unnecessary repetition into training.

The cleaning process removed **5,634 duplicate records**.

The final corpus contained:

| Metric | Result |
|---|---:|
| Records before duplicate removal | 434,447 |
| Duplicate records removed | 5,634 |
| **Final records** | **428,813** |
| Invalid or empty records | 0 |
| Average record length | 185.86 characters |

## 5.2 Final corpus format

The cleaned corpus is stored at:

`data/data/final_philosophy_corpus_clean.jsonl`

It uses JSON Lines, where each line represents an individual JSON record.

The tokenizer-building implementation accesses the textual content through the `text` field:

```python
record["text"]
```

This format allows records to be processed individually without loading the entire corpus into memory as one large JSON document.

---

# 6. Dataset Preparation

The project uses different dataset formats for continued pretraining and supervised fine-tuning.

| | **CPT** | **SFT** |
|---|---|---|
| **Data** | Cleaned philosophical corpus | Separate instruction-style dataset |
| **Content** | Continuous philosophical text | Conversational examples |
| **Max sequence length** | 512 tokens | 512 tokens |

## 6.1 CPT dataset

Continued pretraining uses the cleaned philosophical corpus.

The documents are loaded through the dataset utilities and split into:

| Split | Share |
|---|---:|
| Training | 90% |
| Validation | 5% |
| Test (remaining) | 5% |

The split uses random seed `42`.

The CPT training script uses the training and validation portions.

The maximum sequence length is 512 tokens.

## 6.2 SFT dataset

Supervised fine-tuning uses a separate instruction-style dataset.

Its files are:

- `data/sft/sft_philosophy_train.jsonl`
- `data/sft/sft_philosophy_val.jsonl`
- `data/sft/sft_philosophy_test.jsonl`

Unlike CPT, which learns from continuous philosophical text, SFT uses conversational examples to teach the model how to respond to philosophical instructions and questions.

---

# 7. Base Model Selection

The final base model is:

`Qwen/Qwen3.5-0.8B-Base`

It was selected because it provides pretrained language representations that can be adapted to a specialized domain.

The project uses the Hugging Face Transformers interface:

```python
AutoModelForCausalLM.from_pretrained(
    cfg.base_model_name,
    dtype=dtype
)
```

This loads the architecture and pretrained weights from the model checkpoint.

> [!IMPORTANT]
> The final model is **not** instantiated using the custom 12-layer configuration described in [Section 3](#3-project-development-and-modelling). That configuration belongs to the earlier custom-model experiment.

The final training pipeline uses the architecture defined by the pretrained Qwen checkpoint.

---

# 8. Tokenizer Selection and Vocabulary Extension

## 8.1 Why preserve the original tokenizer?

A tokenizer converts text into token IDs that the language model can process.

For example, a philosophical term may be represented by one token or several subword tokens.

Specialized terminology can be fragmented into multiple tokens, increasing sequence length and potentially making domain-specific vocabulary less convenient to represent.

Training an entirely new tokenizer would require changing the correspondence between token IDs and pretrained embedding weights.

That would undermine the objective of preserving the pretrained model.

The project therefore extends the existing Qwen tokenizer rather than replacing it.

## 8.2 Existing tokenization algorithm

The tokenizer is based on Qwen's existing subword-tokenization system.

The project does not retrain the original BPE merge rules. Instead, it preserves the original tokenizer and adds selected philosophical terms as additional tokens.

This distinction is important:

- Original vocabulary and tokenization behavior are retained.
- New terminology is added to the vocabulary.
- Existing token IDs are intended to remain unchanged.
- Newly introduced tokens receive additional embedding entries.

## 8.3 Candidate term extraction

The tokenizer extension script analyzes the cleaned corpus.

Its main configuration is:

| Parameter | Value |
|---|---:|
| Minimum frequency | 30 |
| Minimum word length | 4 |
| Maximum selected candidates | 2,000 |
| Strict whitelist | False |

A Unicode-aware regular expression extracts words and hyphenated expressions:

```python
r"[^\W\d_]+(?:-[^\W\d_]+)*"
```

The extracted words are normalized using Unicode NFKC normalization.

The script also uses stopword and noise-word lists to reduce irrelevant candidates.

An approved philosophical terminology list is stored in:

`tokenizer/philosophical_terms.txt`

Candidate terms are selected according to their frequency and their fragmentation by the original tokenizer.

## 8.4 Candidate scoring

A candidate receives a score based on its corpus frequency and the number of tokens required to represent it using the original tokenizer.

The scoring function is:

$$
S(w)=f(w)\times(t(w)-1)
$$

Where:

- $f(w)$ is the frequency of word $w$ in the corpus.
- $t(w)$ is the number of original tokens used to represent the word.

A word that occurs frequently and is divided into many subword tokens receives a higher score.

Approved terms are prioritized during sorting.

> [!NOTE]
> This is a heuristic for selecting useful vocabulary additions. It is **not** a BPE merge-learning algorithm.

## 8.5 Adding vocabulary entries

The script uses Hugging Face `AddedToken`:

```python
AddedToken(
    variant,
    single_word=True,
    normalized=False
)
```

It generates lowercase and capitalized variants and removes duplicate or already-existing entries before adding them.

The new tokens are added through:

```python
tokenizer.add_tokens(new_tokens)
```

| Tokenizer | Location |
|---|---|
| Resulting (extended) tokenizer | `tokenizer/qwen3_output` |
| Original tokenizer | `tokenizer/qwen3_base` |

The extension process preserves the existing tokenizer instead of rebuilding its vocabulary from scratch.

## 8.6 New embedding initialization

Adding tokens to a tokenizer also requires corresponding embedding vectors in the model.

Simply resizing the embedding matrix creates additional entries, but those entries need meaningful initialization.

The CPT implementation initializes each new token using the average of its constituent subword embeddings from the base tokenizer.

For a new token represented by $n$ original subword tokens:

$$
e_{\text{new}}=
\frac{1}{n}\sum_{i=1}^{n}e_i
$$

Where $e_i$ represents the embedding of each original subword token.

If the input and output embedding matrices are not tied, the implementation also initializes the corresponding output embedding.

This provides an initialization derived from existing pretrained representations rather than arbitrary random vectors.

---

# 9. Model Architecture and Mathematical Foundations

This section describes the architecture of the final pretrained Qwen model and the mathematical foundations relevant to its operation.

## 9.1 Token embeddings

The model first converts token IDs into vectors.

Given a sequence of token IDs:

$$
X=(x_1,x_2,\ldots,x_T)
$$

An embedding matrix $E$ maps each token ID to a vector:

$$
h_i=E[x_i]
$$

The resulting sequence of vectors forms the initial representation processed by the Transformer.

## 9.2 Transformer architecture

Qwen3.5 uses a hybrid architecture combining two types of sequence-processing layers:

- Gated DeltaNet linear-attention layers.
- Gated Attention layers.

Its language-model backbone contains 24 layers arranged in a 3:1 pattern:

- Three Gated DeltaNet layers.
- One Gated Attention layer.

This pattern repeats six times, giving 18 linear-attention layers and 6 full-attention layers.

```text
┌───────────────┬───────────────┬───────────────┬──────────────────┐
│ Gated DeltaNet│ Gated DeltaNet│ Gated DeltaNet│  Gated Attention │   × 6
└───────────────┴───────────────┴───────────────┴──────────────────┘
   18 linear-attention layers  +  6 full-attention layers  =  24 layers
```

The architecture therefore does not use conventional full self-attention in every Transformer layer.

## 9.3 Gated Attention

Conventional attention constructs query, key, and value representations:

$$
Q=XW_Q
$$

$$
K=XW_K
$$

$$
V=XW_V
$$

The attention operation is:

$$
\operatorname{Attention}(Q,K,V)
=
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}+M
\right)V
$$

Where:

- $Q$ represents queries.
- $K$ represents keys.
- $V$ represents values.
- $d_k$ is the key dimension.
- $M$ is the causal attention mask.

The causal mask prevents a token from accessing future tokens.

Qwen3.5's Gated Attention uses grouped-query attention, with eight query heads and two key-value heads.

## 9.4 Gated DeltaNet

Gated DeltaNet provides a linear-attention mechanism.

Unlike conventional full attention, which explicitly computes interactions between pairs of sequence positions, linear attention uses a recurrent state-based computation.

This provides a more efficient way to process long sequences.

Qwen3.5 combines this mechanism with gating operations to control how information is incorporated into and retained by the recurrent state.

The hybrid design combines the efficiency of linear attention with periodic full-attention layers.

## 9.5 Feed-forward network and SwiGLU

The feed-forward network processes the representations produced by the attention mechanism.

Qwen3.5 uses a SwiGLU-based feed-forward network.

Its activation can be expressed as:

$$
\operatorname{SwiGLU}(x)
=
\operatorname{SiLU}(xW_{\text{gate}})
\odot
(xW_{\text{up}})
$$

Where:

- $W_{\text{gate}}$ is the gating projection.
- $W_{\text{up}}$ is the up-projection.
- $\odot$ represents element-wise multiplication.
- $\operatorname{SiLU}$ is the sigmoid linear unit activation.

The result is projected back to the model's hidden dimension:

$$
\operatorname{FFN}(x)
=
\operatorname{SwiGLU}(x)W_{\text{down}}
$$

This gating mechanism allows the network to control which information passes through the feed-forward transformation.

## 9.6 Positional information

Transformer models require information about token positions.

Qwen3.5 uses Rotary Positional Embeddings (RoPE) in its full-attention layers.

RoPE introduces positional information by rotating query and key representations according to their positions in the sequence.

This allows attention to incorporate relative positional relationships between tokens.

## 9.7 Causal language modelling

The model is trained as a causal language model.

Its objective is to predict the next token given the preceding tokens:

$$
P(x_1,\ldots,x_T)
=
\prod_{t=1}^{T}
P(x_t\mid x_1,\ldots,x_{t-1})
$$

The training objective is the negative log-likelihood:

$$
\mathcal{L}
=
-\sum_{t=1}^{T}
\log P(x_t\mid x_{<t})
$$

In practice, the loss is averaged over the supervised target tokens.

Reducing this loss means that the model assigns higher probability to the correct next tokens.

---

# 10. Continued Pretraining

## 10.1 Objective

Continued pretraining adapts the pretrained model to the statistical characteristics of the philosophical corpus.

The objective is not to teach the model a conversational format at this stage.

Instead, the model learns from philosophical text through the causal language-modelling objective.

The CPT implementation loads the pretrained Qwen model and the extended tokenizer.

## 10.2 Parameter-efficient fine-tuning

The project uses LoRA (Low-Rank Adaptation) to adapt the pretrained model.

Instead of updating all original model weights, LoRA introduces trainable low-rank matrices into selected linear projections.

For a pretrained weight matrix $W$:

$$
W'=W+\Delta W
$$

Where:

$$
\Delta W=BA
$$

The matrices $A$ and $B$ have a lower rank than the original weight matrix.

The LoRA configuration is:

| Parameter | Value |
|---|---:|
| Rank $r$ | 16 |
| Alpha | 32 |
| Dropout | 0.05 |
| Bias | None |

The targeted modules are:

- `q_proj`
- `k_proj`
- `v_proj`
- `o_proj`
- `gate_proj`
- `up_proj`
- `down_proj`

The embedding module is also included in `modules_to_save`.

Weight tying is explicitly enabled through `ensure_weight_tying=True`.

## 10.3 Training configuration

| Parameter | Value |
|---|---:|
| Maximum sequence length | 512 |
| Batch size | 1 |
| Gradient accumulation | 16 |
| Effective batch size | 16 |
| Maximum optimizer steps | 400 |
| Evaluation interval | 50 steps |
| Peak learning rate | $10^{-4}$ |
| Warmup steps | 40 |
| Gradient clipping | 1.0 |
| Random seed | 42 |

The optimizer is **Adafactor**.

Gradient accumulation allows multiple forward and backward passes before updating the model parameters, reducing the memory required for each individual batch.

Gradient checkpointing is also enabled to reduce GPU memory consumption.

## 10.4 Learning-rate schedule

The learning rate uses a warmup stage followed by cosine decay.

During warmup:

$$
lr(s)=lr_{\max}\frac{s}{S_w}
$$

Where:

- $s$ is the current optimizer step.
- $S_w$ is the number of warmup steps.
- $lr_{\max}=10^{-4}$.

After warmup, the implementation uses:

$$
lr(s)=lr_{\max}
\left[
0.1+0.45(1+\cos(\pi p))
\right]
$$

Where $p$ represents normalized training progress after warmup.

The schedule gradually reduces the learning rate while retaining a nonzero final learning rate.

## 10.5 Validation and checkpointing

Validation is performed every 50 optimizer steps.

The validation loop evaluates at most 30 batches and calculates the average batch loss.

When validation loss improves, the current adapter and tokenizer are saved.

The output directory is:

`checkpoints/qwen_philosophy_lora`

> [!TIP]
> This preserves the **best validation checkpoint** rather than automatically selecting the final training step.

---

# 11. Supervised Fine-Tuning

## 11.1 Objective

Continued pretraining exposes the model to philosophical writing, but it does not explicitly teach the model how to respond to questions.

Supervised fine-tuning addresses this by training the model on conversational examples.

The SFT stage teaches the model to:

- Answer philosophical questions.
- Explain philosophical concepts.
- Produce relevant and coherent responses.
- Follow the structure of the supplied conversational instructions.

## 11.2 Training data

SFT uses the prepared JSONL datasets:

- `sft_philosophy_train.jsonl`
- `sft_philosophy_val.jsonl`
- `sft_philosophy_test.jsonl`

The examples use conversational message structures and the model's chat template.

## 11.3 Assistant-only loss

The SFT implementation distinguishes between the prompt and the expected assistant response.

The prompt is rendered with:

```python
add_generation_prompt=True
```

The complete conversation is rendered with:

```python
add_generation_prompt=False
```

The prompt tokens are masked using the label value `-100`.

Consequently, the training loss is calculated on the assistant response rather than on the user's prompt.

The objective is:

$$
\mathcal{L}_{SFT}
=
-\sum_{t\in A}
\log P(x_t\mid x_{<t})
$$

Where $A$ represents the assistant-response token positions.

## 11.4 Training configuration

| Parameter | Value |
|---|---:|
| Maximum sequence length | 512 |
| Batch size | 1 |
| Gradient accumulation | 8 |
| Effective batch size | 8 |
| Epochs | 3 |
| Learning rate | $10^{-4}$ |
| Weight decay | 0.01 |
| Warmup ratio | 0.03 |
| Maximum gradient norm | 1.0 |
| Random seed | 42 |

The SFT stage continues from the CPT adapter.

The resulting adapter is saved at:

`checkpoints/qwen_philosophy_sft_lora`

The final SFT adapter represents the result of the complete adaptation process.

---

# 12. Training Environment and Hardware

The project was developed and trained in a Windows environment.

| Component | Configuration |
|---|---|
| Operating system | Windows |
| GPU | NVIDIA RTX 4050 Laptop GPU |
| GPU memory | 6 GB |
| CUDA | CUDA-enabled PyTorch environment |
| Training precision | BF16 when supported |
| Deep learning framework | PyTorch |
| Model framework | Hugging Face Transformers |
| Parameter-efficient training | PEFT |

The limited GPU memory influenced the training strategy.

Several techniques were used to reduce memory requirements:

- LoRA for parameter-efficient adaptation.
- Gradient accumulation.
- Gradient checkpointing.
- Small per-device batch sizes.
- Reduced sequence length.
- BF16 precision when supported.

These choices made it possible to train the model within the available hardware constraints.

---

# 13. Evaluation Methodology

The project evaluates three model states:

1. Original Qwen base model.
2. Qwen after continued pretraining.
3. Qwen after supervised fine-tuning.

The quantitative evaluation uses the same held-out SFT test dataset and extended tokenizer for the three models.

## 13.1 Loss

Cross-entropy loss measures how well the model predicts the correct next token.

$$
\mathcal{L}
=
-\frac{1}{N}
\sum_{i=1}^{N}\log P(y_i)
$$

A lower value indicates better next-token prediction on the evaluated data.

## 13.2 Perplexity

Perplexity is derived from cross-entropy loss:

$$
PPL=e^{\mathcal{L}}
$$

It measures the model's uncertainty when predicting the next token.

Lower perplexity indicates better predictive performance on the evaluation dataset.

## 13.3 Top-k accuracy

Top-k accuracy measures whether the correct next token appears among the model's $k$ most probable predictions.

The project evaluates:

- Top-1 accuracy.
- Top-5 accuracy.
- Top-10 accuracy.

For example, Top-5 accuracy counts a prediction as correct if the reference token is among the five highest-probability candidates.

> [!NOTE]
> These metrics evaluate next-token prediction. They do not directly measure philosophical reasoning or the correctness of complete philosophical arguments.

## 13.4 Qualitative evaluation

Quantitative metrics alone cannot determine whether a model produces philosophically accurate and coherent answers.

A separate qualitative evaluation is therefore necessary.

The intended evaluation criteria are:

| Criterion | Description |
|---|---|
| Philosophical accuracy | Correctness of philosophical concepts and claims |
| Relevance | Whether the answer addresses the question |
| Conceptual depth | Quality of explanation and conceptual development |
| Logical coherence | Consistency and structure of the argument |
| Philosophical faithfulness | Faithfulness to the relevant philosopher or philosophical tradition |

Each criterion can be rated on a scale from 1 to 5.

---

# 14. Quantitative Results

The following results were obtained on the held-out SFT test dataset.

| Model | Loss ↓ | Perplexity ↓ | Top-1 ↑ | Top-5 ↑ | Top-10 ↑ |
|---|---:|---:|---:|---:|---:|
| Base Qwen | 3.4939 | 32.91 | 35.51% | 60.64% | 69.22% |
| CPT | 3.1463 | 23.25 | 37.54% | 63.38% | 72.12% |
| SFT | **3.0018** | **20.12** | **39.11%** | **65.14%** | **73.86%** |

## 14.1 Base model to CPT

Continued pretraining improved all reported metrics.

| Metric | Base Qwen | → | CPT |
|---|---:|:---:|---:|
| Loss | 3.4939 | → | 3.1463 |
| Perplexity | 32.91 | → | 23.25 |
| Top-1 accuracy | 35.51% | → | 37.54% |
| Top-5 accuracy | 60.64% | → | 63.38% |
| Top-10 accuracy | 69.22% | → | 72.12% |

This indicates that exposure to the philosophical corpus improved next-token prediction on the evaluation dataset.

## 14.2 CPT to SFT

Supervised fine-tuning produced further improvements.

| Metric | CPT | → | SFT |
|---|---:|:---:|---:|
| Loss | 3.1463 | → | 3.0018 |
| Perplexity | 23.25 | → | 20.12 |
| Top-1 accuracy | 37.54% | → | 39.11% |
| Top-5 accuracy | 63.38% | → | 65.14% |
| Top-10 accuracy | 72.12% | → | 73.86% |

## 14.3 Overall improvement

Comparing the original base model with the final SFT model:

| Metric | Improvement |
|---|---:|
| Loss | 14.09% reduction |
| Perplexity | 38.86% reduction |
| Top-1 accuracy | +3.60 percentage points |
| Top-5 accuracy | +4.50 percentage points |
| Top-10 accuracy | +4.64 percentage points |

The results show consistent improvements across all five reported metrics.

They support the effectiveness of the adaptation process for next-token prediction on the evaluated philosophical dataset.

> [!WARNING]
> They should not, by themselves, be interpreted as proof of improved philosophical reasoning. That requires qualitative evaluation.

---

# 15. Limitations

Several limitations must be considered when interpreting the results.

## 15.1 Hardware constraints

Training was performed on a laptop GPU with 6 GB of VRAM.

This restricted the available batch sizes, sequence lengths, and training configurations.

## 15.2 Corpus coverage

The corpus focuses on five major philosophers.

Although these authors cover several important philosophical traditions, they do not represent the full diversity of philosophical literature.

## 15.3 Tokenizer compatibility

The tokenizer extension must remain compatible with the exact base model tokenizer.

The tokenizer extension script identifies `Qwen/Qwen3-1.7B` as its model source, while the final training configuration identifies `Qwen/Qwen3.5-0.8B-Base`.

> [!CAUTION]
> The exact provenance and token-ID compatibility of the saved base tokenizer must therefore be verified before claiming that the extension is fully compatible with the final base model.

## 15.4 Evaluation scope

Next-token prediction metrics measure language-model performance on the test data.

They cannot independently establish philosophical understanding, argument quality, or historical accuracy.

## 15.5 Qualitative evaluation

A systematic blind comparison of base, CPT, and SFT responses is needed to complement the quantitative results.

---

# 16. Project Structure

The principal project directories are:

```text
Philosophy/
│
├── data/
│   ├── data/
│   │   └── final_philosophy_corpus_clean.jsonl
│   │
│   └── sft/
│       ├── sft_philosophy_train.jsonl
│       ├── sft_philosophy_val.jsonl
│       └── sft_philosophy_test.jsonl
│
├── tokenizer/
│   ├── train_tokenizer.py
│   ├── test_tokenizer.py
│   ├── candidate_terms.csv
│   ├── philosophical_terms.txt
│   ├── qwen3_base/
│   └── qwen3_output/
│
├── my_model/
│   └── config.py
│
├── training/
│   ├── dataset.py
│   ├── train_cpt.py
│   ├── train_sft.py
│   └── test_sft.py
│
├── checkpoints/
│   ├── qwen_philosophy_lora/
│   └── qwen_philosophy_sft_lora/
│
└── evaluation/
    └── evaluate.py
```

This is the principal structure of the project. Additional scripts and files are retained in their existing locations.

---

# 17. Technologies

The project uses:

| Technology | Role |
|---|---|
| **Python** | Primary programming language |
| **PyTorch** | Tensor operations and model training |
| **Hugging Face Transformers** | Pretrained model and tokenizer loading |
| **Hugging Face Tokenizers** | Tokenizer operations and vocabulary extension |
| **PEFT** | LoRA-based parameter-efficient fine-tuning |
| **Adafactor** | Optimizer used in continued pretraining |
| **JSONL** | Corpus and dataset storage format |
| **CUDA** | GPU acceleration |

---

## 🎯 Conclusion

This project investigates a practical approach to adapting a pretrained language model to philosophical material under limited computational resources.

The development process moved from an initial custom Transformer implementation toward a pretrained Qwen-based architecture.

The final pipeline combines philosophical corpus construction, vocabulary extension, continued pretraining, and supervised fine-tuning.

The quantitative evaluation shows improvements in loss, perplexity, and top-k accuracy from the original base model through the CPT and SFT stages.

The resulting model provides a foundation for further research into domain adaptation, philosophical language modelling, and the evaluation of specialized language models.