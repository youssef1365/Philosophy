# Philosophical LLM — Project Explanation, Steps Taken & Mathematical Modeling

> **Note:** This document is separate from `README.md` and serves as a complete technical & mathematical reference for the project.

---

## 1. Project Overview

This project adapts a pretrained **Qwen3.5** language model (`Qwen/Qwen3.5-0.8B-Base`) to a specialized **philosophical corpus** (~437k cleaned records spanning 43 philosophers and 74 works, including Plato, Aristotle, David Hume, Immanuel Kant, Friedrich Nietzsche, Hegel, Sartre, Marx, Foucault, and Heidegger).

The project follows a **two-stage domain adaptation pipeline**:
1. **Stage 1 — Continued Pretraining (CPT):** Adapts the base model's weights and extended vocabulary to philosophical prose, terminology, and argumentation styles. *(Completed)*
2. **Stage 2 — Supervised Fine-Tuning (SFT):** Aligns the CPT model on structured `(system, user, assistant)` instruction/Q&A pairs so it answers philosophical questions directly. *(Next Step)*

---

## 2. Steps Already Taken

### Step 1: Data Retrieval, Audit & Merging (`data/`)
- **Sources:**
  - Kaggle `christopherlemke/philosophical-texts` (`107,134` sentences + 5 raw `.txt` books: Plato, Aristotle, Hume, Kant, Nietzsche).
  - Hugging Face `yjkim27/The-Philosophy-Data-Project` (`396,427` sentences across 18 philosophical schools).
- **Duplicate Analysis (`data/Preliminary/compare_datasets.py`):**
  - Identified `1,462` internal repeats in Kaggle, `25` in Hugging Face, and `7,311` cross-dataset overlaps (`1.84%`, mostly Hume and Nietzsche).
- **Unified Corpus Builder (`data/build_cpt_corpus.py`):**
  - Combined `48,099` book paragraphs with `396,427` Hugging Face records, standardized author aliases, and deduplicated on `(author, normalized_text)`.
  - Produced `data/data/final_philosophy_corpus_clean.jsonl`: **`437,296` unique records**, `74` documents, `43` authors (`153.51 MB`).

### Step 2: Domain-Extended Tokenizer (`tokenizer/`)
- Started from `Qwen3_5Tokenizer` (`tokenizer/qwen3_base`, `248,077` base tokens).
- **Fixes applied in `tokenizer/train_tokenizer.py`:**
  - Applied **Unicode NFKC normalization** to resolve OCR ligatures (e.g., `reﬂection` $\to$ `reflection`).
  - Filtered contractions, short words (`< 4` chars), stop words, and non-philosophical proper nouns (`NOISE_TERMS`).
  - Fixed `AddedToken(..., single_word=True)` boundary matching by removing dead `" " + word` variants and keeping lowercase + Title-case forms.
- **Result (`tokenizer/qwen3_output`):**
  - Extended vocabulary: **`252,038` tokens** (`+3,961` philosophical terms), `0` missing base tokens, and `3,961/3,961` single-token recognition.

### Step 3: Baseline & Reference Architectures (`model/`, `my_model/`)
1. **Compact Baseline (`model/model.py`, `train.py`, `generate.py`):**
   - `11.51M`-parameter GPT trained from scratch for `2,000` steps on Apple Silicon (`mps`) over `21.2M` train / `2.35M` validation tokens (`data/train.bin`, `data/val.bin`) with a `2,000`-token BPE tokenizer (`model/tokenizer.json`).
   - Converged from initial loss `~7.60` down to **Train Loss `3.8010`** / **Val Loss `4.1271`**.
2. **Custom 307M Reference (`my_model/`):**
   - Implemented `PhilosophyModel` (`306.97M` parameters, 12 layers, 12 heads, `n_embd=768`, RoPE, RMSNorm, SwiGLU).
   - Identified that random-init training on `~23M` tokens underfits at 307M scale (63% of parameters sit in the `252,038 × 768` embedding table), motivating **Path 1** (LoRA CPT on pretrained Qwen3.5).

### Step 4: Path 1 — Qwen3.5 LoRA Continued Pretraining (`training/train_qwen_cpt.py`)
- Loaded pretrained `Qwen/Qwen3.5-0.8B-Base` and resized embeddings to `252,038`.
- Applied **Smart Subword Initialization** for the `3,961` new philosophical tokens.
- Configured **LoRA** (`r=16`, `alpha=32`, `dropout=0.05`) via `QwenCPTConfig` (`my_model/config.py`).
- **Critical engineering fixes:**
  - **Double-Shift Bug:** `PhilosophyDataset` returns `(chunk[:-1], chunk[1:])`, and Hugging Face `CausalLM` shifts `labels` internally; fixed by passing `labels=input_ids` (or aligning single-shift), eliminating the `8.35` loss / word-salad output.
  - **6 GB VRAM Optimization:** Enabled gradient checkpointing, reduced `block_size` from `1024` to `512`, kept only `embed_tokens` in `modules_to_save`, and switched from `AdamW` to `Adafactor`.
  - **Cross-Platform Support:** Guarded `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` with `sys.platform != "win32"` (for Windows WDDM compatibility) and supported Apple Silicon `mps`.
- Saved adapter checkpoint to `checkpoints/qwen_philosophy_lora/` and verified inference with `generate_qwen.py`.

---

## 3. Mathematical Modeling

### 3.1 Tokenizer Candidate Scoring & Embedding Initialization
Each candidate word $w$ extracted after NFKC normalization is scored by the total token-count savings across the corpus:
$$\text{Score}(w) = f(w) \cdot \big(|T_{\text{base}}(\text{" "} + w)| - 1\big)$$
where $f(w)$ is the corpus frequency and $|T_{\text{base}}(\cdot)|$ is the number of subword tokens produced by the base Qwen3.5 tokenizer.

To avoid random-vector shock when resizing the embedding matrix $E \in \mathbb{R}^{|V| \times d}$ from $|V_{\text{base}}| = 248,077$ to $|V_{\text{ext}}| = 252,038$, each new token $v_{\text{new}}$ is initialized as the centroid of its base subwords $S = T_{\text{base}}(v_{\text{new}})$:
$$E[v_{\text{new}}] = \frac{1}{|S|} \sum_{s \in S} E[s]$$

---

### 3.2 Transformer Architecture & Attention
Given input embeddings $X \in \mathbb{R}^{B \times T \times d}$, each attention head $h \in \{1, \dots, H\}$ with head dimension $d_k = d / H$ projects queries, keys, and values:
$$Q = X W_Q, \quad K = X W_K, \quad V = X W_V$$

#### Rotary Position Embeddings (RoPE)
For position $m \in \{0, \dots, T-1\}$ and pair index $i \in \{0, \dots, d_k/2 - 1\}$, inverse frequencies are defined with base $\theta_{\text{base}} = 10^6$:
$$\theta_i = \theta_{\text{base}}^{-2i / d_k}$$
Each 2D pair $(q_{2i}, q_{2i+1})$ is rotated by angle $m \theta_i$:
$$R_{\Theta, m}^{(i)} \begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix} \begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix}$$
so that the inner product $\langle R_{\Theta, m} q, R_{\Theta, n} k \rangle$ depends strictly on the relative offset $(m - n)$.

#### Causal Scaled Dot-Product Attention
$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M_{\text{causal}}\right) V$$
where the causal mask prevents attending to future tokens:
$$(M_{\text{causal}})_{t, j} = \begin{cases} 0 & \text{if } j \le t \\ -\infty & \text{if } j > t \end{cases}$$

---

### 3.3 Normalization & Gated Feed-Forward Network
- **RMSNorm:**
  $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{j=1}^{d} x_j^2 + \epsilon}} \odot \gamma, \quad \epsilon = 10^{-6}$$
- **SwiGLU MLP:**
  $$\text{SwiGLU}(x) = \big(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\big) W_{\text{down}}, \quad \text{SiLU}(z) = z \cdot \sigma(z)$$

---

### 3.4 Low-Rank Adaptation (LoRA)
During Continued Pretraining, pretrained linear weights $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ remain frozen while low-rank update matrices $B \in \mathbb{R}^{d_{\text{out}} \times r}$ and $A \in \mathbb{R}^{r \times d_{\text{in}}}$ (with rank $r = 16 \ll \min(d_{\text{in}}, d_{\text{out}})$ and scaling $\alpha = 32$) are trained:
$$W' = W_0 + \frac{\alpha}{r} B A$$

---

### 3.5 Training Objective & Evaluation Metrics
For a token sequence $x = (x_1, x_2, \dots, x_T)$, the autoregressive next-token cross-entropy loss is:
$$\mathcal{L}_{\text{CPT}}(\theta) = -\frac{1}{T - 1} \sum_{t=1}^{T-1} \log P_\theta(x_{t+1} \mid x_{\le t})$$
where $P_\theta(\cdot \mid x_{\le t}) = \text{softmax}(h_t W_{\text{lm}}^\top)$.

Validation **Perplexity (PPL)** measures the effective branching factor of predictions on unseen philosophical texts:
$$\text{PPL} = \exp(\mathcal{L}_{\text{val}})$$

For **Stage 2 (SFT)**, the loss is masked on prompt/system tokens ($m_t \in \{0, 1\}$, where $m_t = 1$ only on assistant response tokens):
$$\mathcal{L}_{\text{SFT}}(\theta) = -\frac{\sum_{t=1}^{T-1} m_{t+1} \log P_\theta(x_{t+1} \mid x_{\le t})}{\sum_{t=1}^{T-1} m_{t+1}}$$
