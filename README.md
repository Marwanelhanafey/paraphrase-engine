# Paraphrase Engine ✍️🔁

A **neural paraphrase generator built from scratch**: a **sequence-to-sequence model with a Bidirectional GRU encoder, a GRU decoder and Bahdanau (additive) attention**, using a **SentencePiece BPE** tokenizer and trained on the paraphrase pairs of the **Quora Question Pairs** dataset.

The project covers the full NLP pipeline, from raw CSV to an interactive app:

1. **Tokenizer training:** a 16K-token SentencePiece BPE vocabulary learned on the corpus (`spm_train.py`)
2. **Preprocessing:** normalisation, filtering, de-duplication and data augmentation (`preprocess.py`)
3. **Model:** a custom Keras BiGRU + Bahdanau attention seq2seq network, about 22 M parameters (`model.py`)
4. **Training:** teacher forcing, a PAD-masked loss and accuracy, checkpointing, LR scheduling and early stopping (`train.py`)
5. **Decoding:** a custom **beam search** with length normalisation, repetition control and a source-anchor bonus (`gui.py`, `gui_compare.py`)
6. **Benchmarking** against a large pre-trained transformer, **BART** (`eugenesiow/bart-paraphrase`), with BLEU, ROUGE-L, BERTScore, token-level P/R/F1 and latency (`metrics_report.py`)
7. **Two desktop GUIs** (Tkinter): one to paraphrase with this model, and one to compare it side by side with BART

---

## Table of Contents

- [Example Outputs](#example-outputs)
- [Results](#results)
- [How It Works](#how-it-works)
- [Model Architecture](#model-architecture)
- [Data Pipeline](#data-pipeline)
- [Training](#training)
- [Beam Search Decoding](#beam-search-decoding)
- [BART Baseline & Evaluation](#bart-baseline--evaluation)
- [The GUIs](#the-guis)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Acknowledgements](#acknowledgements)

---

## Example Outputs

Taken from [`outputs/compare_yours_vs_bart.csv`](outputs/compare_yours_vs_bart.csv) (200 sample questions):

| Input | This model (BiGRU + Attention) | BART baseline |
|-------|--------------------------------|---------------|
| how can one earn money on quora? | how can i earn money through quora? | How can I earn money through Quora? |
| what are some of your favorite childhood memories? | what is your favourite childhood memory? | What is your favorite childhood memory? |
| is the climate an hoax? | is global warming a hoax? | Is climate change a hoax? |
| what is the fastest method for learning a foreign language? | what is the best method to learn language? | What is the best method to learn any new foreign language? |
| what does hillary clinton plan on doing during her first 100 days in office if elected? | what will hillary prioritize in her first hundred days of office? | What will Hillary Clinton's plan be for her first 100 days in office? |
| how can i use my time productively during slow day at work? | how can i use my time productively at work? | How can I use my time efficiently during a slow day at work? |

The model has learned real paraphrasing behaviour: synonym substitution (*earn money on → earn money through*, *climate → global warming*), restructuring (*what does X plan on doing → what will X prioritize*) and compression, all from a model trained from scratch.

---

## Results

I re-scored the 200 sample pairs in [`outputs/compare_yours_vs_bart.csv`](outputs/compare_yours_vs_bart.csv) against the reference paraphrase. Both models' outputs were normalised the same way (lower-case, punctuation filtered) before scoring.

| Metric (vs. reference) | **This model** (BiGRU + Attention, ~22 M params, from scratch) | **BART** (`bart-large`, ~400 M params, pre-trained) |
|---|:---:|:---:|
| BLEU (sacreBLEU, corpus) | **40.5** | 37.5 |
| ROUGE-L F1 | **0.642** | 0.623 |
| Token-overlap F1 | **0.636** | 0.616 |
| Outputs identical to the input | 20.5 % | **16.0 %** |
| Average output length (words) | 9.9 | 9.9 |

On these samples, the small from-scratch model scores **on par with, or slightly above, a much larger pre-trained transformer** on n-gram overlap metrics. BART copies the input less often, so its outputs are a little more diverse. BERTScore and latency are also computed by `metrics_report.py` when you run it.

> ⚠️ **Read these numbers with care.** Overlap metrics reward staying close to the reference, and Quora references are often close to the input. In addition, `metrics_report.py` picks its "validation" samples with a different random split than `train.py`, and the training data contains both directions of every pair, so some evaluation pairs may have been seen during training. A strictly held-out test set would give a fairer comparison (see [Future Work](#future-work)).

---

## How It Works

```
 Data.csv (Quora Question Pairs)
        │  keep is_duplicate == 1
        ▼
 ┌──────────────────┐    ┌────────────────────────┐    ┌──────────────────────┐
 │  spm_train.py    │──▶│  preprocess.py         │──▶│  train.py            │
 │  SentencePiece   │    │  normalise → dedup →   │    │  BiGRU + Bahdanau    │
 │  BPE, 16K vocab  │    │  swap-augment → encode │    │  seq2seq (teacher    │
 │  → spm.model     │    │  → X.npy, Y.npy, meta  │    │  forcing) → .keras   │
 └──────────────────┘    └────────────────────────┘    └──────────┬───────────┘
                                                                   │
                         ┌─────────────────────────────────────────┴──────────┐
                         ▼                                                    ▼
              ┌──────────────────────┐                          ┌──────────────────────────┐
              │  gui.py              │                          │  gui_compare.py /        │
              │  beam-search         │                          │  metrics_report.py       │
              │  paraphrasing app    │                          │  vs. BART: BLEU, ROUGE-L,│
              └──────────────────────┘                          │  BERTScore, P/R/F1, speed│
                                                                └──────────────────────────┘
```

---

## Model Architecture

`build_seq2seq_bigru_bahdanau()` in [`src/model.py`](src/model.py):

```
Encoder input (40 tokens)                     Decoder input (39 tokens, teacher forcing)
        │                                                 │
 Embedding (16000 × 256)                         Embedding (16000 × 256)
        │                                                 │
 Bidirectional GRU (256 + 256)                            │
   ├── outputs  (B, 40, 512) ──────────────┐              │
   └── fwd/bwd final states → concat → Dense(256) ──▶ initial state
                                           │              │
                                           │        GRU (256), return_sequences
                                           │              │
                                           └──▶ Bahdanau attention ◀── decoder outputs
                                                (+ PAD mask)   │
                                                         context (B, 39, 512)
                                                               │
                                          concat [decoder output ; context]
                                                               │
                                                  Dense(16000, softmax)
                                                               │
                                              next-token probabilities
```

| Component | Details |
|-----------|---------|
| Tokenizer | SentencePiece **BPE**, vocab **16,000**, `pad=0, unk=1, bos=2, eos=3` |
| Sequence length | `MAX_LEN = 40` (encoder), 39 (decoder input/output after the shift) |
| Embeddings | 256-d, separate for encoder and decoder |
| Encoder | **Bidirectional GRU**, 256 units per direction, dropout 0.3 |
| Bridge | forward and backward final states concatenated → `Dense(256)` → decoder initial state |
| Decoder | GRU, 256 units, dropout 0.3 |
| Attention | **Bahdanau / additive**: `score = Vᵀ·tanh(W₁·h_enc + W₂·h_dec)`; padding positions masked with −1e9 before the softmax |
| Output | `[decoder state ; context]` → `Dense(16000, softmax)` |
| Parameters | **≈ 22.0 M** |

`BahdanauAttention` is a custom Keras layer with `get_config()`, so saved models reload with `custom_objects`. A unidirectional variant (`build_seq2seq_gru_bahdanau`) is also included for comparison.

---

## Data Pipeline

**Dataset:** [Quora Question Pairs](https://www.kaggle.com/competitions/quora-question-pairs), about 404K question pairs labelled `is_duplicate`. Only the **duplicate pairs (`is_duplicate == 1`)** are used, since those are true paraphrases.

**`spm_train.py`**
1. Normalises both questions of every duplicate pair and writes them to `outputs/spm_corpus.txt`.
2. Trains a **SentencePiece BPE** model (`vocab_size=16000`, `character_coverage=1.0`) → `outputs/spm.model` and `spm.vocab`.

**`preprocess.py`**
1. **Normalisation** (shared by every script, so training and inference match exactly):
   lower-case → expand contractions (*don't → do not*, *i'm → i am*, …) → keep only `[a-z0-9 ? ']` → collapse spaces.
2. **De-duplication**, both ordered `(q1, q2)` and unordered `{q1, q2}`.
3. **Data augmentation:** every pair is also added in reverse `(q2 → q1)`, so the model learns both directions and gets twice the data. A final de-duplication follows.
4. **Encoding:** `[BOS] + BPE ids + [EOS]`, post-padded or truncated to 40 tokens.
5. Saves `X.npy` / `Y.npy` (**≈ 297K training pairs** after augmentation) and `meta.json` (token ids, `MAX_LEN`, vocab size).

---

## Training

[`src/train.py`](src/train.py)

| Setting | Value |
|---------|-------|
| Objective | Next-token prediction with **teacher forcing** (`decoder_in = Y[:, :-1]`, `decoder_out = Y[:, 1:]`) |
| Loss | **PAD-masked** sparse categorical cross-entropy (padding positions are ignored) |
| Metric | **PAD-masked token accuracy** |
| Split | 90 % train / 10 % validation (`random_state=42`) |
| Optimiser | Adam, LR 1e-3 |
| Batch size | 32 |
| Epochs | up to 20 |
| Callbacks | `ModelCheckpoint` (best `val_loss`), `ReduceLROnPlateau` (×0.5, patience 1, min 1e-5), `EarlyStopping` (patience 3, restores the best weights) |
| GPU | memory growth enabled, so TensorFlow doesn't reserve all VRAM up front |

The best checkpoint is saved to `outputs/checkpoints/best_model.keras`.

---

## Beam Search Decoding

After training, the network is split into an **encoder model** and a **single-step decoder model** that share the trained weights (`build_inference_models_from_training`). A custom beam search then generates the paraphrase one token at a time:

| Technique | Default | Purpose |
|-----------|---------|---------|
| Beam width | 8 | Keep the 8 best partial hypotheses |
| Minimum length | 6 | `EOS` is blocked until 6 tokens have been generated |
| Length normalisation | α = 0.9 (GNMT-style `((5+len)/6)^α`) | Stops short outputs from being favoured |
| Repetition penalty | 1.15 | Down-weights tokens already generated |
| No-repeat n-gram | 3 | Forbids repeating any 3-gram |
| Source-anchor bonus | +0.12 | Small bonus for tokens from the input, which keeps the meaning and named entities |
| Banned tokens | `BOS`, `PAD` | Never generated |

---

## BART Baseline & Evaluation

**Baseline:** [`eugenesiow/bart-paraphrase`](https://huggingface.co/eugenesiow/bart-paraphrase), a `facebook/bart-large` model fine-tuned on the Quora, PAWS and MSR paraphrase corpora. It is wrapped in [`src/model_bart.py`](src/model_bart.py) (`BartParaphraser`):
- It applies **the same text normalisation** as this model, so the comparison is fair.
- It picks CUDA or CPU automatically.
- It supports beam search, sampling (top-p / temperature) and diverse beam search, as a single call or as a batch.

**[`src/metrics_report.py`](src/metrics_report.py)** prints a full report:
- **A) Teacher-forcing evaluation** of this model: masked validation loss and token accuracy.
- **B) Generation metrics** on 200 validation sentences for **both** models:
  **BLEU**, **ROUGE-L**, **BERTScore F1**, token-overlap **precision / recall / F1**, and **average latency (ms)**.

---

## The GUIs

### `gui.py`: Paraphrase Engine
A simple Tkinter app: type a sentence, choose the **beam width** and **minimum length**, and click **Paraphrase**. Inference runs in a background thread, so the window stays responsive. A copy-to-clipboard button is included.

### `gui_compare.py`: Your Model vs BART
A side-by-side comparison tool:
- Runs **both models** on the same input and shows both outputs with **timing in ms**.
- BART generates 3 sampled candidates (top-p 0.92, temperature 1.05). The best one is chosen:
  - **with a reference:** the candidate with the highest BERTScore F1 against it
  - **without a reference:** `similarity(input) − 0.25 × copying(input)`, which rewards keeping the meaning without copying the input
- If you enter a **reference paraphrase**, it computes **BLEU, ROUGE-L and BERTScore** for both models and names the **winner for each metric**.

---

## Project Structure

```
paraphrase-engine/
├── src/
│   ├── spm_train.py        # 1. Train the SentencePiece BPE tokenizer
│   ├── preprocess.py       # 2. Normalise, dedup, augment, encode → X.npy / Y.npy / meta.json
│   ├── model.py            #    BiGRU + Bahdanau attention seq2seq (custom Keras layer)
│   ├── train.py            # 3. Train with masked loss/accuracy and callbacks
│   ├── gui.py              # 4. Tkinter paraphrasing app (beam search)
│   ├── model_bart.py       #    Hugging Face BART paraphraser wrapper (baseline)
│   ├── gui_compare.py      # 5. Tkinter side-by-side comparison vs BART (+ live metrics)
│   └── metrics_report.py   # 6. Full evaluation report (BLEU, ROUGE-L, BERTScore, P/R/F1, latency)
├── outputs/
│   ├── checkpoints/
│   │   └── best_model.keras         # Trained model weights (88 MB, inference-ready)
│   ├── spm.model / spm.vocab        # Trained SentencePiece tokenizer
│   ├── meta.json                    # MAX_LEN, vocab size, special-token ids
│   └── compare_yours_vs_bart.csv    # 200 sample outputs: input / reference / this model / BART
├── data/
│   └── README.md                    # Where to put Data.csv (not included)
└── requirements.txt
```

Generated files that are not in the repo (re-create them with the scripts): `data/Data.csv`, `outputs/X.npy`, `outputs/Y.npy`, `outputs/spm_corpus.txt`.

> **About the checkpoint:** the original training checkpoint (264 MB) also stored the Adam optimizer state, which is only needed to resume training. To fit under GitHub's 100 MB file limit, the uploaded `best_model.keras` holds only the model architecture and trained weights (byte-identical to the original). All scripts load it with `compile=False`, so inference and evaluation work exactly as before.

---

## Installation

> Tested on **Windows** with **Python 3.8** and **TensorFlow 2.10.1**, the last TensorFlow release with native Windows GPU support.

Check what you already have before installing anything:

```bash
python --version        # 3.8 – 3.10 recommended for TensorFlow 2.10
git --version
pip show tensorflow torch transformers sentencepiece
```

Clone the repository (the trained model is included, ~88 MB):

```bash
git clone https://github.com/Marwanelhanafey/paraphrase-engine.git
cd paraphrase-engine

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

> 💡 For GPU-accelerated BART, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/).

---

## Usage

### Use the pre-trained model (no training needed)

```bash
python src/gui.py              # paraphrase with this model
python src/gui_compare.py      # compare with BART side by side (downloads BART on first run, ~1.6 GB)
python src/metrics_report.py   # full metrics report (needs X.npy / Y.npy from preprocess.py)
```

### Train from scratch

1. Download the **Quora Question Pairs** dataset and save it as `data/Data.csv` (see [`data/README.md`](data/README.md)).
2. Run the pipeline:

```bash
python src/spm_train.py     # → outputs/spm.model, spm.vocab
python src/preprocess.py    # → outputs/X.npy, Y.npy, meta.json
python src/train.py         # → outputs/checkpoints/best_model.keras
```

A GPU is strongly recommended for training.

---

## Limitations

- **Copying:** about 1 in 5 outputs is identical to the input. Quora duplicates are often near-copies, and overlap-based training rewards this.
- **Domain:** trained only on Quora *questions*, so it works best on question-style English sentences.
- **Lossy normalisation:** inputs are lower-cased and most punctuation is removed, so outputs come back lower-case.
- **Fixed length:** inputs longer than 38 BPE tokens are truncated.
- **Evaluation split:** see the note under [Results](#results). The reported numbers may be optimistic for both models.

---

## Future Work

- Evaluate on a **strictly held-out test set** that is split before augmentation, so a pair and its reverse are never on both sides
- Penalise copying, e.g. a decoding penalty based on ROUGE-L or BLEU against the input
- Replace the GRU with a **Transformer** encoder-decoder, or fine-tune T5 or BART for comparison
- Add paraphrase **diversity** metrics (Self-BLEU, iBLEU) next to the fidelity metrics
- Export the model to TF-Lite or ONNX and serve it through a small web API or Gradio demo

---

## Acknowledgements

- **Dataset:** [Quora Question Pairs](https://www.kaggle.com/competitions/quora-question-pairs) (Quora / Kaggle)
- **Baseline model:** [`eugenesiow/bart-paraphrase`](https://huggingface.co/eugenesiow/bart-paraphrase), based on `facebook/bart-large`
- **Tokenizer:** [SentencePiece](https://github.com/google/sentencepiece)
- **Attention:** Bahdanau, Cho & Bengio, *Neural Machine Translation by Jointly Learning to Align and Translate*, ICLR 2015
- **Libraries:** TensorFlow/Keras, PyTorch, Hugging Face Transformers & Evaluate

---

## Author

**Marwan El Hanafy** · GitHub: [@Marwanelhanafey](https://github.com/Marwanelhanafey)
