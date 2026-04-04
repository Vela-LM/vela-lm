# Vela-lm

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-In%20Progress-yellow)

A language model built from scratch. Unigram LM tokenizer, GPT-style Transformer, instruction fine-tuning. Supports English and Vietnamese.

> **Goal**: Understand and implement the full LLM pipeline end-to-end, from raw text to a model that can answer questions.

---

## Key Features

- Unigram LM tokenizer implemented from scratch, Unicode-aware, handles Vietnamese diacritics
- Subword regularization sampling for robust training (Kudo 2018)
- GPT-style causal Transformer architecture, configurable from 10M to 100M+ parameters
- Full training pipeline: data collection, tokenizer, pre-training, fine-tuning, inference
- Instruction fine-tuning (SFT) with chat template for conversational capability
- Sampling strategies: greedy, top-k, temperature, repetition penalty
- Data collection pipeline with crawler, cleaner, and deduplication
- Bilingual support: English and Vietnamese
- FastAPI inference server with streaming response
- WandB logging, checkpoint save/load

---

## Team

| Name | Role | Responsibilities |
|------|------|-----------------|
| **Mai Huu Minh Thong** (Tommy Mai) | Project Lead / ML Engineer | Model architecture, tokenizer, training pipeline, project direction |
| **Le Trung Hieu** | ML Engineer (NLP) | Model training, NLP experiments, evaluation |
| **Phan Nhat Tien** | Fullstack Engineer | Web interface, model inference API integration |
| **Phan Quoc Huy** | Fullstack Engineer | Backend services, AI integration and testing |
| **Aric Nguyen** | Data Engineer (Advisor) | Data pipeline design, large-scale data processing guidance |

---

## Architecture

![Architecture](docs/architecture.svg)

---

## Scale Roadmap

| Stage | Parameters | Purpose |
|-------|-----------|---------|
| **v0.1** | ~10M | Verify full pipeline works end-to-end |
| **v1.0** | ~100M | Actual conversational capability |

### v0.1 config (pipeline validation, ~10M parameters)

```python
config = {
    "vocab_size":  8_000,
    "n_layers":    4,
    "n_heads":     8,
    "d_model":     256,
    "d_ff":        1_024,
    "max_seq_len": 256,
    "dropout":     0.1,
}
# runs on CPU
```

### v1.0 config (conversational target, ~100M parameters)

```python
config = {
    "vocab_size":  32_000,
    "n_layers":    12,
    "n_heads":     12,
    "d_model":     768,
    "d_ff":        3_072,
    "max_seq_len": 1_024,
    "dropout":     0.1,
}
# requires GPU, minimum 8GB VRAM
```

---

## Results

> Results will be updated after training is complete.

### v0.1 (~10M parameters)

| Metric | Value |
|--------|-------|
| Parameters | ~10M |
| Training tokens | TBD |
| Final perplexity | TBD |
| Hardware | CPU |
| Training time | TBD |

### v1.0 (~100M parameters)

| Metric | Value |
|--------|-------|
| Parameters | ~100M |
| Training tokens | TBD |
| Final perplexity | TBD |
| Hardware | TBD |
| Training time | TBD |

---

## Sample Generation

> Samples will be updated after SFT is complete.

```
Prompt:
Xin chào, bạn là ai?

Response:
(TBD after training)
```

```
Prompt:
What is a transformer model?

Response:
(TBD after training)
```

---

## Full Pipeline Roadmap

### Phase 0 -- Setup
- [x] Project structure
- [x] Git repository
- [x] README

### Phase 0.5 -- Data Collection

> Collect and clean raw text corpus for both pre-training and SFT. Must be done before Phase 1.

- [ ] Web crawler (`crawl/web_crawler.py`)
- [ ] Text cleaner, remove HTML, normalize encoding, strip noise (`crawl/cleaner.py`)
- [ ] Deduplication, exact and near-dedup (`crawl/dedup.py`)
- [ ] Formatter, output plain `.txt` per document (`crawl/formatter.py`)
- [ ] SFT pair extractor, scrape Q&A format content (`crawl/sft_scraper.py`)

**Pre-training sources (Vietnamese):**

| Source | Type | Notes |
|--------|------|-------|
| [Wikipedia VI dump](https://dumps.wikimedia.org/viwiki/) | Encyclopedia | Clean, free, recommended first |
| VnExpress | News | Diverse topics, check ToS |
| Tuoi Tre, Thanh Nien | News | Good formal Vietnamese |
| truyen.tangthuvien.vn | Literature | Natural prose, diverse vocabulary |

**Pre-training sources (English):**

| Source | Type | Notes |
|--------|------|-------|
| [WikiText-2](https://huggingface.co/datasets/wikitext) | Encyclopedia | Ready-to-use, good for v0.1 pipeline test |
| [CC-100 en](https://huggingface.co/datasets/cc100) | Web crawl | Large, use for v1.0 |

**SFT sources:**

| Source | Type | Notes |
|--------|------|-------|
| [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) | EN instruction | 52K pairs, ready-to-use |
| [Bactrian-X vi](https://huggingface.co/datasets/MBZUAI/Bactrian-X) | VI instruction | Ready-to-use |
| VnExpress Q&A section | VI Q&A | Crawl manually |

**Crawl rules:**
- Always check `robots.txt` and ToS before crawling any site
- Rate limit requests, minimum 1 to 2 seconds between requests
- Deduplicate aggressively, duplicate data causes overfitting
- Target minimum corpus size: **500MB** for v0.1, **10GB+** for v1.0

**Milestone**: clean corpus ready, deduplicated, split into train/valid/test

### Phase 1 -- Unigram LM Tokenizer
- [x] Normalizer, Unicode NFC, Vietnamese diacritic handling (`tokenizer/normalizer.py`)
- [x] Pre-tokenizer, whitespace split with `▁` boundary marker (`tokenizer/pretokenizer.py`)
- [x] Unigram LM core, Viterbi segmentation + EM training loop (`tokenizer/unigram.py`)
- [x] Corpus trainer, stream large files, count word frequencies (`tokenizer/trainer.py`)
- [x] Save / load vocab as JSON (`tokenizer/tokenizer_io.py`)
- [x] Subword regularization sampler, alpha-controlled sampling (`tokenizer/sampler.py`)
- [x] Special tokens: `<PAD>`, `<BOS>`, `<EOS>`, `<UNK>`, `<|user|>`, `<|assistant|>`
- [x] Benchmark: 270k tokens/sec encode, 181k tokens/sec with sampling

> **Why Unigram LM over BPE**: Unigram uses a probabilistic model (EM algorithm) instead of greedy merging. This produces better segmentation for Vietnamese morphology and enables subword regularization during training, making the model more robust to noise and typos.

**Reference**: Kudo & Richardson (2018) - [SentencePiece](https://arxiv.org/abs/1808.06226), Kudo (2018) - [Subword Regularization](https://arxiv.org/abs/1804.10959)

**Milestone**: tokenizer trains on corpus, encodes/decodes correctly, benchmark verified

### Phase 2 -- Data Pipeline
- [ ] Special token mapping, token to ID (`data/vocab.py`)
- [ ] Text encoder, convert text to list of IDs (`data/encoder.py`)
- [ ] Raw corpus loader with sliding window context (`data/dataset.py`)
  - input = tokens[i:i+seq_len], label = tokens[i+1:i+seq_len+1]
- [ ] Padding and attention masking
- [ ] PyTorch DataLoader (`data/dataloader.py`)

**Milestone**: DataLoader returns correct batches, shapes verified

### Phase 3 -- Model
- [ ] Causal multi-head self-attention (`model/attention.py`)
- [ ] Transformer block: attention + FFN + LayerNorm (`model/transformer.py`)
- [ ] Full model with embedding and LM head (`model/lm.py`)
- [ ] Parameter count verification (~10M for v0.1)

**Milestone**: forward pass runs, output shape correct, ~10M params confirmed

### Phase 4 -- Pre-training
- [ ] Training loop (`training/trainer.py`)
- [ ] AdamW optimizer + cosine LR schedule with warmup
- [ ] Gradient clipping
- [ ] Checkpoint save/load
- [ ] Loss and perplexity logging (WandB)

**Milestone v0.1**: model converges on small corpus, perplexity decreases steadily

### Phase 5 -- Inference and Sampling
- [ ] Text generation (`inference/generate.py`)
- [ ] Greedy decoding
- [ ] Top-k sampling
- [ ] Temperature scaling
- [ ] Repetition penalty

**Milestone**: model generates coherent text given a prompt

### Phase 6 -- Supervised Fine-tuning (SFT)
- [ ] Instruction dataset formatter (`data/sft_dataset.py`)
- [ ] Chat template:
```
<|user|> {question}
<|assistant|> {answer}
```
- [ ] Fine-tuning loop (lower LR, fewer epochs than pre-training)
- [ ] Evaluation on held-out Q&A pairs

**Milestone**: model responds to questions in correct format

### Phase 7 -- Evaluation
- [ ] Perplexity on test set
- [ ] BLEU score on held-out generations
- [ ] Manual quality check: coherence, relevance, language correctness
- [ ] Side-by-side comparison: v0.1 (10M) vs v1.0 (100M) on same prompts

### Phase 8 -- API
- [ ] FastAPI server (`api/main.py`)
- [ ] `POST /generate` endpoint
- [ ] Streaming response (token-by-token)
- [ ] Docker containerization

---

## Project Structure

```
vela-lm/
├── crawl/
│   ├── web_crawler.py      # crawl raw text from web sources
│   ├── cleaner.py          # clean HTML, normalize encoding
│   ├── dedup.py            # exact and near deduplication
│   ├── formatter.py        # output plain text per document
│   └── sft_scraper.py      # scrape Q&A pairs for SFT
├── docs/
│   └── architecture.svg    # architecture diagram
├── tokenizer/
│   ├── normalizer.py       # Unicode NFC, Vietnamese diacritic handling
│   ├── pretokenizer.py     # whitespace split, ▁ boundary marker
│   ├── unigram.py          # Unigram LM: seed vocab, Viterbi, EM, pruning
│   ├── trainer.py          # stream corpus, count word freqs, train
│   ├── tokenizer_io.py     # save/load vocab as JSON
│   ├── sampler.py          # subword regularization sampling
│   └── tests/
│       ├── test_normalizer.py
│       ├── test_pretokenizer.py
│       ├── test_pipeline.py
│       ├── test_unigram.py
│       ├── test_trainer.py
│       ├── test_sampler.py
│       └── benchmark.py
├── data/
│   ├── vocab.py            # special tokens, token to ID mapping
│   ├── encoder.py          # text to ID conversion
│   ├── dataset.py          # pre-training DataLoader
│   └── sft_dataset.py      # instruction fine-tuning DataLoader
├── model/
│   ├── attention.py        # causal multi-head self-attention
│   ├── transformer.py      # transformer block
│   └── lm.py               # full model
├── training/
│   ├── trainer.py          # training loop
│   └── config.py           # hyperparameters
├── inference/
│   └── generate.py         # text generation and sampling
├── api/
│   └── main.py             # FastAPI server
├── scripts/
│   ├── collect_data.py     # run full data collection pipeline
│   ├── train_tokenizer.py  # train Unigram LM tokenizer on corpus
│   ├── train_model.py
│   └── finetune.py
├── checkpoints/            # (gitignored) saved model weights
├── data/raw/               # (gitignored) raw corpus files
├── data/processed/         # (gitignored) cleaned and tokenized data
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Hardware Requirements

| Stage | Minimum | Recommended |
|-------|---------|-------------|
| v0.1, 10M parameters | CPU only | Any GPU |
| v1.0, 100M parameters | 8GB VRAM | 16GB+ VRAM |

---

## Quickstart

```bash
git clone https://github.com/Vela-LM/vela-lm.git
cd vela-lm

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Collect and clean data:
```bash
python scripts/collect_data.py \
  --source wikipedia-vi \
  --output data/raw/ \
  --limit 500mb
```

Train tokenizer:
```bash
python scripts/train_tokenizer.py \
  --corpus data/processed/corpus.txt \
  --vocab-size 8000 \
  --output tokenizer/vocab.json
```

Pre-train:
```bash
python scripts/train_model.py --config training/config.py
```

Fine-tune on instructions:
```bash
python scripts/finetune.py \
  --checkpoint checkpoints/pretrain_final.pt \
  --data data/processed/sft_pairs.jsonl
```

Generate:
```bash
python inference/generate.py \
  --checkpoint checkpoints/sft_final.pt \
  --prompt "Xin chao, ban la ai?" \
  --temperature 0.8 \
  --top-k 40
```

---

## Requirements

- Python 3.10+
- PyTorch 2.0+
- CUDA 11.8+ (optional for v0.1, required for v1.0)
- requests, beautifulsoup4, tqdm (for data collection)

---

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) -- Transformer architecture
- [Language Models are Unsupervised Multitask Learners](https://openai.com/research/language-unsupervised) -- GPT-2
- [SentencePiece: A simple and language independent subword tokenizer](https://arxiv.org/abs/1808.06226) -- Unigram LM tokenizer
- [Subword Regularization: Improving Neural Network Translation Models](https://arxiv.org/abs/1804.10959) -- Subword sampling
- [Training language models to follow instructions](https://arxiv.org/abs/2203.02155) -- InstructGPT / SFT

---

## License

MIT
