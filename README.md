# Vela-lm

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-In%20Progress-yellow)

A language model built from scratch. Unigram LM tokenizer, GPT-style Transformer, instruction fine-tuning. Supports English and Vietnamese.

> **Goal**: Understand and implement the full LLM pipeline end-to-end, from raw text to a model that can answer questions.

---

## Key Features

> This is the target feature set. See **Full Pipeline Roadmap** below for what
> is actually implemented today.

- Unigram LM tokenizer implemented from scratch, Unicode-aware, handles Vietnamese diacritics
- Subword regularization sampling for robust training (Kudo 2018)
- GPT-style causal Transformer architecture, configurable from 10M to 100M+ parameters
- Full training pipeline: data collection, tokenizer, pre-training, fine-tuning, inference
- Instruction fine-tuning (SFT) with chat template for conversational capability
- Sampling strategies: greedy, top-k, top-p, temperature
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
| **v0.1** | 7.3M | Verify full pipeline works end-to-end |
| **v1.0** | 135M | Actual conversational capability |

### v0.1 config (pipeline validation, 7.31M parameters)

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

### v1.0 config (conversational target, 134.9M parameters)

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

> Both counts are exact for the configs above, as reported by `VelaLM.num_parameters()`.
> The v1.0 figure assumes untied embeddings; tying `lm_head` to `token_emb`
> (see the TODO in `model/lm.py`) would bring it down to 110.3M.

---

## Results

### v0.1 (7.3M parameters) -- Vietnamese Wikipedia

| Metric | Value |
|--------|-------|
| Parameters | 7,311,872 |
| Corpus | 495MB cleaned Vietnamese Wikipedia |
| Training tokens | 105.6M (1.01 epochs) |
| Final validation loss | 4.1666 |
| Final validation perplexity | 64.50 |
| Hardware | RTX 4060, bf16 |
| Training time | 8m 25s (13,000 steps, ~228k tokens/sec) |
| Tokenizer | 8,000 Unigram, fertility 1.298 tokens/word |

Validation loss fell monotonically across all 26 evaluations, 6.2998 to 4.1666,
and was still falling at the last step -- the model is limited by data, not by
capacity, so more corpus or more epochs would still help.

Final training loss was 4.3594 against a validation loss of 4.1666. Validation
being *lower* is the dropout gap, not an anomaly: dropout is on while training
and off while evaluating. At one epoch every token is seen once, so there is
nothing to memorise and no generalisation gap opens. The same model trained for
14 epochs on WikiText-2 ended at 3.99 train against 4.10 validation, the gap in
the other direction.

Perplexity here is not comparable to published WikiText or GPT-2 numbers, or to
the English run below: it depends entirely on the tokenizer and vocabulary. Use
it to compare this model against itself across runs, nothing else.

### v0.2 (13.9M parameters) -- full Vietnamese Wikipedia

| Metric | v0.1 | v0.2 |
|--------|------|------|
| Parameters | 5,263,872 | 13,895,424 |
| Corpus | 495MB | 1,332MB |
| Training tokens | 105.6M | 287.2M |
| Context | 256 | 512 |
| Pre-training | 8m 25s | 41m 48s |
| Validation perplexity, pre-trained | 64.50 | **27.43** |
| Validation perplexity, after SFT | 36.98 | **14.37** |

Same tokenizer and the same validation split, so the two columns compare
directly. 2.6x the parameters and 2.7x the tokens cut perplexity by 57%, and
the v0.2 model *before* fine-tuning already beats v0.1 *after* it.

The size was chosen from the data rather than picked. Chinchilla puts the
optimum near 20 tokens per parameter, and 287.2M tokens against 13.9M
parameters lands within 3% of that. A 29.5M model was benchmarked first and
rejected: 76,768 tok/s against 140,233, and it would have wanted 590M tokens.

Raising the context to 512 also recovered most of the SFT data: pairs dropped
for exceeding the context fell from 18,237 to 2,244, so 63,855 pairs trained
instead of 47,862.

### v0.4 (58.8M parameters) -- 16k tokenizer, FineWeb-VI + Wikipedia

| Metric | v0.3 | v0.4 |
|--------|------|------|
| Parameters | 42,132,480 | 58,813,440 |
| Architecture | 12L × d512, 8 heads | 16L × d512, 8 heads |
| Tokenizer | 8,000 Unigram, 1.243 tok/word | 16,000 Unigram, 1.150 tok/word |
| Corpus | Wikipedia vi 1.33GB | Wikipedia vi 1.33GB + FineWeb-VI 4.16GB |
| Training tokens | 1.008B (0.89 epochs) | 1.052B (1.00 epoch) |
| Pre-training | 6.2h (82,000 steps, ~45k tok/s) | 8h 59m (128,358 steps, ~32.5k tok/s) |
| Validation perplexity, pre-trained | 26.18 | 36.44 |
| Validation perplexity, after SFT | 8.76 (SFT val) | 11.57 (SFT val) |
| Hardware | RTX 4060, bf16 | RTX 4060, bf16 |

Two rows, two different tokenizers, so the perplexities **do not compare
directly** — v0.4 tokens average 4.0 chars against 3.7 for v0.3, so the
same text costs fewer but longer tokens and per-token loss is higher at
identical quality. The fair unit is bits per character over identical text.
On the held-out pre-training validation split (42,334,329 chars) v0.3 is
**1.275 bits/char**, v0.4 is **1.299 bits/char** — a **1.9% regression**.
On the SFT validation split, measured strictly over response tokens (the
only tokens the SFT loss covers, 3.78 vs 4.03 chars per response token),
v0.3 is **0.828 bits/char**, v0.4 is **0.877 bits/char** — **5.9% worse**.
The 40% more parameters did not buy lower entropy on this mix. The mix
itself is the likely cause: v0.4 added 4.16GB of FineWeb-VI whose SEO
boilerplate still bleeds verbatim into samples. What the 16k vocab *did*
buy is measured: fertility 1.150 against 1.244 tokens per word on the same
20k-doc sample (seed 42), so every 512-token window carries ~8% more text,
and SFT drops fell to 1,860 pairs against v0.3's 2,244.

The size again came from the data, not preference. Chinchilla puts the
optimum at 20 tokens per parameter; 58.8M against 1.05B tokens is 17.9 —
11% short of the 1.18B Chinchilla target. v0.3 at 23.9 tok/param is 20%
*over* its 0.84B target, so an extra night of training on the same
1.14B-token 8k cache would push further into memorisation. For v0.4 the
remaining 11% of the gap costs ~126M *new* tokens, not another epoch.

**SFT.** 64,239 of 66,099 Bactrian-X vi pairs fit at seq 512 with the 16k
tokenizer (1,860 dropped, 2.8%, against v0.3's 2,244), 3 epochs, 24,090
steps at lr 2e-5; data in `data/sft-vi`, checkpoints in
`checkpoints/sft-v0.4`. Final validation on the held-out 643 SFT
pairs: **11.57 ppl (2.4483 loss, 0.877 bits/response-char)** against
v0.3's **8.76 ppl (2.1703, 0.828)** — the same 6% regression as pre-
training, so it is not an SFT artefact but the corpus mix. The same
question set now gets *terminated* answers with the numbered-list format
instead of encyclopedia continuations.

**The repetition penalty moved again.** Same protocol as the v0.2 sweep —
fifteen questions across greetings, facts, lists, explanations, creative
prompts and arithmetic, greedy, 60 tokens (`scripts/sweep_penalty.py`):

| penalty | usable | empty | ran on | distinct-3 | mean logprob |
|---------|--------|-------|--------|-----------|--------------|
| 1.0 | 8/15 | 0 | 7 | 0.710 | -0.745 |
| 1.2 | 7/15 | 0 | 8 | 0.860 | -0.890 |
| 1.3 | 9/15 | 0 | 6 | 0.935 | -0.955 |
| **1.5** | **10/15** | **0** | 5 | 0.994 | **-1.148** |
| 1.8 | 9/15 | 0 | 5 | 1.000 | -1.657 |
| 2.5 | 8/15 | 0 | 6 | 1.000 | -1.918 |

For v0.3 on the identical question set and protocol, the peak sits at 1.8
(9/15 usable, -1.459 logprob); v0.4 peaks at 1.5. The per-checkpoint rule
from v0.2 holds, but the direction flipped — the sharper 16k distribution
does not simply demand a harder push this time. One thing did not change:
zero empty answers at any penalty, including 2.5, whereas v0.2 produced two
empties at 1.8. The EOS-wins-by-default collapse needs an under-trained
model to happen.

The samples show why 1.5 is the v0.4 setting:

```
Thủ đô của Việt Nam là gì?
1.0 -> ... thành phố Hà Nội và thành phố Hà Nội là thành phố Hà Nội và ...   [never stops]
1.3 -> ... thành phố Hà Nội và thành phố Hồ chí Minh là thành phố Hà Nội ... [still loops]
1.5 -> Thủ đô của Việt Nam là thành phố Hà Nội và có diện tích khoảng
       2 triệu km².                                                          [stops]
```

1.5 stops and names the right city for the first time in the project's
history — then hallucinates the area. It still cannot count either:
`Một năm có bao nhiêu tháng?` answers "khoảng 2 triệu tháng" at 1.5. At
1.8 the capital question drifts to the prime minister entirely, which is
the distinct-3 reaching 1.000 while meaning leaves the room.

**What v0.4 confirms.** +40% parameters on a Chinchilla-matched corpus
bought format stability and the first correct capital answer, and did not
buy reliable facts, counting, or stable multi-item lists. The 2-bit-per-
parameter storage argument from v0.2 still binds: 58.8M parameters is
~15MB, and arithmetic plus world knowledge do not fit in what grammar,
spelling and register already occupy. The lever for the next step is more
*clean* pre-training tokens (the FineWeb-VI share still bleeds SEO
boilerplate into samples), not more SFT epochs.

### Repetition penalty scales with the model

The setting that worked for v0.1 is wrong for v0.2, and the failure is not
subtle. At `repetition_penalty=1.15`, v0.2 is *worse* than v0.1 despite half
the perplexity:

```
Kể tên ba loại trái cây.
1.15 ->  1. Cây trồng 2. Cây trồng ... 12. Cây trồng 11. Cây trồng   [never stops]
1.8  ->  1. Cây trồng 2. Thực phẩm 3. Cà phê 4. Rượu 5. Rau
         7. Cây xanh 8. Cây cam 9. Cây chanh                          [stops]
```

Lower perplexity means a sharper distribution, so the gap between the best
token and the rest is larger. A divisive penalty removes a *proportion* of that
gap, so the same constant strips proportionally less advantage from a confident
model. The better the model, the harder the penalty has to push. Treat it as a
per-checkpoint setting, not a constant.

**How far to push it, measured.** Fifteen questions across greetings, facts,
lists, explanations, creative prompts and arithmetic, greedy, 60 tokens:

| penalty | usable answers | empty | ran on | distinct-3 | mean logprob |
|---------|---------------|-------|--------|-----------|--------------|
| 1.0 | 1/15 | 1 | 13 | 0.374 | -0.551 |
| 1.2 | 5/15 | 1 | 9 | 0.753 | -0.801 |
| **1.3** | **8/15** | **0** | 7 | 0.888 | **-1.003** |
| 1.5 | 8/15 | 0 | 7 | 0.956 | -1.343 |
| 1.8 | 7/15 | 2 | 6 | 1.000 | -1.851 |
| 2.5 | 7/15 | 2 | 6 | 1.000 | -2.010 |

"Usable" excludes answers that terminate in under five tokens. "Mean logprob"
is what the model assigns to its own output *without* the penalty applied --
a proxy for how natural the text is, and the price paid for diversity.

**1.3 is the setting.** Usable answers peak at 1.3-1.5 and fall again at 1.8,
and the reason is a trap worth naming: past 1.5 the model starts returning
*empty* answers. The penalty pushes down every token that already appeared, and
EOS never appears in a prompt, so it is the one token never penalised. Raise the
penalty far enough and EOS wins by default -- termination rate goes up while
answer quality goes down. A metric that only counts "did it stop" reports that
as an improvement.

Between 1.3 and 1.5, both give 8/15, but 1.3 costs less fluency (-1.003 against
-1.343) and it shows:

```
1.3 -> Mùa thu là một ngày đẹp trời, với những cơn gió mạnh và đầy sức sống.
1.5 -> Mùa xuân là ngày sinh nhật của người dân địa phương và đã trải qua
       nhiều khó khăn trong việc tìm kiếm những gì họ đang làm.
```

Asked for a sentence about autumn, 1.3 writes about autumn and 1.5 drifts to
spring and then to something else entirely.

Some prompts stay broken at every setting. `Kể tên ba loại trái cây` repeats one
item until 1.8, which is exactly where other prompts start collapsing to empty.
One decoding constant does not fix a model this small.

### What still does not work

Knowledge. `Thủ đô của Việt Nam là gì?` answers `Thủ đô của Việt Nam là thủ đô
của Việt Nam` -- grammatical, empty. At a higher penalty it reaches
`thủ phủ của nước này bao gồm các thành phố lớn như Hà Nội`, which at least
names the right city, but cannot state the fact plainly.

13.9M parameters is roughly 3.5MB of storage at the rough industry figure of
two bits per parameter, and Vietnamese grammar, spelling, diacritics and
sentence structure compete for the same space. Halving perplexity did not
change this and more of the same will not either. Reliable factual answers
start somewhere above a billion parameters.

### v0.1 -- WikiText-2, English (pipeline check)

| Metric | Value |
|--------|-------|
| Training tokens | 41M (13.8 epochs on 10.4MB) |
| Final validation perplexity | 60.42 |
| Training time | 4m 42s |

### v1.0 (135M parameters)

| Metric | Value |
|--------|-------|
| Parameters | 134,911,488 |
| Training tokens | TBD |
| Final perplexity | TBD |
| Hardware | TBD |
| Training time | TBD |

---

## Sample Generation

From the v0.1 Vietnamese checkpoint. This is a pre-trained model, so it
continues text rather than answering questions -- that needs Phase 6.

Sampled, `temperature=0.8 top_k=40`:

```
Hà Nội là thủ đô  ->  Hà Nội là thủ đô của Việt Nam Cộng hòa Trung Hoa. Theo
                      những năm trước năm 1805, Liên minh miền Bắc Việt Nam đã
                      có nhiều nhà sử học như Việt Nam.

Ông sinh năm      ->  Ông sinh năm 1965 tại Trường Đại học Sư phạm An Trường
                      Đại học Y khoa Quốc gia Hồ Chí Minh.

Năm 1945 , quân đội -> Năm 1945 , quân đội Trung Quốc đã bị bắt giam. Việc quân
                      Đức đã được giải vây vào lúc đó ông bị giết, bị người Đức
                      chiếm giữ, và chiếm được đất đai phải rút khỏi
```

What 7.3M parameters over 105M tokens does learn:

- **Diacritics**, without a single error across every sample: `thủ đô`,
  `chiến tranh`, `lực lượng`, `Cộng hòa`. Syllables are whole tokens, so there
  is no way for a tone mark to end up on the wrong vowel.
- **Vietnamese word order**: `thành phố lớn nhất` (noun, adjective,
  superlative), `con trai của ông`, and the idiom `một trong những`.
- **Compounds staying whole**: `chiến tranh thế giới thứ hai`,
  `Việt Nam Cộng hòa`, `Trường Đại học Sư phạm`.
- **Encyclopedia register**: `Ông sinh năm 1862.`, `Tuy nhiên, sau đó`.

What it does not learn is meaning. `Hà Nội là thủ đô của Việt Nam Cộng hòa
Trung Hoa` is grammatically flawless and factually three different countries.

Greedy decoding degenerates into loops, which is what the repetition penalty in
Phase 5 is for:

```
Việt Nam là  ->  Việt Nam là một trong những người Việt Nam Cộng hòa và Việt Nam
                 Cộng hòa và Việt Nam Cộng hòa và Việt Nam Cộng hòa và ...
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
- [x] Bounded memory and no path explosion at corpus scale
- [x] Benchmark: 270k tokens/sec encode, 181k tokens/sec with sampling
  - Measured on a 500-token vocabulary over short repeated sentences
    (`tokenizer/tests/benchmark.py`); re-measure on the real corpus before
    quoting these numbers.

> Special tokens live in Phase 2 (`data/vocab.py`) — the Unigram trainer emits
> `{token: log-prob}` and has no notion of IDs.

**Scaling to a real corpus.** Three things had to change before this could run on
500MB of crawled text:

| | Before | After |
|---|---|---|
| Seed vocabulary | every substring of every word, held at once — 100k unique words is already 2.05M entries, 5M words extrapolates to ~100M entries (~17GB) | counter pruned as it fills, so peak memory is bounded by `--seed-size` instead of by corpus size |
| Long "words" | the pre-tokenizer splits on whitespace, so one URL becomes a single 60+ character word | `--max-word-length` splits them; only the first piece carries `▁`, so decoding still restores the original |
| Sampling | enumerated every segmentation, which is `2^(n-1)`: 9.1s for a 24-character word and effectively a hang at 31 | forward-filtering / backward-sampling over the lattice, `O(n^2)`: 0.06ms at 24 characters, 0.09ms at 31 |

The sampler rewrite is exact, not an approximation — its output distribution is
tested against brute-force enumeration and is within sampling noise of drawing
from the true distribution directly.

EM itself was never the bottleneck: one `em_step` over 25k unique words takes
0.2s, so a full `train()` at 5M words extrapolates to roughly 15 minutes.

> **Why Unigram LM over BPE**: Unigram uses a probabilistic model (EM algorithm) instead of greedy merging. This produces better segmentation for Vietnamese morphology and enables subword regularization during training, making the model more robust to noise and typos.

**Reference**: Kudo & Richardson (2018) - [SentencePiece](https://arxiv.org/abs/1808.06226), Kudo (2018) - [Subword Regularization](https://arxiv.org/abs/1804.10959)

**Milestone**: tokenizer trains on corpus, encodes/decodes correctly, benchmark verified

### Phase 2 -- Data Pipeline
- [x] Special tokens `<PAD>` `<BOS>` `<EOS>` `<UNK>` `<|user|>` `<|assistant|>`, token to ID (`data/vocab.py`)
- [x] Text encoder with Viterbi / sampled segmentation, encode + decode (`data/encoder.py`)
- [x] Raw corpus loader with sliding window context (`data/dataset.py`)
  - reads `.txt` / `.jsonl` files or a directory of shards, emits EOS at
    document boundaries, and windows one flat token stream so overlapping
    strides cost no extra memory
  - input = tokens[i:i+seq_len], label = **the same slice, unshifted**
  - `VelaLM.forward` applies the next-token shift itself; shifting in the
    dataset as well would train the model to predict two tokens ahead
- [x] Padding and attention masking
  - `CausalSelfAttention` accepts a `(batch, seq_len)` padding mask; pre-training
    windows are always full, so the mask matters for SFT rather than here
- [x] PyTorch DataLoader (`build_pretraining_dataloader` in `data/dataset.py`)

**Milestone**: DataLoader returns correct batches, shapes verified

### Phase 3 -- Model
- [x] Causal multi-head self-attention (`model/attention.py`)
- [x] Transformer block: attention + FFN + LayerNorm (`model/transformer.py`)
- [x] Full model with embedding and LM head (`model/lm.py`)
- [x] Parameter count verification (7,311,872 for v0.1)

**Milestone**: forward pass runs, output shape correct, param count confirmed

### Phase 4 -- Pre-training
- [x] Training loop (`training/trainer.py`)
- [x] AdamW optimizer + cosine LR schedule with warmup
  - weight decay applies to matrices only; biases and LayerNorm gains are exempt
- [x] Gradient clipping and gradient accumulation
- [x] Checkpoint save/load, with rotation and resume
- [x] Loss and perplexity logging, WandB optional (`wandb_project` in the config)
- [x] Mixed precision on CUDA (`use_amp`, `dtype`)
- [ ] Multi-GPU via DistributedDataParallel

**Milestone v0.1**: model converges on small corpus, perplexity decreases steadily

### Phase 5 -- Inference and Sampling
- [x] Text generation (`inference/generate.py`)
- [x] Greedy decoding
- [x] Top-k sampling
- [x] Top-p (nucleus) sampling
- [x] Temperature scaling
- [ ] Repetition penalty
- [ ] KV-cache (generation currently recomputes the full context each step)

**Milestone**: model generates coherent text given a prompt

### Phase 6 -- Supervised Fine-tuning (SFT)
- [x] Instruction dataset formatter (`data/sft_dataset.py`)
- [x] Chat template, implemented as `Encoder.encode_chat` (`data/encoder.py`):
```
<|user|> {question} <|assistant|> {answer} <EOS>
```
> Settled on the special-token template rather than an Alpaca-style text one.
> The special tokens have reserved IDs, so nothing in a corpus can collide with
> them, and they cost one token each instead of a dozen.
- [x] Prompt masking: only response tokens contribute to the loss
- [x] Fine-tuning loop (`scripts/finetune.py`, lower LR, weights-only load)
- [x] Instruction data (`python -m scripts.prepare_data --source bactrian-vi`)
- [x] Evaluation on held-out Q&A pairs

**Result.** 47,862 pairs from Bactrian-X vi over 3 epochs, 8,976 steps in 201
seconds on the RTX 4060. Validation loss 4.0587 to 3.6105, perplexity 57.90 to
36.98. 28% of the pairs were dropped for exceeding seq_len=256, which is v0.1's
whole context; v1.0 at 1024 keeps nearly all of them.

The model now answers instead of continuing:

```
Xin chào, bạn là ai?     ->  Tôi không có thông tin về một người bạn.
                             [11 tokens, stopped on EOS]
Kể tên ba loại trái cây.  ->  1. Cây xanh 2. Cây xanh 3. Cây xanh
                             [13 tokens, stopped on EOS]
```

Three of four test questions terminate themselves rather than running to the
token limit, and the numbered-list format comes straight from the instruction
data. What it does not gain is knowledge: asked for Vietnam's capital it
answers `Thành phố Hồ Chí Minh là thành phố lớn nhất thế giới với dân số khoảng
2 triệu người` -- wrong city, wrong claim, wrong number, right shape. SFT
teaches the form of an answer in three minutes; the content has to come from
pre-training scale.

The embedding norms show the mechanism. `<|assistant|>` moves from 0.2537 to
0.3009, up 18.6%, while `<|user|>` and ordinary tokens drift *down* slightly
under weight decay. Neither special token is ever a prediction target -- both
sit in the masked prompt -- but `<|assistant|>` is the last token the model sees
before it has to produce an answer, so it collects gradient through the
embedding from every response token that follows. `<|user|>` sits at position 0,
too far from the supervised positions for its signal to outrun the decay. The
template works because that one vector climbed out of the noise.

> **Why SFT is needed, measured.** The pre-trained model writes fluent
> Vietnamese but continues text rather than answering. Asked `Hà Nội ở đâu?` it
> replies `ông là người có thể làm quan trọng trong việc. Ông cũng là một người
> con trai của nhà vua Lê` -- it sees a question mark and switches to
> encyclopedia biography, the only register it has read.
>
> Wrapping the question in the chat template changes nothing, and the embedding
> norms say why. After 13,000 pre-training steps, `<EOS>` sits at 0.4730 and
> `<UNK>` at 0.4082, both near the 0.4492 average of ordinary tokens, because
> both appear in the corpus. `<|user|>` and `<|assistant|>` sit at 0.2679 and
> 0.2537 -- *below* their 0.32 initialisation, because they never appeared, so
> they received no gradient while AdamW's decoupled weight decay shrank them
> every step. The template is two decayed noise vectors until SFT trains them.

**Milestone**: model responds to questions in correct format

### Phase 7 -- Evaluation
- [ ] Perplexity on test set
- [ ] BLEU score on held-out generations
- [ ] Manual quality check: coherence, relevance, language correctness
- [ ] Side-by-side comparison: v0.1 (7.3M) vs v1.0 (135M) on same prompts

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
│       ├── test_unigram.py
│       ├── test_pretokenizer.py
│       ├── test_trainer.py
│       ├── test_sampler.py
│       ├── test_io.py
│       ├── benchmark.py
│       └── fixtures/
├── data/
│   ├── vocab.py            # special tokens, token to ID mapping
│   ├── encoder.py          # text to ID conversion, encode/decode
│   ├── dataset.py          # pre-training DataLoader
│   ├── sft_dataset.py      # instruction fine-tuning DataLoader
│   └── tests/
│       ├── test_encoder.py
│       └── test_dataset.py
├── model/
│   ├── attention.py        # causal multi-head self-attention
│   ├── transformer.py      # transformer block
│   └── lm.py               # full model
├── training/
│   ├── trainer.py          # training loop
│   ├── config.py           # hyperparameters
│   └── tests/
│       └── test_trainer.py
├── configs/
│   ├── v0.1.json           # 7.3M params, CPU
│   └── v1.0.json           # 135M params, GPU
├── inference/
│   ├── generate.py         # text generation and sampling
│   └── tests/
│       └── test_generate.py
├── api/
│   └── main.py             # FastAPI server
├── scripts/
│   ├── collect_data.py     # run full data collection pipeline
│   ├── train_tokenizer.py  # train Unigram LM tokenizer on corpus
│   ├── train_model.py
│   ├── finetune.py
│   ├── prepare_data.py     # build a corpus from a public dataset
│   ├── smoke_test.py       # end-to-end pipeline check on the fixture corpus
│   └── tests/
│       └── test_prepare_data.py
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
| v0.1, 7.3M parameters | CPU only | Any GPU |
| v1.0, 135M parameters | 8GB VRAM | 16GB+ VRAM |

---

## Quickstart

```bash
git clone https://github.com/Vela-LM/vela-lm.git
cd vela-lm

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

All commands are run as modules from the repository root, so that the packages
(`tokenizer`, `data`, `model`, ...) resolve:

Build a corpus. Phase 0.5 builds one by crawling, which is the path to the
10GB+ that v1.0 needs, but the sources listed above are downloadable and v0.1
only needs a few hundred MB, so pre-training does not have to wait on the crawler:
```bash
python -m scripts.prepare_data --source wikitext-2                 # English, ~13MB, quick check
python -m scripts.prepare_data --source wikipedia-vi --limit-mb 500  # Vietnamese, the real v0.1 corpus
```

Check the pipeline end to end on the bundled fixture corpus — trains a tokenizer,
encodes text, trains a small model, and generates from it in about a minute:
```bash
python -m scripts.smoke_test
```

Train the tokenizer on a real corpus:
```bash
python -m scripts.train_tokenizer \
  --corpus data/processed/corpus.txt \
  --vocab-size 8000 \
  --output tokenizer/artifacts/vocab.json
```

`--seed-size` caps the seed substring vocabulary and is what bounds peak memory;
`--max-word-length` splits URL-like runs before segmentation. See the scaling
note under Phase 1.

Pre-train:
```bash
python -m scripts.train_model --config configs/v0.1.json
python -m scripts.train_model --config configs/v0.1.json --resume checkpoints/v0.1/step_500.pt
```

`configs/v0.1.json` and `configs/v1.0.json` hold the two configurations from the
Scale Roadmap above. A config file has up to three sections — `model`,
`training` and `data` — and an unknown field is an error rather than a silent
default, so a typo cannot quietly leave a hyperparameter unset. `vocab_size` is
always taken from the tokenizer artifact, overriding whatever the config says.

Run the tests:
```bash
python -m tokenizer.tests.test_unigram
python -m tokenizer.tests.test_pretokenizer
python -m tokenizer.tests.test_sampler
python -m tokenizer.tests.test_io
python -m tokenizer.tests.test_trainer
python -m data.tests.test_encoder
python -m data.tests.test_dataset
python -m scripts.tests.test_prepare_data
python -m inference.tests.test_generate
python -m training.tests.test_trainer
```

The remaining entry points exist but are not wired up yet:

```bash
python -m scripts.collect_data   # Phase 0.5 -- crawl/ modules are stubs
python -m scripts.finetune       # Phase 6  -- data/sft_dataset.py is a stub
```

There is no generation CLI yet; use `inference.generate.generate()` directly,
as `scripts/smoke_test.py` does.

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
