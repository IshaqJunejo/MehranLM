# MehranLM Small Transformer Baseline

A reproducible causal Transformer baseline using HuggingFace `LlamaForCausalLM`, trained on `Corpus/Cleaned/` using `MehranLM-Tokenizer` from `pipeline/tokenization/files/`.

## Architecture & Setup

- **Model:** HuggingFace `LlamaForCausalLM` (`AutoModelForCausalLM`-compatible)
- **Parameters:** 13,063,424 (~13.06M) with tied input/output embeddings
- **Config:** `vocab_size=32488`, `hidden_size=256`, `intermediate_size=688`, `num_layers=6`, `num_heads=4`, `block_size=256`, `dropout=0.1`
- **Data Split (v0.2):** 95/5 line-level split (`seed=42`), filtering short stub lines (`< 4` words) **only from training** (95,112 train lines / 5,815,040 tokens), while keeping the exact full validation set (7,346 val lines / 319,232 tokens) for apples-to-apples comparison with v0.1.
- **Optimization:** AdamW (`lr=5e-4`, `weight_decay=0.1`), cosine learning-rate decay, 5% warmup, fp16 mixed precision (10 epochs; best checkpoint at Epoch 8).

## v0.1 vs. v0.2 Comparison

| Metric | v0.1 (`5 epochs`, all lines) | v0.2 (`Epoch 8 best`, `--train_min_words 4`) |
|---|---:|---:|
| **Validation Loss** | `4.6692` | **`4.4866`** |
| **Validation Perplexity** | `106.61` | **`88.82`** |
| **Validation BPC** | `1.7227` | **`1.6553`** |
| **`sindhi_sentiment_parsed.txt` BPC** | `2.1259` | **`2.0804`** |
| **`sindhi_misspelling_corrected_sentences.txt` BPC** | `2.3881` | **`2.3724`** |
| **`sindhi_misspelled_sentences.txt` BPC** | `4.0367` | **`4.1338`** |

## Validation Results (v0.2 — 10 Epochs)

| Epoch | Train Loss | Train PPL | Val Loss | Val PPL | Val BPC | Time |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7.1394 | 1260.61 | 5.6752 | 291.55 | 2.0939 | 100.3s |
| 2 | 5.3213 | 204.64 | 5.0623 | 157.96 | 1.8677 | 101.9s |
| 3 | 4.8666 | 129.88 | 4.8075 | 122.42 | 1.7737 | 103.0s |
| 4 | 4.6042 | 99.90 | 4.6622 | 105.87 | 1.7201 | 103.0s |
| 5 | 4.4147 | 82.65 | 4.5763 | 97.15 | 1.6884 | 103.0s |
| 6 | 4.2651 | 71.17 | 4.5256 | 92.35 | 1.6697 | 103.0s |
| 7 | 4.1436 | 63.03 | 4.4949 | 89.56 | 1.6584 | 103.0s |
| 8 | 4.0472 | 57.24 | 4.4866 | 88.82 | 1.6553 | 103.0s |
| 9 | 3.9751 | 53.25 | 4.4879 | 88.93 | 1.6558 | 103.0s |
| 10 | 3.9278 | 50.80 | 4.4880 | 88.94 | 1.6558 | 103.0s |

## Held-Out Evaluation (`Corpus/Testing-data/`)

Evaluated on held-out testing datasets excluded from training:

| Dataset | Lines | Loss | Perplexity | BPC |
|---|---:|---:|---:|---:|
| `sindhi_sentiment_parsed.txt` | 1,904 | 5.4863 | 241.36 | 2.0804 |
| `sindhi_misspelling_corrected_sentences.txt` | 100,000 | 6.0743 | 434.56 | 2.3724 |
| `sindhi_misspelled_sentences.txt` | 100,000 | 7.8711 | 2620.52 | 4.1338 |

## Usage

### Train (v0.2 Recommended)

```bash
cd pipeline
python model/transformer/train_transformer.py --train_min_words 4 --epochs 10
```

*(Omit --train_min_words or set --train_min_words 0 to reproduce the unfiltered v0.1 setup.)*

### Test Generation and Perplexity / BPC

Bash
```
cd pipeline
python model/transformer/testing_transformer.py --max_new_tokens 80
```

Sample outputs are saved in text_generated_by_transformer.txt. Training and evaluation metrics are stored in training_metrics.json.
