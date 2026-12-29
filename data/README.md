# Data

Binary token caches are **not committed** to this repository because of size
(about 250 MB total). They are deterministic and rebuilt with
`models/prepare_data.py`.

| Cache | Tokens | Purpose |
|---|---|---|
| `data/tinystories_bpe8k/` | 24,000,000 train + 2,000,000 val | 20M-token experiments (`exp-20m`). |
| `data/tinystories_bpe8k_100m/` | 100,000,000 train + 2,000,000 val | 100M-token experiments (`exp-100m`). Same tokenizer as the 20M cache; validation split identical. |

Rebuild commands:

```bash
# 20M-scale cache
python models/prepare_data.py --out-dir data/tinystories_bpe8k \
  --train-tokens 24000000 --val-tokens 2000000 --seed 1337 --buffer-size 10000

# 100M-scale cache (reuses the exact 20M tokenizer, sha256 60f12252...3bcf)
python models/prepare_data.py --out-dir data/tinystories_bpe8k_100m \
  --train-tokens 100000000 --val-tokens 2000000 \
  --tokenizer-file data/tinystories_bpe8k/tokenizer.json \
  --seed 1337 --buffer-size 10000
```

Each cache directory contains `metadata.json` with counts, dtypes, and SHA-256
hashes, plus `tokenizer.json`, `train.bin`, and `val.bin`. Known hashes:

- 20M cache: `train.bin` `254f9009fd6da6f977e35bf9dd1c7fbfc957e514f50a1990e14b90430f6c3564`,
  `val.bin` `ce2336e21a83032052b4773d584fcbd6e5b752f89dc3d9038f95019bf7afa52a`.
- 100M cache: `train.bin` `d199ba6110c42d9fb3ee7583c88794768c044c901c476fa018ee5639f12ec368`,
  `val.bin` `ce2336e21a83032052b4773d584fcbd6e5b752f89dc3d9038f95019bf7afa52a`.
- Tokenizer (both caches): `60f122523e3c8c92275a5c452fc805af15c9b099e8bee61dbce2d387a5ae3bcf`.

## Source, citation, and license

TinyStories is by Ronen Eldan and Yuanzhi Li, *TinyStories: How small can
language models be and still speak coherent English?* (arXiv:2305.07759,
2023), from the Hugging Face dataset
[`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories).

The upstream dataset is distributed under the Community Data License Agreement
- Sharing - Version 1.0 (CDLA-Sharing-1.0); the full license text is included
as `LICENSE` in this directory. Derived token caches are subject to the same
terms.
