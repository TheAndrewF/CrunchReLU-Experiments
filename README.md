# CrunchReLU Experiments

Append-only verification, benchmarking, and scaling harness for the
**CrunchReLU** activation family (V1, V2, V3, and controls). This repository
holds every experiment-related artifact: activation implementations, the
activation verification gate, the matched GPT training harness, analysis
scripts, environment metadata, and all completed timestamped run outputs.

Companion repositories:

- [`TheAndrewF/CrunchReLU-Paper`](https://github.com/TheAndrewF/CrunchReLU-Paper) — frozen paper artifact, manuscript, and release `v1.0.1`.
- [`TheAndrewF/CrunchReLU-Test-Suite`](https://github.com/TheAndrewF/CrunchReLU-Test-Suite) — interactive MNIST benchmark/test suite for the core activation.
- [`TheAndrewF/polycrunch`](https://github.com/TheAndrewF/polycrunch) — packaged NumPy/PyTorch/CUDA implementation (`polycrunch==0.4.0`).

## Experiment-size tags

Tags are organized by **experiment size** (`exp-<token budget>`) rather than
semantic version numbers. Each tag marks a reproducible snapshot of the code
and results for that scale.

| Tag | Scale | Model | Tokens | Status |
|---|---|---|---|---|
| `exp-20m` | 20M tokens | 6.88M-param GPT | 20,004,864 | Complete — 3 seeds, 5 activations + controls, verification gates, canonical report |
| `exp-100m` | 100M tokens | 21.0M-param GPT (10 layers, 6 heads, `d_embd=384`) | 100,000,000 | In progress — results are added to `main` as runs complete; tag is created only when all 15 runs finish |

Tag naming rule: use `exp-<token-budget>`; if multiple model sizes are tested
at the same token budget, extend the tag (for example `exp-100m-21m`). Tags are
created only for completed, checked-in results — never for partial runs.

## Layout

| Path | Contents |
|---|---|
| `activations/` | `crunchrelu.py` (published V1), `crunchrelu_variants.py` (V2, V3, scaled V1 control), `cubic_polyrelu.py` (preserved PolyReLU-era legacy module, not used in runs). |
| `benchmarks/` | `verify_activation.py` (gradcheck + stability + `torch.compile` gate + CUDA-event timing), `analyze_llm_runs.py`, `plot_llm_runs.py`, `paper_report.py`, `plot_activation_shapes.py`, `build_paper_assets.py`. |
| `models/` | `gpt.py` (matched GPT + activation registry), `train_llm.py` (matched training harness), `prepare_data.py` (deterministic TinyStories BPE cache builder). |
| `results/` | Append-only timestamped run outputs (`results/YYYYMMDD_HHMMSS_<run_label>/`): verification gates, smoke tests, probes, ablations, pilot, 3-seed comparisons, and analysis reports. |
| `environment/` | Captured environment (`environment.json`) and `pip-freeze.txt`. |
| `data/` | Data attribution/license only. Binary token caches are not committed (see `data/README.md` for rebuild commands). |
| `AGENTS.md` | Mandatory workspace rules: never overwrite runs, verification gate, strict CUDA-event timing, matched baselines. |
| `LICENSE` | MIT (code and experiment outputs). |

## Result summary at 20M tokens (`exp-20m`)

Final validation cross-entropy (nats/token; mean ± sample std over seeds
1337–1339; lower is better; 6.88M-param GPT):

| Activation | Final val loss | vs GELU | vs ReLU² |
|---|---:|---:|---:|
| GELU | 2.3055 ± 0.0008 | — | +0.0491 ± 0.0074 |
| SiLU | 2.4207 ± 0.0046 | +0.1152 ± 0.0044 | +0.1642 ± 0.0101 |
| ReLU² | 2.2564 ± 0.0081 | -0.0491 ± 0.0074 | — |
| CrunchReLU V1 (learned) | 2.5024 ± 0.0052 | +0.1969 ± 0.0060 | +0.2460 ± 0.0130 |
| CrunchReLU V2 (learned) | 2.3026 ± 0.0049 | -0.0029 ± 0.0044 | +0.0462 ± 0.0086 |
| CrunchReLU V3 (learned) | 2.2488 ± 0.0108 | -0.0567 ± 0.0101 | -0.0076 ± 0.0035 |

Conservative interpretation:

- **V1 is worse** than GELU, SiLU, and ReLU².
- **V2 statistically ties GELU**; the paired interval versus GELU includes zero.
- **V3 has the best mean**, slightly ahead of ReLU², but the three-seed 95%
  paired *t* interval for V3 − ReLU² is `[-0.01642, +0.00113]`, which includes
  zero. Treat it as a small, consistent edge in this setting, not a decisive
  win.
- This is one controlled small-scale, three-seed setting without a clear
  efficiency advantage; it does not establish universal superiority.

Canonical report: `results/20261228_131037_analysis_20m_3seed_canonical_final/`.

## Reproducing

The rules in `AGENTS.md` apply to every new experiment.

### 1. Verification gate

```bash
python benchmarks/verify_activation.py --help
```

Every new or modified activation must pass `torch.autograd.gradcheck`
(float64), finiteness across `[-100, 100]` in float32/bfloat16 (forward and
backward), and `torch.compile(..., fullgraph=True)` forward/backward before
training. Verification runs write to a fresh timestamped directory under
`results/`.

### 2. Token cache

The 20M-scale cache is the 24M-train / 2M-val TinyStories BPE-8k cache
(`vocab_size=8192`, seed `1337`, shuffle buffer `10000`):

```bash
python models/prepare_data.py --out-dir data/tinystories_bpe8k \
  --train-tokens 24000000 --val-tokens 2000000 --seed 1337 --buffer-size 10000
```

The 100M-scale cache reuses the exact same tokenizer:

```bash
python models/prepare_data.py --out-dir data/tinystories_bpe8k_100m \
  --train-tokens 100000000 --val-tokens 2000000 \
  --tokenizer-file data/tinystories_bpe8k/tokenizer.json \
  --seed 1337 --buffer-size 10000
```

### 3. Training at 100M tokens (21M model)

```bash
python models/train_llm.py \
  --data-dir data/tinystories_bpe8k_100m \
  --activations gelu relu2 crunchrelu crunchrelu_v2 crunchrelu_v3 \
  --seeds 1337 1338 1339 \
  --max-tokens 100000000 \
  --n-layer 10 --n-head 6 --n-embd 384 --d-ff 1536 \
  --warmup-steps 500 --eval-interval 500 --log-interval 250 \
  --run-label llm_100m_21m_3seed_main
```

### 4. Analysis

See `benchmarks/paper_report.py --help` and `benchmarks/analyze_llm_runs.py --help`.
Every analysis writes a new timestamped directory under `results/`.

## Provenance

- CrunchReLU was formerly named **PolyReLU**; the legacy name is preserved in
  `activations/cubic_polyrelu.py` and historical records. See the paper
  repository for the full rename timeline.
- TinyStories data attribution and license: `data/README.md` and
  `data/LICENSE` (CDLA-Sharing-1.0). TinyStories by Ronen Eldan and Yuanzhi Li,
  arXiv:2305.07759.
- Code and experiment outputs: MIT (`LICENSE`).
