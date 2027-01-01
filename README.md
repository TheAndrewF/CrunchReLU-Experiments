# CrunchReLU Experiments

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25792217.svg)](https://doi.org/10.5281/zenodo.25792217)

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
| `exp-20m` | 20M tokens | 6.88M-param GPT (6 layers, 4 heads, `d_model=256`) | 20,004,864 | Complete — 3 seeds, 10 activation configurations + verification gates, canonical report |
| `exp-100m` | 100M tokens | 20,946,836-param GPT (10 layers, 6 heads, `d_model=384`, `d_ff=1536`) | 100,007,936 | Complete — 3 seeds × 5 activations (GELU, ReLU², V1, V2, V3), canonical report with paired intervals |
| `exp-500m` | 500M tokens | 20,946,836-param GPT (10 layers, 6 heads, `d_model=384`, `d_ff=1536`) | 500,006,912 | Complete — initial 3-seed suite × 4 pointwise activations (GELU, ReLU², V2, V3) + parameter-matched SwiGLU gated-MLP baseline, Modal L40S, canonical report with paired intervals (tag snapshot, commit `29e30d3`) |
| `exp-500m-7seed` | 500M tokens | 20,946,836-param GPT (10 layers, 6 heads, `d_model=384`, `d_ff=1536`) | 500,006,912 | Complete — expanded suite: 7 seeds for GELU, ReLU², SwiGLU, and V3 plus 3 seeds for V2 (31 runs), extra-seed launcher, and 7-seed canonical report |

Tag naming rule: use `exp-<token-budget>`; if multiple model sizes are tested
at the same token budget, extend the tag (for example `exp-100m-21m`). Tags are
created only for completed, checked-in results — never for partial runs. The
`exp-500m` tag remains at commit `29e30d3` (the initial three-seed 500M snapshot;
unchanged); `exp-500m-7seed` is the subsequent expanded suite with seeds
1340–1343 for GELU, ReLU², SwiGLU, and V3 and the 31-run canonical report.

## Experiment tracks: non-fused vs fused

This repository keeps two experiment tracks separate and never pools them
into a single canonical report:

- **Non-fused track**: the original `exp-20m` and `exp-100m` runs. V2 and V3
  use the pure-PyTorch implementation, the fixed baselines use their standard
  implementations, and V1 uses its pre-existing package CUDA path. Outputs live
  under `results/non-fused/`.
- **Fused-kernel track**: reruns with the new Triton CUDA kernels enabled for
  learned V2/V3. Outputs live under `results/fused/`; run labels include
  `fused_kernel`, and canonical reports use separate analysis directories.
  Baseline, control, and fixed ablation activations use their pre-existing
  execution paths; the fixed V2/V3 ablations remain pure PyTorch.

The archived `exp-20m` and `exp-100m` runs were executed with the then-existing
CUDA option enabled (that is, without `--no-cuda-kernel`): V1 used its package
CUDA path, while V2/V3 were pure PyTorch. Passing `--no-cuda-kernel` with
current code also disables V1's package CUDA path, so it is appropriate only
for comparisons that exclude V1, such as the V2/V3 1M A/B probe.

The `exp-20m` and `exp-100m` tags were created before this folder split. They
are not moved; each tag remains a snapshot with its original flat `results/`
layout.

## Layout

| Path | Contents |
|---|---|
| `activations/` | `crunchrelu.py` (published V1), `crunchrelu_variants.py` (V2, V3, scaled V1 control), `crunchrelu_variants_cuda.py` (fused Triton CUDA kernels for V2/V3), `cubic_polyrelu.py` (preserved PolyReLU-era legacy module, not used in runs). |
| `benchmarks/` | `verify_activation.py` (gradcheck + stability + `torch.compile` gate + CUDA-event timing), `analyze_llm_runs.py`, `plot_llm_runs.py`, `paper_report.py`, `plot_activation_shapes.py`, `build_paper_assets.py`. |
| `models/` | `gpt.py` (matched GPT + activation registry + parameter-matched SwiGLU gated-MLP baseline), `train_llm.py` (matched training harness), `prepare_data.py` (deterministic TinyStories BPE cache builder). |
| `cloud/` | Modal deployment: `modal_app.py` (Linux/L40S verification gate, 1M smokes, parameterized 500M-token training), `modal_build_data.py` (CPU-only 500M cache builder), detached launch/watcher scripts, and `run_500m_extra_seeds_detached.py` for seeds 1340–1343. |
| `results/non-fused/` | Append-only timestamped outputs for the original non-fused track: verification gates, smoke tests, probes, ablations, pilot, 20M/100M 3-seed runs, and analyses. |
| `results/fused/` | Append-only timestamped outputs for the fused-kernel track: V2/V3 fused verification gates, 1M A/B probes, kernel-backed 20M/100M 3-seed runs, 3-seed and 7-seed 500M L40S runs, and separate analyses. |
| `environment/` | Captured environment (`environment.json`) and `pip-freeze.txt`. |
| `data/` | Data attribution/license only. Binary token caches are not committed (see `data/README.md` for rebuild commands). |
| `AGENTS.md` | Mandatory workspace rules: never overwrite runs, verification gate, strict CUDA-event timing, matched baselines. |
| `LICENSE` | MIT (code and experiment outputs). |

## Non-fused results at 20M tokens (`exp-20m`)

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

Canonical report: `results/non-fused/20261228_131037_analysis_20m_3seed_canonical_final/`
(original pure-PyTorch V2/V3 run; a kernel-backed 3-seed rerun is reported
below).

## Non-fused results at 100M tokens (`exp-100m`)

Final validation cross-entropy (nats/token; mean ± sample std over seeds
1337–1339; lower is better; 20,946,836-param GPT; 100M-token budget):

| Activation | Final val loss | Δ vs GELU | Δ vs ReLU² |
|---|---:|---:|---:|
| GELU | 1.71292 ± 0.00263 | — | +0.00125 ± 0.00237 |
| ReLU² | 1.71166 ± 0.00037 | -0.00125 ± 0.00237 | — |
| CrunchReLU V1 (learned) | 1.80805 ± 0.00397 | +0.09513 ± 0.00301 | +0.09638 ± 0.00400 |
| CrunchReLU V2 (learned) | 1.75034 ± 0.00121 | +0.03743 ± 0.00329 | +0.03868 ± 0.00114 |
| CrunchReLU V3 (learned) | **1.70658 ± 0.00112** | -0.00634 ± 0.00368 | -0.00508 ± 0.00147 |

Paired 95% Student-*t* intervals (3 seed pairs):

- **V3 − ReLU²:** `-0.00508 [-0.00874, -0.00143]` — excludes zero; V3 is
  lower on all three seeds.
- **V3 − GELU:** `-0.00634 [-0.01549, +0.00282]` — includes zero (all three
  seeds are lower, but the three-seed interval is not conclusive).
- **GELU − ReLU²:** `+0.00125 [-0.00464, +0.00714]` — statistically tied.
- **V2** is `+0.03743 [+0.02926, +0.04560]` worse than GELU and
  `+0.03868 [+0.03585, +0.04150]` worse than ReLU².
- **V1** is clearly worse than both baselines.

Conservative interpretation:

- At 100M tokens, **V3 had the best mean** and a three-seed paired interval
  versus ReLU² that excludes zero in this single setting. In the archived
  `exp-100m` run (pure-PyTorch V2/V3 path, before the fused kernels below), V3
  was slower (110.2 vs 71.0 ms/step vs ReLU²; 74.4k vs 115.4k tok/s) and used
  more memory (3,418.7 vs 2,702.9 MB), so that run alone was not an efficiency
  win.
- The V2 result changed with scale: it tied GELU at 20M but is clearly behind
  at 100M. This is exactly why the claims stay scoped to the measured setting.
- Results cover two scales, one synthetic-stories dataset, one architecture
  family, and three seeds. No universal-superiority claim is warranted.

Canonical report: `results/non-fused/20261229_140007_analysis_100m_3seed_canonical_final/`
(earlier `results/non-fused/20261229_135928_analysis_100m_3seed_canonical/` is the
first-generation report from the same run, before plot titles were
parameterized and paired CIs added to the report).

## Fused Triton-kernel experiments

The `exp-100m` loss table above was produced with the pure-PyTorch V2/V3
implementations and is unchanged. After that run, V2 and V3 received fused
Triton CUDA forward/backward kernels in `activations/crunchrelu_variants_cuda.py`.
The kernels run only in eager CUDA mode with fp16/bf16/fp32; `torch.compile`
tracing and float64 gradcheck keep using the pure-PyTorch path. Both variants
pass the full verification gate:

- `results/fused/20261229_140843_verify_CrunchReLUV2/`
- `results/fused/20261229_140949_verify_CrunchReLUV3/`

Matched 1M-token A/B probes (21M-param GPT, seed 1337, identical data and
training arguments; only the V2/V3 execution path changed):

| Activation | Path | Wall time (s) | Logged step ms | Wall tok/s | Peak MB | Final val loss |
|---|---|---:|---:|---:|---:|---:|
| GELU | probe baseline | 6.77 | 50.3–50.7 | 148,849 | 2,229.6 | 4.00217 |
| ReLU² | probe baseline | 9.47 | 70.7 | 106,423 | 2,702.9 | 3.99233 |
| V2 | pure PyTorch | 14.17 | 105.3–105.9 | 71,096 | 3,418.7 | 4.15477 |
| V2 | fused Triton | 6.73 | 50.3 | 149,641 | 2,229.1 | 4.15380 |
| V3 | pure PyTorch | 14.96 | 111.5–111.9 | 67,363 | 3,418.7 | 3.98676 |
| V3 | fused Triton | 6.74 | 50.4 | 149,422 | 2,230.0 | 3.98906 |

Conservative reading:

- The kernels remove the V2/V3 training overhead: wall time drops **2.10× for
  V2** and **2.22× for V3**, peak memory falls from **3,418.7 MB to about
  2,230 MB** (GELU-level), and step time drops from ~105/112 ms to ~50 ms,
  matching GELU in this probe.
- The fused kernels compute internally in fp32, so they are not bitwise
  identical to the pure-PyTorch bf16 path. The 1M-token V3 loss moved by
  `+0.00230` and V2 by `-0.00097`; that single-seed probe is a speed/memory
  check, not evidence of a quality change.
- The non-fused loss claims above come from the pure-PyTorch runs. The
  kernel-backed 20M and 100M reruns are reported separately below, each with
  its own run and canonical analysis directories; results from the two tracks
  are never pooled.

Probe outputs: `results/non-fused/20261229_141240_probe_21m_scale_pure_torch/` and
`results/fused/20261229_141126_probe_21m_scale_fused_kernel/`.

### Fused-kernel 20M-token 3-seed rerun

The full canonical 30-run 20M suite (10 activations × seeds 1337–1339,
6.88M-param GPT) was rerun with the fused V2/V3 path enabled. The fixed V2/V3
diagnostic ablations and all baseline/control activations use their existing
implementations. The kernel-backed run matches the original 20M loss results
within run-to-run variation and removes the V2/V3 step-time and memory penalty:

| Activation | Path | Final val loss | Step ms (event) | Event tok/s | Peak MB |
|---|---|---:|---:|---:|---:|
| GELU | 20M original | 2.30551 | 23.03 | 355,851 | 1,369.5 |
| GELU | 20M kernel run | 2.30549 | 21.96 | 373,128 | 1,369.5 |
| ReLU² | 20M original | 2.25643 | 30.82 | 265,875 | 1,561.5 |
| ReLU² | 20M kernel run | 2.25504 | 29.57 | 277,023 | 1,561.5 |
| V2 (learned) | 20M original (pure PyTorch) | 2.30261 | 42.97 | 190,670 | 1,849.5 |
| V2 (learned) | 20M kernel run | 2.30240 | **22.39** | **365,877** | **1,369.5** |
| V3 (learned) | 20M original (pure PyTorch) | 2.24879 | 45.29 | 180,895 | 1,849.5 |
| V3 (learned) | 20M kernel run | 2.25047 | **22.66** | **361,636** | **1,369.5** |

Conservative reading:

- The fused path is **1.92× faster per step for V2** (42.97 → 22.39 ms) and
  **2.00× faster for V3** (45.29 → 22.66 ms), reaching GELU-level step time,
  and peak memory falls by **480 MB** (1,849.5 → 1,369.5 MB, GELU-level).
- **V2 statistically ties GELU** in the kernel-backed rerun: paired 95% CI for
  V2 − GELU is `[-0.03389, +0.02769]` (includes zero). It remains worse than
  ReLU² (`+0.04736 [+0.03159, +0.06313]`).
- **V3 is lower than GELU** (`-0.05503 [-0.08854, -0.02152]`, excludes zero),
  while **V3 − ReLU²** is `-0.00457 [-0.01604, +0.00690]`, which still includes
  zero. V3 has the best mean but the 20M result versus ReLU² remains
  inconclusive, matching the original run.
- The kernel computes internally in fp32 and is not bitwise identical to the
  pure-PyTorch bf16 path. The V3 mean loss moved by `+0.00168` and V2 by
  `-0.00022` versus the original run; baseline GELU/ReLU² also shifted
  slightly from run-to-run nondeterminism. This is not a quality claim.

Run output: `results/fused/20261229_141737_llm_20m_3seed_fused_kernel/`;
canonical report:
`results/fused/20261229_145413_analysis_20m_3seed_fused_kernel_canonical/`.

### Fused-kernel 100M-token 3-seed rerun

The canonical 100M-token 15-run suite (GELU, ReLU², V1, V2, V3 × seeds
1337–1339; 20,946,836-param GPT) was rerun with the fused V2/V3 path enabled.
All other training settings match the original 100M run. The original
non-fused table above is unchanged.

| Activation | Path | Final val loss | Step ms (event) | Event tok/s | Peak MB |
|---|---|---:|---:|---:|---:|
| GELU | 100M original | 1.71292 | 50.58 | 161,989 | 2,229.8 |
| GELU | 100M kernel run | 1.71379 | 49.69 | 164,957 | 2,229.8 |
| ReLU² | 100M original | 1.71166 | 70.97 | 115,429 | 2,702.9 |
| ReLU² | 100M kernel run | 1.71088 | 72.25 | 114,156 | 2,702.9 |
| V1 (learned) | 100M original | 1.80805 | 53.31 | 153,685 | 2,229.7 |
| V1 (learned) | 100M kernel run | 1.80666 | 50.34 | 162,811 | 2,229.7 |
| V2 (learned) | 100M original (pure PyTorch) | 1.75034 | 101.29 | 80,954 | 3,418.7 |
| V2 (learned) | 100M kernel run | 1.75159 | **49.13** | **166,914** | **2,229.7** |
| V3 (learned) | 100M original (pure PyTorch) | 1.70658 | 110.22 | 74,381 | 3,418.7 |
| V3 (learned) | 100M kernel run | 1.70749 | **47.50** | **172,475** | **2,230.0** |

Conservative reading:

- The fused path is **2.06× faster per step for V2** (101.29 → 49.13 ms) and
  **2.32× faster for V3** (110.22 → 47.50 ms), reaching GELU-level step time.
  Peak memory falls by **~1,189 MB** (3,418.7 → ~2,230 MB, GELU-level), and
  V2/V3 event throughput rises from ~81k/74k to ~167k/172k tok/s.
- Losses are essentially unchanged: V2 `+0.00125`, V3 `+0.00091`. Baselines
  also shifted slightly (GELU `+0.00087`, ReLU² `-0.00079`, V1 `-0.00138`)
  from fp32-vs-bf16 internal rounding and run-to-run nondeterminism. This is
  not a quality claim.
- Paired 95% Student-*t* intervals in the kernel-backed 100M rerun:
  - **V2 − GELU:** `+0.03780 [+0.03375, +0.04185]` — worse than GELU.
  - **V2 − ReLU²:** `+0.04071 [+0.03470, +0.04672]` — worse than ReLU².
  - **V3 − GELU:** `-0.00630 [-0.01072, -0.00188]` — excludes zero in this
    rerun.
  - **V3 − ReLU²:** `-0.00339 [-0.01330, +0.00652]` — includes zero; not
    conclusive versus ReLU² in this rerun.
- V3 has the best mean in both 100M runs, but the 3-seed intervals are
  borderline and flip across reruns: the non-fused run’s V3 − ReLU² interval
  excluded zero while V3 − GELU included zero; the fused run shows the reverse.
  The conservative conclusion is that V3 is competitive with the strongest
  baselines at 100M in this single setting, not that it robustly beats both.

Run output: `results/fused/20261229_145733_llm_100m_21m_3seed_fused_kernel/`;
canonical report:
`results/fused/20261229_175041_analysis_100m_3seed_fused_kernel_canonical/`.

### Modal L40S 500M-token suite (with SwiGLU baseline)

A 500M-token suite was run on Modal L40S GPUs (44.4 GB, compute capability
8.9; Linux; `torch 2.12.0.dev20260408+cu128`, Triton 3.7.0, bf16) with the
same 20,946,836-param GPT (10 layers, 6 heads, `d_model=384`, `d_ff=1536`),
optimizer/schedule, and batch size (32 sequences × 256 tokens) as the 100M
fused-kernel runs. Each run processed 500,006,912 tokens (61,036 steps).
The initial suite ran three seeds (1337–1339) for all five configurations.
Four additional seeds (1340–1343) were then run for GELU, ReLU², SwiGLU, and
V3, while V2 remained at three seeds because its deficit was already decisive.
The canonical seven-seed report selects 31 runs: seven seeds for GELU, ReLU²,
SwiGLU, and V3 and three seeds for V2.

The 500M cache (`/data/tinystories_bpe8k_500m` on the Modal `crunchrelu-data`
volume) was built from the TinyStories train split, which contains
467,079,077 unique tokens under the archived BPE-8k tokenizer; the requested
500M training tokens therefore include about 6.6% repeated chunks sampled with
replacement. Tokenizer, validation split, and the first 100M training tokens
hash-match the archived 100M cache. V2/V3 passed the full verification gate on
Linux/L40S before training (`results/fused/20270101_050653_verify_CrunchReLUV2/`
and `results/fused/20270101_050722_verify_CrunchReLUV3/`), and 1M-token V3 and
SwiGLU smoke runs were also recorded.

The suite adds **SwiGLU** as a parameter-matched gated-MLP architectural
baseline (not a drop-in pointwise activation): three projections (gate, up,
down) with hidden width 1024 (`floor(2 * d_ff / 3)`) and a SiLU gate, matched
to the standard two-matrix MLP parameter count by construction, with the
remaining 20-parameter difference supplied by the existing parameter-matching
dummy vector. The pointwise activations keep the standard two-matrix MLP; V2
and V3 use the fused Triton path.

| Activation | Seeds | FFN / path | Final val loss | Event step ms | Event tok/s | Peak MB |
|---|---:|---|---:|---:|---:|---:|
| GELU | 7 | standard MLP | 1.54667 ± 0.00390 | 16.83 ± 0.14 | 486,862 ± 4,135 | 2,178.3 ± 0.8 |
| ReLU² | 7 | standard MLP | 1.54837 ± 0.00157 | 23.66 ± 0.03 | 346,295 ± 414 | 2,654.5 ± 0.5 |
| SwiGLU | 7 | gated MLP, hidden 1024 | 1.54916 ± 0.00379 | 18.00 ± 0.02 | 455,053 ± 600 | 2,385.1 ± 0.0 |
| CrunchReLU V2 (learned) | 3 | standard MLP, fused Triton | 1.57620 ± 0.00272 | 17.16 ± 0.02 | 477,344 ± 679 | 2,179.1 ± 0.5 |
| CrunchReLU V3 (learned) | 7 | standard MLP, fused Triton | 1.54322 ± 0.00310 | 17.18 ± 0.19 | 477,032 ± 5,276 | 2,179.1 ± 0.4 |

Paired 95% Student-*t* intervals within the 500M suite (seven paired seeds for
comparisons among GELU, ReLU², SwiGLU, and V3; three paired seeds for
comparisons involving V2):

- **V3 − SwiGLU:** `-0.00594 [-0.01040, -0.00148]` — excludes zero (primary comparison; V3 lower on all seven seeds).
- **V3 − GELU:** `-0.00345 [-0.00606, -0.00084]` — excludes zero (V3 lower on six of seven seeds).
- **V3 − ReLU²:** `-0.00515 [-0.00680, -0.00351]` — excludes zero (V3 lower on all seven seeds).
- **V2 − GELU:** `+0.02905 [+0.02176, +0.03634]` — worse than GELU (three seeds).
- **V2 − ReLU²:** `+0.02778 [+0.02013, +0.03543]` — worse than ReLU² (three seeds).
- **SwiGLU − GELU:** `+0.00249 [-0.00196, +0.00694]` — tied.
- **SwiGLU − ReLU²:** `+0.00079 [-0.00277, +0.00436]` — tied.
- **ReLU² − GELU:** `+0.00170 [-0.00069, +0.00409]` — tied.

Conservative reading:

- Under the pre-declared rule (primary V3 − SwiGLU; secondary V3 − GELU and
  V3 − ReLU²; superiority requires a negative mean difference and a two-sided
  95% interval excluding zero), the seven-seed 500M suite resolves a **scoped
  V3 advantage** over SwiGLU, GELU, and ReLU² in the 21M GPT / TinyStories /
  500M-token / L40S setting. This is not evidence of universal activation
  superiority.
- **V2 is clearly worse** than both pointwise baselines, continuing the 100M
  fused pattern; its three-seed deficit was decisive, so no additional V2
  seeds were run.
- **SwiGLU is statistically tied with GELU and ReLU²** in this 21M-parameter
  setting, with higher seed-to-seed variance; it is slower and uses more
  memory than GELU and the fused variants.
- The fused V2/V3 path keeps step time and peak memory at GELU level. L40S
  timings are not comparable in absolute terms to the RTX 5060 Ti 100M runs;
  within this suite, fused V2/V3 match GELU speed and are faster than both
  ReLU² and SwiGLU.
- The 500M cache resamples chunks from 467,079,077 unique tokens, so the
  budget is not a single pass over 500M unique tokens.

Initial three-seed run outputs (unchanged):
`results/fused/20270101_052443_llm_500m_21m_3seed_modal_linux_gelu/`,
`results/fused/20270101_052459_llm_500m_21m_3seed_modal_linux_relu2/`,
`results/fused/20270101_052513_llm_500m_21m_3seed_modal_linux_swiglu/`,
`results/fused/20270101_052531_llm_500m_21m_3seed_modal_linux_crunchrelu_v2/`,
`results/fused/20270101_052544_llm_500m_21m_3seed_modal_linux_crunchrelu_v3/`.
Extra-seed run outputs (seeds 1340–1343):
`results/fused/20270101_115701_llm_500m_21m_4seed_modal_linux_gelu/`,
`results/fused/20270101_115717_llm_500m_21m_4seed_modal_linux_relu2/`,
`results/fused/20270101_115732_llm_500m_21m_4seed_modal_linux_swiglu/`,
`results/fused/20270101_115747_llm_500m_21m_4seed_modal_linux_crunchrelu_v3/`.
Canonical seven-seed report:
`results/fused/20270101_103855_analysis_500m_21m_7seed_modal_linux_canonical/`
(31 runs, no duplicates). The earlier three-seed canonical report,
`results/fused/20270101_033958_analysis_500m_21m_3seed_modal_linux_canonical/`,
is retained unchanged. An initial non-detached launch was interrupted by local
client disconnects; those partial directories remain only on the Modal volume
and are excluded from all local results and this report.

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
`results/non-fused/` or `results/fused/` depending on the track.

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

### 3. Training at 100M tokens (~21M-param model)

Archived non-fused track (check out tag `exp-100m`; omit
`--no-cuda-kernel`, because the original runs kept the pre-existing CUDA option
enabled, which enables V1's package CUDA path while V2/V3 remain pure PyTorch):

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

The tag uses the flat `results/` layout from before the track split. For a
current-code V2/V3-only rerun that excludes V1, `--results-dir results/non-fused`
and `--no-cuda-kernel` can be added; that flag is not equivalent to the archived
track when V1 is included.

Fused-kernel track (default eager-CUDA Triton V2/V3 path):

```bash
python models/train_llm.py \
  --results-dir results/fused \
  --data-dir data/tinystories_bpe8k_100m \
  --activations gelu relu2 crunchrelu crunchrelu_v2 crunchrelu_v3 \
  --seeds 1337 1338 1339 \
  --max-tokens 100000000 \
  --n-layer 10 --n-head 6 --n-embd 384 --d-ff 1536 \
  --warmup-steps 500 --eval-interval 500 --log-interval 250 \
  --run-label llm_100m_21m_3seed_fused_kernel
```

### 4. Modal L40S 500M-token runs (Linux/Triton)

The 500M-token cache and runs use Modal (`cloud/modal_app.py`), with data in
the `crunchrelu-data` volume and outputs in the `crunchrelu-results` volume.
Set `CRUNCHRELU_MODAL_GPU=L40S` if the default L4 pool is queued.

```bash
modal run cloud/modal_build_data.py::build_data   # CPU cache builder, hash-checked
modal run cloud/modal_app.py::preflight           # V2/V3 verification gate + 1M smokes
modal run --detach cloud/modal_app.py::train_500m \
  --activation swiglu --seeds 1337,1338,1339
# repeat for gelu, relu2, crunchrelu_v2, crunchrelu_v3
modal volume get crunchrelu-results /fused/<new_run_dir> results/fused/<new_run_dir>
```

`modal run --detach` is required for long runs so a local client timeout does
not stop the remote app. `cloud/run_500m_suite_detached.py` launches the five
activations with staggered app creation; `cloud/watch_500m_detached.py` waits
for the detached apps to finish. After the initial three-seed suite,
`cloud/run_500m_extra_seeds_detached.py` launches seeds 1340–1343 for GELU,
ReLU², SwiGLU, and V3 (the four activations run in parallel); the resulting
31-run canonical report is produced by `benchmarks/paper_report.py` over the
five initial and four extra-seed run directories.

### 5. Analysis

See `benchmarks/paper_report.py --help` and `benchmarks/analyze_llm_runs.py --help`.
Analyze each track separately with `--results-dir results/<track>` and
`--run-dirs results/<track>/<run_dir>`; every analysis writes a new
timestamped directory under that track, never pooled across tracks.

## Provenance

- CrunchReLU was formerly named **PolyReLU**; the legacy name is preserved in
  `activations/cubic_polyrelu.py` and historical records. See the paper
  repository for the full rename timeline.
- TinyStories data attribution and license: `data/README.md` and
  `data/LICENSE` (CDLA-Sharing-1.0). TinyStories by Ronen Eldan and Yuanzhi Li,
  arXiv:2305.07759.
- Code and experiment outputs: MIT (`LICENSE`).
