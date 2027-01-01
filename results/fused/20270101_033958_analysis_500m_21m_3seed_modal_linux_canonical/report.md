# Combined canonical LLM report

- Created: 2027-01-01T03:39:58.099791
- Source directories: `C:\Users\Andrew\Desktop\Andrew's AI research\CrunchReLU-Experiments\results\fused\20270101_052443_llm_500m_21m_3seed_modal_linux_gelu`, `C:\Users\Andrew\Desktop\Andrew's AI research\CrunchReLU-Experiments\results\fused\20270101_052459_llm_500m_21m_3seed_modal_linux_relu2`, `C:\Users\Andrew\Desktop\Andrew's AI research\CrunchReLU-Experiments\results\fused\20270101_052513_llm_500m_21m_3seed_modal_linux_swiglu`, `C:\Users\Andrew\Desktop\Andrew's AI research\CrunchReLU-Experiments\results\fused\20270101_052531_llm_500m_21m_3seed_modal_linux_crunchrelu_v2`, `C:\Users\Andrew\Desktop\Andrew's AI research\CrunchReLU-Experiments\results\fused\20270101_052544_llm_500m_21m_3seed_modal_linux_crunchrelu_v3`
- Completed runs selected: 15

| Activation | Seeds | Final val loss (mean ± std) | Δ vs GELU (mean ± std) | Δ vs ReLU² (mean ± std) | Step ms (event) | Event tok/s | Peak MB | Total params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GELU | 3 | 1.54715 ± 0.00036 | — | -0.00127 ± 0.00065 | 16.98 ± 0.05 | 482542 ± 1452 | 2178.2 ± 0.9 | 20,946,836 |
| ReLU² | 3 | 1.54842 ± 0.00097 | +0.00127 ± 0.00065 | — | 23.66 ± 0.02 | 346228 ± 221 | 2654.5 ± 0.6 | 20,946,836 |
| SwiGLU (gated MLP) | 3 | 1.54928 ± 0.00384 | +0.00213 ± 0.00420 | +0.00086 ± 0.00477 | 18.02 ± 0.01 | 454600 ± 329 | 2385.1 ± 0.0 | 20,946,836 |
| CrunchReLU V2 (learned) | 3 | 1.57620 ± 0.00272 | +0.02905 ± 0.00293 | +0.02778 ± 0.00308 | 17.16 ± 0.02 | 477344 ± 679 | 2179.1 ± 0.5 | 20,946,836 |
| CrunchReLU V3 (learned) | 3 | 1.54282 ± 0.00304 | -0.00433 ± 0.00280 | -0.00560 ± 0.00220 | 17.37 ± 0.06 | 471729 ± 1734 | 2179.1 ± 0.5 | 20,946,836 |

## Paired deltas with 95% Student-t intervals

| Comparison | Δ mean ± std (n pairs) | 95% CI | Excludes zero |
|---|---:|---:|---|
| ReLU² vs GELU | +0.00127 ± 0.00065 (3) | [-0.00035, +0.00289] | no |
| SwiGLU (gated MLP) vs GELU | +0.00213 ± 0.00420 (3) | [-0.00830, +0.01255] | no |
| CrunchReLU V2 (learned) vs GELU | +0.02905 ± 0.00293 (3) | [+0.02176, +0.03634] | yes |
| CrunchReLU V3 (learned) vs GELU | -0.00433 ± 0.00280 (3) | [-0.01129, +0.00263] | no |
| GELU vs ReLU² | -0.00127 ± 0.00065 (3) | [-0.00289, +0.00035] | no |
| SwiGLU (gated MLP) vs ReLU² | +0.00086 ± 0.00477 (3) | [-0.01098, +0.01270] | no |
| CrunchReLU V2 (learned) vs ReLU² | +0.02778 ± 0.00308 (3) | [+0.02013, +0.03543] | yes |
| CrunchReLU V3 (learned) vs ReLU² | -0.00560 ± 0.00220 (3) | [-0.01106, -0.00014] | yes |

## Learned activation parameters by layer (mean across seeds)

- **CrunchReLU V2 (learned)**
  - a: [-0.2351, -0.3818, -0.3721, -0.2652, -0.5451, -0.5852, -0.6926, -0.7697, -0.8749, -0.7480]
  - b: [+0.0066, +0.0001, -0.0000, -0.0001, -0.0066, -0.0341, -0.0909, -0.1853, -0.3130, -0.3251]
- **CrunchReLU V3 (learned)**
  - a: [+0.1028, +0.0745, -0.2237, -0.2621, -0.3328, -0.4274, -0.5041, -0.6343, -0.6717, -0.7532]
  - b: [+0.0032, -0.0003, -0.0003, -0.0363, -0.0593, -0.1079, -0.1540, -0.2465, -0.2946, -0.3311]
