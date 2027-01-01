# Combined canonical LLM report

- Created: 2027-01-01T10:38:55.237672
- Source directories: `C:\Users\Andrew\Desktop\Andrew's AI research\CrunchReLU-Experiments\results\fused\20270101_052443_llm_500m_21m_3seed_modal_linux_gelu`, `C:\Users\Andrew\Desktop\Andrew's AI research\CrunchReLU-Experiments\results\fused\20270101_052459_llm_500m_21m_3seed_modal_linux_relu2`, `C:\Users\Andrew\Desktop\Andrew's AI research\CrunchReLU-Experiments\results\fused\20270101_052513_llm_500m_21m_3seed_modal_linux_swiglu`, `C:\Users\Andrew\Desktop\Andrew's AI research\CrunchReLU-Experiments\results\fused\20270101_052531_llm_500m_21m_3seed_modal_linux_crunchrelu_v2`, `C:\Users\Andrew\Desktop\Andrew's AI research\CrunchReLU-Experiments\results\fused\20270101_052544_llm_500m_21m_3seed_modal_linux_crunchrelu_v3`, `C:\Users\Andrew\Desktop\Andrew's AI research\CrunchReLU-Experiments\results\fused\20270101_115701_llm_500m_21m_4seed_modal_linux_gelu`, `C:\Users\Andrew\Desktop\Andrew's AI research\CrunchReLU-Experiments\results\fused\20270101_115717_llm_500m_21m_4seed_modal_linux_relu2`, `C:\Users\Andrew\Desktop\Andrew's AI research\CrunchReLU-Experiments\results\fused\20270101_115732_llm_500m_21m_4seed_modal_linux_swiglu`, `C:\Users\Andrew\Desktop\Andrew's AI research\CrunchReLU-Experiments\results\fused\20270101_115747_llm_500m_21m_4seed_modal_linux_crunchrelu_v3`
- Completed runs selected: 31

| Activation | Seeds | Final val loss (mean ± std) | Δ vs GELU (mean ± std) | Δ vs ReLU² (mean ± std) | Step ms (event) | Event tok/s | Peak MB | Total params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GELU | 7 | 1.54667 ± 0.00390 | — | -0.00170 ± 0.00258 | 16.83 ± 0.14 | 486862 ± 4135 | 2178.3 ± 0.8 | 20,946,836 |
| ReLU² | 7 | 1.54837 ± 0.00157 | +0.00170 ± 0.00258 | — | 23.66 ± 0.03 | 346295 ± 414 | 2654.5 ± 0.5 | 20,946,836 |
| SwiGLU (gated MLP) | 7 | 1.54916 ± 0.00379 | +0.00249 ± 0.00481 | +0.00079 ± 0.00385 | 18.00 ± 0.02 | 455053 ± 600 | 2385.1 ± 0.0 | 20,946,836 |
| CrunchReLU V2 (learned) | 3 | 1.57620 ± 0.00272 | +0.02905 ± 0.00293 | +0.02778 ± 0.00308 | 17.16 ± 0.02 | 477344 ± 679 | 2179.1 ± 0.5 | 20,946,836 |
| CrunchReLU V3 (learned) | 7 | 1.54322 ± 0.00310 | -0.00345 ± 0.00282 | -0.00515 ± 0.00178 | 17.18 ± 0.19 | 477032 ± 5276 | 2179.1 ± 0.4 | 20,946,836 |

## Paired deltas with 95% Student-t intervals

| Comparison | Δ mean ± std (n pairs) | 95% CI | Excludes zero |
|---|---:|---:|---|
| ReLU² vs GELU | +0.00170 ± 0.00258 (7) | [-0.00069, +0.00409] | no |
| SwiGLU (gated MLP) vs GELU | +0.00249 ± 0.00481 (7) | [-0.00196, +0.00694] | no |
| CrunchReLU V2 (learned) vs GELU | +0.02905 ± 0.00293 (3) | [+0.02176, +0.03634] | yes |
| CrunchReLU V3 (learned) vs GELU | -0.00345 ± 0.00282 (7) | [-0.00606, -0.00084] | yes |
| GELU vs ReLU² | -0.00170 ± 0.00258 (7) | [-0.00409, +0.00069] | no |
| SwiGLU (gated MLP) vs ReLU² | +0.00079 ± 0.00385 (7) | [-0.00277, +0.00436] | no |
| CrunchReLU V2 (learned) vs ReLU² | +0.02778 ± 0.00308 (3) | [+0.02013, +0.03543] | yes |
| CrunchReLU V3 (learned) vs ReLU² | -0.00515 ± 0.00178 (7) | [-0.00680, -0.00351] | yes |

## Learned activation parameters by layer (mean across seeds)

- **CrunchReLU V2 (learned)**
  - a: [-0.2351, -0.3818, -0.3721, -0.2652, -0.5451, -0.5852, -0.6926, -0.7697, -0.8749, -0.7480]
  - b: [+0.0066, +0.0001, -0.0000, -0.0001, -0.0066, -0.0341, -0.0909, -0.1853, -0.3130, -0.3251]
- **CrunchReLU V3 (learned)**
  - a: [+0.1014, +0.0689, -0.2207, -0.2658, -0.3232, -0.4136, -0.5168, -0.6247, -0.6775, -0.7438]
  - b: [+0.0023, -0.0003, -0.0021, -0.0340, -0.0555, -0.1035, -0.1578, -0.2397, -0.3115, -0.3304]
