| Defense | Keystrokes segmented | Key top-1 | Key top-3 | Words recovered | Pose distortion (RMS °) |
|---|---|---|---|---|---|
| none (baseline) | 84% | **88.0%** | 99.5% | 43.1% | 0.00 |
| noise σ=0.5° | 54% | **80.1%** | 98.0% | 6.1% | 0.50 |
| noise σ=1.0° | 36% | **72.6%** | 95.6% | 3.7% | 1.00 |
| noise σ=2.0° | 24% | **60.3%** | 87.1% | 1.1% | 2.00 |
| quantize 1.0° | 69% | **84.1%** | 98.9% | 28.0% | 0.29 |
| quantize 2.0° | 35% | **68.2%** | 93.6% | 13.7% | 0.59 |
| rate limit 10 Hz | 71% | **86.7%** | 99.4% | 23.9% | 0.71 |
| rate limit 10 Hz + noise σ=1.0° | 33% | **73.7%** | 94.9% | 3.0% | 1.23 |

Random guessing: 3.7% per key. Train: 40 users, test: 15 unseen users, seed 7.
