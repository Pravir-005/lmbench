# lmbench results (balanced profile)

**Hardware:** AMD Ryzen 7 7435HS | 23.15 GB RAM | NVIDIA GeForce RTX 3050 A Laptop GPU (4.0 GB VRAM)

| # | Model | Score | Quality | tok/s | Loaded GB | Offload | Notes |
|---|---|---|---|---|---|---|---|
| 1 | qwen2.5:7b | 63 | 100% | 12.8 | 4.8 | 61% |  |
| 2 | llama3.1:8b | 62 | 100% | 12.0 | 5.2 | 63% |  |
| 3 | deepseek-r1:7b | 60 | 95% | 12.9 | 4.8 | 61% |  |

## Generation speed by context size (tok/s)

| Model | 1024 ctx | 2048 ctx |
|---|---|---|
| deepseek-r1:7b | 13.0 (58% off) | 12.3 (61% off) |
| llama3.1:8b | 12.1 (60% off) | 11.5 (60% off) |
| qwen2.5:7b | 13.1 (58% off) | 12.4 (61% off) |
