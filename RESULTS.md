# lmbench results (balanced profile)

**Hardware:** AMD Ryzen 7 7435HS | 23.15 GB RAM | NVIDIA GeForce RTX 3050 A Laptop GPU (4.0 GB VRAM)

| # | Model | Score | Quality | tok/s | Loaded GB | Offload | Notes |
|---|---|---|---|---|---|---|---|
| 1 | qwen2.5:7b | 60 | 98% | 11.4 | 4.8 | 67% |  |
| 2 | smollm2:135m | 59 | 49% | 228.9 | 0.3 | 0% | score reduced: quality below 60% |
| 3 | llama3.1:8b | 54 | 87% | 10.7 | 5.2 | 68% |  |

## Generation speed by context size (tok/s)

| Model | 1024 ctx | 4096 ctx |
|---|---|---|
| smollm2:135m | 273.4 | 243.2 |
| qwen2.5:7b | 11.2 (66% off) | 10.2 (67% off) |
| llama3.1:8b | 10.5 (68% off) | 9.4 (68% off) |
