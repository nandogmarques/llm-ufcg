| Experimento | Parâmetros totais | Ativos/token | Val loss | Perplexidade | BPB val | tokens/s (média do treino) | Memória (MiB) | Tempo (s) |
|---|---|---|---|---|---|---|---|---|
| vanilla | 11,414,016 | 11,414,016 | 4.6659 | 106.26 | 1.3450 | 115,722 | 4,495 | 238 |
| moe_ativos | 17,733,120 | 11,423,232 | 4.5958 | 99.07 | 1.3248 | 81,145 | 4,716 | 339 |
| moe_totais | 11,429,376 | 9,847,296 | 4.7673 | 117.61 | 1.3743 | 90,361 | 4,391 | 304 |
| rmsnorm_swiglu | 11,410,688 | 11,410,688 | 4.6534 | 104.94 | 1.3414 | 109,414 | 4,310 | 251 |

| Otimização (cumulativa) | tokens/s | vs. base | Memória (MiB) | vs. base |
|---|---|---|---|---|
| Base (fp32, atenção do livro) | 46,901 | 1.00× | 6,876 | +0% |
| + fp16 + GradScaler | 76,331 | 1.63× | 5,870 | -15% |
| + SDPA | 87,238 | 1.86× | 5,423 | -21% |
| + AdamW fused | 89,658 | 1.91× | 5,423 | -21% |
| + torch.compile | 153,408 | 3.27× | 4,495 | -35% |
