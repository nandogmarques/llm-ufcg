| Experimento | Parâmetros totais | Ativos/token | Val loss | Perplexidade | BPB val | tokens/s | Memória (MiB) | Tempo (s) |
|---|---|---|---|---|---|---|---|---|
| vanilla | 11,414,016 | 11,414,016 | 4.6659 | 106.26 | 1.3450 | 115,722 | 4,495 | 238 |

| Otimização (cumulativa) | tokens/s | vs. base | Memória (MiB) | vs. base |
|---|---|---|---|---|
| Base (fp32, atenção do livro) | 46,901 | 1.00× | 6,876 | +0% |
| + fp16 + GradScaler | 76,331 | 1.63× | 5,870 | -15% |
| + SDPA | 87,238 | 1.86× | 5,423 | -21% |
| + AdamW fused | 89,658 | 1.91× | 5,423 | -21% |
| + torch.compile | 153,408 | 3.27× | 4,495 | -35% |
