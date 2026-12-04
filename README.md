# Atividade 1 — GPT-2 do zero em português: modificações e comparação com o vanilla

Atividade 1 da disciplina (trilha de pós-graduação). Treinamos do zero o GPT-2 do livro
*Build a Large Language Model (From Scratch)* (Raschka) no corpus de introduções de
trabalhos acadêmicos da UFCG e comparamos o modelo denso (vanilla) com duas variantes
de Mixture of Experts e uma modificação de arquitetura, sob o mesmo orçamento de tokens.

## Status

| Semana | Conteúdo | Status |
|---|---|---|
| 1 | Vanilla com treino otimizado (treino 1), [`semana1.ipynb`](notebooks/semana1.ipynb) |concluída |
| 2 | Camada MoE implementada e testada | Não concluída |
| 3 | Treinos 2 e 3 (MoE) e 4 (modificação) | Não concluída |
| 4 | Artigo, apresentação e oral | Não concluída |

## Estrutura do repositório

```
src/
├── gpt.py            modelo GPT-2 do livro (+ SDPA)
├── prepare_data.py   tokeniza um .txt e salva os ids em .bin
├── train.py          treino (warmup + cosine, clipping, AdamW, fp16,
│                     torch.compile, checkpoint e retomada)
├── evaluate.py       recebe um texto e devolve o BPB
└── plot.py           gera as figuras e tabelas a partir dos logs
config/               hiperparâmetros de cada experimento (um arquivo por treino)
checkpoints/          checkpoint final de cada experimento (<experimento>/final.pt)
notebooks/            notebooks usados no Kaggle (execução + verificações)
results/              logs versionados, resumos, amostras e figuras
```

## Ambiente

Os experimentos foram executados no Kaggle, numa GPU **NVIDIA T4** (16 GB),
com PyTorch 2.x. O código também roda em CPU (lento para treinar; viável para avaliar).

```bash
pip install torch numpy tokenizers pandas matplotlib
```

Dados: pacote da disciplina (`train.txt`, `val.txt` e `tokenizer_16k/tokenizer.json`).
Nos comandos abaixo, `<pacote>` é a pasta desse pacote.

## Reprodução

### 1. Preparar os dados (uma vez)

```bash
python src/prepare_data.py --tokenizer <pacote>/tokenizer_16k/tokenizer.json --input <pacote>/train.txt --output data/train.bin
python src/prepare_data.py --tokenizer <pacote>/tokenizer_16k/tokenizer.json --input <pacote>/val.txt   --output data/val.bin
```

### 2. Experimentos (um comando cada)

| Experimento | Comando |
|---|---|
| Treino 1: vanilla | `python src/train.py --config config/vanilla.json --data_dir data --out_dir runs/vanilla --tokenizer <pacote>/tokenizer_16k/tokenizer.json --resume` |

Todos os treinos usam o pipeline otimizado (fp16 + GradScaler, SDPA, AdamW fused e
`torch.compile`), 1 época (~27,5M tokens), semente 123, validação a cada 10% do treino
e checkpoint a cada 500 passos. Se a sessão cair, o mesmo comando com `--resume`
continua do último checkpoint.

### 3. Benchmark das otimizações (200 passos cada)

```bash
B="python src/train.py --config config/vanilla.json --data_dir data --max_steps 200 --benchmark --no_eval"
$B --out_dir runs/benchmark/bench_0_antes --no_amp --no_flash --no_fused --no_compile
$B --out_dir runs/benchmark/bench_1_amp   --no_flash --no_fused --no_compile
$B --out_dir runs/benchmark/bench_2_flash --no_fused --no_compile
$B --out_dir runs/benchmark/bench_3_fused --no_compile
$B --out_dir runs/benchmark/bench_4_todas
```

### 4. Avaliação (BPB)

```bash
python src/evaluate.py --ckpt runs/vanilla/final.pt --text <arquivo.txt> --tokenizer <pacote>/tokenizer_16k/tokenizer.json
```

### 5. Figuras e tabelas

```bash
python src/plot.py --results results --out results/figuras
```

No Kaggle, esses passos são executados pelos notebooks descritos a seguir.

## Notebooks

Os notebooks em `notebooks/` executam os comandos acima no Kaggle (GPU T4). Eles não
contêm lógica própria de treino: apenas chamam os scripts de `src/`, para que o
resultado seja o mesmo rodando no notebook ou na linha de comando.

| Notebook | Semana | O que faz |
|---|---|---|
| [`notebooks/semana1.ipynb`](notebooks/semana1.ipynb) | 1 | Tokenização, benchmark das otimizações, treino 1 (vanilla), BPB de validação, hash do checkpoint, figuras e verificações |

**Conteúdo de `semana1.ipynb`:**

| Parte | Células | Conteúdo |
|---|---|---|
| Execução | 1–6 | setup, tokenização, benchmark (5 rodadas de 200 passos), treino do vanilla, BPB + SHA-256, figuras |
| Verificações | 7–16 | dados, carregador, modelo e kernel de atenção, loss inicial ≈ ln\|V\|, weight decay, learning rate, retomada após queda, BPB à mão e hash, efeito das otimizações na loss, amostras |
| Limpeza | 17 | remove os dados tokenizados e o `last.pt` do Output |

**Como executar no Kaggle:**

1. *File → Import Notebook* e selecione o notebook.
2. *Settings*: acelerador **GPU T4** e **Internet** ligada.
3. *Add-ons → Secrets*: crie `GITHUB_TOKEN` (token do GitHub com leitura deste repositório) e libere-o para o notebook.
4. *Add Input*: dataset do corpus (`corpus-ufcg-introducoes-alunos`).
5. *Save Version → Save & Run All (Commit)*. O notebook roda em segundo plano (~15 min) e o conteúdo de `/kaggle/working/runs` fica salvo no Output da versão.

**Do Output para o repositório:** baixe o Output da versão (aba *Output* → ⋮ → *Download*,
ou `kaggle kernels output <usuario>/<notebook> -p <destino>`) e organize:

| No Output | No repositório |
|---|---|
| `runs/vanilla/final.pt` | `checkpoints/vanilla/final.pt` |
| `runs/vanilla/` (demais arquivos, exceto `last.pt`) | `results/vanilla/` |
| `runs/benchmark/` | `results/benchmark/` |
| `runs/figuras/` | `results/figuras/` |

## Resultados

### Semana 1: vanilla

| Métrica | Valor |
|---|---|
| Parâmetros totais / ativos por token | 11.414.016 / 11.414.016 |
| Tokens de treino | 27.492.352 (1 época) |
| Loss de validação | `<summary.json: val_loss>` |
| Perplexidade de validação | `<summary.json: val_ppl>` |
| **BPB de validação** | `<eval_val.txt: BPB>` |
| Tempo de parede | `<summary.json: wall_time_s>` s |
| Memória de pico | 4.495 MiB |

Curva de loss: `results/figuras/curva_vanilla.png` · Amostras: `results/vanilla/samples.txt`

### Benchmark das otimizações

| Configuração (cumulativa) | tokens/s | vs. base | Memória (MiB) | vs. base |
|---|---|---|---|---|
| Base (fp32, atenção do livro) | 43.302 | 1,00× | 6.876 | — |
| + fp16 + GradScaler | 75.015 | 1,73× | 5.870 | −15% |
| + SDPA | 83.891 | 1,94× | 5.423 | −21% |
| + AdamW fused | 85.941 | 1,98× | 5.423 | −21% |
| + torch.compile | 144.646 | 3,34× | 4.495 | −35% |

Na T4 (arquitetura sm75), a SDPA executa o kernel *memory-efficient attention*:
o kernel FlashAttention exige sm80 ou superior.

## Checkpoints e hashes

Cada experimento tem sua própria pasta, e o checkpoint final de cada um é o arquivo
`final.pt` dentro dela (ex.: `checkpoints/vanilla/final.pt`). O hash SHA-256 de cada
checkpoint, registrado abaixo na entrega, identifica o arquivo de forma única:
qualquer alteração, por menor que seja, produz um hash completamente diferente.

| Modelo | Arquivo | SHA-256 |
|---|---|---|
| Vanilla (treino 1) | `checkpoints/vanilla/final.pt` | `af0f550a52bfa4f3fe3309beb59d44592e8e8c8489eee33f5bfe06b929398d2d` |
| MoE, mesmos parâmetros ativos (treino 2) | `checkpoints/moe_ativos/final.pt` | 7ba8bc669b53e2883e24d3c254ba4280ce37afdcab6596ab79541da7c2030e5b  |
| MoE, mesmos parâmetros totais (treino 3) | `checkpoints/moe_totais/final.pt` | 4bdd9ee6b09e95f49196b969ec478751117e9b4f6e999cc4dace4a7e7080afc5  |
| Modificação (treino 4) | — | — |

Para conferir um checkpoint:

```bash
sha256sum final.pt                      # Linux
shasum -a 256 final.pt                  # macOS
certutil -hashfile final.pt SHA256      # Windows
```
