# Atividade 1 — GPT-2 do zero em português: modificações e comparação com o vanilla

Atividade 1 da disciplina (trilha de pós-graduação). Treinamos do zero o GPT-2 do livro
*Build a Large Language Model (From Scratch)* (Raschka) no corpus de introduções de
trabalhos acadêmicos da UFCG e comparamos o modelo denso (vanilla) com duas variantes
de Mixture of Experts e uma modificação de arquitetura, sob o mesmo orçamento de tokens.

## Status

| Semana | Conteúdo | Status |
|---|---|---|
| 1 | Vanilla com treino otimizado (treino 1), [`semana1.ipynb`](notebooks/semana1.ipynb) | concluída |
| 2 | Camada MoE implementada e testada, [`semana2.ipynb`](notebooks/semana2.ipynb) | concluída |
| 3 | Treinos 2 e 3 (MoE), [`semana3_moe.ipynb`](notebooks/semana3_moe.ipynb), e 4 (modificação) | em andamento |
| 4 | Artigo, apresentação e oral | não concluída |

## Estrutura do repositório

```
src/
├── gpt.py              modelo GPT-2 do livro (+ SDPA e camada MoE)
├── prepare_data.py     tokeniza um .txt e salva os ids em .bin
├── train.py            treino (warmup + cosine, clipping, AdamW, fp16, torch.compile,
│                       checkpoint e retomada; no MoE, loss de balanceamento e
│                       registro da utilização dos especialistas)
├── evaluate.py         recebe um texto e devolve o BPB
├── analyze_experts.py  analisa o roteamento de um MoE: tipos de token e sigla_centro
└── plot.py             gera as figuras e tabelas a partir dos logs
config/                 hiperparâmetros de cada experimento (um arquivo por treino)
checkpoints/            checkpoint final de cada experimento (<experimento>/final.pt)
notebooks/              notebooks usados no Kaggle (execução + verificações)
results/                logs versionados, resumos, amostras e figuras (por semana)
```

## Ambiente

Os experimentos foram executados no Kaggle, numa GPU **NVIDIA T4** (16 GB),
com PyTorch 2.x. O código também roda em CPU (lento para treinar; viável para avaliar
e para a análise dos especialistas).

Preparação do ambiente (uma vez), a partir da raiz do repositório:

```bash
python3 -m venv .venv               # ambiente isolado
source .venv/bin/activate
pip install torch numpy tokenizers pandas pyarrow matplotlib
```

Em cada novo terminal, ative o ambiente e defina o caminho do pacote de dados:

```bash
source .venv/bin/activate
PACOTE=/caminho/para/o/pacote       # pasta com val.txt, val.parquet e tokenizer_16k/
ls $PACOTE
```

Dados: pacote da disciplina (`train.txt`, `val.txt`, `val.parquet` e
`tokenizer_16k/tokenizer.json`). Nos comandos abaixo, `<pacote>` é a pasta desse pacote
(`$PACOTE` no terminal).

## Reprodução

### 1. Preparar os dados (uma vez)

```bash
python src/prepare_data.py --tokenizer <pacote>/tokenizer_16k/tokenizer.json --input <pacote>/train.txt --output data/train.bin
python src/prepare_data.py --tokenizer <pacote>/tokenizer_16k/tokenizer.json --input <pacote>/val.txt   --output data/val.bin
```

### 2. Experimentos (um comando cada)

| Experimento | Config | Comando |
|---|---|---|
| Treino 1: vanilla | `vanilla.json` | `python src/train.py --config config/vanilla.json --data_dir data --out_dir runs/vanilla --tokenizer <pacote>/tokenizer_16k/tokenizer.json --resume` |
| Treino 2: MoE, mesmos parâmetros ativos | `moe_ativos.json` (8 × 512, top-2) | `python src/train.py --config config/moe_ativos.json --data_dir data --out_dir runs/moe_ativos --tokenizer <pacote>/tokenizer_16k/tokenizer.json --resume` |
| Treino 3: MoE, mesmos parâmetros totais | `moe_totais.json` (8 × 128, top-2) | `python src/train.py --config config/moe_totais.json --data_dir data --out_dir runs/moe_totais --tokenizer <pacote>/tokenizer_16k/tokenizer.json --resume` |

Todos os treinos usam o pipeline otimizado (fp16 + GradScaler, SDPA, AdamW fused e
`torch.compile`), 1 época (~27,5M tokens), semente 123, validação a cada 10% do treino
e checkpoint a cada 500 passos. Se a sessão cair, o mesmo comando com `--resume`
continua do último checkpoint. Nos MoEs, a loss de balanceamento (Switch Transformer,
coeficiente 0,01) é somada à loss de treino, e a fração de tokens que cada especialista
recebe na validação é registrada em `expert_usage.csv` a cada avaliação.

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
python src/evaluate.py --ckpt checkpoints/<experimento>/final.pt --text <arquivo.txt> --tokenizer <pacote>/tokenizer_16k/tokenizer.json
```

### 5. Análise dos especialistas (MoE)

Roda o checkpoint sobre cada texto do `val.parquet` e cruza o especialista escolhido
por token com o tipo do token (citação *(AUTOR, ano)*, número, pontuação, palavra
funcional, conteúdo) e com a `sigla_centro` do texto:

```bash
for exp in moe_ativos moe_totais; do
  python src/analyze_experts.py --ckpt checkpoints/$exp/final.pt \
      --parquet <pacote>/val.parquet --tokenizer <pacote>/tokenizer_16k/tokenizer.json \
      --out results/semana3/$exp/analise
done
```

### 6. Figuras e tabelas

```bash
python src/plot.py --results results --out results/figuras
```

Gera as curvas de loss, a comparação das curvas de validação, o benchmark, a
utilização dos especialistas ao longo do treino, os mapas de preferência por tipo de
token e por `sigla_centro` e a tabela-resumo (`resumo.md`). Roda em CPU, a partir dos
arquivos em `results/`.

No Kaggle, os passos 1 a 4 são executados pelos notebooks descritos a seguir.

### Execução local (CPU): avaliação, análise e figuras

Os passos 4 a 6 não precisam de GPU e rodam a partir dos checkpoints e logs do
repositório, nesta ordem (avaliar → analisar → desenhar):

```bash
source .venv/bin/activate
PACOTE=.source/data
# 4. BPB de um checkpoint (confere o valor registrado em eval_val.txt; alguns minutos em CPU)
python src/evaluate.py --ckpt checkpoints/moe_ativos/final.pt \
    --text $PACOTE/val.txt --tokenizer $PACOTE/tokenizer_16k/tokenizer.json

# 5a. teste rápido da análise (50 textos, menos de 1 minuto)
python src/analyze_experts.py --ckpt checkpoints/moe_ativos/final.pt \
    --parquet $PACOTE/val.parquet --tokenizer $PACOTE/tokenizer_16k/tokenizer.json \
    --out /tmp/teste_analise --max_docs 50

# 5b. análise completa dos dois MoEs
for exp in moe_ativos moe_totais; do
  python src/analyze_experts.py --ckpt checkpoints/$exp/final.pt \
      --parquet $PACOTE/val.parquet --tokenizer $PACOTE/tokenizer_16k/tokenizer.json \
      --out results/semana3/$exp/analise
done

# 6. figuras e tabela-resumo (depois da análise: os mapas de tipos e centros vêm dos CSVs dela)
python src/plot.py --results results --out results/figuras
ls results/figuras
```

Valores esperados no passo 4: vanilla ≈ 1,345; MoE ativos 1,3248; MoE totais 1,3743.

## Notebooks

Os notebooks em `notebooks/` executam os comandos acima no Kaggle (GPU T4). Eles não
contêm lógica própria de treino: apenas chamam os scripts de `src/`, para que o
resultado seja o mesmo rodando no notebook ou na linha de comando.

| Notebook | Semana | O que faz |
|---|---|---|
| [`notebooks/semana1.ipynb`](notebooks/semana1.ipynb) | 1 | Tokenização, benchmark das otimizações, treino 1 (vanilla), BPB de validação, hash do checkpoint, figuras e verificações |
| [`notebooks/semana2.ipynb`](notebooks/semana2.ipynb) | 2 | Testes da camada MoE, treinos curtos (200 passos) dos dois MoEs, benchmark de custo MoE × vanilla e verificações |
| [`notebooks/semana3_moe.ipynb`](notebooks/semana3_moe.ipynb) | 3 | Treinos 2 e 3 completos, BPB de validação, hash dos checkpoints, utilização dos especialistas e formato do `val.parquet` |

**Conteúdo de `semana1.ipynb`:**

| Parte | Células | Conteúdo |
|---|---|---|
| Execução | 1–6 | setup, tokenização, benchmark (5 rodadas de 200 passos), treino do vanilla, BPB + SHA-256, figuras |
| Verificações | 7–16 | dados, carregador, modelo e kernel de atenção, loss inicial ≈ ln\|V\|, weight decay, learning rate, retomada após queda, BPB à mão e hash, efeito das otimizações na loss, amostras |
| Limpeza | 17 | remove os dados tokenizados e o `last.pt` do Output |

**Conteúdo de `semana2.ipynb`:**

| Parte | Células | Conteúdo |
|---|---|---|
| Preparação | 1–2 | setup e tokenização |
| Testes | 3 | testes do `gpt.py`: parâmetros totais e ativos, máscara causal, top-k, loss de balanceamento, gradiente no roteador, MoE com 1 especialista = FFN denso |
| Treinos curtos | 4–6 | 200 passos de cada MoE e benchmark de custo (vanilla × MoE ativos × MoE totais) |
| Verificações | 7–10 | parâmetros e loss auxiliar, utilização dos especialistas, `evaluate.py` com MoE, benchmark |
| Limpeza | 11 | remove os dados tokenizados e os checkpoints dos testes |

**Conteúdo de `semana3_moe.ipynb`:**

| Parte | Células | Conteúdo |
|---|---|---|
| Preparação | 1–2 | setup (com verificação da GPU) e tokenização |
| Treinos | 3–5 | treinos 2 e 3 completos, BPB + SHA-256 de cada checkpoint |
| Verificações | 6–9 | resumo dos treinos, utilização dos especialistas, amostras, formato do `val.parquet` |
| Limpeza | 10 | remove os dados tokenizados e os `last.pt` |

**Como executar no Kaggle:**

1. *File → Import Notebook* e selecione o notebook.
2. *Settings*: acelerador **GPU T4** e **Internet** ligada.
3. *Add-ons → Secrets*: crie `GITHUB_TOKEN` (token do GitHub com leitura deste repositório) e libere-o para o notebook.
4. *Add Input*: dataset do corpus (`corpus-ufcg-introducoes-alunos`).
5. *Save Version → Save & Run All (Commit)*. O notebook roda em segundo plano e o conteúdo de `/kaggle/working/runs` fica salvo no Output da versão.

**Do Output para o repositório:** baixe o Output da versão (aba *Output* → ⋮ → *Download*,
ou `kaggle kernels output <usuario>/<notebook> -p <destino>`) e organize:

| No Output | No repositório |
|---|---|
| `runs/<experimento>/final.pt` | `checkpoints/<experimento>/final.pt` |
| `runs/<experimento>/` (demais arquivos, exceto `last.pt`) | `results/semana<N>/<experimento>/` |
| `runs/benchmark/` (semana 1) | `results/semana1/benchmark/` |
| `runs/benchmark_moe/`, `runs/teste_*` (semana 2) | `results/semana2/` |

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

Curva de loss: `results/figuras/curva_vanilla.png` · Amostras: `results/semana1/vanilla/samples.txt`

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

### Semana 2: custo do MoE (200 passos, mesmo pipeline otimizado)

| Modelo | Parâmetros totais | Ativos por token | tokens/s | vs. vanilla | Memória (MiB) |
|---|---|---|---|---|---|
| Vanilla | 11.414.016 | 11.414.016 | 142.187 | — | 4.495 |
| MoE, mesmos ativos | 17.733.120 | 11.423.232 | 108.041 | −24% | 4.716 |
| MoE, mesmos totais | 11.429.376 | 9.847.296 | 113.262 | −20% | 4.434 |

Logs: `results/semana2/benchmark_moe/`. Os treinos curtos de teste (`results/semana2/teste_*`)
verificam o funcionamento e não são comparáveis em qualidade.

### Semana 3: treinos 2 e 3 (MoE)

| Modelo | Val loss | Perplexidade | **BPB de validação** | Tempo de treino | Memória de pico |
|---|---|---|---|---|---|
| MoE, mesmos ativos | 4,5958 | 99,07 | **1,3248** | 339 s | 4.716 MiB |
| MoE, mesmos totais | 4,7673 | 117,61 | **1,3743** | 304 s | 4.391 MiB |

Sem colapso: a loss de balanceamento ficou em ~4,02 durante todo o treino (mínimo 4,
uma por camada), e no fim todos os especialistas recebem entre 8,6% e 16,2% dos tokens
de validação (equilíbrio perfeito: 12,5%). Figuras: `results/figuras/utilizacao_moe_*.png`,
`tipos_moe_*.png` e `centros_moe_*.png`. Logs e análises: `results/semana3/`.

Comparação completa dos modelos: `results/figuras/resumo.md` e `results/figuras/comparacao_val.png`.

## Checkpoints e hashes

Cada experimento tem sua própria pasta, e o checkpoint final de cada um é o arquivo
`final.pt` dentro dela (ex.: `checkpoints/vanilla/final.pt`). O hash SHA-256 de cada
checkpoint, registrado abaixo na entrega, identifica o arquivo de forma única:
qualquer alteração, por menor que seja, produz um hash completamente diferente.

| Modelo | Arquivo | SHA-256 |
|---|---|---|
| Vanilla (treino 1) | `checkpoints/vanilla/final.pt` | `af0f550a52bfa4f3fe3309beb59d44592e8e8c8489eee33f5bfe06b929398d2d` |
| MoE, mesmos parâmetros ativos (treino 2) | `checkpoints/moe_ativos/final.pt` | `7ba8bc669b53e2883e24d3c254ba4280ce37afdcab6596ab79541da7c2030e5b` |
| MoE, mesmos parâmetros totais (treino 3) | `checkpoints/moe_totais/final.pt` | `4bdd9ee6b09e95f49196b969ec478751117e9b4f6e999cc4dace4a7e7080afc5` |
| RMSNorm + SwiGLU (treino 4) | `checkpoints/rmsnorm_swiglu/final.pt` | `afc710b682156f8fae1eebd8b77a1b60ab78b5fe98a61d93f9f0691fdf80ca78` |

Para conferir um checkpoint:

```bash
sha256sum final.pt                      # Linux
shasum -a 256 final.pt                  # macOS
certutil -hashfile final.pt SHA256      # Windows
```