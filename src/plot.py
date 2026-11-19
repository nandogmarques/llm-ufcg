"""Gera as figuras e a tabela-resumo do artigo a partir dos logs versionados em results/.

Uso:
    python src/plot.py --results results --out results/figuras

Estrutura esperada (cada experimento numa pasta; benchmark separado):
    results/
    ├── vanilla/        log.csv, summary.json, eval_val.txt (opcional)
    ├── moe_ativos/     ...
    └── benchmark/      bench_0_antes.json ... (ou bench_0_antes/benchmark.json)

Saídas em --out:
    curva_<experimento>.png   loss de treino e validação de cada experimento
    comparacao_val.png        loss de validação de todos os experimentos sobrepostas
    benchmark.png             tokens/s e memória de pico por otimização
    resumo.md                 tabela com as métricas de cada experimento
"""
import argparse
import csv
import glob
import json
import math
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Paleta categórica validada (ordem fixa: a cor segue o experimento, nunca a posição)
CORES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
ORDEM = ["vanilla", "moe_ativos", "moe_totais"]   # os demais entram depois, em ordem alfabética
TEXTO, TEXTO_2, GRADE = "#1f1f1f", "#6b6b6b", "#e6e6e6"

NOMES_BENCH = {
    "bench_0_antes": "Base (fp32, atenção do livro)",
    "bench_1_amp": "+ fp16 + GradScaler",
    "bench_2_flash": "+ SDPA",
    "bench_3_fused": "+ AdamW fused",
    "bench_4_todas": "+ torch.compile",
}


def estilo():
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": GRADE, "axes.labelcolor": TEXTO_2,
        "xtick.color": TEXTO_2, "ytick.color": TEXTO_2, "axes.titlecolor": TEXTO,
        "axes.grid": True, "grid.color": GRADE, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
    })


def ler_log(caminho):
    """Lê o log.csv do train.py. Retorna listas de (tokens em milhões, loss)."""
    treino, val = [], []
    with open(caminho) as f:
        for linha in csv.DictReader(f):
            t = int(linha["tokens_seen"]) / 1e6
            treino.append((t, float(linha["train_loss"])))
            if linha["val_loss"]:
                val.append((t, float(linha["val_loss"])))
    # um log retomado pode repetir passos: fica a última ocorrência de cada um
    treino = sorted(dict(treino).items())
    val = sorted(dict(val).items())
    return treino, val


def experimentos(results):
    """Pastas de results/ que têm log.csv (exceto benchmark), na ordem fixa."""
    nomes = [os.path.basename(os.path.dirname(p))
             for p in glob.glob(os.path.join(results, "*", "log.csv"))]
    nomes = [n for n in nomes if n != "benchmark"]
    return sorted(nomes, key=lambda n: (ORDEM.index(n) if n in ORDEM else len(ORDEM), n))


def rotulo_final(ax, x, y, texto, cor):
    """Rótulo direto no fim da linha (a identidade não depende só da cor)."""
    ax.plot([x], [y], "o", color=cor, markersize=4)
    ax.annotate(texto, (x, y), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color=TEXTO)


def curva(nome, treino, val, out):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(*zip(*treino), color=CORES[0], linewidth=2, label="treino")
    if val:
        ax.plot(*zip(*val), "o-", color=CORES[1], linewidth=2, markersize=6,
                markeredgecolor="white", markeredgewidth=1.5, label="validação")
        x, y = val[-1]
        ax.annotate(f"{y:.3f}", (x, y), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXTO)
        ax.margins(x=0.08)
    ax.set_xlabel("tokens vistos (milhões)")
    ax.set_ylabel("loss (entropia cruzada)")
    ax.set_title(f"Curva de loss: {nome}", loc="left")
    ax.legend()
    fig.savefig(os.path.join(out, f"curva_{nome}.png"))
    plt.close(fig)


def comparacao(dados, out):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for i, (nome, (_, val)) in enumerate(dados.items()):
        if not val:
            continue
        cor = CORES[i % len(CORES)]
        ax.plot(*zip(*val), "o-", color=cor, linewidth=2, markersize=5,
                markeredgecolor="white", markeredgewidth=1.5, label=nome)
        x, y = val[-1]
        rotulo_final(ax, x, y, f"{nome} ({y:.3f})", cor)
    ax.set_xlabel("tokens vistos (milhões)")
    ax.set_ylabel("loss de validação")
    ax.set_title("Loss de validação por experimento (mesmo orçamento de tokens)", loc="left")
    ax.legend(loc="upper right")
    ax.margins(x=0.18)   # espaço para os rótulos no fim das linhas
    fig.savefig(os.path.join(out, "comparacao_val.png"))
    plt.close(fig)


def ler_benchmarks(pasta):
    arquivos = glob.glob(os.path.join(pasta, "*.json")) + \
        glob.glob(os.path.join(pasta, "*", "benchmark.json"))
    res = {}
    for a in arquivos:
        nome = os.path.basename(a)[:-5] if not a.endswith("benchmark.json") \
            else os.path.basename(os.path.dirname(a))
        res[nome] = json.load(open(a))
    return dict(sorted(res.items()))


def benchmark(bench, out):
    nomes = [NOMES_BENCH.get(n, n) for n in bench]
    tps = [b["tokens_per_s"] / 1e3 for b in bench.values()]
    mem = [(b["peak_mem_MiB"] or 0) / 1024 for b in bench.values()]   # 0 se rodou em CPU

    # Duas medidas de escalas diferentes: dois painéis, cada um com seu eixo
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    y = list(range(len(nomes)))[::-1]
    for ax, valores, titulo, fmt in [(a1, tps, "Throughput (mil tokens/s)", "{:.0f}"),
                                     (a2, mem, "Memória de pico (GiB)", "{:.2f}")]:
        ax.barh(y, valores, height=0.6, color=CORES[0])
        for yi, v in zip(y, valores):
            ax.annotate(fmt.format(v), (v, yi), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=9, color=TEXTO)
        ax.set_title(titulo, loc="left", fontsize=10)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(valores) * 1.18)
    a1.set_yticks(y)
    a1.set_yticklabels(nomes)
    fig.suptitle("Efeito cumulativo das otimizações (200 passos, T4)", x=0.02, y=1.06,
                 ha="left", color=TEXTO)
    fig.savefig(os.path.join(out, "benchmark.png"))
    plt.close(fig)


def resumo(results, nomes, bench, out):
    linhas = ["| Experimento | Parâmetros totais | Ativos/token | Val loss | Perplexidade | BPB val "
              "| tokens/s | Memória (MiB) | Tempo (s) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for n in nomes:
        p = os.path.join(results, n, "summary.json")
        if not os.path.exists(p):
            continue
        s = json.load(open(p))
        bpb = s.get("val_bpb_aprox")
        ev = os.path.join(results, n, "eval_val.txt")
        if os.path.exists(ev):   # BPB oficial do evaluate.py, se houver
            m = re.search(r"BPB:\s*([\d.]+)", open(ev).read())
            bpb = float(m.group(1)) if m else bpb
        mem = s.get("peak_mem_MiB")
        linhas.append(
            f"| {n} | {s['params_total']:,} | {s['params_active_per_token']:,} "
            f"| {s.get('val_loss', float('nan')):.4f} | {s.get('val_ppl', float('nan')):.2f} "
            f"| {bpb:.4f} | {s['avg_tokens_per_s']:,.0f} "
            f"| {'' if mem is None else f'{mem:,.0f}'} | {s['wall_time_s']:.0f} |")
    if bench:
        base = next(iter(bench.values()))
        linhas += ["", "| Otimização (cumulativa) | tokens/s | vs. base | Memória (MiB) | vs. base |",
                   "|---|---|---|---|---|"]
        for n, b in bench.items():
            linhas.append(
                f"| {NOMES_BENCH.get(n, n)} | {b['tokens_per_s']:,.0f} "
                f"| {b['tokens_per_s'] / base['tokens_per_s']:.2f}× | {b['peak_mem_MiB'] or 0:,.0f} "
                f"| {100 * ((b['peak_mem_MiB'] or 0) / (base['peak_mem_MiB'] or 1) - 1):+.0f}% |")
    texto = "\n".join(linhas) + "\n"
    open(os.path.join(out, "resumo.md"), "w", encoding="utf-8").write(texto)
    print(texto)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/figuras")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    estilo()

    nomes = experimentos(args.results)
    dados = {n: ler_log(os.path.join(args.results, n, "log.csv")) for n in nomes}
    for n, (treino, val) in dados.items():
        curva(n, treino, val, args.out)
    if len(dados) > 1:
        comparacao(dados, args.out)

    bench = ler_benchmarks(os.path.join(args.results, "benchmark"))
    if bench:
        benchmark(bench, args.out)

    resumo(args.results, nomes, bench, args.out)
    print("figuras em:", args.out, "->", sorted(os.listdir(args.out)))


if __name__ == "__main__":
    main()