"""Gera as figuras e a tabela-resumo do artigo a partir dos logs versionados em results/.

Uso:
    python src/plot.py --results results --out results/figuras

Os experimentos são encontrados em qualquer nível de results/ (ex.: results/semana1/vanilla,
results/semana3/moe_ativos): toda pasta com log.csv é um experimento, exceto testes
(teste_*) e benchmarks (bench_*, benchmark_moe). O benchmark das otimizações são as pastas
bench_*/benchmark.json.

Saídas em --out:
    curva_<experimento>.png        loss de treino e validação de cada experimento
    comparacao_val.png             loss de validação de todos os experimentos sobrepostas
    benchmark.png                  tokens/s e memória de pico por otimização
    utilizacao_<experimento>.png   (MoE) fração de tokens de cada especialista ao longo do treino
    tipos_<experimento>.png        (MoE, se houver analise/) lift por tipo de token
    centros_<experimento>.png      (MoE, se houver analise/) lift por sigla_centro
    resumo.md                      tabela com as métricas de cada experimento
"""
import argparse
import csv
import glob
import json
import math
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Paleta categórica validada (ordem fixa: a cor segue o experimento, nunca a posição)
CORES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
ORDEM = ["vanilla", "moe_ativos", "moe_totais", "rmsnorm_swiglu"]   # os demais entram depois, em ordem alfabética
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


def ignorada(caminho):
    """Testes e benchmarks não são experimentos."""
    partes = caminho.split(os.sep)
    return any(p.startswith(("teste", "bench")) for p in partes)


def experimentos(results):
    """{nome: pasta} de todo experimento (pasta com log.csv) em qualquer nível de results/."""
    pastas = [os.path.dirname(p) for p in glob.glob(os.path.join(results, "**", "log.csv"), recursive=True)]
    exps = {os.path.basename(p): p for p in pastas if not ignorada(os.path.relpath(p, results))}
    ordem = sorted(exps, key=lambda n: (ORDEM.index(n) if n in ORDEM else len(ORDEM), n))
    return {n: exps[n] for n in ordem}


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
    finais = []
    for i, (nome, (_, val)) in enumerate(dados.items()):
        if not val:
            continue
        cor = CORES[i % len(CORES)]
        ax.plot(*zip(*val), "o-", color=cor, linewidth=2, markersize=5,
                markeredgecolor="white", markeredgewidth=1.5, label=nome)
        finais.append((val[-1][1], val[-1][0], nome, cor))

    x0, x1 = ax.get_xlim()
    ax.set_xlim(x0, x1 + 0.30 * (x1 - x0))   # espaço à direita para os rótulos
    # Rótulos no fim das linhas, afastados verticalmente quando os valores finais são próximos
    y_min, y_max = ax.get_ylim()
    folga = 0.06 * (y_max - y_min)
    finais.sort()
    posicoes = []
    for y, _, _, _ in finais:
        posicoes.append(max(y, posicoes[-1] + folga) if posicoes else y)
    excesso = posicoes[-1] - finais[-1][0] if finais else 0
    posicoes = [p - excesso / 2 for p in posicoes]          # recentra o bloco de rótulos
    for (y, x, nome, cor), y_rot in zip(finais, posicoes):
        ax.plot([x], [y], "o", color=cor, markersize=4)
        dx = 0.02 * (ax.get_xlim()[1] - ax.get_xlim()[0])
        ax.annotate(f"{nome} ({y:.3f})", (x, y), xytext=(x + dx, y_rot), textcoords="data",
                    va="center", fontsize=9, color=TEXTO,
                    xycoords="data", annotation_clip=False,
                    bbox=dict(boxstyle="square,pad=0", fc="none", ec="none"))
    ax.set_xlabel("tokens vistos (milhões)")
    ax.set_ylabel("loss de validação")
    ax.set_title("Loss de validação por experimento (mesmo orçamento de tokens)", loc="left")
    ax.legend(loc="upper right")
    fig.savefig(os.path.join(out, "comparacao_val.png"))
    plt.close(fig)


def ler_benchmarks(results):
    """Benchmark das otimizações: pastas bench_*/benchmark.json em qualquer nível."""
    res = {}
    for a in glob.glob(os.path.join(results, "**", "bench_*", "benchmark.json"), recursive=True):
        res[os.path.basename(os.path.dirname(a))] = json.load(open(a))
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


def utilizacao(nome, caminho, out):
    """Fração de tokens de cada especialista ao longo do treino, um painel por camada.
    Colapso aparece como linhas se afastando da referência 1/E (umas subindo, outras indo a 0)."""
    linhas = list(csv.DictReader(open(caminho)))
    camadas = sorted({int(l["layer"]) for l in linhas})
    especialistas = sorted({int(l["expert"]) for l in linhas})
    ref = 1 / len(especialistas)
    fig, eixos = plt.subplots(1, len(camadas), figsize=(2.6 * len(camadas), 2.8), sharey=True)
    for ax, c in zip(eixos, camadas):
        for e in especialistas:
            pts = sorted((int(l["step"]), float(l["fraction"])) for l in linhas
                         if int(l["layer"]) == c and int(l["expert"]) == e)
            ax.plot(*zip(*pts), color=CORES[0], linewidth=1.2, alpha=0.55)
        ax.axhline(ref, color=TEXTO_2, linestyle="--", linewidth=1)
        ax.set_title(f"camada {c}", loc="left", fontsize=10)
        ax.set_xlabel("passo")
    eixos[0].set_ylabel("fração dos tokens")
    eixos[0].annotate(f"equilíbrio (1/{len(especialistas)})", (eixos[0].get_xlim()[0], ref),
                      xytext=(4, 4), textcoords="offset points", fontsize=8, color=TEXTO_2)
    ax_max = max(float(l["fraction"]) for l in linhas)
    eixos[0].set_ylim(0, max(0.3, ax_max * 1.1))
    fig.suptitle(f"Utilização dos especialistas ao longo do treino: {nome} "
                 f"(cada linha é um especialista)", x=0.02, y=1.04, ha="left", color=TEXTO)
    fig.savefig(os.path.join(out, f"utilizacao_{nome}.png"))
    plt.close(fig)


def mapa_lift(nome, caminho, coluna, prefixo, out):
    """Mapa de calor do lift (especialista × categoria) por camada, em escala log2.
    Azul: o especialista recebe a categoria mais que o acaso; vermelho: menos; cinza: igual."""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    linhas = list(csv.DictReader(open(caminho)))
    camadas = sorted({int(l["layer"]) for l in linhas})
    especialistas = sorted({int(l["expert"]) for l in linhas})
    if coluna == "tipo":
        categorias = ["citação", "número", "pontuação", "funcional", "conteúdo"]
    else:
        categorias = sorted({l[coluna] for l in linhas})
    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
    cmap.set_bad("#ffffff")
    fig, eixos = plt.subplots(1, len(camadas), figsize=(0.55 * len(categorias) * len(camadas) + 1.5, 3.4),
                              sharey=True)
    for ax, c in zip(eixos, camadas):
        m = np.zeros((len(especialistas), len(categorias)))
        com_tokens = set()
        for l in linhas:
            if int(l["layer"]) == c and l[coluna] in categorias:
                m[especialistas.index(int(l["expert"])), categorias.index(l[coluna])] = float(l["lift"])
                com_tokens.add(int(l["expert"]))
        log = np.log2(np.clip(m, 1 / 8, 8))
        for e in especialistas:                 # especialista sem nenhum token: em branco, não "evita"
            if e not in com_tokens:
                log[especialistas.index(e)] = np.nan
        img = ax.imshow(log, cmap=cmap, norm=TwoSlopeNorm(0, -3, 3), aspect="auto")
        ax.set_xticks(range(len(categorias)))
        ax.set_xticklabels(categorias, rotation=60, ha="right", fontsize=8)
        ax.set_title(f"camada {c}", loc="left", fontsize=10)
        ax.grid(False)
    eixos[0].set_yticks(range(len(especialistas)))
    eixos[0].set_ylabel("especialista")
    barra = fig.colorbar(img, ax=list(eixos), shrink=0.8, ticks=[-3, -1, 0, 1, 3])
    barra.ax.set_yticklabels(["÷8", "÷2", "1", "×2", "×8"])
    barra.set_label("lift (vs. acaso)")
    titulo = "tipo de token" if coluna == "tipo" else "sigla_centro"
    fig.suptitle(f"Preferência dos especialistas por {titulo}: {nome}", x=0.02, y=1.04,
                 ha="left", color=TEXTO)
    fig.savefig(os.path.join(out, f"{prefixo}_{nome}.png"))
    plt.close(fig)


def resumo(exps, bench, out):
    linhas = ["| Experimento | Parâmetros totais | Ativos/token | Val loss | Perplexidade | BPB val "
              "| tokens/s (média do treino) | Memória (MiB) | Tempo (s) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for n, pasta in exps.items():
        p = os.path.join(pasta, "summary.json")
        if not os.path.exists(p):
            continue
        s = json.load(open(p))
        bpb = s.get("val_bpb_aprox")
        ev = os.path.join(pasta, "eval_val.txt")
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

    exps = experimentos(args.results)
    print("experimentos:", {n: os.path.relpath(p, args.results) for n, p in exps.items()})
    dados = {n: ler_log(os.path.join(p, "log.csv")) for n, p in exps.items()}
    for n, (treino, val) in dados.items():
        curva(n, treino, val, args.out)
    if len(dados) > 1:
        comparacao(dados, args.out)

    bench = ler_benchmarks(args.results)
    if bench:
        benchmark(bench, args.out)

    for n, pasta in exps.items():                       # análises do MoE
        uso = os.path.join(pasta, "expert_usage.csv")
        if os.path.exists(uso):
            utilizacao(n, uso, args.out)
        for arquivo, coluna, prefixo in [("tipos_token.csv", "tipo", "tipos"),
                                         ("centros.csv", "sigla_centro", "centros")]:
            caminho = os.path.join(pasta, "analise", arquivo)
            if os.path.exists(caminho):
                mapa_lift(n, caminho, coluna, prefixo, args.out)

    resumo(exps, bench, args.out)
    print("figuras em:", args.out, "->", sorted(os.listdir(args.out)))


if __name__ == "__main__":
    main()