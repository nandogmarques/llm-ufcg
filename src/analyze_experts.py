"""Analisa o roteamento de um checkpoint MoE na validação (etapas A6 e A7).

Para cada token de cada texto do val.parquet, registra quais especialistas (top-k)
o roteador escolheu em cada camada e cruza isso com:
  - o TIPO do token: citação (AUTOR, ano), número, pontuação, palavra funcional ou conteúdo;
  - a ÁREA do texto: coluna sigla_centro.

Uso:
    python src/analyze_experts.py --ckpt checkpoints/moe_ativos/final.pt \
        --parquet <pacote>/val.parquet --tokenizer <pacote>/tokenizer_16k/tokenizer.json \
        --out results/semana3/moe_ativos/analise

Saídas em --out (CSV, lidas pelo plot.py):
    tipos_token.csv            camada × especialista × tipo de token
    centros.csv                camada × especialista × sigla_centro
    tokens_caracteristicos.csv tokens mais típicos de cada especialista
    especializacao.csv         V de Cramér por camada: especialista×tipo vs. especialista×centro

Como ler: "lift" = fração do tipo (ou centro) entre os tokens do especialista ÷ fração
do mesmo tipo (ou centro) entre todos os tokens. lift > 1: o especialista recebe esse
tipo mais do que o acaso; lift ≈ 1: sem preferência.
"""
import argparse
import math
import os
import re
import string
import sys
from collections import Counter

import numpy as np
import pandas as pd
import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpt import GPTModel  # noqa: E402

# Artigos, preposições, contrações, conjunções e pronomes mais comuns do português
FUNCIONAIS = set("""
a à às ao aos o os as um uma uns umas de do da dos das em no na nos nas num numa
por pelo pela pelos pelas para pra com sem sob sobre entre até após ante contra desde
e ou mas nem que se porque pois porém como quando onde enquanto embora caso
eu tu ele ela nós vós eles elas me te lhe nos vos lhes se seu sua seus suas
meu minha meus minhas nosso nossa nossos nossas este esta estes estas esse essa esses
essas aquele aquela aqueles aquelas isto isso aquilo qual quais cujo cuja não também já
""".split())

# Citação no formato (AUTOR, ano), incluindo (SILVA; SOUZA, 2019) e (SILVA et al., 2020a)
CITACAO = re.compile(r"\([A-ZÀ-Ý][A-ZÀ-Ý\s\.\-;&]*(?:et al\.)?,\s*\d{4}[a-z]?(?:,\s*p\.\s*\d+)?\)")
PONTUACAO = set(string.punctuation) | set("–—“”‘’«»…")

TIPOS = ["citação", "número", "pontuação", "funcional", "conteúdo"]


def tipo_do_token(texto_token, dentro_de_citacao):
    """Classifica um token pelo seu texto (prioridade: citação > número > pontuação > funcional)."""
    t = texto_token.strip()
    if dentro_de_citacao:
        return "citação"
    if not t:
        return "pontuação"          # espaços e quebras de linha
    if any(c.isdigit() for c in t) and all(c.isdigit() or c in ".,/" for c in t):
        return "número"
    if all(c in PONTUACAO for c in t):
        return "pontuação"
    if t.lower() in FUNCIONAIS:
        return "funcional"
    return "conteúdo"


def cramer_v(tabela):
    """V de Cramér de uma tabela de contingência: 0 = independência, 1 = associação total."""
    tabela = np.asarray(tabela, dtype=float)
    tabela = tabela[tabela.sum(1) > 0][:, tabela.sum(0) > 0]
    n = tabela.sum()
    esperado = tabela.sum(1, keepdims=True) * tabela.sum(0, keepdims=True) / n
    chi2 = ((tabela - esperado) ** 2 / esperado).sum()
    return math.sqrt(chi2 / (n * (min(tabela.shape) - 1)))


def tabela_lift(contagem, rotulos, coluna):
    """contagem: dict (camada, especialista, rótulo) -> nº de escolhas. Devolve DataFrame com lift."""
    linhas = [(c, e, r, n) for (c, e, r), n in contagem.items()]
    df = pd.DataFrame(linhas, columns=["layer", "expert", coluna, "tokens"])
    tot_esp = df.groupby(["layer", "expert"])["tokens"].transform("sum")
    tot_rot = df.groupby(["layer", coluna])["tokens"].transform("sum")
    tot_cam = df.groupby("layer")["tokens"].transform("sum")
    df["fracao_no_especialista"] = df["tokens"] / tot_esp
    df["fracao_geral"] = tot_rot / tot_cam
    df["lift"] = df["fracao_no_especialista"] / df["fracao_geral"]
    return df.sort_values(["layer", "expert", coluna]).reset_index(drop=True)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--parquet", required=True, help="val.parquet (colunas texto e sigla_centro)")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_docs", type=int, default=None, help="limita o nº de textos (teste rápido)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    assert cfg.get("num_experts", 0) > 0, "o checkpoint não é um MoE"
    model = GPTModel(cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    k, ctx = cfg["num_experts_per_tok"], cfg["context_length"]

    # Captura a saída do roteador (gate) de cada camada MoE: logits (tokens, especialistas)
    escolhas = {}
    def gancho(camada):
        def f(_modulo, _entrada, logits):
            escolhas[camada] = logits.float().topk(k, dim=-1).indices.cpu()   # mesmos k da camada
        return f
    for i, m in enumerate(model.moe_layers()):
        m.gate.register_forward_hook(gancho(i))

    tok = Tokenizer.from_file(args.tokenizer)
    texto_id = [tok.decode([i]) for i in range(tok.get_vocab_size())]   # texto de cada id
    df = pd.read_parquet(args.parquet)
    if args.max_docs:
        df = df.head(args.max_docs)

    cont_tipo, cont_centro, cont_token = Counter(), Counter(), Counter()
    total_token = Counter()
    for texto, centro in zip(df["texto"], df["sigla_centro"]):
        enc = tok.encode(texto, add_special_tokens=False)
        ids, offsets = enc.ids, enc.offsets
        spans = [m.span() for m in CITACAO.finditer(texto)]
        tipos = [tipo_do_token(texto_id[t], any(a < fim and b > ini for a, b in spans))
                 for t, (ini, fim) in zip(ids, offsets)]

        for ini in range(0, len(ids), ctx):          # janelas de até `ctx` tokens
            janela = ids[ini:ini + ctx]
            model(torch.tensor([janela], device=device))
            for camada, idx in escolhas.items():     # idx: (tokens da janela, k)
                for pos, especialistas in enumerate(idx.tolist()):
                    t = janela[pos]
                    for e in especialistas:
                        cont_tipo[(camada, e, tipos[ini + pos])] += 1
                        cont_centro[(camada, e, centro)] += 1
                        cont_token[(camada, e, t)] += 1
            for t in janela:
                total_token[t] += 1

    tipos_df = tabela_lift(cont_tipo, TIPOS, "tipo")
    centros_df = tabela_lift(cont_centro, None, "sigla_centro")
    tipos_df.to_csv(os.path.join(args.out, "tipos_token.csv"), index=False)
    centros_df.to_csv(os.path.join(args.out, "centros.csv"), index=False)

    # Tokens característicos: frequentes (≥ 30 escolhas) e mais concentrados no especialista
    tok_df = tabela_lift(cont_token, None, "token_id")
    tok_df = tok_df[tok_df["tokens"] >= 30].copy()
    tok_df["token"] = tok_df["token_id"].map(lambda i: repr(texto_id[i]))
    tok_df = (tok_df.sort_values("lift", ascending=False).groupby(["layer", "expert"]).head(10)
              .sort_values(["layer", "expert", "lift"], ascending=[True, True, False]))
    tok_df[["layer", "expert", "token", "tokens", "lift"]].to_csv(
        os.path.join(args.out, "tokens_caracteristicos.csv"), index=False)

    # Um número por camada: quanto a escolha do especialista depende do tipo × do centro
    linhas = []
    for camada in sorted(tipos_df["layer"].unique()):
        t = tipos_df[tipos_df["layer"] == camada].pivot(index="expert", columns="tipo", values="tokens").fillna(0)
        c = centros_df[centros_df["layer"] == camada].pivot(index="expert", columns="sigla_centro", values="tokens").fillna(0)
        linhas.append({"layer": camada, "cramer_v_tipo": cramer_v(t), "cramer_v_centro": cramer_v(c)})
    esp = pd.DataFrame(linhas)
    esp.to_csv(os.path.join(args.out, "especializacao.csv"), index=False)

    print(f"textos: {len(df)} | tokens: {sum(total_token.values()):,}")
    print("\nV de Cramér por camada (0 = sem relação, 1 = relação total):")
    print(esp.round(3).to_string(index=False))
    print("\nLift por tipo de token (camada 0; linhas = especialistas):")
    print(tipos_df[tipos_df["layer"] == 0].pivot(index="expert", columns="tipo", values="lift")
          .reindex(columns=TIPOS).fillna(0).round(2).to_string())
    print("\nArquivos em:", args.out)


if __name__ == "__main__":
    main()