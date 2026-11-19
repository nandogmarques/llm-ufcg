"""Recebe um arquivo de texto e devolve o BPB (bits por byte) de um checkpoint.

Uso:
    python src/evaluate.py --ckpt <saida>/runs/vanilla/final.pt \
        --text <pacote>/val.txt --tokenizer <pacote>/tokenizer_16k/tokenizer.json

BPB = (soma da NLL em nats / ln 2) / numero de bytes UTF-8 do texto.
Diferente da perplexidade, o BPB nao depende do tokenizador: divide pelo
numero de bytes do texto, que e o mesmo para qualquer tokenizacao.
"""
import argparse
import math

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from gpt import GPTModel


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="checkpoint final (final.pt)")
    ap.add_argument("--text", required=True, help="arquivo .txt a avaliar")
    ap.add_argument("--tokenizer", required=True, help="tokenizer.json")
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    model = GPTModel(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    # Texto e numero de bytes (o denominador do BPB)
    text = open(args.text, encoding="utf-8").read()
    n_bytes = len(text.encode("utf-8"))

    # Mesma tokenizacao do prepare_data.py (blocos de linhas)
    tok = Tokenizer.from_file(args.tokenizer)
    lines = text.splitlines(keepends=True)
    chunks = ["".join(lines[i:i + 2000]) for i in range(0, len(lines), 2000)]
    ids = [t for enc in tok.encode_batch(chunks, add_special_tokens=False) for t in enc.ids]
    ids = torch.tensor(ids, dtype=torch.long)

    # Janelas nao sobrepostas de (contexto + 1): cada token, exceto o primeiro
    # de cada janela, e previsto exatamente uma vez
    c = cfg["context_length"]
    n_win = (len(ids) - 1) // c
    windows = ids[:n_win * c + 1].unfold(0, c + 1, c)   # (n_win, c + 1)
    rest = ids[n_win * c:]                              # cauda que nao fecha uma janela

    total_nll, total_pred = 0.0, 0
    for s in range(0, n_win, args.batch_size):
        w = windows[s:s + args.batch_size].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(w[:, :-1])
        total_nll += F.cross_entropy(logits.float().flatten(0, 1), w[:, 1:].flatten(),
                                     reduction="sum").item()
        total_pred += w[:, 1:].numel()
    if len(rest) > 1:
        r = rest.unsqueeze(0).to(device)
        logits = model(r[:, :-1])
        total_nll += F.cross_entropy(logits.float().flatten(0, 1), r[:, 1:].flatten(),
                                     reduction="sum").item()
        total_pred += r.numel() - 1

    loss = total_nll / total_pred
    bpb = total_nll / math.log(2) / n_bytes
    print(f"tokens previstos: {total_pred:,} | bytes: {n_bytes:,}")
    print(f"loss: {loss:.4f} | perplexidade: {math.exp(loss):.2f}")
    print(f"BPB: {bpb:.4f}")


if __name__ == "__main__":
    main()