"""Tokeniza um .txt UMA vez e salva os ids como uint16 (.bin) + metadados (.json).

Uso:
    python src/prepare_data.py --tokenizer <pacote>/tokenizer_16k/tokenizer.json \
        --input <pacote>/train.txt --output <saida>/data/train.bin
"""
import argparse
import json
import os

import numpy as np
from tokenizers import Tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="tokenizer.json (Hugging Face)")
    ap.add_argument("--input", required=True, help="arquivo .txt")
    ap.add_argument("--output", required=True, help="arquivo .bin de saída")
    ap.add_argument("--lines_per_chunk", type=int, default=2000)
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    assert tok.get_vocab_size() <= 65535, "vocabulário grande demais para uint16"

    with open(args.input, encoding="utf-8") as f:
        text = f.read()
    n_bytes = len(text.encode("utf-8"))   # necessário para o BPB
    n_words = len(text.split())           # necessário para a fertilidade

    # Tokeniza em blocos de linhas (encode_batch roda em paralelo)
    lines = text.splitlines(keepends=True)
    chunks = ["".join(lines[i:i + args.lines_per_chunk])
              for i in range(0, len(lines), args.lines_per_chunk)]
    ids = []
    for enc in tok.encode_batch(chunks, add_special_tokens=False):
        ids.extend(enc.ids)

    # 16k cabe em uint16 (máx. 65535): metade do espaço de int32
    arr = np.array(ids, dtype=np.uint16)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    arr.tofile(args.output)

    meta = {
        "n_tokens": int(arr.size),
        "n_bytes": n_bytes,
        "n_words": n_words,
        "fertility_tokens_per_word": arr.size / max(n_words, 1),
        "vocab_size": tok.get_vocab_size(),
    }
    with open(os.path.splitext(args.output)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()