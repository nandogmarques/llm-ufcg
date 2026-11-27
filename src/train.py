"""Treino do GPT-2 com o loop do Apendice D do livro.

- warmup linear + cosine decay, gradient clipping, AdamW com weight decay so nos pesos
- fp16 + GradScaler, AdamW fused e torch.compile (cada um desligavel por flag)
- checkpoint a cada N passos e retomada com --resume
- loss de validacao a cada 10% do treino, log em CSV

Uso:
    python src/train.py --config config/vanilla.json \
        --data_dir <saida>/data --out_dir <saida>/runs/vanilla --resume
"""
import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from gpt import GPTModel, GPT_CONFIG, count_params, generate_text_simple

PROMPTS = ["Nos últimos anos,", "Este trabalho tem como objetivo", "No contexto brasileiro,"]


# ============================================================ argumentos
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="JSON com hiperparametros (a linha de comando tem prioridade)")
    ap.add_argument("--data_dir", required=True, help="pasta com train.bin e val.bin")
    ap.add_argument("--out_dir", required=True, help="pasta para checkpoints e logs")
    ap.add_argument("--tokenizer", default=None, help="tokenizer.json (para gerar as amostras)")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_steps", type=int, default=None, help="padrao: 1 epoca")
    ap.add_argument("--peak_lr", type=float, default=1e-3)
    ap.add_argument("--initial_lr", type=float, default=1e-5)
    ap.add_argument("--min_lr", type=float, default=1e-4)
    ap.add_argument("--warmup_frac", type=float, default=0.05)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--aux_loss_coef", type=float, default=0.01, help="peso da loss de balanceamento do MoE")
    ap.add_argument("--ckpt_interval", type=int, default=500)
    ap.add_argument("--log_interval", type=int, default=50)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--benchmark", action="store_true", help="so mede tokens/s e memoria (sem checkpoint)")
    ap.add_argument("--no_eval", action="store_true")
    ap.add_argument("--no_amp", action="store_true", help="desliga fp16")
    ap.add_argument("--no_flash", action="store_true", help="desliga FlashAttention (atenção do livro)")
    ap.add_argument("--no_fused", action="store_true", help="desliga AdamW fused")
    ap.add_argument("--no_compile", action="store_true", help="desliga torch.compile")

    args, _ = ap.parse_known_args()
    if args.config:
        with open(args.config) as f:
            ap.set_defaults(**json.load(f))
    return ap.parse_args()


# ============================================================ dados
class EpochLoader:
    """Janelas nao sobrepostas de (contexto + 1) tokens, embaralhadas com semente fixa.

    Mesma ideia do GPTDatasetV1 do livro (alvo = entrada deslocada em 1),
    mas lendo do .bin pre-tokenizado com memmap, sem carregar tudo na RAM.
    Como a ordem so depende da semente, a posicao do data loader e o
    numero do passo: retomar no passo s reproduz os mesmos batches.
    """
    def __init__(self, path, context, batch_size, seed):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.context = context
        self.batch_size = batch_size
        n_windows = (len(self.data) - 1) // context
        self.perm = np.random.default_rng(seed).permutation(n_windows)
        self.steps_per_epoch = n_windows // batch_size

    def get_batch(self, step):
        idx = self.perm[step * self.batch_size:(step + 1) * self.batch_size]
        c = self.context
        chunk = np.stack([self.data[i * c:i * c + c + 1] for i in idx]).astype(np.int64)
        return torch.from_numpy(chunk[:, :-1]), torch.from_numpy(chunk[:, 1:])


def val_batches(path, context, batch_size):
    """Validacao inteira, em ordem, janelas nao sobrepostas."""
    data = np.memmap(path, dtype=np.uint16, mode="r")
    n_windows = (len(data) - 1) // context
    for start in range(0, n_windows, batch_size):
        idx = range(start, min(start + batch_size, n_windows))
        chunk = np.stack([data[i * context:i * context + context + 1] for i in idx]).astype(np.int64)
        yield torch.from_numpy(chunk[:, :-1]), torch.from_numpy(chunk[:, 1:])


# ============================================================ utilidades
def lr_at(step, total, warmup, peak, initial, minimum):
    """Apendice D: warmup linear (initial -> peak), depois cosine decay (peak -> min)."""
    if step < warmup:
        return initial + (peak - initial) * step / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return minimum + 0.5 * (peak - minimum) * (1 + math.cos(math.pi * progress))


def make_optimizer(model, lr, weight_decay, fused):
    """AdamW com weight decay so nas matrizes de peso (dim >= 2).
    Bias e scale/shift do LayerNorm (dim 1) ficam sem decay."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=fused)


@torch.no_grad()
def evaluate(model, raw_model, val_path, context, batch_size, device, use_amp):
    """Loss media por token na validacao inteira.
    No MoE, tambem devolve a fracao de tokens de cada especialista (por camada) na validacao;
    no vanilla, devolve None no lugar."""
    model.eval()
    total_loss, total_tokens = 0.0, 0
    uso = None
    for x, y in val_batches(val_path, context, batch_size):
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        total_loss += F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="sum").item()
        total_tokens += y.numel()
        camadas = raw_model.expert_usage()      # [] no vanilla
        if camadas:
            batch_uso = torch.stack(camadas) * y.numel()          # (camadas, especialistas)
            uso = batch_uso if uso is None else uso + batch_uso
    model.train()
    return total_loss / total_tokens, (None if uso is None else uso / total_tokens)


def save_checkpoint(path, model, optimizer, scaler, step, wall_time):
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "step": step,              # = posicao do data loader
        "wall_time": wall_time,
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "rng_numpy": np.random.get_state(),
        "rng_python": random.getstate(),
    }
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)  # escrita atomica: queda no meio nao corrompe o last.pt


# ============================================================ main
def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    use_amp = is_cuda and not args.no_amp
    use_fused = is_cuda and not args.no_fused
    use_compile = not args.no_compile

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = dict(GPT_CONFIG)
    cfg.update(getattr(args, "model", None) or {})   # campos do modelo no config (ex.: MoE)
    cfg["use_flash"] = not args.no_flash
    model = GPTModel(cfg).to(device)
    n_params, n_active = count_params(model)
    is_moe = cfg["num_experts"] > 0

    train_path = os.path.join(args.data_dir, "train.bin")
    val_path = os.path.join(args.data_dir, "val.bin")
    loader = EpochLoader(train_path, cfg["context_length"], args.batch_size, args.seed)
    total_steps = args.max_steps or loader.steps_per_epoch
    warmup = int(args.warmup_frac * total_steps)
    eval_every = max(1, total_steps // 10)
    tokens_per_step = args.batch_size * cfg["context_length"]

    print(f"device={device} amp={use_amp} flash={cfg['use_flash']} fused={use_fused} compile={use_compile}")
    print(f"parametros: {n_params:,} (ativos por token: {n_active:,}) | moe={is_moe} | passos: {total_steps} | warmup: {warmup} | "
          f"tokens: {total_steps * tokens_per_step:,}")

    optimizer = make_optimizer(model, args.peak_lr, args.weight_decay, use_fused)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    # ---------- retomada
    start_step, wall_offset = 0, 0.0
    ckpt_path = os.path.join(args.out_dir, "last.pt")
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start_step, wall_offset = ck["step"], ck["wall_time"]
        torch.set_rng_state(ck["rng_torch"].cpu())   # estado do RNG precisa estar na CPU
        if is_cuda and ck["rng_cuda"] is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["rng_cuda"]])
        np.random.set_state(ck["rng_numpy"])
        random.setstate(ck["rng_python"])
        print(f"retomando do passo {start_step}")

    if start_step >= total_steps:
        print("treino já concluído neste out_dir; nada a fazer")
        return

    # compile depois de carregar os pesos; o checkpoint salva sempre o `model` original
    train_model = torch.compile(model) if use_compile else model

    # ---------- log CSV
    log_path = os.path.join(args.out_dir, "log.csv")
    append = args.resume and os.path.exists(log_path) and start_step > 0
    log_f = open(log_path, "a" if append else "w", newline="")
    log = csv.writer(log_f)
    if not append:
        log.writerow(["step", "tokens_seen", "lr", "train_loss", "val_loss", "val_ppl",
                      "tokens_per_s", "elapsed_s", "aux_loss"])

    # utilizacao dos especialistas (so no MoE): uma linha por (passo, camada, especialista)
    if is_moe:
        uso_f = open(os.path.join(args.out_dir, "expert_usage.csv"), "a" if append else "w", newline="")
        uso_log = csv.writer(uso_f)
        if not append:
            uso_log.writerow(["step", "layer", "expert", "fraction"])

    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
    model.train()
    t_start = t_log = time.time()
    tok_log, running, running_aux, n_running = 0, 0.0, 0.0, 0
    bench_skip, bench_t0 = 10, None   # benchmark ignora os 1os passos (compilacao)

    # ---------- loop de treino
    for step in range(start_step, total_steps):
        lr = lr_at(step, total_steps, warmup, args.peak_lr, args.initial_lr, args.min_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        x, y = loader.get_batch(step)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = train_model(x)
            loss_lm = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten())
        aux = model.aux_loss()                    # loss de balanceamento (0 no vanilla)
        loss = loss_lm + args.aux_loss_coef * aux # e o que o otimizador minimiza

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()     # fp16: escala a loss para nao zerar gradientes pequenos
        scaler.unscale_(optimizer)        # volta a escala real antes do clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        running += loss_lm.detach()       # sem .item() aqui: evita sincronizar a GPU a cada passo
        running_aux += aux.detach()       # log separado: train_loss continua comparavel ao vanilla
        n_running += 1
        tok_log += tokens_per_step
        done = step + 1

        if args.benchmark and done - start_step == bench_skip:
            if is_cuda:
                torch.cuda.synchronize()
            bench_t0 = time.time()

        is_eval = not args.no_eval and (done % eval_every == 0 or done == total_steps)
        if done % args.log_interval == 0 or is_eval or done == total_steps:
            if is_cuda:
                torch.cuda.synchronize()
            now = time.time()
            tps = tok_log / (now - t_log)
            train_loss = float(running) / n_running
            aux_mean = float(running_aux) / n_running
            val_loss, uso = evaluate(train_model, model, val_path, cfg["context_length"],
                                     args.batch_size, device, use_amp) if is_eval else (None, None)
            if uso is not None:
                for camada, fracoes in enumerate(uso.tolist()):
                    for especialista, fracao in enumerate(fracoes):
                        uso_log.writerow([done, camada, especialista, f"{fracao:.5f}"])
                uso_f.flush()
            elapsed = wall_offset + (now - t_start)
            log.writerow([done, done * tokens_per_step, f"{lr:.6g}", f"{train_loss:.4f}",
                          "" if val_loss is None else f"{val_loss:.4f}",
                          "" if val_loss is None else f"{math.exp(val_loss):.2f}",
                          f"{tps:.0f}", f"{elapsed:.1f}", f"{aux_mean:.4f}"])
            log_f.flush()
            msg = f"passo {done}/{total_steps} | lr {lr:.2e} | train {train_loss:.3f} | {tps:,.0f} tok/s"
            if is_moe:
                msg += f" | aux {aux_mean:.3f}"
            if val_loss is not None:
                msg += f" | val {val_loss:.3f} (ppl {math.exp(val_loss):.1f})"
            print(msg, flush=True)
            running, running_aux, n_running, tok_log, t_log = 0.0, 0.0, 0, 0, time.time()

        if not args.benchmark and (done % args.ckpt_interval == 0 or done == total_steps):
            save_checkpoint(ckpt_path, model, optimizer, scaler, done,
                            wall_offset + (time.time() - t_start))

    if is_cuda:
        torch.cuda.synchronize()
    log_f.close()
    if is_moe:
        uso_f.close()
    wall = wall_offset + (time.time() - t_start)
    peak_mem = torch.cuda.max_memory_allocated() / 2**20 if is_cuda else None

    # ---------- modo benchmark: so imprime tokens/s e memoria
    if args.benchmark:
        n = total_steps - start_step - bench_skip
        res = {"tokens_per_s": n * tokens_per_step / (time.time() - bench_t0),
               "peak_mem_MiB": peak_mem, "steps_measured": n,
               "amp": use_amp, "flash": cfg["use_flash"], "fused": use_fused, "compile": use_compile}
        print(json.dumps(res, indent=2))
        json.dump(res, open(os.path.join(args.out_dir, "benchmark.json"), "w"), indent=2)
        return

    # ---------- modelo final (o SHA-256 deste arquivo vai no README)
    torch.save({"model": model.state_dict(), "cfg": cfg}, os.path.join(args.out_dir, "final.pt"))

    summary = {"params_total": n_params, "params_active_per_token": n_active,
               "tokens_trained": total_steps * tokens_per_step, "wall_time_s": wall,
               "avg_tokens_per_s": (total_steps - start_step) * tokens_per_step / (wall - wall_offset),
               "peak_mem_MiB": peak_mem}
    if not args.no_eval:
        val_loss, _ = evaluate(model, model, val_path, cfg["context_length"], args.batch_size, device, use_amp)
        summary.update(val_loss=val_loss, val_ppl=math.exp(val_loss))
        meta_path = os.path.join(args.data_dir, "val.json")
        if os.path.exists(meta_path):
            meta = json.load(open(meta_path))
            # aproximacao; o valor oficial sai do evaluate.py
            summary["val_bpb_aprox"] = val_loss * meta["n_tokens"] / (math.log(2) * meta["n_bytes"])

    # ---------- amostras para os 3 prompts fixos
    if args.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(args.tokenizer)
        model.eval()
        with open(os.path.join(args.out_dir, "samples.txt"), "w", encoding="utf-8") as f:
            for p in PROMPTS:
                ids = torch.tensor([tok.encode(p).ids], device=device)
                out = generate_text_simple(model, ids, 60, cfg["context_length"])
                text = tok.decode(out[0].tolist())
                f.write(f"### {p}\n{text}\n\n")
                print(f"\n### {p}\n{text}")

    json.dump(summary, open(os.path.join(args.out_dir, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()