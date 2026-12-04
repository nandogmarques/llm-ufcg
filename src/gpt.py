import torch
import torch.nn as nn

GPT_CONFIG = {
    "vocab_size": 16000,     # tokenizador de referência (livro: 50257)
    "context_length": 256,   # livro: 1024
    "emb_dim": 256,          # livro: 768
    "n_heads": 4,            # livro: 12
    "n_layers": 4,           # livro: 12
    "drop_rate": 0.1,
    "qkv_bias": False,
    "use_flash": True,       # True = FlashAttention via SDPA; False = atenção original do livro
    # MoE (semana 2). num_experts = 0 -> FFN denso (vanilla)
    "num_experts": 0,          # número de especialistas por camada
    "num_experts_per_tok": 2,  # k do roteamento top-k
    "moe_hidden_dim": 1024,    # dimensão oculta de cada especialista
    # Modificação (treino 4): estilo Llama
    "norm": "layernorm",       # "layernorm" (vanilla) ou "rmsnorm"
    "ffn": "gelu",             # "gelu" (vanilla) ou "swiglu"
    "ffn_hidden_dim": None,    # None -> 4 * emb_dim; no SwiGLU usamos 684 (~2/3 de 1024)
}

#####################################
# Chapter 3
#####################################
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False, use_flash=True):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads  # Reduce the projection dim to match desired output dim
        self.use_flash = use_flash
        self.dropout_p = dropout            # taxa de dropout, usada pelo SDPA

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # Linear layer to combine head outputs
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)  # Shape: (b, num_tokens, d_out)
        queries = self.W_query(x)
        values = self.W_value(x)

        # We implicitly split the matrix by adding a `num_heads` dimension
        # Unroll last dim: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # Transpose: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        if self.use_flash:
            # FlashAttention: a mesma atenção causal (softmax(QK^T / sqrt(d)) V),
            # calculada num kernel fundido que não materializa a matriz
            # num_tokens x num_tokens. is_causal=True faz o papel da máscara triangular.
            context_vec = torch.nn.functional.scaled_dot_product_attention(
                queries, keys, values,
                attn_mask=None,
                is_causal=True,
                dropout_p=self.dropout_p if self.training else 0.0,
            )
        else:
            # Versão original do livro
            # Compute scaled dot-product attention (aka self-attention) with a causal mask
            attn_scores = queries @ keys.transpose(2, 3)  # Dot product for each head

            # Original mask truncated to the number of tokens and converted to boolean
            mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

            # Use the mask to fill attention scores
            attn_scores.masked_fill_(mask_bool, -torch.inf)

            attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
            attn_weights = self.dropout(attn_weights)

            context_vec = attn_weights @ values  # (b, num_heads, num_tokens, head_dim)

        # Shape: (b, num_tokens, num_heads, head_dim)
        context_vec = context_vec.transpose(1, 2)

        # Combine heads, where self.d_out = self.num_heads * self.head_dim
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)  # optional projection

        return context_vec


#####################################
# Chapter 4
#####################################
class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))


class FeedForward(nn.Module):
    def __init__(self, cfg, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or 4 * cfg["emb_dim"]   # vanilla: 4 * emb_dim
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], hidden_dim),
            GELU(),
            nn.Linear(hidden_dim, cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


#####################################
# Modificação (treino 4): RMSNorm + SwiGLU (ch05/07_gpt_to_llama do livro)
#####################################
class RMSNorm(nn.Module):
    """Normaliza só pela raiz da média dos quadrados (sem subtrair a média e sem shift).
    Zhang & Sennrich (2019): mais simples que a LayerNorm, com qualidade comparável."""
    def __init__(self, emb_dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x):
        means = x.pow(2).mean(dim=-1, keepdim=True)
        x_normed = x * torch.rsqrt(means + self.eps)
        return (x_normed * self.weight).to(dtype=x.dtype)


class SiLU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class SwiGLUFeedForward(nn.Module):
    """FFN com porta (Shazeer, 2020): fc3( SiLU(fc1(x)) * fc2(x) ), sem bias, como no Llama.
    Tem três matrizes em vez de duas; por isso a dimensão oculta é ~2/3 da do FFN do vanilla,
    para manter o número de parâmetros."""
    def __init__(self, cfg, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or cfg.get("ffn_hidden_dim") or 4 * cfg["emb_dim"]
        self.fc1 = nn.Linear(cfg["emb_dim"], hidden_dim, bias=False)   # caminho principal
        self.fc2 = nn.Linear(cfg["emb_dim"], hidden_dim, bias=False)   # porta
        self.fc3 = nn.Linear(hidden_dim, cfg["emb_dim"], bias=False)
        self.silu = SiLU()

    def forward(self, x):
        return self.fc3(self.silu(self.fc1(x)) * self.fc2(x))


def make_norm(cfg):
    return RMSNorm(cfg["emb_dim"]) if cfg.get("norm") == "rmsnorm" else LayerNorm(cfg["emb_dim"])


def make_ff(cfg):
    if cfg.get("num_experts", 0) > 0:
        return MoEFeedForward(cfg)
    if cfg.get("ffn") == "swiglu":
        return SwiGLUFeedForward(cfg)
    return FeedForward(cfg)


#####################################
# Mixture of Experts (semana 2)
#####################################
class MoEFeedForward(nn.Module):
    """Substitui o FeedForward por num_experts FeedForwards (especialistas) e um roteador.

    Para cada token:
      1. o roteador (gate) dá uma pontuação para cada especialista;
      2. softmax -> probabilidades; ficam só os k maiores (top-k), renormalizados para somar 1;
      3. o token passa só pelos k especialistas escolhidos;
      4. a saída é a soma das saídas desses k especialistas, ponderada pelas probabilidades.

    Baseado em ch04/07_moe do livro e no Qwen3 MoE. Cada especialista é o mesmo FFN do
    vanilla (GELU), só com dimensão oculta menor, para isolar o efeito do roteamento.
    A loss de balanceamento (que o código do livro não tem) segue o Switch Transformer.
    """
    def __init__(self, cfg):
        super().__init__()
        self.num_experts = cfg["num_experts"]
        self.top_k = cfg["num_experts_per_tok"]
        self.gate = nn.Linear(cfg["emb_dim"], self.num_experts, bias=False)   # roteador
        self.experts = nn.ModuleList(
            [FeedForward(cfg, hidden_dim=cfg["moe_hidden_dim"]) for _ in range(self.num_experts)])
        self.aux_loss = torch.tensor(0.0)         # loss de balanceamento do último forward
        self.tokens_per_expert = None             # fração de tokens por especialista (para análise)

    def forward(self, x):
        b, n, d = x.shape
        x_flat = x.reshape(b * n, d)                                  # (T, d), T = b * n tokens

        # 1-2) roteamento top-k
        probs = torch.softmax(self.gate(x_flat).float(), dim=-1)      # (T, E)
        topk_probs, topk_idx = probs.topk(self.top_k, dim=-1)         # (T, k)
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)

        # 3-4) cada especialista processa só os tokens que o escolheram
        out = torch.zeros_like(x_flat)
        for e, expert in enumerate(self.experts):
            token_idx, slot = (topk_idx == e).nonzero(as_tuple=True)  # quais tokens, em qual das k posições
            y = expert(x_flat[token_idx])
            peso = topk_probs[token_idx, slot].unsqueeze(-1)
            out.index_add_(0, token_idx, (y * peso).to(out.dtype))

        # Loss de balanceamento (Switch Transformer): E * soma_i f_i * P_i
        #   f_i = fração das escolhas que foram para o especialista i (soma 1)
        #   P_i = probabilidade média que o roteador deu ao especialista i
        # Vale 1 quando o roteamento é uniforme e cresce quando poucos especialistas dominam.
        escolhido = torch.zeros_like(probs).scatter_(1, topk_idx, 1.0)   # (T, E): 1 se escolhido
        f = escolhido.mean(dim=0) / self.top_k
        P = probs.mean(dim=0)
        self.aux_loss = self.num_experts * (f * P).sum()
        self.tokens_per_expert = f.detach()

        return out.reshape(b, n, d)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
            use_flash=cfg.get("use_flash", True))
        self.ff = make_ff(cfg)          # FFN denso (vanilla), SwiGLU (treino 4) ou MoE (treinos 2 e 3)
        self.norm1 = make_norm(cfg)     # LayerNorm (vanilla) ou RMSNorm (treino 4)
        self.norm2 = make_norm(cfg)
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # Shortcut connection for attention block
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)   # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        # Shortcut connection for feed-forward block
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        self.final_norm = make_norm(cfg)
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds  # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits

    def moe_layers(self):
        return [blk.ff for blk in self.trf_blocks if isinstance(blk.ff, MoEFeedForward)]

    def aux_loss(self):
        """Soma das losses de balanceamento de todas as camadas MoE (0 no vanilla)."""
        return sum((m.aux_loss for m in self.moe_layers()), torch.tensor(0.0))

    def expert_usage(self):
        """Lista (uma por camada MoE) com a fração de tokens de cada especialista."""
        return [m.tokens_per_expert for m in self.moe_layers()]


def count_params(model):
    """Retorna (parâmetros totais, parâmetros ativos por token).
    No MoE, cada token usa só top_k dos num_experts especialistas de cada camada."""
    total = sum(p.numel() for p in model.parameters())
    inativos = 0
    for m in model.moe_layers():
        por_especialista = sum(p.numel() for p in m.experts[0].parameters())
        inativos += (m.num_experts - m.top_k) * por_especialista
    return total, total - inativos


def generate_text_simple(model, idx, max_new_tokens, context_size):
    # idx is (B, T) array of indices in the current context
    for _ in range(max_new_tokens):

        # Crop current context if it exceeds the supported context size
        # E.g., if LLM supports only 5 tokens, and the context size is 10
        # then only the last 5 tokens are used as context
        idx_cond = idx[:, -context_size:]

        # Get the predictions
        with torch.no_grad():
            logits = model(idx_cond)

        # Focus only on the last time step
        # (batch, n_token, vocab_size) becomes (batch, vocab_size)
        logits = logits[:, -1, :]

        # Get the idx of the vocab entry with the highest logits value
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)  # (batch, 1)

        # Append sampled index to the running sequence
        idx = torch.cat((idx, idx_next), dim=1)  # (batch, n_tokens+1)

    return idx


def main():
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG)

    # 1) Contagem de parâmetros
    total = sum(p.numel() for p in model.parameters())
    sem_out_head = total - sum(p.numel() for p in model.out_head.parameters())
    print(f"Parâmetros totais: {total:,}")
    print(f"Com weight tying (sem out_head): {sem_out_head:,}")

    # 2) Shape da saída
    x = torch.randint(0, GPT_CONFIG["vocab_size"], (2, GPT_CONFIG["context_length"]))
    logits = model(x)
    print("Entrada:", tuple(x.shape), "-> Saída:", tuple(logits.shape))
    assert logits.shape == (2, GPT_CONFIG["context_length"], GPT_CONFIG["vocab_size"])

    # 3) Máscara causal: mudar um token futuro não pode alterar a saída do passado
    model.eval()
    x2 = x.clone()
    x2[:, -1] = (x2[:, -1] + 1) % GPT_CONFIG["vocab_size"]
    with torch.no_grad():
        igual = torch.allclose(model(x)[:, :-1], model(x2)[:, :-1], atol=1e-5)
    print("Máscara causal OK:", igual)

    # 4) FlashAttention (SDPA) calcula a mesma coisa que a atenção do livro:
    #    mesmos pesos, as duas versões, saídas iguais (modo eval, sem dropout)
    cfg_livro = dict(GPT_CONFIG, use_flash=False)
    model_livro = GPTModel(cfg_livro)
    model_livro.load_state_dict(model.state_dict())
    model_livro.eval()
    with torch.no_grad():
        mesma_saida = torch.allclose(model(x), model_livro(x), atol=1e-4)
    print("SDPA == atenção do livro:", mesma_saida)

    # ---------------- Testes do MoE ----------------
    print("\n--- MoE ---")
    cfg_ativos = dict(GPT_CONFIG, num_experts=8, num_experts_per_tok=2, moe_hidden_dim=512)
    cfg_totais = dict(GPT_CONFIG, num_experts=8, num_experts_per_tok=2, moe_hidden_dim=128)
    for nome, cfg in [("vanilla", GPT_CONFIG), ("moe_ativos", cfg_ativos), ("moe_totais", cfg_totais)]:
        torch.manual_seed(123)
        total, ativos = count_params(GPTModel(cfg))
        print(f"{nome:11} totais: {total:>11,} | ativos por token: {ativos:>11,}")

    # 5) Saída com o mesmo shape do FFN e máscara causal preservada
    torch.manual_seed(123)
    moe = GPTModel(cfg_ativos).eval()
    with torch.no_grad():
        saida = moe(x)
        causal = torch.allclose(saida[:, :-1], moe(x2)[:, :-1], atol=1e-5)
    print("shape da saída:", tuple(saida.shape), "| máscara causal OK:", causal)

    # 6) Cada token vai para exatamente k especialistas, com pesos somando 1
    camada = moe.trf_blocks[0].ff
    h = torch.randn(4, 16, GPT_CONFIG["emb_dim"])
    probs = torch.softmax(camada.gate(h.reshape(-1, GPT_CONFIG["emb_dim"])), dim=-1)
    topk_probs, topk_idx = probs.topk(camada.top_k, dim=-1)
    pesos = topk_probs / topk_probs.sum(-1, keepdim=True)
    print("k especialistas distintos por token:", bool((topk_idx[:, 0] != topk_idx[:, 1]).all()),
          "| pesos somam 1:", torch.allclose(pesos.sum(-1), torch.ones(len(pesos))))

    # 7) Loss de balanceamento: 1 com probabilidades uniformes, maior com colapso
    with torch.no_grad():
        camada.gate.weight.zero_()                  # roteador sem preferência -> P uniforme
        camada(h)
        uniforme = camada.aux_loss.item()
        camada.gate.weight[0] = 10.0                # especialista 0 domina -> colapso
        camada(h.abs())
        colapso = camada.aux_loss.item()
    print(f"loss de balanceamento -> uniforme: {uniforme:.3f} (esperado 1) | colapso: {colapso:.3f} (> 1)")

    # 8) O gradiente chega ao roteador (ele aprende)
    torch.manual_seed(123)
    moe = GPTModel(cfg_ativos)
    loss = torch.nn.functional.cross_entropy(moe(x).flatten(0, 1), x.flatten()) + 0.01 * moe.aux_loss()
    loss.backward()
    grad = moe.trf_blocks[0].ff.gate.weight.grad
    print("gradiente no roteador:", grad is not None and grad.abs().sum().item() > 0)

    # 9) MoE com 1 especialista (top-1, mesma dimensão) == FFN denso com os mesmos pesos
    cfg_um = dict(GPT_CONFIG, num_experts=1, num_experts_per_tok=1, moe_hidden_dim=1024)
    denso, um = FeedForward(GPT_CONFIG), MoEFeedForward(cfg_um)
    um.experts[0].load_state_dict(denso.state_dict())
    with torch.no_grad():
        print("MoE com 1 especialista == FFN denso:", torch.allclose(um(h), denso(h), atol=1e-6))

    # ---------------- Testes da modificação (RMSNorm + SwiGLU) ----------------
    print("\n--- RMSNorm + SwiGLU ---")
    cfg_mod = dict(GPT_CONFIG, norm="rmsnorm", ffn="swiglu", ffn_hidden_dim=684)
    torch.manual_seed(123)
    mod = GPTModel(cfg_mod).eval()
    total_mod, _ = count_params(mod)
    total_van, _ = count_params(GPTModel(GPT_CONFIG))
    print(f"parâmetros: {total_mod:,} (vanilla {total_van:,}, diferença {total_mod - total_van:+,})")
    print("normalizações são RMSNorm:", isinstance(mod.final_norm, RMSNorm),
          "| FFN é SwiGLU:", isinstance(mod.trf_blocks[0].ff, SwiGLUFeedForward))
    with torch.no_grad():
        saida = mod(x)
        causal = torch.allclose(saida[:, :-1], mod(x2)[:, :-1], atol=1e-5)
    print("shape da saída:", tuple(saida.shape), "| máscara causal OK:", causal)

    # RMSNorm (peso = 1): a saída tem raiz da média dos quadrados = 1 em cada posição
    rms = RMSNorm(GPT_CONFIG["emb_dim"])(h * 5 + 3)
    print("RMSNorm -> RMS de cada vetor ≈ 1:", torch.allclose(rms.pow(2).mean(-1).sqrt(), torch.ones(rms.shape[:-1]), atol=1e-3))

    # SwiGLU confere com a fórmula fc3( SiLU(fc1 x) * fc2 x )
    ff = mod.trf_blocks[0].ff
    with torch.no_grad():
        manual = ff.fc3(torch.nn.functional.silu(ff.fc1(h)) * ff.fc2(h))
        print("SwiGLU == fórmula:", torch.allclose(ff(h), manual, atol=1e-6))


if __name__ == "__main__":
    main()