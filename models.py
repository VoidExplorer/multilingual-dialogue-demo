import math
import os
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download, snapshot_download
from tokenizers import Tokenizer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MAX_LEN = 48
MT5_MAX_LEN = 64


# ============================================================
# Shared Decoding Helpers (same logic as training notebook)
# ============================================================
def block_repeated_ngrams(logits, generated, n=2):
    if n < 2 or len(generated) < n - 1:
        return logits
    prefix = tuple(generated[-(n - 1):])
    for i in range(len(generated) - n + 1):
        if tuple(generated[i : i + n - 1]) == prefix:
            logits[generated[i + n - 1]] = -1e9
    return logits


def apply_repetition_penalty(logits, generated, penalty=1.2):
    if penalty == 1.0 or not generated:
        return logits
    for tok in set(generated):
        if logits[tok] > 0:
            logits[tok] /= penalty
        else:
            logits[tok] *= penalty
    return logits


def sample_next_token(logits, pad_id, sos_id, temperature=0.7, top_p=0.9, repetition_penalty=1.2, generated=None, no_repeat_ngram=2):
    logits = logits.clone()
    logits[pad_id] = -1e9
    logits[sos_id] = -1e9
    if generated is not None:
        logits = apply_repetition_penalty(logits, generated, repetition_penalty)
        logits = block_repeated_ngrams(logits, generated, no_repeat_ngram)
    logits = logits / max(temperature, 1e-5)
    probs = torch.softmax(logits, dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cumsum = torch.cumsum(sorted_probs, dim=-1)
    mask = cumsum - sorted_probs > top_p
    sorted_probs[mask] = 0.0
    sorted_probs /= sorted_probs.sum()
    choice = torch.multinomial(sorted_probs, 1)
    return sorted_idx[choice].item()


def encode_bpe(bpe, text, sos_id, eos_id, max_len=MAX_LEN):
    ids = bpe.encode(text).ids[: max_len - 2]
    return [sos_id] + ids + [eos_id]


def decode_bpe(bpe, ids, pad_id, sos_id, eos_id):
    clean = []
    for i in ids:
        if i == eos_id:
            break
        if i in (pad_id, sos_id):
            continue
        clean.append(int(i))
    return bpe.decode(clean, skip_special_tokens=True).strip()


# ============================================================
# Model 1: GRU Seq2Seq + Bahdanau Attention
# ============================================================
class GRUEncoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, num_layers, dropout, pad_id):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(
            emb_dim, hid_dim, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, src):
        emb = self.dropout(self.embedding(src))
        return self.gru(emb)


class BahdanauAttention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        self.w_enc = nn.Linear(hid_dim, hid_dim)
        self.w_dec = nn.Linear(hid_dim, hid_dim)
        self.v = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, enc_outputs, dec_hidden_top, src_pad_mask):
        energy = torch.tanh(self.w_enc(enc_outputs) + self.w_dec(dec_hidden_top).unsqueeze(1))
        scores = self.v(energy).squeeze(-1).masked_fill(src_pad_mask, -1e9)
        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(attn_weights.unsqueeze(1), enc_outputs).squeeze(1)
        return context, attn_weights


class GRUDecoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, num_layers, dropout, pad_id):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.attention = BahdanauAttention(hid_dim)
        self.gru = nn.GRU(
            emb_dim + hid_dim, hid_dim, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc_out = nn.Linear(hid_dim + hid_dim + emb_dim, vocab_size)

    def forward(self, input_tok, hidden, enc_outputs, src_pad_mask):
        emb = self.dropout(self.embedding(input_tok)).unsqueeze(1)
        context, attn_w = self.attention(enc_outputs, hidden[-1], src_pad_mask)
        out, hidden = self.gru(torch.cat([emb, context.unsqueeze(1)], dim=-1), hidden)
        logits = self.fc_out(torch.cat([out.squeeze(1), context, emb.squeeze(1)], dim=-1))
        return logits, hidden, attn_w


class GRUSeq2Seq(nn.Module):
    def __init__(self, vocab_size, emb_dim=256, hid_dim=256, num_layers=2, dropout=0.25, pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        self.encoder = GRUEncoder(vocab_size, emb_dim, hid_dim, num_layers, dropout, pad_id)
        self.decoder = GRUDecoder(vocab_size, emb_dim, hid_dim, num_layers, dropout, pad_id)


@torch.no_grad()
def generate_gru(model, bpe, text, device, max_new_tokens=40, use_sampling=False, temperature=0.65, top_p=0.9):
    pad_id = bpe.token_to_id("<pad>")
    sos_id = bpe.token_to_id("<sos>")
    eos_id = bpe.token_to_id("<eos>")

    model.eval()
    src = torch.tensor([encode_bpe(bpe, text, sos_id, eos_id)], dtype=torch.long, device=device)
    src_pad_mask = (src == pad_id)
    enc_outputs, hidden = model.encoder(src)

    input_tok = torch.tensor([sos_id], dtype=torch.long, device=device)
    generated = []
    for _ in range(max_new_tokens):
        logits, hidden, _ = model.decoder(input_tok, hidden, enc_outputs, src_pad_mask)
        step_logits = logits[0]
        if use_sampling:
            next_id = sample_next_token(step_logits, pad_id, sos_id, temperature, top_p, 1.2, generated, 2)
        else:
            step_logits = step_logits.clone()
            step_logits[pad_id] = -1e9
            step_logits[sos_id] = -1e9
            step_logits = apply_repetition_penalty(step_logits, generated, 1.2)
            step_logits = block_repeated_ngrams(step_logits, generated, 2)
            next_id = step_logits.argmax(dim=-1).item()
        if next_id == eos_id:
            break
        generated.append(next_id)
        input_tok = torch.tensor([next_id], dtype=torch.long, device=device)
    return decode_bpe(bpe, generated, pad_id, sos_id, eos_id)


# ============================================================
# Model 2: Transformer From Scratch (NO nn.Transformer / nn.MultiheadAttention)
# ============================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=256, dropout=0.15):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.15):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = self.dropout(torch.softmax(scores, dim=-1))
        return torch.matmul(attn, v), attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.15):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn = ScaledDotProductAttention(dropout)

    def forward(self, q, k, v, mask=None):
        B = q.size(0)
        Q = self.w_q(q).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(k).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(v).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)
        ctx, weights = self.attn(Q, K, V, mask)
        ctx = ctx.transpose(1, 2).contiguous().view(B, -1, self.d_model)
        return self.w_o(ctx), weights


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.15):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        attn_out, _ = self.self_attn(x, x, x, src_mask)
        x = self.norm1(x + self.dropout(attn_out))
        return self.norm2(x + self.dropout(self.ffn(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.15):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_out, src_mask, tgt_mask):
        self_out, _ = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(self_out))
        cross_out, _ = self.cross_attn(x, enc_out, enc_out, src_mask)
        x = self.norm2(x + self.dropout(cross_out))
        return self.norm3(x + self.dropout(self.ffn(x)))


class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, num_layers, d_ff, max_len, dropout, pad_id):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_enc = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(num_layers)])

    def forward(self, src, src_mask):
        x = self.pos_enc(self.embedding(src) * math.sqrt(self.d_model))
        for layer in self.layers:
            x = layer(x, src_mask)
        return x


class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, num_layers, d_ff, max_len, dropout, pad_id):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_enc = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(num_layers)])

    def forward(self, tgt, enc_out, src_mask, tgt_mask):
        x = self.pos_enc(self.embedding(tgt) * math.sqrt(self.d_model))
        for layer in self.layers:
            x = layer(x, enc_out, src_mask, tgt_mask)
        return x


class ScratchTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_heads=4, num_layers=2, d_ff=512, max_len=56, dropout=0.15, pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        self.encoder = TransformerEncoder(vocab_size, d_model, n_heads, num_layers, d_ff, max_len, dropout, pad_id)
        self.decoder = TransformerDecoder(vocab_size, d_model, n_heads, num_layers, d_ff, max_len, dropout, pad_id)
        self.fc_out = nn.Linear(d_model, vocab_size)

    def make_src_mask(self, src):
        return (src != self.pad_id).unsqueeze(1).unsqueeze(2)

    def make_tgt_mask(self, tgt):
        T = tgt.size(1)
        pad_mask = (tgt != self.pad_id).unsqueeze(1).unsqueeze(2)
        causal_mask = torch.tril(torch.ones((T, T), device=tgt.device, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)
        return pad_mask & causal_mask


@torch.no_grad()
def generate_transformer(model, bpe, text, device, max_new_tokens=40, use_sampling=False, temperature=0.65, top_p=0.9):
    pad_id = bpe.token_to_id("<pad>")
    sos_id = bpe.token_to_id("<sos>")
    eos_id = bpe.token_to_id("<eos>")

    model.eval()
    src = torch.tensor([encode_bpe(bpe, text, sos_id, eos_id)], dtype=torch.long, device=device)
    src_mask = model.make_src_mask(src)
    enc_out = model.encoder(src, src_mask)

    generated = [sos_id]
    for _ in range(max_new_tokens):
        tgt_in = torch.tensor([generated], dtype=torch.long, device=device)
        tgt_mask = model.make_tgt_mask(tgt_in)
        dec_out = model.decoder(tgt_in, enc_out, src_mask, tgt_mask)
        step_logits = model.fc_out(dec_out[0, -1])
        if use_sampling:
            next_id = sample_next_token(step_logits, pad_id, sos_id, temperature, top_p, 1.2, generated[1:], 2)
        else:
            step_logits = step_logits.clone()
            step_logits[pad_id] = -1e9
            step_logits[sos_id] = -1e9
            step_logits = apply_repetition_penalty(step_logits, generated[1:], 1.2)
            step_logits = block_repeated_ngrams(step_logits, generated[1:], 2)
            next_id = step_logits.argmax(dim=-1).item()
        if next_id == eos_id:
            break
        generated.append(next_id)
    return decode_bpe(bpe, generated, pad_id, sos_id, eos_id)


# ============================================================
# Model 3: Fine-Tuned mT5-small Generator
# ============================================================
@torch.no_grad()
def generate_mt5(model, tokenizer, text, device, use_sampling=False, temperature=0.7, top_p=0.92):
    model.eval()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MT5_MAX_LEN).to(device)
    if use_sampling:
        out = model.generate(
            **inputs,
            max_new_tokens=48,
            do_sample=True,
            top_p=top_p,
            temperature=max(temperature, 0.1),
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
        )
    else:
        out = model.generate(
            **inputs,
            max_new_tokens=48,
            num_beams=4,
            length_penalty=1.2,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
    return tokenizer.decode(out[0], skip_special_tokens=True).strip()


# ============================================================
# Load Real Trained Models From Hugging Face Hub (Low-RAM Friendly)
# ============================================================
def load_fast_models(repo_id):
    """Loads BPE tokenizer, Model 1 (GRU), Model 2 (Scratch Transformer), and loss plot (~80 MB)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bpe_path = hf_hub_download(repo_id=repo_id, filename="bpe_tokenizer.json")
    gru_path = hf_hub_download(repo_id=repo_id, filename="gru_best.pt")
    tf_path = hf_hub_download(repo_id=repo_id, filename="scratch_tf_best.pt")
    loss_plot_path = None
    try:
        loss_plot_path = hf_hub_download(repo_id=repo_id, filename="loss_curves.png")
    except Exception:
        pass

    bpe = Tokenizer.from_file(bpe_path)
    vocab_size = bpe.get_vocab_size()
    pad_id = bpe.token_to_id("<pad>")

    gru_model = GRUSeq2Seq(vocab_size=vocab_size, emb_dim=256, hid_dim=256, num_layers=2, dropout=0.25, pad_id=pad_id).to(device)
    gru_model.load_state_dict(torch.load(gru_path, map_location=device))
    gru_model.eval()

    tf_model = ScratchTransformer(vocab_size=vocab_size, d_model=256, n_heads=4, num_layers=2, d_ff=512, max_len=MAX_LEN + 8, dropout=0.15, pad_id=pad_id).to(device)
    tf_model.load_state_dict(torch.load(tf_path, map_location=device))
    tf_model.eval()

    return {
        "device": device,
        "bpe": bpe,
        "gru": gru_model,
        "tf": tf_model,
        "loss_plot": loss_plot_path,
    }


def load_mt5_model(repo_id):
    """Lazy-loads Model 3 (fine-tuned mT5-small) with low CPU memory usage."""
    import gc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mt5_dir = snapshot_download(repo_id=repo_id, allow_patterns=["mt5_small_dailydialog/*"])
    mt5_local = os.path.join(mt5_dir, "mt5_small_dailydialog")

    mt5_tok = AutoTokenizer.from_pretrained(mt5_local)
    mt5_model = AutoModelForSeq2SeqLM.from_pretrained(
        mt5_local,
        low_cpu_mem_usage=True,
        dtype=torch.float32,
    ).to(device)
    mt5_model.eval()
    gc.collect()
    return {"mt5": mt5_model, "mt5_tok": mt5_tok, "device": device}


def load_all_models(repo_id):
    bundle = load_fast_models(repo_id)
    bundle.update(load_mt5_model(repo_id))
    return bundle
