# SPDX-License-Identifier: Apache-2.0
"""Small from-scratch decoder for local runs and the fixed public-data pilot."""

import codecs
import io
import math
import random
import sys
import time
from itertools import islice

import gguf
import sentencepiece as spm
import torch
from torch import nn
from torch.nn import functional as F

from .pack import read_file

EPS = 1e-6
THETA = 10000.0


def texts(source, raw=False, rng=None):
    folder, manifest = source
    entries = manifest["files"].copy()
    if rng:
        rng.shuffle(entries)
    for entry in entries:
        decoder = codecs.getincrementaldecoder("utf8")()
        for block in read_file(folder, entry, raw=raw):
            for offset in range(0, len(block), 8192):
                text = decoder.decode(block[offset:offset + 8192])
                if text:
                    yield text
        decoder.decode(b"", final=True)


def tokenizer(base, vocab_size):
    # Bound fitting to a base-only sample. Never put personal text in a vocabulary.
    def sample():
        remaining = 8 * 1024 * 1024
        for text in texts(base):
            yield text[:remaining]
            remaining -= len(text)
            if remaining <= 0:
                break

    buf = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=sample(), model_writer=buf, model_type="bpe",
        normalization_rule_name="identity", remove_extra_whitespaces=False,
        byte_fallback=True, character_coverage=1.0, hard_vocab_limit=False,
        max_sentence_length=32768, vocab_size=vocab_size, num_threads=1,
        shuffle_input_sentence=False, minloglevel=2,
    )
    return spm.SentencePieceProcessor(model_proto=buf.getvalue())


def token_stream(source, tok, raw, seed):
    rng = random.Random(seed)
    while True:
        for text in texts(source, raw=raw, rng=rng):
            yield tok.bos_id()
            yield from tok.encode(text)
            yield tok.eos_id()


def batches(recipe, base, delta, tok):
    length = recipe["dims"][-1]
    primary = token_stream(base, tok, False, recipe["seed"])
    private = token_stream(delta, tok, True, recipe["seed"]) if delta else None
    index = 0
    while True:
        rows = []
        for _ in range(recipe["batch"]):
            # Separate attention contexts; a short delta can't disappear behind a huge base.
            personal = private is not None and index % recipe["delta_every"] == 1
            rows.append(list(islice(private if personal else primary, length + 1)))
            index += 1
        data = torch.tensor(rows, dtype=torch.long)
        yield data[:, :-1], data[:, 1:]


def mixed_batches(recipe, folder, manifest):
    import numpy as np

    from . import mix

    streams = {n: np.memmap(folder / (n + ".u16"), dtype="<u2", mode="r")
               for n in manifest["targets"]}
    for data, valid in mix.batches(streams, manifest["targets"], recipe["batch"],
                                   recipe["dims"][-1], recipe["seed"]):
        x = torch.from_numpy(data)
        labels = x[:, 1:].clone()
        for i, count in enumerate(valid):
            labels[i, count:] = -100
        yield x[:, :-1], labels


def education(folder, device, *, large=False):
    import numpy as np

    from . import dataset, pack

    steps = dataset.STEPS_124 if large else dataset.MAX_STEPS
    expected = dataset.WINDOWS_124 if large else dataset.WINDOWS
    size = steps * dataset.ROWS * (dataset.CONTEXT + 1) * 2
    blob = pack.limited(folder / "windows.u16", size)
    vocab = pack.limited(folder / "tokenizer.model", 8 * 1024 * 1024)
    if (len(blob) != size or pack.digest(blob) != expected
            or pack.digest(vocab) != dataset.VOCAB):
        raise ValueError("education cache integrity failure")
    tok = spm.SentencePieceProcessor(model_proto=vocab)
    windows = np.frombuffer(blob, dtype="<u2").reshape(-1, dataset.ROWS, dataset.CONTEXT + 1)
    if len(tok) != 25600 or windows.max() >= len(tok):
        raise ValueError("education vocabulary mismatch")
    # One host-to-device copy instead of per-token Python work in the training loop.
    data = torch.from_numpy(windows.copy()).to(device=device, dtype=torch.long)
    return tok, ((batch[:, :-1], batch[:, 1:]) for batch in data)


def evaluation_bank(folder, device, *, digest=None, vocab_size=25600):
    import numpy as np

    from . import dataset, pack

    shape = (len(dataset.SOURCES), dataset.EVAL_ROWS, dataset.CONTEXT + 1)
    blob = pack.limited(folder / "heldout.u16", math.prod(shape) * 2)
    if pack.digest(blob) != (digest or dataset.HELDOUT):
        raise ValueError("held-out cache integrity failure")
    ids = np.frombuffer(blob, dtype="<u2").reshape(shape)
    if ids.max() >= vocab_size:
        raise ValueError("held-out vocabulary mismatch")
    data = torch.from_numpy(ids.astype(np.int64)).to(device)
    return dict(zip(dataset.SOURCES, data, strict=True))


@torch.no_grad()
def evaluate(model, bank):
    """Mean next-token cross entropy (nats), on the same documents both times."""
    training = model.training
    model.eval()
    try:
        scores = {}
        for name, rows in bank.items():
            with torch.autocast(device_type=rows.device.type, dtype=torch.bfloat16,
                                enabled=rows.device.type != "cpu"):
                logits = model(rows[:, :-1])
                scores[name] = F.cross_entropy(logits.flatten(0, 1), rows[:, 1:].reshape(-1)).item()
        return scores
    finally:
        model.train(training)


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(x.dtype)


class Block(nn.Module):
    # Opt-in timing trial only. Keep separate parameters and the same GGUF layout.
    pack_projections = False
    fused_qk = None

    def __init__(self, width, heads, hidden):
        super().__init__()
        self.heads = heads
        self.attn_norm = nn.RMSNorm(width, eps=EPS)
        self.attn_q_norm = nn.RMSNorm(width // heads, eps=EPS)
        self.attn_k_norm = nn.RMSNorm(width // heads, eps=EPS)
        self.attn_q = nn.Linear(width, width, bias=False)
        self.attn_k = nn.Linear(width, width, bias=False)
        self.attn_v = nn.Linear(width, width, bias=False)
        self.attn_output = nn.Linear(width, width, bias=False)
        self.ffn_norm = nn.RMSNorm(width, eps=EPS)
        self.ffn_gate = nn.Linear(width, hidden, bias=False)
        self.ffn_up = nn.Linear(width, hidden, bias=False)
        self.ffn_down = nn.Linear(hidden, width, bias=False)

    def forward(self, x, cos, sin):
        normalized = self.attn_norm(x)

        def heads(t):
            return t.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        if self.pack_projections:
            qkv = torch.cat([self.attn_q.weight, self.attn_k.weight, self.attn_v.weight])
            q, k, v = F.linear(normalized, qkv).chunk(3, dim=-1)
        else:
            q, k, v = self.attn_q(normalized), self.attn_k(normalized), self.attn_v(normalized)
        if self.fused_qk is None:
            q = rotate(self.attn_q_norm(heads(q)), cos, sin)
            k = rotate(self.attn_k_norm(heads(k)), cos, sin)
        else:
            q, k = self.fused_qk(q, k, self.attn_q_norm.weight, self.attn_k_norm.weight, cos, sin)
        y = F.scaled_dot_product_attention(q, k, heads(v), is_causal=True)
        x = x + self.attn_output(y.transpose(1, 2).flatten(2))
        z = self.ffn_norm(x)
        if self.pack_projections:
            weights = torch.cat([self.ffn_gate.weight, self.ffn_up.weight])
            gate, up = F.linear(z, weights).chunk(2, dim=-1)
        else:
            gate, up = self.ffn_gate(z), self.ffn_up(z)
        return x + self.ffn_down(F.silu(gate) * up)


class Decoder(nn.Module):
    def __init__(self, dims, vocab_size):
        super().__init__()
        width, depth, heads, hidden, _, length = dims
        self.token_embd = nn.Embedding(vocab_size, width)
        self.blk = nn.ModuleList(Block(width, heads, hidden) for _ in range(depth))
        self.output_norm = nn.RMSNorm(width, eps=EPS)
        self.output = nn.Linear(width, vocab_size, bias=False)
        nn.init.normal_(self.token_embd.weight, std=0.02)
        d = width // heads
        angle = torch.outer(torch.arange(length), THETA ** (-torch.arange(0, d, 2) / d))
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)

    def forward(self, ids):
        x = self.token_embd(ids)
        length = ids.shape[1]
        for layer in self.blk:
            x = layer(x, self.cos[:length], self.sin[:length])
        return self.output(self.output_norm(x))


def export(model, tok, dims, path, *, direct_q8=False, name=None):
    # qwen3 is the llama.cpp graph layout (split-half RoPE + per-head QK RMSNorm),
    # not the origin of any parameters or vocabulary.
    width, depth, heads, hidden, _, length = dims
    w = gguf.GGUFWriter(str(path), "qwen3")
    from .local import PROFILES
    w.add_name(name or next(key for key, shape in PROFILES.items() if shape == tuple(dims)))
    w.add_file_type(int(gguf.LlamaFileType.MOSTLY_Q8_0 if direct_q8
                        else gguf.LlamaFileType.MOSTLY_F16))
    w.add_context_length(length)
    w.add_embedding_length(width)
    w.add_block_count(depth)
    w.add_feed_forward_length(hidden)
    w.add_head_count(heads)
    w.add_head_count_kv(heads)
    w.add_rope_dimension_count(width // heads)
    w.add_rope_freq_base(THETA)
    w.add_layer_norm_rms_eps(EPS)
    w.add_vocab_size(len(tok))
    w.add_tokenizer_model("llama")
    w.add_token_list([tok.id_to_piece(i) for i in range(len(tok))])
    w.add_token_scores([tok.get_score(i) for i in range(len(tok))])
    types = gguf.TokenType
    w.add_token_types([int(types.UNKNOWN if tok.is_unknown(i) else
                           types.CONTROL if tok.is_control(i) else
                           types.BYTE if tok.is_byte(i) else types.NORMAL)
                       for i in range(len(tok))])
    w.add_bos_token_id(tok.bos_id())
    w.add_eos_token_id(tok.eos_id())
    w.add_unk_token_id(tok.unk_id())
    w.add_add_bos_token(True)
    w.add_add_eos_token(False)
    w.add_add_space_prefix(True)
    for tensor_name, weight in model.named_parameters():
        if direct_q8 and weight.ndim == 2:
            kind = gguf.GGMLQuantizationType.Q8_0
            data = gguf.quants.quantize(weight.detach().cpu().float().numpy(), kind)
            w.add_tensor(tensor_name, data, raw_dtype=kind)
            continue
        dtype = torch.float32 if weight.ndim == 1 else torch.float16
        w.add_tensor(tensor_name, weight.detach().to("cpu", dtype=dtype).numpy())
    try:
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
    finally:
        w.close()


def train(recipe, base, delta, path, *, direct_q8=False, tokenizer_base=None):
    started = time.monotonic()
    device = recipe["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but not available")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Metal (MPS) requested but unavailable")
    torch.set_num_threads(4)
    torch.manual_seed(recipe["seed"])
    large = recipe["recipe"] == "ms-124m-education-v1"
    timed = large or recipe["recipe"] == "ms-24m-education-v1"
    bank = evaluation_bank(base[0], device) if large else None
    if timed:
        tok, feed = education(base[0], device, large=large)
    elif recipe.get("mix"):
        from . import mix
        tok = spm.SentencePieceProcessor(model_proto=mix.verify(*base))
        if len(tok) != recipe["dims"][4]:
            raise ValueError("unexpected mix vocabulary")
        if recipe["profile"] in ("ms-50m", "ms-100m"):
            bank = evaluation_bank(base[0], device, digest=base[1]["heldout_sha256"],
                                   vocab_size=len(tok))
        feed = mixed_batches(recipe, *base)
    else:
        tok = tokenizer(tokenizer_base or base, recipe["dims"][4])
        feed = batches(recipe, base, delta, tok)
    return fit(recipe, path, direct_q8, started, tok, bank, feed)


def fit(recipe, path, direct_q8, started, tok, bank, feed):
    tokenizer_seconds = time.monotonic() - started
    device = recipe["device"]
    large = recipe["recipe"] == "ms-124m-education-v1"
    timed = large or recipe["recipe"] == "ms-24m-education-v1"
    model = Decoder(recipe["dims"], len(tok)).to(device)
    count = sum(p.numel() for p in model.parameters())
    print(f"{count:,} parameters; {len(tok):,} tokens in vocabulary; {device}", file=sys.stderr)
    lr = 0.002 if recipe["profile"] == "ms-734k" else 0.0006
    fused = (timed and device == "cuda") or (device == "mps" and recipe.get("fused_adamw"))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1,
                            fused=True if fused else None)
    steps = recipe["steps"]
    accum = recipe["accum"]
    initial = final = 0.0
    tokens_per_step = recipe["batch"] * accum * recipe["dims"][-1]
    extra = {}
    if bank:
        before = evaluate(model, bank)
    loop_start = time.monotonic()
    warm_steps = min(5, steps // 4)
    steady_start = loop_start
    last_log = loop_start
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        warmup = min(1.0, (step + 1) / (64 if large else max(1, steps // 20)))
        progress = step / steps
        if large:
            progress = max(progress, min(1, (time.monotonic() - loop_start) / recipe["loop_seconds"]))
        opt.param_groups[0]["lr"] = lr * warmup * (0.55 + 0.45 * math.cos(math.pi * progress))
        total = 0.0
        for _ in range(accum):
            x, labels = next(feed)
            x, labels = x.to(device), labels.to(device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device != "cpu"):
                logits = model(x)
                loss = F.cross_entropy(logits.flatten(0, 1), labels.reshape(-1)) / accum
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step == 0:
            initial = total
        final = total
        done = step + 1
        # Keep time for Q8 export and delivery. Report actual targets, not the ceiling.
        stop = timed and done >= 8 and time.monotonic() - loop_start >= recipe.get("loop_seconds", 90)
        if (stop or done in (1, warm_steps, steps) or done % max(1, steps // 10) == 0
                or time.monotonic() - last_log > 30):
            if device == "mps":
                torch.mps.synchronize()
            elif device == "cuda":
                torch.cuda.synchronize()
            last_log = time.monotonic()
            if done == warm_steps:
                steady_start = last_log
            rate = min(tokens_per_step * done, recipe["tokens"]) / (last_log - loop_start)
            print(f"step {done}/{steps} loss {total:.4f} {rate:.0f} tokens/s "
                  f"elapsed {last_log - loop_start:.1f}s", file=sys.stderr, flush=True)
        if stop:
            break
    loop_seconds = last_log - loop_start
    if bank:
        after = evaluate(model, bank)
        extra["heldout"] = {
            name: {"before": before[name], "after": after[name], "targets": rows[:, 1:].numel()}
            for name, rows in bank.items()}
    export(model.eval(), tok, recipe["dims"], path, direct_q8=direct_q8)
    tokens = min(recipe["tokens"], done * tokens_per_step)
    return {**extra, "parameters": count, "vocab": len(tok), "initial_loss": initial,
            "completed_steps": done, "trained_tokens": tokens,
            "tokenizer_seconds": round(tokenizer_seconds, 3),
            "train_loop_seconds": round(loop_seconds, 3),
            "tokens_per_second": round(tokens / loop_seconds, 2),
            "warmup_steps_excluded": warm_steps,
            "steady_tokens_per_second": round(
                (tokens - warm_steps * tokens_per_step) / (last_log - steady_start), 2),
            "final_loss": final, "train_export_seconds": round(time.monotonic() - started, 3)}
