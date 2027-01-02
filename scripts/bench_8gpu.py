# SPDX-License-Identifier: Apache-2.0
"""Operator benchmark, not a hosted worker. Only pinned public 8K-vocabulary recipes."""
import argparse
import ctypes as c
import json
import math
import os
import signal
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mindseed import local, mix, pack

GPUS, ROWS, LENGTH, VOCAB = 8, 16, 1024, 8192
BUDGET = sum(mix.TARGETS.values())
GLOBAL_BATCH = GPUS * ROWS * LENGTH
STEPS = math.ceil(BUDGET / GLOBAL_BATCH)
KERNELS = {
    (9, 0): "220fbb949b296cc2d51f6adb97e3eee587c86f68e6bea26c3fba5c00ad16e301",
    (10, 0): "c21e404b68a5c1ade1f2ee8d36b126fa00bedbb6742ebf6313c823e862d518b0",
    (10, 3): "143f1d7cca118a7b72eb31787b217f2db02a76b86358781c5a5b6bf3e0c3ccf0",
}
VECTOR_SM103 = "b22ff43dba7cfc46d7a9413ad6acd164e13d4aafc90c0057ab6b991bdfc2212b"
QK_SM103 = "f61fd31b685dd5b0c5ba975808811db6959edff6e19838be029c7f0918064e31"
MEASURED_KERNELS = {"loss-sm103.cubin": KERNELS[(10, 3)], "qk-sm103.cubin": QK_SM103}
CORRECTIONS = "format-corrections"
WSP100 = "format-wsp100"
RESTARTS = "format-restarts"
WEIGHTED_WSP = {WSP100, RESTARTS}
WSP100_TRAIN_LIMIT_S = 360
READING_RUNS = ("format-base1b", "format-hybrid1b", "format-book1b")
PUBLISHED_RUNS = ("format-natural1b", "format-rewrite1b", "format-synth1b")
SHORT_RUNS = ("format-dense7", "format-prose7", "format-random7")
SHORT_BUDGET = BUDGET // 7
SHORT_STEPS = 1093
SHORT_COUNTS = "e1289575876722d42613fd438ac72a252b554909b206f5648a6db83db2573788"
BALANCED = "format-balanced1b"
BRIDGE = "format-bridge1b"
RELAY = "format-relay1b"
CONTRAST = "format-contrast1b"
EVIDENCE = "format-evidence1b"
TRACE = "format-trace1b"
DISTILL500 = "format-distill500"
ANCHOR = "format-anchor1b"
BOUNDARY = "format-boundary1b"
BLIND = "format-blind1b"
FOCUS = "format-focus1b"
REASON = "format-reason1b"
CLARITY = "format-clarity1b"
DENSITY = "format-density1b"
HINGE = "format-hinge1b"
FIVE_MINUTE_RUNS = {BLIND, FOCUS, REASON, CLARITY, DENSITY, HINGE}
SINGLE_RUNS = {
    *READING_RUNS, *PUBLISHED_RUNS, *SHORT_RUNS, BALANCED, BRIDGE, RELAY, CONTRAST, EVIDENCE,
    TRACE, DISTILL500, ANCHOR, BOUNDARY, BLIND, FOCUS, REASON, CLARITY, DENSITY, HINGE
}
DOUBLE_RUNS = {CORRECTIONS, *WEIGHTED_WSP}
WIDE_RECIPES = {*DOUBLE_RUNS, *SINGLE_RUNS}
ANSWER_WEIGHT = {"format-hybrid1b": 4, "format-book1b": 4, BLIND: 1}
WIDE_KERNELS = {
    "loss-sm103.cubin": KERNELS[(10, 3)],
    "qk12-sm103.cubin": "018dc414316199208afa00c51ca35df9cb78a867f904b64bce10dd328fb8c7cb",
}
CLASSROOM_ROOT = "13c3f72a379ace33adfd038076d2ef3280d99d81ca81fa11fe4bca771d56ed5a"
# SHA-256 of the ordered rank digests from the original stage() at seed 42.
# Each digest covers the entire little-endian mask counts followed by token IDs.
RANK_PINS = {
    mix.MS50_ROOT: "06371b9422d14f89d39f2e5af1139eeb0980244381b1a4f1b14b6a628778e26f",
    CLASSROOM_ROOT: "83ff36d83eb0495d7a178bdac9ad9a844c564c5cea4f41cea2be9f48108e615f",
}

# Both Grounded runs read identical tokens; only the refusal loss weight differs.
GROUNDED_PIN = "b78b095256f6cc3e9d65c3067774044df7eee14c98b20e21141746e103574d2c"
REFUSAL_WEIGHTS = {"grounded": 32, "grounded-16": 16, "span": 16, "span-early": 16}
SPAN_START_WEIGHT = 96
DEPTH_TRIALS = {"format-10": (10, 1984), "format-14": (14, 1216)}
FORMAT_CONTROLS = {"format-floor", "format-scale", "format-induction", *DEPTH_TRIALS}
FORMAT_TRIALS = {"format-science", "format-group", "format-contrast", "format-wsp",
                 "format-editor", "format-tools", *FORMAT_CONTROLS}
BOOT_RECIPES = {"span-early", "format", "reason", "format-200", *WIDE_RECIPES, *FORMAT_TRIALS}
EXTRACT_RECIPES = {"extract", "format", "reason", "format-200", *WEIGHTED_WSP, *FORMAT_TRIALS}

# Precomputed over every mask count and token ID, in contiguous rank order.
# Only the public benchmark accepts a selection. The guest still pins Education.
PUBLIC_RANKS = {
    BRIDGE: "7c2ecd0a5c708037b19df649fb560505ca8530ad316832d312640a50d85848a8",
    RELAY: "dad6b33d989132cb7f10181bed42d3f6b5ee1e8ab01fff090652c00862d77f08",
    CONTRAST: "58a578c12684d7433b22f7c2e93acc221998390faabb4e28975008a1c4039dd0",
    EVIDENCE: "e5f923d06ab756d57391754639d3058c0ef699d6644c4efe7b158641e04fc057",
    TRACE: "726ea34ac5fc0e6317ca1f5cbf03ddfb4f00e2affdf5e155f7e7585985059fc9",
    DISTILL500: "2ada8e5ac9d41c15c1f9c1a0b1dc14fe4d424b8c9e0185041949fbf9e3673375",
    ANCHOR: "29116280eafbfc9828b230f499e474bdd91f42278b177b79891166011611e4bc",
    BOUNDARY: "b9a235bf1b26c584bfe48a5d6ba4a3e82c66ab88ccc42158edce1194831f9a53",
    BLIND: "e6c4c7ab90c6944ec384b07c7c9bf57ee990506ef0b10b76908882478b9ace7f",
    FOCUS: "92b0ce70fbf366a1ca74a23c5cb0586bd9f9ceab20c3492087bfe130671787d2",
    REASON: "b47484c7ac18247b9ef5bb253c47c82a023b6b76f6b818aa01042a896b81f3fb",
    CLARITY: "942703272aaf0a57cf406feb4542115863a46c604daadeeab573ee44b4b6ce91",
    DENSITY: "5b4eb19baa9b8a6082ca6128d6f590858f9543d20c7a14e508ac1edeb8b290c7",
    HINGE: "ecc6ec3e3c4cff7af8100353e95ef96a1a35e84535280bfe9e0741bab04cfea2",
    BALANCED: "744d43497f9956add26aa26a0d19cf07246a8d8cb7c461db1ba9374210335c25",
    "format-dense7": "9c2a63bb553fb42cb0a501091bfbacdc7281100637d8ce56a9429e07e7713da9",
    "format-prose7": "0f7b62d88fd9383e6924ed13580891a6429ea38778b22404eb4a569c26e3520c",
    "format-random7": "473067bf0f889acaf9aae45b425923f12d490f69329617f94723088b97ca90af",
    "format-natural1b": "3bbd55ba826df93889d7eec6f9ba84152cc651ee2ae7475d71beec949f679a63",
    "format-rewrite1b": "d18d8c8a95202e653568e90024f112bc35a3e19fd4953dac9fbb90ee6daf9cac",
    "format-synth1b": "1bc0d5eb44eb8734024c5b7d6a2648e30beafa2d8d0f6390364a00d9855e7b18",
    "format-base1b": "27a341eb5f04ac59051a0c3e7d4a5861aae772ca373ac02e4b529b02a0a406ec",
    "format-hybrid1b": "b83e2d12165c7a276c17122929fa6e0ddaca803383b5580c0fcbc051cbff72c2",
    "format-book1b": "04d4a6f5ec52452f51cff45cc81c67018886b545bdee2cb4f87fc3c3f986e192",
    "education": RANK_PINS[mix.MS50_ROOT],
    "books": "fc4957bd51b6eb0a34ac70360e8db226c85fafbd16f7dd49a02aae884c6b366a",
    "reader": "e981371b6288ae4a7c9347ec8d2da30086512e3ca06c13fe9a684c736dd885be",
    "books-reader": "d5152d20b71bc147fa024e0451f6968e5de0ba6f99d81162ba7dead7048daff2",
    "extract": "ab13642a0f39baad9dead45451e510483977af2dd852f36390e066f96cc17502",
    "grounded": GROUNDED_PIN,
    "grounded-16": GROUNDED_PIN,
    "span": "97d7045ce305243ff37fce82532ded589a711ebd88eb396ca98d8f49a37ac544",
    "span-early": "6813114431aff7ac9e723d4578b167bc6fa43d51f34c5fae0e9666fe37c02c65",
    "format": "85377b7a785abe691ef06228900060e2eef45967d151fc6868f34e472b89d697",
    "format-200": "ac8316ecb399a933c5b9792ca6f05cb03ab0333cde34714dc959bb1bd97baa44",
    "format-science": "555311d463b826202d66cec2724799c14f1936c7b597344fe51b85c9ce89a6c1",
    "format-group": "b1d9e80ee5970c8b56d318090da7a6fdb0ec9ff30c2c35be6bb733402d0af2db",
    "format-contrast": "4f18dcb341d1f8d0e3bda1888008f76bae96e4422f798d2a29e29d4e4f04bd5f",
    "format-wsp": "1d82cea96d4c1616cf30279fc783e3ca242f1ca3002c55e1eb30e5bed61d9619",
    "format-editor": "503771dc9a71e6123a9ab5f794e246ec2ebfc8e885f041ab435a1da7f1d1a8c2",
    "format-tools": "6aec41ef183c522d1ec77bc2eac5a3d15e49edadea2151c6d336b83d45b4b6d2",
    CORRECTIONS: "86ba09143e60bb1b4a31eed8232f4645172e1f6047835628c3292723a254b3df",
    WSP100: "20d4eef1cbf498210e1967bbb20a5cc7eae992c7e6ba9bdb3907d6f648e9bd93",
    RESTARTS: "2fffc092e9303e77920f42f837de988cdc25c56577a5d8ec08dacccee40ca475",
    "reason": "396fb7a014b693f77af2e7736b9af498dd0c84c8453d40d030ad16e566b3b32f",
}


# Same byte-for-byte training stream, distinct receipts and cache identities.
PUBLIC_RANKS.update({name: PUBLIC_RANKS["format"] for name in FORMAT_CONTROLS})


def trial_shape(name):
    if name in WIDE_RECIPES:
        return local.PROFILES["ms-100m"]
    width, depth, heads, hidden, vocab, length = local.PROFILES["ms-50m"]
    depth, hidden = DEPTH_TRIALS.get(name, (depth, hidden))
    return width, depth, heads, hidden, vocab, length


def trial_steps(name):
    if name in SHORT_RUNS:
        return SHORT_STEPS
    return 2 * STEPS if name in DOUBLE_RUNS else STEPS


def trial_train_limit(name):
    return 300 if name in FIVE_MINUTE_RUNS else WSP100_TRAIN_LIMIT_S


def trial_budget(name):
    if name in SHORT_RUNS:
        return SHORT_BUDGET
    return 2 * BUDGET if name in DOUBLE_RUNS else BUDGET


def trial_rate(i, name):
    steps = trial_steps(name)
    warm = min(1.0, (i + 1) / (steps // 20))
    mean, amplitude = (0.65, 0.35) if name == "format-floor" else (0.55, 0.45)
    return 0.0006 * warm * (mean + amplitude * math.cos(math.pi * i / steps))


def seed_induction(model):
    """Seed one previous-token head and one match head. No frozen parameters."""
    import torch

    if model.token_embd.weight.shape != (8192, 512):
        raise ValueError("expected MS-50M")
    first, second = model.blk[:2]
    with torch.no_grad():
        # Constant anchor and a -1 shift in split-half RoPE. The RMS gains
        # are shared by all heads, so use a modest gain only on these planes.
        model.token_embd.weight[:, 0] = 0.02
        q, k = (p.weight[:64].zero_() for p in (first.attn_q, first.attn_k))
        q[:8, 0], q[32:40, 0] = model.cos[1, :8], -model.sin[1, :8]
        k[:8, 0] = 1
        for norm in (first.attn_q_norm, first.attn_k_norm):
            norm.weight[:8] = norm.weight[32:40] = 1.5

        # Protect 16 current and 16 previous features from the other updates
        # at initialization only. Keep the ordinary random vocabulary readout.
        eye = torch.eye(16, device=q.device)
        first.attn_v.weight[:16].zero_()[:, 1:17] = eye
        first.attn_output.weight[1:33].zero_()
        first.attn_output.weight[17:33, :16] = 0.1 * eye
        first.ffn_down.weight[1:33].zero_()
        for projection, start in ((second.attn_q, 1), (second.attn_k, 17)):
            head = projection.weight[:64].zero_()
            head[24:32, start:start+16] = eye[:8]
            head[56:64, start:start+16] = eye[8:]


def scale_blocks(model):
    # Captured during graph construction. Fold the constants into the norm
    # weights only after AdamW has finished, for ordinary llama.cpp inference.
    hooks = []
    for index, block in enumerate(model.blk, 1):
        factor = 1 / math.sqrt(index)
        for norm in (block.attn_norm, block.ffn_norm):
            hook = norm.register_forward_hook(lambda m, args, y, scale=factor: y * scale)
            hooks.append((norm, hook, factor))
    return hooks


def fold_scales(model, hooks):
    import torch

    with torch.no_grad():
        probe = torch.arange(16, device=model.token_embd.weight.device)[None]
        before = model(probe)
        for norm, hook, factor in hooks:
            hook.remove()
            norm.weight.mul_(factor)
        torch.testing.assert_close(model(probe), before, rtol=2e-4, atol=2e-4)


def public_root(name):
    if name == "education":
        return mix.MS50_ROOT
    return pack.digest(pack.canonical({"format": "mindseed/reader-ranks-v1",
                                       "base": mix.MS50_ROOT, "recipe": name,
                                       "ranks": PUBLIC_RANKS[name]}))


RANK_PINS.update({public_root(name): pin for name, pin in PUBLIC_RANKS.items()})


def classroom_manifest(folder):
    """Separate public experiment. Never accept a caller-supplied recipe pin."""
    manifest = json.loads(pack.limited(folder / "mix.json", 65536))
    root = manifest.pop("root")
    if (root != CLASSROOM_ROOT or pack.digest(pack.canonical(manifest)) != root
            or manifest["base_root"] != mix.MS50_ROOT
            or manifest["format"] != "mindseed/classroom-1b-v1"
            or sum(manifest["targets"].values()) != BUDGET):
        raise ValueError("unapproved Classroom benchmark mix")
    return {**manifest, "root": root}


def check_preload_kernels(folder, *, wide=False):
    pins = WIDE_KERNELS if wide else MEASURED_KERNELS
    if {p.name for p in folder.iterdir()} != pins.keys():
        raise ValueError("unexpected measured kernel set")
    kernel_bytes(folder, (10, 3))
    qk_bytes(folder, (10, 3), wide=wide)


def qk_bytes(folder, capability, *, wide=False):
    if capability != (10, 3):
        raise ValueError("QK fusion requires SM103")
    name = "qk12-sm103.cubin" if wide else "qk-sm103.cubin"
    code = pack.limited(folder / name, 1024**2)
    if pack.digest(code) != (WIDE_KERNELS[name] if wide else QK_SM103):
        raise ValueError("unexpected QK kernel digest")
    return code


def kernel_bytes(folder, capability, *, vector=False):
    if capability not in KERNELS:
        raise ValueError("no precompiled loss for this GPU")
    if vector and capability != (10, 3):
        raise ValueError("vector loss is an SM103 experiment")
    name = "loss-vec" if vector else "loss"
    path = folder / f"{name}-sm{capability[0]}{capability[1]}.cubin"
    code = pack.limited(path, 1024 * 1024)
    expected = VECTOR_SM103 if vector else KERNELS[capability]
    if pack.digest(code) != expected:
        raise ValueError("unexpected kernel digest")
    return code


def stage(folder, manifest, rank, steps, *, rows=ROWS, length=LENGTH, world=GPUS):
    """Same shuffle on every worker. Split each global batch into contiguous rank blocks."""
    import numpy as np

    targets = manifest["targets"]
    order, offsets, valid = mix.windows(targets, length, 42)
    slots = np.arange(steps * rows).reshape(steps, rows)
    slots = ((slots // rows * world + rank) * rows + slots % rows).ravel()
    slots = slots[slots < len(order)]
    counts = np.zeros(rows * steps, dtype=np.int32)
    counts[:len(slots)] = valid[slots]
    data = np.zeros((rows * steps, length + 1), dtype=np.int16)
    sources = order[slots]
    for source, name in enumerate(sorted(targets)):
        ids = np.fromfile(folder / (name + ".u16"), dtype="<u2", count=targets[name] + 2)
        if (len(ids) != targets[name] + 1 or pack.digest(memoryview(ids)) != manifest["sha256"][name]
                or ids.max() >= VOCAB):
            raise ValueError("invalid training stream")
        indices = np.flatnonzero(sources == source)
        # Select entire contiguous contexts. The view shares the checked input;
        # only the selected rows, not an index matrix per token, are copied.
        full = indices[counts[indices] == length]
        if len(full):
            windows = np.lib.stride_tricks.sliding_window_view(ids, length + 1)
            for i in range(0, len(full), 4096):
                idx = full[i:i + 4096]
                data[idx] = windows[offsets[slots[idx]]]
            del windows
        for idx in indices[counts[indices] < length]:
            start = offsets[slots[idx]]
            size = counts[idx] + 1
            data[idx, :size] = ids[start:start + size]
            data[idx, size:] = data[idx, size - 1]
        del ids
    return data.reshape(steps, rows, length + 1), counts.reshape(steps, rows)


def stage_cached(folder, manifest, rank, steps):
    """Read only this rank, into private memory. Never map mutable data after checking."""
    import numpy as np

    checks = pack.limited(folder / "ranks.json", 1024)
    if pack.digest(checks) != RANK_PINS.get(manifest["root"]):
        raise ValueError("unapproved rank cache")
    total = next((trial_steps(name) for name in (*DOUBLE_RUNS, *SHORT_RUNS)
                  if public_root(name) == manifest["root"]), STEPS)
    if not 0 <= rank < GPUS or not 1 <= steps <= total:
        raise ValueError("invalid rank or step count")
    path = folder / f"rank-{rank}.bin"
    size = total * ROWS * (4 + 2 * (LENGTH + 1))
    if path.is_symlink():
        raise ValueError("expected a regular rank file")
    if path.is_file():
        data = np.fromfile(path, dtype=np.uint8, count=size + 1)
    else:
        compressed = path.with_suffix(".bin.zst")
        if compressed.is_symlink() or not compressed.is_file():
            raise ValueError("expected a regular rank file")
        with pack.zstd.open(compressed, "rb") as fp:
            data = np.frombuffer(fp.read(size + 1), dtype=np.uint8).copy()
    if len(data) != size or pack.digest(memoryview(data)) != json.loads(checks)[rank]:
        raise ValueError("rank cache integrity failure")
    counts = np.frombuffer(data, "<i4", count=total * ROWS)
    ids = np.frombuffer(data, "<i2", offset=counts.nbytes)
    return (ids.reshape(total, ROWS, LENGTH + 1)[:steps],
            counts.reshape(total, ROWS)[:steps])


def check(status):
    if status:
        raise RuntimeError(f"CUDA driver error {status}")


def stage_single(folder, manifest, steps):
    """Preserve global batch order: step 0 ranks 0..7, then step 1 ranks 0..7, etc."""
    import numpy as np

    ids = np.empty((steps * GPUS, ROWS, LENGTH + 1), dtype=np.int16)
    valid = np.empty((steps * GPUS, ROWS), dtype=np.int32)
    for rank in range(GPUS):
        ids[rank::GPUS], valid[rank::GPUS] = stage_cached(folder, manifest, rank, steps)
    return ids, valid


class Loss:
    """Run on PyTorch's current stream. The last linear output becomes dL/dlogits."""

    def __init__(self, folder, *, vector=False):
        import torch

        self.driver = c.CDLL("libcuda.so.1")
        self.module, self.func = c.c_void_p(), c.c_void_p()
        self.vector = vector
        code = kernel_bytes(folder, torch.cuda.get_device_capability(), vector=vector)
        check(self.driver.cuModuleLoadData(c.byref(self.module), c.c_char_p(code)))
        check(self.driver.cuModuleGetFunction(c.byref(self.func), self.module, b"ms_loss"))
        # No optimizer step before the actual device code agrees with a reference.
        x = torch.randn(35, VOCAB, device="cuda", dtype=torch.bfloat16)
        y = torch.arange(len(x), device="cuda")
        if vector:
            # Exercise packed word boundaries, each stripe, ties and masking.
            y[:9] = torch.tensor([0, 7, 8, 2047, 2048, 4095, 4096, 6143, 6144], device="cuda")
            x[0].zero_()
            x[1, 7] = 80
            x[2, 8] = -80
        y[-2:] = torch.tensor([VOCAB - 1, -100], device="cuda")
        ref = x.float().requires_grad_()
        loss = torch.nn.functional.cross_entropy(ref, y, reduction="none")
        (loss.sum() / GLOBAL_BATCH).backward()
        got = self(x, y)
        torch.testing.assert_close(got, loss.detach(), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(x.float(), ref.grad, atol=1e-12, rtol=0.005)

    def __call__(self, logits, labels):
        import torch

        if (logits.dtype != torch.bfloat16 or labels.dtype != torch.long
                or logits.shape[-1] != VOCAB or logits.shape[:-1] != labels.shape
                or not logits.is_contiguous() or not labels.is_contiguous()
                or logits.device != labels.device or logits.device.index != torch.cuda.current_device()
                or (self.vector and logits.data_ptr() % 16)
                or not logits.is_cuda or not 0 < labels.numel() <= ROWS * LENGTH):
            raise ValueError("wrong CUDA kernel inputs")
        result = torch.empty_like(labels, dtype=torch.float32)
        values = [c.c_void_p(t.data_ptr()) for t in (logits, labels, result)]
        values.append(c.c_float(1 / GLOBAL_BATCH))
        args = (c.c_void_p * len(values))(*(c.addressof(x) for x in values))
        stream = c.c_void_p(torch.cuda.current_stream().cuda_stream)
        check(self.driver.cuLaunchKernel(self.func, labels.numel(), 1, 1, 256, 1, 1, 0,
                                        stream, args, None))
        return result


def timing_summary(rows):
    # The standalone loss is already inside the graph; do not add it to step time.
    graph, reduce, update, loss = zip(*rows, strict=True)
    return {name: statistics.median(samples) for name, samples in (
        ("copy_and_graph", graph), ("gradient_reduce", reduce), ("clip_and_adamw", update),
        ("step", [a + b + c for a, b, c, _ in rows]), ("isolated_loss", loss))}


def time_loss(kernel, events):
    import torch

    raw = torch.randn(ROWS * LENGTH, VOCAB, dtype=torch.bfloat16, device="cuda")
    labels = torch.arange(ROWS * LENGTH, device="cuda") % VOCAB
    buf = torch.empty_like(raw)
    kernel(buf.copy_(raw), labels)
    for _, _, _, _, start, stop in events:
        buf.copy_(raw)  # The fused kernel overwrites its input.
        start.record()
        kernel(buf, labels)
        stop.record()


class SplitBackward:
    """Separate the two halves without changing the decoder or its exported weights."""

    def __init__(self, model, flat):
        cut = len(model.blk) // 2
        self.boundary = model.blk[cut - 1]
        lower = [*model.token_embd.parameters(), *model.blk[:cut].parameters()]
        params = list(model.parameters())
        if (not cut or len(params) != len(list(model.named_parameters(remove_duplicate=False)))
                or any(a is not b for a, b in zip(lower, params[:len(lower)], strict=True))):
            raise ValueError("overlap requires disjoint, ordered decoder parameters")
        offset = sum(p.numel() for p in lower)
        self.lower, self.upper = flat[:offset], flat[offset:]

    def detach(self, module, inputs, hidden):
        # Keep the bridge and its gradient alive across both graph replays.
        self.hidden = hidden
        self.bridge = hidden.detach().requires_grad_()
        return self.bridge

    def finish(self):
        if self.bridge.grad is None:
            raise ValueError("missing activation gradient")
        self.hidden.backward(self.bridge.grad)

    def reduce(self, all_reduce, replay_lower, sample):
        # The upper bucket is final. Only the lower bucket is written by
        # the remaining backward graph. Keep NCCL outside both captures.
        pending = all_reduce(self.upper, async_op=True)
        replay_lower()
        if sample:
            sample[1].record()
        pending.wait()
        all_reduce(self.lower)


def synthetic_batches(rank, steps):
    """No corpus, tokenizer or export. Keep per-rank work identical across timing trials."""
    import numpy as np

    rng = np.random.default_rng(42 + rank)
    return (rng.integers(VOCAB, size=(steps, ROWS, LENGTH + 1), dtype=np.int16),
            np.full((steps, ROWS), LENGTH, dtype=np.int32))


class DeviceBatches:
    """Keep one compact token stream; widen into the fixed CUDA graph buffers."""

    def __init__(self, ids, valid, device, *, refusal_weight=32, span=False, answer_weight=32):
        import torch

        self.data = torch.from_numpy(ids).to(device)
        self.refusal_weight = refusal_weight
        self.answer_weight = answer_weight
        self.span = span
        length = ids.shape[-1] - 1
        # Find partial batches on the CPU, without synchronizing in the loop.
        partial, = (valid < length).any(axis=1).nonzero()
        self.padding = {}
        if len(partial):
            limits = torch.from_numpy(valid[partial]).to(device)
            masks = torch.arange(length, device=device) >= limits[:, :, None]
            self.padding = dict(zip(partial.tolist(), masks.unbind(), strict=True))

    def copy(self, index, x, y, weights=None):
        if index < 0:
            raise IndexError("padding masks require a nonnegative batch index")
        batch = self.data[index]
        x.copy_(batch[:, :-1])
        y.copy_(batch[:, 1:])
        if weights is not None:
            # Class markers belong to the target, never the preceding token.
            weights.copy_(y >= VOCAB).mul_(self.answer_weight - 1).add_(1)
            if self.refusal_weight != 32:
                weights.masked_fill_(y >= 2 * VOCAB, self.refusal_weight)
            if self.span:
                weights.masked_fill_(y >= 3 * VOCAB, SPAN_START_WEIGHT)
            x.remainder_(VOCAB)
            y.remainder_(VOCAB)
        if (mask := self.padding.get(index)) is not None:
            y.masked_fill_(mask, -100)


def clip_flat(flat, finite):
    """Clip the shared FP32 gradient buffer, retaining any failure until the next log."""
    import torch

    norm = torch.linalg.vector_norm(flat)
    finite.logical_and_(torch.isfinite(norm))
    flat.mul_((1.0 / (norm + 1e-6)).clamp_max_(1.0))


def boot_inputs(args, rank):
    """Overlap the pinned public rank read and module imports with fabric startup."""
    from concurrent.futures import ThreadPoolExecutor

    import numpy  # noqa: F401  # Finish NumPy initialization before torch imports it too.

    if args.public_mix not in BOOT_RECIPES or not args.rank_cache or args.single:
        raise ValueError("boot prefetch requires an approved eight-rank recipe")

    def read():
        start = time.monotonic()
        data = stage_cached(args.mix, {"root": public_root(args.public_mix)}, rank, args.steps)
        return *data, time.monotonic() - start

    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(read)
        import torch.distributed  # noqa: F401

        from mindseed import train  # noqa: F401

        return result.result()


def benchmark(args, rank, started, *, preloaded=None, startup=None, cpu_model=None):
    import sentencepiece as spm
    import torch
    import torch.distributed as dist

    from mindseed import train

    if not args.synthetic:
        manifest = (classroom_manifest(args.mix) if args.classroom
                    else mix.load(args.mix, mix.MS50_ROOT))
        if args.public_mix:
            # The base manifest pins the shared tokenizer and evaluation bank.
            manifest = {**manifest, "root": public_root(args.public_mix)}
        vocab = pack.limited(args.mix / "tokenizer.model", 1024**2)
        if pack.digest(vocab) != manifest["vocab_sha256"]:
            raise ValueError("tokenizer digest mismatch")
        tok = spm.SentencePieceProcessor(model_proto=vocab)
        if len(tok) != VOCAB:
            raise ValueError("unexpected vocabulary")
    kernel = Loss(args.kernels, vector=args.vector_loss)
    stage_start = time.monotonic()
    # The measured image contains only pinned worker partitions. It must never
    # reconstruct or fetch a replacement stream if a partition is missing.
    loader = stage_cached if args.private_return or args.rank_cache else stage
    if preloaded is not None:
        if args.public_mix not in BOOT_RECIPES or args.private_return or loader is not stage_cached:
            raise ValueError("unexpected boot prefetch")
        ids, valid, stage_seconds = preloaded
    elif args.synthetic:
        ids, valid = synthetic_batches(rank, args.steps)
    elif args.single:
        ids, valid = stage_single(args.mix, manifest, args.steps)
    else:
        ids, valid = loader(args.mix, manifest, rank, args.steps)
    if preloaded is None:
        stage_seconds = time.monotonic() - stage_start
    counts = torch.from_numpy(valid.reshape(args.steps, -1).sum(axis=1)).cuda()
    if not args.single:
        dist.all_reduce(counts)
    wide = args.public_mix in WIDE_RECIPES
    expected = counts.tolist()
    if args.public_mix in SHORT_RUNS:
        # Whole records leave different amounts of padding in each batch.
        if (len(expected) != SHORT_STEPS or sum(expected) != SHORT_BUDGET
                or pack.digest(pack.canonical(expected)) != SHORT_COUNTS):
            raise ValueError("incorrect short-run sample counts")
    elif expected != [min(GLOBAL_BATCH, BUDGET - (i % STEPS) * GLOBAL_BATCH) for i in range(args.steps)]:
        raise ValueError("incorrect distributed sample counts")
    if startup is not None:
        startup["first_collective"] = time.monotonic() - started
    flat_clip = (args.public_mix in REFUSAL_WEIGHTS or args.public_mix in WEIGHTED_WSP
                 or args.public_mix in SINGLE_RUNS)
    batches = DeviceBatches(ids, valid, "cuda", refusal_weight=REFUSAL_WEIGHTS.get(args.public_mix, 32),
                            span=args.public_mix in ("span", "span-early"),
                            answer_weight=ANSWER_WEIGHT.get(args.public_mix, 32))
    del ids, valid
    torch.manual_seed(42)
    dims = trial_shape(args.public_mix) if args.public_mix else local.PROFILES[args.profile]
    model = (cpu_model if cpu_model is not None else train.Decoder(dims, VOCAB)).cuda()
    if args.public_mix == "format-induction":
        seed_induction(model)
    scales = scale_blocks(model) if args.public_mix == "format-scale" else None
    params = list(model.parameters())
    flat = torch.empty(sum(p.numel() for p in params), device="cuda")
    for p, buf in zip(params, flat.split([p.numel() for p in params]), strict=True):
        p.grad = buf.view_as(p)
    if rank == 0 and not args.synthetic:
        bank = train.evaluation_bank(args.mix, "cuda", digest=manifest["heldout_sha256"],
                                     vocab_size=VOCAB)
        before = train.evaluate(model, bank)
    opt = torch.optim.AdamW(params, lr=0.0006, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    if startup is not None:
        startup["optimizer"] = time.monotonic() - started
    x = torch.zeros((ROWS, LENGTH), dtype=torch.long, device="cuda")
    y = torch.zeros_like(x)
    weights = (torch.ones_like(y, dtype=torch.bfloat16)
               if args.public_mix in EXTRACT_RECIPES or flat_clip else None)
    finite = torch.tensor(True, device="cuda") if flat_clip else None
    if args.fused_qk:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from fused_qk import FusedQK, check_equivalence, check_replay

        code = qk_bytes(args.kernels, torch.cuda.get_device_capability(), wide=wide)
        qk = FusedQK(kernel.driver, code, check, heads=dims[2])
        qk_errors = check_equivalence(qk, model)
        for layer in model.blk:
            layer.fused_qk = qk

    def backward():
        flat.zero_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        score = kernel(logits.detach(), y).sum()
        if weights is not None:
            # The loss kernel has replaced the logits with dL/dlogits. Keep the
            # reported NLL unweighted; only amplify the answer gradients.
            logits.detach().mul_(weights.unsqueeze(-1))
        logits.backward(logits.detach())
        return score

    if args.pack_projections:
        # Same individual weights, different BF16 accumulation order in dX.
        # Compare the whole gradient before capturing a graph or taking a step.
        batches.copy(0, x, y, weights)
        reference_loss = backward().detach()
        reference_grad = flat.clone()
        for layer in model.blk:
            layer.pack_projections = True
        trial_loss = backward()
        torch.testing.assert_close(trial_loss, reference_loss, rtol=1e-4, atol=1e-5)
        error = torch.linalg.vector_norm(flat - reference_grad) / reference_grad.norm()
        if not error.item() < 0.03:
            raise ValueError("packed projection gradient diverged")
        del reference_grad

    split = SplitBackward(model, flat) if args.overlap_grad else None

    def first_graph():
        if split is None:
            return backward()
        with split.boundary.register_forward_hook(split.detach):
            return backward()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            first_graph()
            if split:
                split.finish()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        score = first_graph()
    if split:
        lower_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(lower_graph, stream=stream):
            split.finish()

    def replay(sample=None):
        graph.replay()
        if split:
            split.reduce(dist.all_reduce, lower_graph.replay, sample)
        else:
            if sample:
                sample[1].record()
            dist.all_reduce(flat)

    if split or args.fused_qk:
        # Different inputs catch stale graph buffers. Check the masked tail
        # on full runs too. No optimizer or scheduler updates in this gate.
        for batch, tail in ((0, False), (args.steps - 1, True)):
            batches.copy(batch, x, y, weights)
            if args.fused_qk:
                # A timing prefix normally has no masked tail. Exercise one
                # in the scratch labels without touching the training inputs.
                if tail:
                    y[-1, LENGTH // 2:] = -100
                for layer in model.blk:
                    layer.fused_qk = None
            reference_loss = backward().detach()
            dist.all_reduce(flat)
            reference_grad = flat.clone()
            replay()
            if args.fused_qk:
                torch.testing.assert_close(score, reference_loss, rtol=1e-4, atol=1e-5)
                check_replay(model, flat, reference_grad, qk_errors)
                for layer in model.blk:
                    layer.fused_qk = qk
            else:
                torch.testing.assert_close(score, reference_loss, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(flat, reference_grad, rtol=1e-5, atol=1e-7)
            del reference_grad, reference_loss
    events = []
    if args.timings:
        events = [[torch.cuda.Event(enable_timing=True) for _ in range(6)] for _ in range(32)]
        time_loss(kernel, events)
    if args.single:
        accumulated = torch.empty_like(flat)
        total_score = torch.empty_like(score)
    else:
        dist.barrier()
    torch.cuda.synchronize()
    # Limit actual training, including the midpoint export, not cold boot or download.
    timed_wsp = (args.public_mix in WEIGHTED_WSP or args.public_mix in SINGLE_RUNS) and os.environ.get("MINDSEED_SPAN_BOOT") == "1"
    train_limit = trial_train_limit(args.public_mix)
    if timed_wsp:
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(train_limit)
    loop = time.monotonic()
    for i, n in enumerate(expected):
        # Record only after eight updates, skipping first-step setup and logging.
        sample = events[i - 8] if 8 <= i < 8 + len(events) else None
        if sample:
            sample[0].record()
        if args.single:
            # Each gradient already contains 1/GLOBAL_BATCH from the loss kernel.
            # Add, rather than average, exactly as NCCL SUM does across ranks.
            accumulated.zero_()
            total_score.zero_()
            for micro in range(i * GPUS, (i + 1) * GPUS):
                batches.copy(micro, x, y, weights)
                graph.replay()
                accumulated.add_(flat)
                total_score.add_(score)
            flat.copy_(accumulated)
        else:
            batches.copy(i, x, y, weights)
            replay(sample)
        if sample:
            sample[2].record()
        if n != GLOBAL_BATCH:
            flat.mul_(GLOBAL_BATCH / n)
        if flat_clip:
            clip_flat(flat, finite)
        else:
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = trial_rate(i, args.public_mix)
        opt.step()
        if sample:
            sample[3].record()
        if args.public_mix in DOUBLE_RUNS and i + 1 == STEPS:
            torch.cuda.synchronize()
            if flat_clip and not finite.item():
                raise ValueError("nonfinite gradient norm before midpoint")
            midpoint_seconds = time.monotonic() - loop
            if rank == 0:
                mid = Path("/dev/shm/mindseed-return/ms-100m-1b.gguf")
                if mid.exists():
                    raise ValueError("stale midpoint")
                train.export(model, tok, dims, mid, direct_q8=True)
            dist.barrier()
        if i == 0 or i % 250 == 249 or i + 1 == args.steps:
            if not args.single:
                dist.all_reduce(score)
            loss = (total_score if args.single else score).item() / n
            if flat_clip and not finite.item():
                raise ValueError("nonfinite gradient norm")
            if not math.isfinite(loss):
                raise ValueError("nonfinite loss")
            if rank == 0:
                print(f"step {i+1} loss {loss:.5f}", file=sys.stderr, flush=True)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - loop
    if timed_wsp:
        signal.alarm(0)
        if elapsed >= train_limit:
            raise TimeoutError("WSP100 training deadline exceeded")
    details = {}
    if events and rank == 0:
        # Resolve all event times together, never synchronize for a per-step timer.
        rows = [[a.elapsed_time(b), b.elapsed_time(c), c.elapsed_time(d), e.elapsed_time(f)]
                for a, b, c, d, e, f in events]
        details["rank0_median_ms"] = timing_summary(rows)
    if args.vector_loss or events or split or args.rank_cache or args.private_return:
        details["rank_cache"] = loader is stage_cached
        if args.single:
            details["microbatches_per_update"] = GPUS
            sm = torch.cuda.get_device_capability()
            details["kernel_sha256"] = {f"loss-sm{sm[0]}{sm[1]}.cubin": KERNELS[sm]}
        if weights is not None:
            details["answer_weight"] = batches.answer_weight
        if batches.span:
            details["span_start_weight"] = SPAN_START_WEIGHT
        if args.public_mix in REFUSAL_WEIGHTS:
            details["refusal_weight"] = batches.refusal_weight
        if flat_clip:
            details["flat_clip"] = True
        details["loss_kernel"] = "vector" if args.vector_loss else "baseline"
        details["overlap_grad"] = bool(split)
        if args.fused_qk:
            details["qk_relative_errors"] = qk_errors
            if not args.vector_loss:
                details["kernel_sha256"] = WIDE_KERNELS if wide else MEASURED_KERNELS
        if args.pack_projections:
            details["packed_relative_grad_error"] = error.item()
        details["cpu_stage_seconds"] = stage_seconds
        details["setup_seconds"] = loop - started
        if startup is not None:
            details["startup_elapsed_s"] = startup
    if args.synthetic:
        if rank == 0:
            print(json.dumps({"synthetic": True, "steps": args.steps, "train_seconds": elapsed,
                              "targets_per_second": sum(expected) / elapsed, **details}, allow_nan=False))
        dist.barrier()
        return
    if rank == 0:
        if args.fused_qk:
            for layer in model.blk:
                layer.fused_qk = None
        if scales:
            fold_scales(model, scales)
        if args.public_mix in DOUBLE_RUNS:
            details.update(midpoint_seconds=midpoint_seconds, midpoint_targets=BUDGET)
        if args.public_mix in FORMAT_TRIALS or wide:
            if args.public_mix == "format-induction":
                details["induction_prior"] = "shift-match-v1"
            details.update(blocks=dims[1], ffn_width=dims[3], scaled_norms=bool(scales),
                           last_lr=trial_rate(args.steps - 1, args.public_mix))
        after = train.evaluate(model, bank)
        if args.private_return or args.public_mix or (args.classroom and not args.timings):
            # The launcher creates this owner-only, RAM-backed directory.
            path = Path("/dev/shm/mindseed-return") / (args.profile + ".gguf")
            if not path.parent.is_dir() or path.exists():
                raise ValueError("missing or stale return directory")
            if args.public_mix in DEPTH_TRIALS:
                train.export(model.eval(), tok, dims, path, direct_q8=True, name=args.public_mix)
            else:
                train.export(model.eval(), tok, dims, path, direct_q8=True)
            size = path.stat().st_size
        else:
            with os.fdopen(os.memfd_create("benchmark"), "w+b") as out:
                train.export(model.eval(), tok, dims, Path(f"/proc/self/fd/{out.fileno()}"), direct_q8=True)
                size = os.fstat(out.fileno()).st_size
        print(json.dumps({
            "profile": args.profile, "root": manifest["root"], "parameters": flat.numel(),
            "targets": sum(expected),
            "train_seconds": elapsed, "targets_per_second": sum(expected) / elapsed,
            "worker_seconds": time.monotonic() - started, "q8_bytes": size,
            "before": before, "after": after,
            **details,
        }, allow_nan=False))
    if not args.single:
        dist.barrier()


def seconds_left(ordered_at, now):
    """Leave time for the operator's independent lease cleanup. Never restart the clock."""
    elapsed = now - ordered_at
    if not 0 <= elapsed < 3590:
        raise ValueError("expired or future single B300 order")
    # alarm(0) would disarm the timeout.
    return math.ceil(3590 - elapsed)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mix", type=Path)
    parser.add_argument("kernels", type=Path)
    parser.add_argument("--profile", choices=("ms-50m", "ms-100m"), default="ms-50m")
    parser.add_argument("--steps", type=int, default=STEPS, help="shorter benchmark prefix")
    parser.add_argument("--vector-loss", action="store_true", help="opt in to the SM103 MS-50M kernel")
    parser.add_argument("--fused-qk", action="store_true", help="SM103 MS-50M RMSNorm + RoPE trial")
    parser.add_argument("--overlap-grad", action="store_true", help="reduce upper gradients during backward")
    parser.add_argument("--pack-projections", action="store_true",
                        help="time joint QKV and feedforward projections")
    parser.add_argument("--timings", action="store_true", help="sample 32 warmed-up steps on rank zero")
    parser.add_argument("--synthetic", action="store_true",
                        help="time random token IDs, no data or export (use - as the mix)")
    parser.add_argument("--classroom", action="store_true",
                        help="public MS-50M comparison with a RAM-backed return directory")
    parser.add_argument("--rank-cache", action="store_true",
                        help="use a pinned directory from prepare_ranks.py (public benchmark only)")
    parser.add_argument("--private-return", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--public-mix", choices=PUBLIC_RANKS,
                        help="fixed MS-50M comparison, public rank cache and RAM-only return")
    one = parser.add_mutually_exclusive_group()
    one.add_argument("--single", action="store_true",
                     help="public H100 comparison only: accumulate all eight ranks locally")
    one.add_argument("--single-b300", action="store_true",
                     help="public single B300 comparison; does not establish attestation")
    parser.add_argument("--gpu-ordered-at", type=int,
                        help="single B300 only: original order time in Unix seconds, including boot")
    args = parser.parse_args(argv)
    if args.single_b300 != (args.gpu_ordered_at is not None):
        parser.error("--single-b300 and --gpu-ordered-at must be supplied together")
    args.single = args.single or args.single_b300
    wide = args.public_mix in WIDE_RECIPES
    if args.single and (args.public_mix in FORMAT_TRIALS or wide):
        parser.error("Format trials require eight GPUs")
    if args.single and (not args.public_mix or args.fused_qk):
        parser.error("single-GPU runs require a public recipe and the pinned native loss kernel")
    if args.public_mix:
        if (args.private_return or args.classroom or args.synthetic or args.timings
                or args.steps != STEPS or args.profile != ("ms-100m" if wide else "ms-50m") or args.vector_loss
                or args.overlap_grad or args.pack_projections):
            parser.error("public mixes require the matching fixed full run")
        args.rank_cache = True
        args.fused_qk = not args.single
    if args.synthetic and (not args.timings or args.steps > 256 or args.mix != Path("-")
                           or args.rank_cache or args.classroom or args.private_return):
        parser.error("synthetic timings require mix -, 40-256 steps and no corpus or return")
    if args.private_return and (args.steps != STEPS or args.profile != "ms-50m"):
        parser.error("measured jobs require the complete MS-50M run")
    if args.rank_cache and (args.private_return or (args.profile != "ms-50m" and not wide)):
        parser.error("rank caches require the matching public benchmark")
    if args.pack_projections and (not args.timings or args.steps == STEPS):
        parser.error("packed projections require a short timing trial")
    if args.fused_qk:
        trial = args.timings and args.steps < STEPS
        full = (args.rank_cache and args.steps == STEPS and not args.timings
                and not args.vector_loss and not args.classroom)
        if args.pack_projections or args.overlap_grad or not (trial or full):
            parser.error("fused QK requires a short timing trial or the full public Education rank cache")
    experiment = args.vector_loss or args.timings or args.overlap_grad
    if args.classroom:
        trial = args.timings and args.steps < STEPS
        full = args.steps == STEPS and not experiment
        if args.private_return or args.profile != "ms-50m" or not (trial or full):
            parser.error("Classroom requires a public MS-50M timing trial or unchanged full run")
    if experiment and (args.private_return or args.profile != "ms-50m"):
        parser.error("experiments are only for MS-50M benchmarks")
    if args.timings and args.steps < 40:
        parser.error("timings need at least 40 steps")
    if not 1 <= args.steps <= STEPS:
        parser.error("expected a non-repeating step count")
    # No server-configurable algorithm: the measured guest always runs the
    # qualified pair. The opt-in flag is for public benchmark comparisons.
    if args.private_return:
        args.fused_qk = True
    if args.public_mix:
        args.steps = trial_steps(args.public_mix)
    return args


if __name__ == "__main__":
    started = time.monotonic()
    args = parse_args()
    if args.single_b300:
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(seconds_left(args.gpu_ordered_at, time.time()))
    preloaded = startup = cpu_model = None
    if not args.single and args.public_mix in BOOT_RECIPES and os.environ.get("MINDSEED_SPAN_BOOT") == "1":
        preloaded = boot_inputs(args, int(os.environ["LOCAL_RANK"]))
        startup = {"inputs_and_imports": time.monotonic() - started}

    import torch
    import torch.distributed as dist

    if startup is not None:
        if args.public_mix in WIDE_RECIPES:
            # Initialize CPU parameters while Fabric Manager is starting. CUDA
            # remains gated and every worker must use the same seed.
            from mindseed import train

            torch.set_num_threads(2)
            torch.random.default_generator.manual_seed(42)
            cpu_model = train.Decoder(trial_shape(args.public_mix), VOCAB)
            startup["cpu_decoder"] = time.monotonic() - started
        gate = Path("/dev/shm/mindseed-return/gpu.ready")
        deadline = started + 175
        while not gate.is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError("public boot GPU check did not pass")
            time.sleep(0.05)
        startup["gate_released"] = time.monotonic() - started

    if args.single:
        name, sm = ("B300", (10, 3)) if args.single_b300 else ("H100", (9, 0))
        if (torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != sm
                or name not in torch.cuda.get_device_name() or "WORLD_SIZE" in os.environ):
            raise SystemExit(f"single mode requires one isolated {name}")
        torch.cuda.set_device(0)
        torch.set_num_threads(2)
        benchmark(args, 0, started)
        sys.exit(0)
    if torch.cuda.device_count() != GPUS:
        raise SystemExit("requires eight GPUs")
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != GPUS or int(os.environ["RANK"]) != rank:
        raise SystemExit("expected one eight-GPU node")
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    dist.init_process_group("nccl")
    try:
        if startup is not None:
            startup["process_group"] = time.monotonic() - started
        benchmark(args, rank, started, preloaded=preloaded, startup=startup, cpu_model=cpu_model)
    finally:
        dist.destroy_process_group()
