# SPDX-License-Identifier: Apache-2.0
"""Operator benchmark, not a hosted worker. Only the pinned public 8K-vocabulary recipe."""
import argparse
import ctypes as c
import json
import math
import os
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


def kernel_bytes(folder, capability):
    if capability not in KERNELS:
        raise ValueError("no precompiled loss for this GPU")
    path = folder / f"loss-sm{capability[0]}{capability[1]}.cubin"
    code = pack.limited(path, 1024 * 1024)
    if pack.digest(code) != KERNELS[capability]:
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
    for source, name in enumerate(sorted(targets)):
        ids = np.fromfile(folder / (name + ".u16"), dtype="<u2", count=targets[name] + 2)
        if (len(ids) != targets[name] + 1 or pack.digest(memoryview(ids)) != manifest["sha256"][name]
                or ids.max() >= VOCAB):
            raise ValueError("invalid training stream")
        indices = np.flatnonzero(order[slots] == source)
        # Gather only this rank's rows, with bounded temporary storage.
        for i in range(0, len(indices), 4096):
            idx = indices[i:i + 4096]
            start = offsets[slots[idx]]
            cols = np.minimum(np.arange(length + 1), counts[idx, None])
            data[idx] = ids[start[:, None] + cols]
    return data.reshape(steps, rows, length + 1), counts.reshape(steps, rows)


def check(status):
    if status:
        raise RuntimeError(f"CUDA driver error {status}")


class Loss:
    """Run on PyTorch's current stream. The last linear output becomes dL/dlogits."""

    def __init__(self, folder):
        import torch

        self.driver = c.CDLL("libcuda.so.1")
        self.module, self.func = c.c_void_p(), c.c_void_p()
        code = kernel_bytes(folder, torch.cuda.get_device_capability())
        check(self.driver.cuModuleLoadData(c.byref(self.module), c.c_char_p(code)))
        check(self.driver.cuModuleGetFunction(c.byref(self.func), self.module, b"ms_loss"))
        # No optimizer step before the actual device code agrees with a reference.
        x = torch.randn(35, VOCAB, device="cuda", dtype=torch.bfloat16)
        y = torch.arange(len(x), device="cuda")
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


def benchmark(args, rank, started):
    import sentencepiece as spm
    import torch
    import torch.distributed as dist

    from mindseed import train

    manifest = mix.load(args.mix, mix.MS50_ROOT)
    vocab = pack.limited(args.mix / "tokenizer.model", 1024**2)
    if pack.digest(vocab) != manifest["vocab_sha256"]:
        raise ValueError("tokenizer digest mismatch")
    tok = spm.SentencePieceProcessor(model_proto=vocab)
    if len(tok) != VOCAB:
        raise ValueError("unexpected vocabulary")
    kernel = Loss(args.kernels)
    ids, valid = stage(args.mix, manifest, rank, args.steps)
    counts = torch.from_numpy(valid.sum(axis=1)).cuda()
    dist.all_reduce(counts)
    expected = [min(GLOBAL_BATCH, BUDGET - i * GLOBAL_BATCH) for i in range(args.steps)]
    if counts.tolist() != expected:
        raise ValueError("incorrect distributed sample counts")
    data = torch.from_numpy(ids).cuda().long()
    targets = data[:, :, 1:].contiguous()
    padding = torch.arange(LENGTH, device="cuda") >= torch.from_numpy(valid).cuda()[:, :, None]
    targets.masked_fill_(padding, -100)
    torch.manual_seed(42)
    dims = local.PROFILES[args.profile]
    model = train.Decoder(dims, VOCAB).cuda()
    params = list(model.parameters())
    flat = torch.empty(sum(p.numel() for p in params), device="cuda")
    for p, buf in zip(params, flat.split([p.numel() for p in params]), strict=True):
        p.grad = buf.view_as(p)
    if rank == 0:
        bank = train.evaluation_bank(args.mix, "cuda", digest=manifest["heldout_sha256"],
                                     vocab_size=VOCAB)
        before = train.evaluate(model, bank)
    opt = torch.optim.AdamW(params, lr=0.0006, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    x = torch.zeros((ROWS, LENGTH), dtype=torch.long, device="cuda")
    y = torch.zeros_like(x)

    def backward():
        flat.zero_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        score = kernel(logits.detach(), y).sum()
        logits.backward(logits.detach())
        return score

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            backward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        score = backward()
    dist.barrier()
    torch.cuda.synchronize()
    loop = time.monotonic()
    for i, n in enumerate(expected):
        x.copy_(data[i, :, :-1])
        y.copy_(targets[i])
        graph.replay()
        dist.all_reduce(flat)
        if n != GLOBAL_BATCH:
            flat.mul_(GLOBAL_BATCH / n)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        warm = min(1.0, (i + 1) / (STEPS // 20))
        opt.param_groups[0]["lr"] = 0.0006 * warm * (0.55 + 0.45 * math.cos(math.pi * i / STEPS))
        opt.step()
        if i == 0 or i % 250 == 249 or i + 1 == args.steps:
            dist.all_reduce(score)
            loss = score.item() / n
            if not math.isfinite(loss):
                raise ValueError("nonfinite loss")
            if rank == 0:
                print(f"step {i+1} loss {loss:.5f}", file=sys.stderr, flush=True)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - loop
    if rank == 0:
        after = train.evaluate(model, bank)
        if args.private_return:
            # The measured launcher creates this owner-only, RAM-backed directory.
            path = Path("/dev/shm/mindseed-return") / (args.profile + ".gguf")
            if not path.parent.is_dir() or path.exists():
                raise ValueError("missing or stale return directory")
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
        }, allow_nan=False))
    dist.barrier()


if __name__ == "__main__":
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mix", type=Path)
    parser.add_argument("kernels", type=Path)
    parser.add_argument("--profile", choices=("ms-50m", "ms-100m"), default="ms-50m")
    parser.add_argument("--steps", type=int, default=STEPS, help="shorter benchmark prefix")
    parser.add_argument("--private-return", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    import torch
    import torch.distributed as dist

    if not 1 <= args.steps <= STEPS or torch.cuda.device_count() != GPUS:
        parser.error("requires eight GPUs and a non-repeating step count")
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != GPUS or int(os.environ["RANK"]) != rank:
        parser.error("expected one eight-GPU node")
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    dist.init_process_group("nccl")
    try:
        benchmark(args, rank, started)
    finally:
        dist.destroy_process_group()
