# SPDX-License-Identifier: Apache-2.0
"""B300 Q/K fusion. No JIT or parameter changes."""
import ctypes as c

import torch

from mindseed import train


def validate(q, k, wq, wk, cos, sin, heads=8):
    if q.ndim != 3:
        raise ValueError("expected B,T,width projections")
    batch, length, width = q.shape
    if (heads not in (8, 12) or width != 64*heads or not 1 <= batch <= 16 or not 1 <= length <= 1024
            or k.shape != q.shape or wq.shape != (64,) or wk.shape != wq.shape
            or cos.shape != (length, 32) or sin.shape != cos.shape
            or cos.requires_grad or sin.requires_grad
            or q.dtype != torch.bfloat16 or k.dtype != q.dtype
            or any(t.dtype != torch.float32 for t in (wq, wk, cos, sin))
            or any(t.device != q.device or not t.is_contiguous()
                   for t in (q, k, wq, wk, cos, sin))):
        raise ValueError("wrong QK inputs")


class _QK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kernel, q, k, wq, wk, cos, sin):
        validate(q, k, wq, wk, cos, sin, kernel.heads)
        batch, length, _ = q.shape
        n = batch * length
        oq, ok = torch.empty_like(q), torch.empty_like(k)
        rq = torch.empty((n, kernel.heads), device=q.device, dtype=torch.float32)
        rk = torch.empty_like(rq)
        kernel.launch(kernel.fwd, n, (q, k, wq, wk, cos, sin, oq, ok, rq, rk),
                      c.c_int(length), c.c_float(train.EPS))
        ctx.save_for_backward(q, k, wq, wk, cos, sin, rq, rk)
        ctx.kernel = kernel
        return tuple(t.view(batch, length, kernel.heads, 64).transpose(1, 2) for t in (oq, ok))

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gq, gk):
        q, k, wq, wk, cos, sin, rq, rk = ctx.saved_tensors
        batch, length, _ = q.shape
        if any(g is None or g.dtype != q.dtype or g.shape != (batch, ctx.kernel.heads, length, 64)
               for g in (gq, gk)):
            raise ValueError("invalid QK output gradient")
        n = batch * length
        groups = min(2048, n)
        # SDPA typically supplies BTHD storage. Also accept strided gradients.
        grads = tuple(g.transpose(1, 2).contiguous() for g in (gq, gk))
        dq, dk = torch.empty_like(q), torch.empty_like(k)
        partial = torch.empty((groups, 128), device=q.device, dtype=torch.float32)
        ctx.kernel.launch(ctx.kernel.bwd, groups,
                          (*grads, q, k, wq, wk, cos, sin, rq, rk, dq, dk, partial),
                          c.c_int(n), c.c_int(length))
        dwq, dwk = partial.sum(0).chunk(2)
        return None, dq, dk, dwq, dwk, None, None


class FusedQK:
    def __init__(self, driver, code, check, heads=8):
        if heads not in (8, 12):
            raise ValueError("unsupported QK geometry")
        self.heads = heads
        suffix = b"12" if heads == 12 else b""
        self.driver, self.check = driver, check
        self.device = torch.cuda.current_device()
        self.context = c.c_void_p()
        check(driver.cuCtxGetCurrent(c.byref(self.context)))
        if not self.context.value:
            raise RuntimeError("no CUDA context for QK module")
        self.module, self.fwd, self.bwd = c.c_void_p(), c.c_void_p(), c.c_void_p()
        check(driver.cuModuleLoadData(c.byref(self.module), c.c_char_p(code)))
        check(driver.cuModuleGetFunction(c.byref(self.fwd), self.module, b"ms_qk_forward"+suffix))
        check(driver.cuModuleGetFunction(c.byref(self.bwd), self.module, b"ms_qk_backward"+suffix))

    def launch(self, func, blocks, tensors, *scalars):
        if (torch.cuda.current_device() != self.device
                or any(not t.is_cuda or t.device.index != self.device for t in tensors)):
            raise ValueError("wrong QK device")
        values = [*(c.c_void_p(t.data_ptr()) for t in tensors), *scalars]
        args = (c.c_void_p * len(values))(*(c.addressof(v) for v in values))
        stream = c.c_void_p(torch.cuda.current_stream().cuda_stream)
        # A fresh autograd thread may have a PyTorch stream but no current
        # driver context. Borrow the module's context only for this launch.
        current = c.c_void_p()
        self.check(self.driver.cuCtxGetCurrent(c.byref(current)))
        if current.value and current.value != self.context.value:
            raise RuntimeError("unexpected CUDA context for QK launch")
        if not current.value:
            self.check(self.driver.cuCtxPushCurrent_v2(self.context))
        try:
            self.check(self.driver.cuLaunchKernel(func, blocks, 1, 1, self.heads*32, 1, 1, 0,
                                                  stream, args, None))
        finally:
            if not current.value:
                self.check(self.driver.cuCtxPopCurrent_v2(c.byref(current)))
                if current.value != self.context.value:
                    raise RuntimeError("unbalanced QK context stack")

    def __call__(self, *inputs):
        return _QK.apply(self, *inputs)


def check_replay(model, flat, reference, errors):
    """Do not let two 64-value gradients disappear in a 49M-parameter norm."""
    offset = 0
    current, expected = [], []
    for name, p in model.named_parameters():
        end = offset + p.numel()
        if name.endswith(("attn_q_norm.weight", "attn_k_norm.weight")):
            current.append(flat[offset:end])
            expected.append(reference[offset:end])
        offset = end
    if offset != flat.numel() or len(current) != len(model.blk) * 2:
        raise ValueError("unexpected flat gradient layout")
    weights, baseline = torch.stack(current), torch.stack(expected)
    layer_error = (weights - baseline).norm(dim=1) / baseline.norm(dim=1).clamp_min(1e-12)
    for name, error in (("model", (flat - reference).norm() / reference.norm()),
                        ("max_norm_weight", layer_error.max())):
        value = error.item()
        if not value < 0.03:
            raise ValueError(f"QK replay gradient diverged: {name} {value}")
        errors[name] = max(errors.get(name, 0), value)


def check_equivalence(kernel, model):
    """Check full-width rows, independent head weights, zero RMS, and strided dY."""
    device = model.cos.device
    generator = torch.Generator(device=device).manual_seed(760)
    errors = {}
    for batch, length in ((2, 17), (3, 1024)):
        q, k = [torch.randn(batch, length, kernel.heads*64, device=device, dtype=torch.bfloat16,
                            generator=generator) for _ in range(2)]
        q[0, 0].zero_()
        wq, wk = [torch.randn(64, device=device, generator=generator) for _ in range(2)]
        inputs = tuple(t.requires_grad_() for t in (q, k, wq, wk))
        cos, sin = model.cos[:length], model.sin[:length]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rotated = tuple(train.rotate(torch.nn.functional.rms_norm(
                x.view(batch, length, kernel.heads, 64).transpose(1, 2), (64,), w, train.EPS), cos, sin)
                for x, w in ((q, wq), (k, wk)))
            if any(t.dtype != torch.float32 for t in rotated):
                raise ValueError("expected FP32 rotary inputs to CUDA autocast attention")
            ref = tuple(t.bfloat16() for t in rotated)
            out = kernel(*inputs, cos, sin)
        grad = tuple(torch.randn(*t.shape, 2, dtype=t.dtype, device=device,
                                 generator=generator)[..., 0] for t in ref)
        expected = (*ref, *torch.autograd.grad(ref, inputs, grad))
        actual = (*out, *torch.autograd.grad(out, inputs, grad))
        for name, a, b in zip(("q", "k", "dq", "dk", "dwq", "dwk"), actual, expected, strict=True):
            if a.shape != b.shape or a.dtype != b.dtype:
                raise ValueError(f"QK {name}: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}")
            error = (a.detach().float() - b.detach().float()).norm() / b.detach().float().norm()
            if not error.item() < 0.001:
                raise ValueError(f"QK relative error: {name} {error.item()}")
            errors[name] = max(errors.get(name, 0), error.item())
    return errors
