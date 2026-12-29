"""Fused Triton CUDA kernels for CrunchReLU V2 and V3.

V2 and V3 are smooth piecewise-polynomial activations with two learnable
scalars ``a`` and ``b``. Their piecewise definitions are in
``activations.crunchrelu_variants``. The pure-PyTorch implementations launch
many separate elementwise kernels per forward/backward; this module fuses each
pass into a single Triton kernel with fp32 math and fp32 scalar-gradient
reductions.

Kernel formulas
---------------
Both variants share the middle-branch parameter derivative:

    x in [-1, 1]:
        p(x) = base(x) + a * (x + 1) * (x - 1)^2 / 4
        dp/da = (x + 1) * (x - 1)^2 / 4

V2 (zero-tail cubic):
    high (x > 1):   f = x,        f' = 1
    mid  (-1..1):   f = ((a/4)x + (1-a)/4)x^2 + ... (Horner below)
    low  (x < -1):  f = b(x+1),   df/dx = b, db = x+1
    mid f' = 0.75*a*x^2 + 0.5*(1-a)*x + (0.5 - 0.25*a)

V3 (smooth ReLU^2-like quadratic tail):
    high (x > 1):   f = x^2,      f' = 2x
    mid  (-1..1):   same cubic family with p'(1)=2
    low  (x < -1):  f = b(x+1),   df/dx = b, db = x+1
    mid f' = (0.75*(1+a))x^2 + (1 - 0.5*a)*x + (0.25 - 0.25*a)

For scalar ``a``/``b`` (the LLM setting), each backward program writes one
partial sum per parameter and a small torch reduction combines the partials.
This avoids tens of thousands of contending atomic adds to a single address.
Per-channel parameters use elementwise atomics into a fp32 buffer that is
reduced back to the parameter shape.

The Triton path is used only in eager CUDA mode with float16/bfloat16/float32;
everything else (CPU, float64, ``torch.compile`` tracing) falls back to the
pure-PyTorch path in ``activations.crunchrelu_variants``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_IMPORT_OK = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_IMPORT_OK = False

SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

# Fixed backward block size; scalar param gradients use one partial per program.
_BWD_BLOCK_SIZE = 1024


def is_available() -> bool:
    """Return True when PyTorch CUDA and Triton kernels are ready."""
    if not _TRITON_IMPORT_OK or not torch.cuda.is_available():
        return False
    return True


if _TRITON_IMPORT_OK:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_SIZE": 256}, num_warps=4),
            triton.Config({"BLOCK_SIZE": 512}, num_warps=4),
            triton.Config({"BLOCK_SIZE": 1024}, num_warps=8),
            triton.Config({"BLOCK_SIZE": 2048}, num_warps=8),
        ],
        key=["n_elements"],
    )
    @triton.jit
    def _variants_fwd_kernel(
        x_ptr,
        y_ptr,
        a_ptr,
        b_ptr,
        n_elements,
        VARIANT: tl.constexpr,  # 0 = V2, 1 = V3
        a_is_scalar: tl.constexpr,
        b_is_scalar: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements

        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        if a_is_scalar:
            a = tl.load(a_ptr).to(tl.float32)
        else:
            a = tl.load(a_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        if b_is_scalar:
            b = tl.load(b_ptr).to(tl.float32)
        else:
            b = tl.load(b_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

        xc = tl.minimum(tl.maximum(x, -1.0), 1.0)
        if VARIANT == 0:
            # V2: c3=a/4, c2=(1-a)/4, c1=1/2 - a/4, c0=(1+a)/4
            c3 = 0.25 * a
            c2 = 0.25 * (1.0 - a)
            c1 = 0.5 - 0.25 * a
            c0 = 0.25 * (1.0 + a)
            high = x
        else:
            # V3: c3=(1+a)/4, c2=1/2 - a/4, c1=1/4 - a/4, c0=a/4
            c3 = 0.25 * (1.0 + a)
            c2 = 0.5 - 0.25 * a
            c1 = 0.25 - 0.25 * a
            c0 = 0.25 * a
            high = x * x

        mid = ((c3 * xc + c2) * xc + c1) * xc + c0
        low = b * (x + 1.0)
        y = tl.where(x > 1.0, high, tl.where(x < -1.0, low, mid))
        tl.store(y_ptr + offsets, y, mask=mask)

    @triton.jit
    def _variants_bwd_kernel(
        grad_out_ptr,
        x_ptr,
        a_ptr,
        b_ptr,
        dx_ptr,
        da_ptr,
        db_ptr,
        n_elements,
        VARIANT: tl.constexpr,  # 0 = V2, 1 = V3
        a_is_scalar: tl.constexpr,
        b_is_scalar: tl.constexpr,
        compute_dx: tl.constexpr,
        compute_da: tl.constexpr,
        compute_db: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements

        g = tl.load(grad_out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        if a_is_scalar:
            a = tl.load(a_ptr).to(tl.float32)
        else:
            a = tl.load(a_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        if b_is_scalar:
            b = tl.load(b_ptr).to(tl.float32)
        else:
            b = tl.load(b_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

        is_high = x > 1.0
        is_low = x < -1.0
        is_mid = ~(is_high | is_low)
        x2 = x * x

        if compute_dx:
            if VARIANT == 0:
                df_mid = (
                    (0.75 * a) * x2
                    + (0.5 * (1.0 - a)) * x
                    + (0.5 - 0.25 * a)
                )
                df_high = 1.0
            else:
                df_mid = (
                    (0.75 * (1.0 + a)) * x2
                    + (1.0 - 0.5 * a) * x
                    + (0.25 - 0.25 * a)
                )
                df_high = 2.0 * x
            df_dx = tl.where(is_high, df_high, tl.where(is_low, b, df_mid))
            dx = g * df_dx
            tl.store(dx_ptr + offsets, dx, mask=mask)

        if compute_da:
            da_elem = tl.where(
                mask & is_mid,
                g * (x + 1.0) * (x - 1.0) * (x - 1.0) * 0.25,
                0.0,
            )
            if a_is_scalar:
                tl.store(da_ptr + pid, tl.sum(da_elem, axis=0))
            else:
                tl.atomic_add(da_ptr + offsets, da_elem, mask=mask)

        if compute_db:
            db_elem = tl.where(mask & is_low, g * (x + 1.0), 0.0)
            if b_is_scalar:
                tl.store(db_ptr + pid, tl.sum(db_elem, axis=0))
            else:
                tl.atomic_add(db_ptr + offsets, db_elem, mask=mask)


def _validate_cuda_inputs(x: "torch.Tensor", a: "torch.Tensor", b: "torch.Tensor") -> None:
    if not is_available():
        raise RuntimeError("Triton CUDA backend is not available on this machine.")
    if not (x.is_cuda and a.is_cuda and b.is_cuda):
        raise ValueError("x, a, and b must all reside on CUDA.")
    if x.dtype not in SUPPORTED_DTYPES:
        raise TypeError(f"Unsupported dtype {x.dtype}; expected one of {SUPPORTED_DTYPES}.")


def _prepare_param(param: "torch.Tensor", target_shape: "torch.Size", dtype: "torch.dtype"):
    if param.numel() == 1:
        return param.reshape(1).to(dtype=dtype).contiguous(), True
    if param.shape != target_shape:
        param = param.broadcast_to(target_shape)
    return param.to(dtype=dtype).contiguous(), False


def _reduce_param_grad(buf: "torch.Tensor", param: "torch.Tensor") -> "torch.Tensor":
    """Reduce a broadcast-shape fp32 gradient buffer back to ``param.shape``."""
    if param.numel() == 1:
        return buf.sum().reshape(param.shape).to(param.dtype)
    if buf.shape == param.shape:
        return buf.to(param.dtype)
    return buf.reshape(-1, param.numel()).sum(dim=0).reshape(param.shape).to(param.dtype)


def variants_cuda_forward(
    x: "torch.Tensor",
    a: "torch.Tensor",
    b: "torch.Tensor",
    variant: int,
) -> "torch.Tensor":
    """Fused Triton CUDA forward pass for CrunchReLU V2 (0) or V3 (1)."""
    _validate_cuda_inputs(x, a, b)
    if variant not in (0, 1):
        raise ValueError(f"Unknown variant {variant}; expected 0 (V2) or 1 (V3).")

    x_c = x.contiguous()
    n_elements = x_c.numel()
    y = torch.empty_like(x_c)
    if n_elements == 0:
        return y.view_as(x)

    a_buf, a_scalar = _prepare_param(a, x_c.shape, x_c.dtype)
    b_buf, b_scalar = _prepare_param(b, x_c.shape, x_c.dtype)

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _variants_fwd_kernel[grid](
        x_c,
        y,
        a_buf,
        b_buf,
        n_elements,
        VARIANT=variant,
        a_is_scalar=a_scalar,
        b_is_scalar=b_scalar,
    )
    return y.view_as(x)


def variants_cuda_backward(
    grad_out: "torch.Tensor",
    x: "torch.Tensor",
    a: "torch.Tensor",
    b: "torch.Tensor",
    variant: int,
    need_dx: bool = True,
    need_da: bool = True,
    need_db: bool = True,
) -> Tuple[Optional["torch.Tensor"], Optional["torch.Tensor"], Optional["torch.Tensor"]]:
    """Fused Triton CUDA backward pass returning (dx, da, db)."""
    _validate_cuda_inputs(x, a, b)
    if variant not in (0, 1):
        raise ValueError(f"Unknown variant {variant}; expected 0 (V2) or 1 (V3).")

    x_c = x.contiguous()
    g_c = grad_out.contiguous().to(x_c.dtype)
    n_elements = x_c.numel()

    a_buf, a_scalar = _prepare_param(a, x_c.shape, x_c.dtype)
    b_buf, b_scalar = _prepare_param(b, x_c.shape, x_c.dtype)

    if n_elements == 0:
        dx_out = torch.empty_like(x_c) if need_dx else None
        da_out = torch.zeros_like(a) if need_da else None
        db_out = torch.zeros_like(b) if need_db else None
        return (
            dx_out.view_as(x) if dx_out is not None else None,
            da_out,
            db_out,
        )

    dx = torch.empty_like(x_c) if need_dx else None
    grid_size = triton.cdiv(n_elements, _BWD_BLOCK_SIZE)

    da_buf = None
    if need_da:
        da_buf = torch.zeros(
            grid_size if a_scalar else x_c.shape,
            device=x_c.device,
            dtype=torch.float32,
        )
    db_buf = None
    if need_db:
        db_buf = torch.zeros(
            grid_size if b_scalar else x_c.shape,
            device=x_c.device,
            dtype=torch.float32,
        )

    _variants_bwd_kernel[(grid_size,)](
        g_c,
        x_c,
        a_buf,
        b_buf,
        dx if dx is not None else x_c,
        da_buf if da_buf is not None else a_buf,
        db_buf if db_buf is not None else b_buf,
        n_elements,
        VARIANT=variant,
        a_is_scalar=a_scalar,
        b_is_scalar=b_scalar,
        compute_dx=need_dx,
        compute_da=need_da,
        compute_db=need_db,
        BLOCK_SIZE=_BWD_BLOCK_SIZE,
    )

    dx_out = dx.view_as(x) if need_dx and dx is not None else None
    if need_da and da_buf is not None:
        da_out = (
            da_buf.sum().reshape(a.shape).to(a.dtype)
            if a_scalar
            else _reduce_param_grad(da_buf, a)
        )
    else:
        da_out = None
    if need_db and db_buf is not None:
        db_out = (
            db_buf.sum().reshape(b.shape).to(b.dtype)
            if b_scalar
            else _reduce_param_grad(db_buf, b)
        )
    else:
        db_out = None
    return dx_out, da_out, db_out


class _CrunchReLUVariantCudaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: "torch.Tensor", a: "torch.Tensor", b: "torch.Tensor", variant: int):
        ctx.save_for_backward(x, a, b)
        ctx.variant = int(variant)
        return variants_cuda_forward(x, a, b, ctx.variant)

    @staticmethod
    def backward(ctx, grad_out: "torch.Tensor"):
        x, a, b = ctx.saved_tensors
        dx, da, db = variants_cuda_backward(
            grad_out,
            x,
            a,
            b,
            ctx.variant,
            need_dx=ctx.needs_input_grad[0],
            need_da=ctx.needs_input_grad[1],
            need_db=ctx.needs_input_grad[2],
        )
        return dx, da, db, None


def crunchrelu_v2_cuda_autograd(x, a, b):
    """Autograd wrapper around the fused Triton CUDA V2 kernels."""
    return _CrunchReLUVariantCudaFn.apply(x, a, b, 0)


def crunchrelu_v3_cuda_autograd(x, a, b):
    """Autograd wrapper around the fused Triton CUDA V3 kernels."""
    return _CrunchReLUVariantCudaFn.apply(x, a, b, 1)
