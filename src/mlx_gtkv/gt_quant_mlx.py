"""Pure NumPy/SciPy IEEE ``bfloat16`` rounding, MLX ``uint32`` bit-packing, and reverse-Cholesky ``Hinv``."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky, solve_triangular


def round_to_bfloat16_np(x: np.ndarray) -> np.ndarray:
    """Round float32 array to exact IEEE-754 round-to-nearest-even bfloat16 values (returned as float32)."""
    xf = np.ascontiguousarray(x, dtype=np.float32)
    u32 = xf.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def round_to_dtype_np(x: np.ndarray, scale_dtype: str = "bfloat16") -> np.ndarray:
    """Pre-round scales/biases to exact target MLX floating dtype so GPTQ leaves 0.0 packing drift."""
    if scale_dtype == "bfloat16":
        return round_to_bfloat16_np(x)
    if scale_dtype == "float16":
        return np.asarray(x, dtype=np.float16).astype(np.float32)
    return np.asarray(x, dtype=np.float32)


def pack_uint_mlx_np(q_int: np.ndarray, bits: int) -> np.ndarray:
    """Pack integer weights in ``[0, 2**bits - 1]`` into MLX's exact little-endian ``uint32`` layout."""
    orig_shape = q_int.shape
    d_in = orig_shape[-1]
    if d_in % 32 != 0:
        raise ValueError(f"d_in={d_in} must be divisible by 32 for MLX QuantizedLinear packing.")
    q = np.asarray(q_int, dtype=np.uint32).reshape(-1, d_in)
    rows = q.shape[0]
    if bits == 2:
        q16 = q.reshape(rows, d_in // 16, 16)
        shifts = (np.arange(16, dtype=np.uint32) * np.uint32(2))[None, None, :]
        packed = np.bitwise_or.reduce(q16 << shifts, axis=-1)
    elif bits == 4:
        q8 = q.reshape(rows, d_in // 8, 8)
        shifts = (np.arange(8, dtype=np.uint32) * np.uint32(4))[None, None, :]
        packed = np.bitwise_or.reduce(q8 << shifts, axis=-1)
    elif bits == 3:
        q32 = q.reshape(rows, d_in // 32, 32)
        w0 = np.zeros((rows, d_in // 32), dtype=np.uint32)
        w1 = np.zeros((rows, d_in // 32), dtype=np.uint32)
        w2 = np.zeros((rows, d_in // 32), dtype=np.uint32)
        for i in range(10):
            w0 |= q32[:, :, i] << np.uint32(3 * i)
        w0 |= (q32[:, :, 10] & np.uint32(0x3)) << np.uint32(30)
        w1 |= (q32[:, :, 10] >> np.uint32(2)) & np.uint32(0x1)
        for i in range(11, 21):
            w1 |= q32[:, :, i] << np.uint32(3 * i - 32)
        w1 |= (q32[:, :, 21] & np.uint32(0x1)) << np.uint32(31)
        w2 |= (q32[:, :, 21] >> np.uint32(1)) & np.uint32(0x3)
        for i in range(22, 32):
            w2 |= q32[:, :, i] << np.uint32(3 * i - 64)
        packed = np.stack([w0, w1, w2], axis=-1).reshape(rows, (d_in * 3) // 32)
    else:
        raise ValueError(f"Unsupported bits={bits}; expected 2, 3, or 4.")
    return packed.reshape(*orig_shape[:-1], packed.shape[-1])


def unpack_uint_mlx_np(packed: np.ndarray, bits: int, d_in: int) -> np.ndarray:
    """Inverse of ``pack_uint_mlx_np`` for pure-NumPy lossless round-trip verification."""
    orig_prefix = packed.shape[:-1]
    p = np.asarray(packed, dtype=np.uint32).reshape(-1, packed.shape[-1])
    rows = p.shape[0]
    if bits == 2:
        shifts = (np.arange(16, dtype=np.uint32) * np.uint32(2))[None, None, :]
        out = ((p[:, :, None] >> shifts) & np.uint32(0x3)).reshape(rows, d_in)
    elif bits == 4:
        shifts = (np.arange(8, dtype=np.uint32) * np.uint32(4))[None, None, :]
        out = ((p[:, :, None] >> shifts) & np.uint32(0xF)).reshape(rows, d_in)
    elif bits == 3:
        p3 = p.reshape(rows, d_in // 32, 3)
        w0, w1, w2 = p3[:, :, 0], p3[:, :, 1], p3[:, :, 2]
        out32 = np.empty((rows, d_in // 32, 32), dtype=np.uint8)
        for i in range(10):
            out32[:, :, i] = ((w0 >> np.uint32(3 * i)) & np.uint32(0x7)).astype(np.uint8)
        out32[:, :, 10] = (((w0 >> np.uint32(30)) & np.uint32(0x3)) | ((w1 & np.uint32(0x1)) << np.uint32(2))).astype(np.uint8)
        for i in range(11, 21):
            out32[:, :, i] = ((w1 >> np.uint32(3 * i - 32)) & np.uint32(0x7)).astype(np.uint8)
        out32[:, :, 21] = (((w1 >> np.uint32(31)) & np.uint32(0x1)) | ((w2 & np.uint32(0x3)) << np.uint32(1))).astype(np.uint8)
        for i in range(22, 32):
            out32[:, :, i] = ((w2 >> np.uint32(3 * i - 64)) & np.uint32(0x7)).astype(np.uint8)
        out = out32.reshape(rows, d_in)
    else:
        raise ValueError(f"Unsupported bits={bits}")
    return out.astype(np.uint8).reshape(*orig_prefix, d_in)


def compute_hinv_and_perm_np(
    H: np.ndarray,
    *,
    actorder: bool = True,
    percdamp: float = 0.01,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
    """Compute upper-Cholesky inverse factor ``Hinv`` in descending Hessian-diagonal order."""
    d_in = H.shape[0]
    H_f = np.asarray(H, dtype=np.float32).copy()
    diag_h = np.diag(H_f)
    dead = diag_h <= 1e-12
    if np.any(dead):
        H_f[dead, dead] = 1.0
    orig_diag_h = np.diag(H_f).copy()
    damp = max(float(percdamp) * float(np.mean(orig_diag_h)), 1e-8)
    idx = np.arange(d_in)
    H_f[idx, idx] += np.float32(damp)

    perm = np.argsort(-orig_diag_h, kind="stable") if actorder else np.arange(d_in, dtype=np.int64)
    H_p = np.ascontiguousarray(H_f[np.ix_(perm, perm)], dtype=np.float32)
    diag_s = np.maximum(np.diag(H_p), 1e-8)
    Hinv = None
    eye = np.eye(d_in, dtype=np.float32)
    for mult in (0.0, 0.02, 0.10, 0.50):
        try:
            H_try = H_p.copy()
            if mult > 0.0:
                H_try[idx, idx] += np.float32(mult) * diag_s
            L_rev = cholesky(np.ascontiguousarray(H_try[::-1, ::-1]), lower=True, overwrite_a=True, check_finite=False)
            Linv_rev = solve_triangular(L_rev, eye, lower=True, overwrite_b=False, check_finite=False)
            Hinv = np.ascontiguousarray(Linv_rev[::-1, ::-1], dtype=np.float32)
            break
        except np.linalg.LinAlgError:
            continue
    return Hinv, perm, orig_diag_h, dead
