#!/usr/bin/env python3
"""Build the ~17 MiB PCA-64 Fast MTP Draft LM Head sidecar (`nc_pca64.bin`).

Why this exists:
  NemoChonk-Nano's LM head is [262144, 3072] BF16 = 1.61 GB.
  Running 3-step MTP reads that full LM head 3 times per cycle = 4.83 GB!
  Projecting through a rank-64 FP8 PCA shortlist reduces draft LM-head traffic
  by ~70x (4.83 GB -> 0.07 GB) while target verification remains 100% exact.

Uses streaming randomized SVD over `output.weight` from the safetensors shards
in < 2 GiB RAM (pure NumPy, no PyTorch required).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import numpy as np


def bf16_bytes_to_f32(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = arr.astype(np.float32, copy=False).view(np.uint32)
    # Round-to-nearest-even
    rounding_bias = ((u32 >> 16) & 1) + 0x7FFF
    return ((u32 + rounding_bias) >> 16).astype(np.uint16)


def f32_to_fp8_e4m3_rows(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [V, R] float32 matrix per-row to FP8 E4M3 (stored as uint8) + float32 scale."""
    amax = np.max(np.abs(mat), axis=1, keepdims=True)
    scales = np.maximum(amax / 448.0, 1e-12).astype(np.float32)
    scaled = np.clip(mat / scales, -448.0, 448.0).astype(np.float32)

    # Software IEEE/OCP FP8 E4M3FN encoder (1 sign, 4 exp bias=7, 3 mantissa)
    u32 = scaled.view(np.uint32)
    sign = ((u32 >> 31) & 1).astype(np.uint8) << 7
    exp = ((u32 >> 23) & 0xFF).astype(np.int32) - 127 + 7
    mant = (u32 & 0x7FFFFF).astype(np.uint32)

    out = np.zeros(scaled.shape, dtype=np.uint8)
    # Normal range: 1 <= exp <= 15
    norm_mask = (exp >= 1) & (exp <= 15)
    m_round = (mant[norm_mask] + (1 << 19)) >> 20
    e_norm = exp[norm_mask] + (m_round >> 3)
    m_norm = m_round & 7
    # Clamp max finite E4M3FN = 0x7E (exp=15, mant=6 -> 448.0)
    overflow = (e_norm > 15) | ((e_norm == 15) & (m_norm > 6))
    e_norm = np.where(overflow, 15, e_norm)
    m_norm = np.where(overflow, 6, m_norm)
    out[norm_mask] = sign[norm_mask] | (e_norm.astype(np.uint8) << 3) | m_norm.astype(np.uint8)

    # Subnormal range: -2 <= exp <= 0
    sub_mask = (exp <= 0) & (exp >= -2)
    shift = (1 - exp[sub_mask]).astype(np.uint32)
    full_m = (1 << 23) | mant[sub_mask]
    m_sub = (full_m + (1 << (19 + shift))) >> (20 + shift)
    m_sub = np.minimum(m_sub, 7)
    out[sub_mask] = sign[sub_mask] | m_sub.astype(np.uint8)

    return out, scales.squeeze(1)


def find_output_weight(model_dir: str) -> tuple[str, int, int, int, int]:
    for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with open(path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            if "output.weight" in hdr:
                info = hdr["output.weight"]
                v, d = int(info["shape"][0]), int(info["shape"][1])
                off0, off1 = info["data_offsets"]
                return path, 8 + hlen + off0, off1 - off0, v, d
    raise FileNotFoundError(f"output.weight not found in {model_dir}/*.safetensors")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--oversample", type=int, default=16)
    ap.add_argument("--chunk-rows", type=int, default=32768)
    ap.add_argument("--exact-gram", action="store_true",
                    help="Compute exact FP64 vocabulary-centered Gram eigendecomposition W_c^T W_c (strictly optimal subspace!)")
    ap.add_argument("--cov-traces", default="",
                    help="Optional NCHMTP01 (or raw BF16 [N,D]) hidden-state trace for covariance-weighted oblique-U PCA-256")
    ap.add_argument("--cov-lambda", type=float, default=1.0,
                    help="Isotropic shrinkage weight lambda for Sigma_reg = Sigma_hat + lambda * I (default 1.0)")
    ap.add_argument("--cov-iters", type=int, default=8,
                    help="Subspace iteration count for covariance-weighted generalized eigenproblem")
    ap.add_argument("--cov-oversample", type=int, default=44,
                    help="Oversampling width for covariance-weighted subspace iteration")
    args = ap.parse_args()

    shard_path, data_off, _, vocab, dim = find_output_weight(args.model_dir)
    print(f"[pca] Found output.weight [{vocab}, {dim}] in {os.path.basename(shard_path)}")

    r = args.rank
    M_proj = None
    if args.cov_traces:
        print(f"[pca-cov] Loading h_mtp traces from {args.cov_traces} (lambda={args.cov_lambda})...")
        with open(args.cov_traces, "rb") as tf:
            magic = tf.read(8)
            if magic == b"NCHMTP01":
                n_rows, t_dim = struct.unpack("<ii", tf.read(8))
                assert t_dim == dim, f"trace dim {t_dim} != output.weight dim {dim}"
                raw_off = 16
            else:
                tf.seek(0, os.SEEK_END)
                nbytes = tf.tell()
                assert nbytes % (dim * 2) == 0
                n_rows = nbytes // (dim * 2)
                raw_off = 0
            Sg = np.zeros((dim, dim), dtype=np.float64)
            tf.seek(raw_off)
            step = 4096
            for r0 in range(0, n_rows, step):
                nr = min(step, n_rows - r0)
                h_chunk = bf16_bytes_to_f32(tf.read(nr * dim * 2), (nr, dim))
                Sg += (h_chunk.T @ h_chunk).astype(np.float64)
        Sg = 0.5 * (Sg + Sg.T)
        tr_sg = float(np.trace(Sg))
        assert tr_sg > 0.0
        Sg /= (tr_sg / float(dim))
        print(f"[pca-cov] Accumulated Sigma_hat from {n_rows} rows (normalized tr/D = 1.0)")

        print(f"[pca-cov] Computing exact FP64 centered Gram matrix [{dim}, {dim}] (chunk={args.chunk_rows})...")
        col_sum = np.zeros((dim,), dtype=np.float64)
        gram = np.zeros((dim, dim), dtype=np.float64)
        with open(shard_path, "rb") as f:
            for r0 in range(0, vocab, args.chunk_rows):
                nr = min(args.chunk_rows, vocab - r0)
                f.seek(data_off + r0 * dim * 2)
                w_chunk = bf16_bytes_to_f32(f.read(nr * dim * 2), (nr, dim))
                col_sum += w_chunk.sum(axis=0, dtype=np.float64)
                gram += (w_chunk.T @ w_chunk).astype(np.float64)
        mu = col_sum / float(vocab)
        gram_c = gram - float(vocab) * np.outer(mu, mu)
        gram_c = 0.5 * (gram_c + gram_c.T)
        tr_gc = float(np.trace(gram_c))
        gram_c /= tr_gc

        lam = float(args.cov_lambda)
        def apply_s(mat: np.ndarray) -> np.ndarray:
            return Sg @ mat + lam * mat

        k = min(r + args.cov_oversample, dim)
        rng = np.random.default_rng(12345)
        X, _ = np.linalg.qr(rng.standard_normal((dim, k)))
        print(f"[pca-cov] Subspace iteration (k={k}, iters={args.cov_iters})...")
        for it in range(args.cov_iters):
            X, _ = np.linalg.qr(gram_c @ apply_s(X))
        Y = apply_s(X)
        A = Y.T @ gram_c @ Y
        A = 0.5 * (A + A.T)
        B = X.T @ Y
        B = 0.5 * (B + B.T)
        L = np.linalg.cholesky(B)
        Li = np.linalg.inv(L)
        He = Li @ A @ Li.T
        He = 0.5 * (He + He.T)
        eigvals, Q = np.linalg.eigh(He)
        top_idx = np.argsort(eigvals)[::-1][:r]
        tot_e = float(np.trace(gram_c @ (Sg + lam * np.eye(dim))))
        cap_e = float(eigvals[top_idx].sum())
        print(f"[pca-cov] Captured covariance-weighted logit energy: {cap_e / tot_e * 100:.2f}% "
              f"(eig[0]={eigvals[top_idx[0]]:.6f}, eig[{r-1}]={eigvals[top_idx[-1]]:.6f})")
        C = X @ Li.T @ Q[:, top_idx]
        Vo, _ = np.linalg.qr(C)
        Z = apply_s(Vo)
        M_proj = (Z @ np.linalg.inv(Vo.T @ Z)).astype(np.float32)  # [dim, r]
        V_r = Vo.T.astype(np.float32)  # [r, dim]
        V_r_bf16 = f32_to_bf16_u16(V_r)
        mu_f32 = mu.astype(np.float32)
    elif args.exact_gram:
        print(f"[pca] Computing exact FP64 vocabulary-centered Gram matrix [{dim}, {dim}] (chunk={args.chunk_rows})...")
        col_sum = np.zeros((dim,), dtype=np.float64)
        gram = np.zeros((dim, dim), dtype=np.float64)
        with open(shard_path, "rb") as f:
            for r0 in range(0, vocab, args.chunk_rows):
                nr = min(args.chunk_rows, vocab - r0)
                f.seek(data_off + r0 * dim * 2)
                w_chunk = bf16_bytes_to_f32(f.read(nr * dim * 2), (nr, dim))
                col_sum += w_chunk.sum(axis=0, dtype=np.float64)
                # Accumulate W^T W in FP64 (using float32 GEMM into float64 accumulator -> fast & accurate)
                gram += (w_chunk.T @ w_chunk).astype(np.float64)
        mu = col_sum / float(vocab)
        # Centered Gram: (W - 1*mu^T)^T (W - 1*mu^T) = W^T W - V * mu mu^T
        # Notice: subtracting row mean mu cancels identically under softmax (w_i - mu)^T h = w_i^T h - mu^T h!
        gram_c = gram - float(vocab) * np.outer(mu, mu)
        tot_raw = float(np.trace(gram))
        tot_c = float(np.trace(gram_c))
        eigvals, eigvecs = np.linalg.eigh(gram_c)
        top_idx = np.argsort(eigvals)[::-1][:r]
        top_energy = float(eigvals[top_idx].sum())
        print(f"[pca] Exact centered Gram energy: mean_share={(tot_raw - tot_c)/tot_raw*100:.2f}%, "
              f"top-{r} centered_energy={top_energy/tot_c*100:.2f}% (eig[0]={eigvals[top_idx[0]]:.1f}, eig[{r-1}]={eigvals[top_idx[-1]]:.1f})")
        V_r = eigvecs[:, top_idx].T.astype(np.float32)  # [r, dim]
        V_r_bf16 = f32_to_bf16_u16(V_r)
        # Project centered rows (W - 1*mu^T) @ V_r^T so shortlist scores rank exact softmax differences!
        mu_f32 = mu.astype(np.float32)
    else:
        k = r + args.oversample
        rng = np.random.default_rng(12345)
        omega = rng.standard_normal((dim, k), dtype=np.float32)

        def matmul_wtw(mat_dk: np.ndarray) -> np.ndarray:
            accum = np.zeros_like(mat_dk, dtype=np.float64)
            with open(shard_path, "rb") as f:
                for r0 in range(0, vocab, args.chunk_rows):
                    nr = min(args.chunk_rows, vocab - r0)
                    f.seek(data_off + r0 * dim * 2)
                    w_chunk = bf16_bytes_to_f32(f.read(nr * dim * 2), (nr, dim))
                    y = w_chunk @ mat_dk  # [nr, k]
                    accum += w_chunk.T @ y  # [dim, k]
            q, _ = np.linalg.qr(accum.astype(np.float32))
            return q

        print(f"[pca] Running streaming randomized SVD (rank={r}, chunk={args.chunk_rows})...")
        Q = matmul_wtw(omega)
        Q = matmul_wtw(Q)

        gram = np.zeros((k, k), dtype=np.float64)
        with open(shard_path, "rb") as f:
            for r0 in range(0, vocab, args.chunk_rows):
                nr = min(args.chunk_rows, vocab - r0)
                f.seek(data_off + r0 * dim * 2)
                w_chunk = bf16_bytes_to_f32(f.read(nr * dim * 2), (nr, dim))
                wq = w_chunk @ Q
                gram += wq.T @ wq

        eigvals, eigvecs = np.linalg.eigh(gram)
        top_idx = np.argsort(eigvals)[::-1][:r]
        V_r = (Q @ eigvecs[:, top_idx]).T.astype(np.float32)
        V_r_bf16 = f32_to_bf16_u16(V_r)
        mu_f32 = None

    # Project output.weight onto V_r^T -> U_r ([vocab, r]) and quantize per-row to FP8 E4M3!
    U_fp8 = np.empty((vocab, r), dtype=np.uint8)
    U_scale = np.empty((vocab,), dtype=np.float32)
    Vt = M_proj.copy() if M_proj is not None else V_r.T.copy()
    mu_proj = (mu_f32 @ Vt) if mu_f32 is not None else None

    with open(shard_path, "rb") as f:
        for r0 in range(0, vocab, args.chunk_rows):
            nr = min(args.chunk_rows, vocab - r0)
            f.seek(data_off + r0 * dim * 2)
            w_chunk = bf16_bytes_to_f32(f.read(nr * dim * 2), (nr, dim))
            u_chunk = w_chunk @ Vt  # [nr, r]
            if mu_proj is not None:
                u_chunk -= mu_proj[None, :]
            q_chunk, s_chunk = f32_to_fp8_e4m3_rows(u_chunk)
            U_fp8[r0 : r0 + nr] = q_chunk
            U_scale[r0 : r0 + nr] = s_chunk

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(b"NCPCA001")
        f.write(struct.pack("<iii", vocab, dim, r))
        f.write(V_r_bf16.tobytes())
        f.write(U_fp8.tobytes())
        f.write(U_scale.tobytes())

    size_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"[pca] Wrote {args.out} ({size_mb:.2f} MiB) — ready for --pca-sidecar!")


if __name__ == "__main__":
    main()
