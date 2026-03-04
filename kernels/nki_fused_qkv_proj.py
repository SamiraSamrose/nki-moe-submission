"""
NKI Fused QKV Projection Kernel
================================
Fuses the three separate Q, K, V linear projections into one kernel invocation,
eliminating 2 redundant HBM reads of the hidden_states tensor.

Qwen3-30B-A3B dims:
  hidden_size          = 2048
  num_q_heads * head_dim  = 16 * 128 = 2048
  num_kv_heads * head_dim =  8 * 128 = 1024

Concatenated weight W_qkv: [hidden, 2048 + 1024 + 1024] = [2048, 4096]
"""

import nki
import nki.language as nl
import nki.isa as nisa

TILE_P = nl.tile_size.pmax   # 128
TILE_F = 512

HIDDEN   = 2048
Q_DIM    = 2048   # 16 heads * 128
KV_DIM   = 1024   # 8 heads * 128


@nki.jit
def fused_qkv_proj_kernel(
    hidden_states,   # [num_tokens, hidden]
    w_q,             # [hidden, Q_DIM]
    w_k,             # [hidden, KV_DIM]
    w_v,             # [hidden, KV_DIM]
    b_q,             # [Q_DIM]   — optional bias (pass zeros if none)
    b_k,             # [KV_DIM]
    b_v,             # [KV_DIM]
    out_q,           # [num_tokens, Q_DIM]
    out_k,           # [num_tokens, KV_DIM]
    out_v,           # [num_tokens, KV_DIM]
):
    """
    Compute Q, K, V projections in one pass over hidden_states.
    Each hidden_states tile is loaded once and used for all three projections.
    """
    num_tokens = hidden_states.shape[0]

    for tok_start in nl.affine_range(0, num_tokens, TILE_P):
        tok_end   = nl.minimum(tok_start + TILE_P, num_tokens)
        tok_chunk = tok_end - tok_start

        # Accumulation buffers
        q_acc = nl.zeros((TILE_P, Q_DIM),  dtype=nl.bfloat16)
        k_acc = nl.zeros((TILE_P, KV_DIM), dtype=nl.bfloat16)
        v_acc = nl.zeros((TILE_P, KV_DIM), dtype=nl.bfloat16)

        for k_start in nl.affine_range(0, HIDDEN, TILE_F):
            k_end     = nl.minimum(k_start + TILE_F, HIDDEN)
            h_chunk   = nl.load(hidden_states[tok_start:tok_end, k_start:k_end])

            wq_chunk  = nl.load(w_q[k_start:k_end, :])
            wk_chunk  = nl.load(w_k[k_start:k_end, :])
            wv_chunk  = nl.load(w_v[k_start:k_end, :])

            q_acc = nl.add(q_acc, nisa.nc_matmul(h_chunk, wq_chunk))
            k_acc = nl.add(k_acc, nisa.nc_matmul(h_chunk, wk_chunk))
            v_acc = nl.add(v_acc, nisa.nc_matmul(h_chunk, wv_chunk))

        # Add bias
        bq = nl.load(b_q)
        bk = nl.load(b_k)
        bv = nl.load(b_v)

        q_acc = nl.add(q_acc, bq[nl.newaxis, :])
        k_acc = nl.add(k_acc, bk[nl.newaxis, :])
        v_acc = nl.add(v_acc, bv[nl.newaxis, :])

        nl.store(out_q[tok_start:tok_end, :], q_acc[:tok_chunk, :])
        nl.store(out_k[tok_start:tok_end, :], k_acc[:tok_chunk, :])
        nl.store(out_v[tok_start:tok_end, :], v_acc[:tok_chunk, :])
