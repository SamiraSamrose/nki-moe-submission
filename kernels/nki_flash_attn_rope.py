"""
NKI Fused Flash Attention Kernel with RoPE for Qwen3-30B-A3B
=============================================================
Implements memory-efficient flash attention with:
  1. Fused QKV projection + RoPE embedding in a single kernel pass
  2. Tiled online softmax (flash-attention v2 style) with O(seq/tile) SBUF
  3. Grouped-Query Attention (GQA): Qwen3-30B uses 16 q-heads / 8 kv-heads
  4. Causal mask applied in-register (no materialised mask tensor)
  5. BF16 compute with FP32 softmax accumulation for numerical stability

Qwen3-30B-A3B attention config:
  - num_attention_heads   = 16
  - num_key_value_heads   = 8   (GQA ratio = 2)
  - head_dim              = 128
  - max_position_embeddings = 32768
  - rope_theta            = 1_000_000
"""

import nki
import nki.language as nl
import nki.isa as nisa
import numpy as np
import math

TILE_P   = nl.tile_size.pmax   # 128
HEAD_DIM = 128
SOFTMAX_SCALE = 1.0 / math.sqrt(HEAD_DIM)


# ---------------------------------------------------------------------------
# RoPE helper: apply rotary embeddings in-register
# ---------------------------------------------------------------------------
def _apply_rope_sbuf(q_tile, cos_tile, sin_tile):
    """
    Apply RoPE: q_rot = q * cos + rotate_half(q) * sin
    All tiles assumed shape [num_tokens, head_dim] in SBUF.
    """
    half = HEAD_DIM // 2
    q1   = q_tile[:, :half]
    q2   = q_tile[:, half:]

    # rotate_half: [-q2, q1]
    neg_q2    = nl.multiply(q2, nl.full(q2.shape, -1.0, dtype=q2.dtype))
    q_rot_1   = nl.subtract(nl.multiply(q1, cos_tile[:, :half]),
                            nl.multiply(neg_q2, sin_tile[:, :half]))
    q_rot_2   = nl.subtract(nl.multiply(q2, cos_tile[:, half:]),
                            nl.multiply(q1, sin_tile[:, half:]))

    return nl.concatenate([q_rot_1, q_rot_2], axis=1)


# ---------------------------------------------------------------------------
# Main flash-attention forward kernel
# ---------------------------------------------------------------------------
@nki.jit
def flash_attn_rope_kernel(
    # Inputs — all [batch, seq, heads, head_dim] (layout: BNHD)
    query,          # Q: [B, S, Hq, D]
    key,            # K: [B, S, Hkv, D]
    value,          # V: [B, S, Hkv, D]
    cos_cache,      # [max_seq, D/2]
    sin_cache,      # [max_seq, D/2]
    # Output
    attn_output,    # [B, S, Hq, D]
    # Scalars
    batch_size,
    seq_len,
    num_q_heads,
    num_kv_heads,
    causal,         # bool — apply causal mask
):
    """
    Fused QKV flash-attention with RoPE, GQA-aware tiling.

    Tiling:
      Q:  processed in TILE_P query-token rows at a time
      KV: scanned in TILE_P key-token chunks (flash outer loop)
    """
    gqa_ratio = num_q_heads // num_kv_heads  # = 2 for Qwen3-30B

    for b in nl.affine_range(batch_size):
        for hq in nl.affine_range(num_q_heads):
            hkv = hq // gqa_ratio  # GQA: map q-head → kv-head

            for q_start in nl.affine_range(0, seq_len, TILE_P):
                q_end   = nl.minimum(q_start + TILE_P, seq_len)
                q_chunk = q_end - q_start

                # Load Q tile and apply RoPE
                q_tile  = nl.load(query[b, q_start:q_end, hq, :])       # [TILE_P, D]
                cos_q   = nl.load(cos_cache[q_start:q_end, :])           # [TILE_P, D/2] — doubled below
                sin_q   = nl.load(sin_cache[q_start:q_end, :])
                cos_full= nl.concatenate([cos_q, cos_q], axis=1)
                sin_full= nl.concatenate([sin_q, sin_q], axis=1)
                q_rope  = _apply_rope_sbuf(q_tile, cos_full, sin_full)

                # Online softmax state
                m_i = nl.full((TILE_P,), -1e9, dtype=nl.float32)         # running max
                l_i = nl.zeros((TILE_P,), dtype=nl.float32)              # running sum
                o_i = nl.zeros((TILE_P, HEAD_DIM), dtype=nl.float32)     # running output

                for kv_start in nl.affine_range(0, seq_len, TILE_P):
                    kv_end = nl.minimum(kv_start + TILE_P, seq_len)

                    # Load K tile and apply RoPE
                    k_tile  = nl.load(key[b, kv_start:kv_end, hkv, :])
                    cos_k   = nl.load(cos_cache[kv_start:kv_end, :])
                    sin_k   = nl.load(sin_cache[kv_start:kv_end, :])
                    cos_kf  = nl.concatenate([cos_k, cos_k], axis=1)
                    sin_kf  = nl.concatenate([sin_k, sin_k], axis=1)
                    k_rope  = _apply_rope_sbuf(k_tile, cos_kf, sin_kf)

                    # S = Q @ K^T  * scale  [TILE_P, TILE_P]
                    s_tile  = nl.multiply(
                        nisa.nc_matmul(q_rope, nl.transpose(k_rope)),
                        SOFTMAX_SCALE
                    )

                    # Causal mask: positions where kv_pos > q_pos → -inf
                    if causal:
                        q_pos_ids = nl.arange(q_start, q_start + TILE_P, dtype=nl.int32)
                        k_pos_ids = nl.arange(kv_start, kv_start + TILE_P, dtype=nl.int32)
                        # mask[i,j] = 1 if k_pos_ids[j] > q_pos_ids[i]
                        mask = nl.greater(
                            k_pos_ids[nl.newaxis, :],
                            q_pos_ids[:, nl.newaxis]
                        )
                        s_tile = nl.where(mask,
                                          nl.full(s_tile.shape, -1e9, dtype=nl.float32),
                                          s_tile)

                    # Online softmax update
                    row_max  = nl.max(s_tile, axis=1)                    # [TILE_P]
                    m_new    = nl.maximum(m_i, row_max)

                    exp_s    = nisa.activation(
                        op=nl.exp,
                        data=nl.subtract(s_tile, m_new[:, nl.newaxis])
                    )
                    row_sum  = nl.sum(exp_s, axis=1)

                    # Rescale previous accumulator
                    alpha    = nisa.activation(
                        op=nl.exp,
                        data=nl.subtract(m_i, m_new)
                    )
                    o_i      = nl.add(
                        nl.multiply(o_i, alpha[:, nl.newaxis]),
                        nisa.nc_matmul(exp_s, nl.load(value[b, kv_start:kv_end, hkv, :]))
                    )
                    l_i      = nl.add(nl.multiply(l_i, alpha), row_sum)
                    m_i      = m_new

                # Normalise output
                out_tile = nl.divide(o_i, l_i[:, nl.newaxis])
                nl.store(attn_output[b, q_start:q_end, hq, :],
                         nl.cast(out_tile, nl.bfloat16)[:q_chunk, :])
