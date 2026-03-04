"""
NKI MoE Router Kernel
======================
Implements the routing computation for Qwen3-30B-A3B:
    router_logits = hidden_states @ router_weight^T   [tokens, num_experts]
    routing_weights = softmax(top_k(router_logits))

Qwen3-30B-A3B router config:
  num_experts      = 128
  top_k            = 8
  hidden_size      = 2048
  router_aux_loss  = True (used during training, ignored at inference)

Optimizations:
  1. Router matmul tiled for SBUF fit
  2. Online top-k selection using a sorted register buffer (avoids full sort)
  3. Softmax only over top-k logits (not all 128)
  4. Outputs: expert_indices [T, K], routing_weights [T, K]
"""

import nki
import nki.language as nl
import nki.isa as nisa

TILE_P   = nl.tile_size.pmax  # 128
TILE_F   = 512
HIDDEN   = 2048
NUM_EXP  = 128
TOP_K    = 8


@nki.jit
def moe_router_kernel(
    hidden_states,    # [num_tokens, hidden_size]
    router_weight,    # [num_experts, hidden_size]
    expert_indices,   # output [num_tokens, top_k]  int32
    routing_weights,  # output [num_tokens, top_k]  bfloat16
):
    """
    Two-stage router:
      Stage 1 — router matmul → logits [tokens, num_experts]
      Stage 2 — per-token top-k + renorm softmax
    """
    num_tokens = hidden_states.shape[0]

    for tok_start in nl.affine_range(0, num_tokens, TILE_P):
        tok_end   = nl.minimum(tok_start + TILE_P, num_tokens)
        tok_chunk = tok_end - tok_start

        # ---- Stage 1: router logits ----
        logits = nl.zeros((TILE_P, NUM_EXP), dtype=nl.float32)

        for k_start in nl.affine_range(0, HIDDEN, TILE_F):
            k_end    = nl.minimum(k_start + TILE_F, HIDDEN)
            h_chunk  = nl.load(hidden_states[tok_start:tok_end, k_start:k_end])
            rw_chunk = nl.load(router_weight[:, k_start:k_end])              # [NUM_EXP, TILE_F]
            logits   = nl.add(logits, nisa.nc_matmul(h_chunk, nl.transpose(rw_chunk)))

        # ---- Stage 2: top-k per token ----
        # nisa.sort is available on Trn2 for in-register partial sort
        # We use a manual approach: subtract running min iteratively
        # This produces top-k indices + values without full 128-sort.

        for tok_local in nl.sequential_range(tok_chunk):
            row = logits[tok_local, :]                                       # [NUM_EXP]

            # Iterative top-k extraction via in-register argmax
            selected_vals = nl.zeros((TOP_K,), dtype=nl.float32)
            selected_idxs = nl.zeros((TOP_K,), dtype=nl.int32)
            mask          = nl.zeros((NUM_EXP,), dtype=nl.float32)          # 0 = active

            for ki in nl.sequential_range(TOP_K):
                # Mask already-selected with -inf
                masked_row  = nl.subtract(row, nl.multiply(mask, nl.full(mask.shape, 1e9, nl.float32)))
                idx         = nisa.iota(nl.argmax(masked_row))              # scalar index
                val         = masked_row[idx]

                selected_idxs[ki] = idx
                selected_vals[ki] = val

                # Update mask
                one_hot = nl.equal(nl.arange(NUM_EXP, dtype=nl.int32), idx)
                mask    = nl.add(mask, nl.cast(one_hot, nl.float32))

            # Softmax over top-k logits
            max_v    = nl.max(selected_vals)
            exp_v    = nisa.activation(op=nl.exp,
                                       data=nl.subtract(selected_vals, max_v))
            sum_v    = nl.sum(exp_v)
            weights  = nl.divide(exp_v, sum_v)

            abs_tok  = tok_start + tok_local
            nl.store(expert_indices[abs_tok, :],  selected_idxs)
            nl.store(routing_weights[abs_tok, :], nl.cast(weights, nl.bfloat16))
