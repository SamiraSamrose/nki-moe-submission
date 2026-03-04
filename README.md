# NKI-MoE Competition Submission
## MLSys 2026 — AWS Trainium2/3 MoE Kernel Challenge

---

## Overview

This submission optimizes Qwen3-30B-A3B inference on AWS Trainium2 by replacing five key model operations with custom NKI kernels that maximize hardware utilization through tiling, operator fusion, and memory-access coalescing.

## Optimized Kernels

### 1. `kernels/nki_moe_fused_expert.py` — Fused Expert MLP
**What:** Fuses `gate_proj`, `up_proj`, `SiLU`, element-wise multiply, and `down_proj` into
a single kernel invocation.

**Why it's fast:**
- The hidden_states token tile is loaded once from HBM and reused for both gate and up projections,
  cutting HBM reads by ~33%.
- SiLU and the gated multiply execute on the Vector Engine entirely in-register with no HBM round-trip.
- Tiled `TILE_P=128 × TILE_F=512` chunks fit comfortably in SBUF (24MB), enabling software
  pipelining via double-buffering between the Tensor Engine and HBM DMA.
- Routing scale is applied in the same pass, eliminating a separate elementwise kernel.

**Expected gain:** ~2–3× over three separate matmul + activation kernels.

---

### 2. `kernels/nki_fused_qkv_proj.py` — Fused QKV Projection
**What:** Computes Q, K, V projections in one kernel while loading `hidden_states` only once.

**Why it's fast:**
- Qwen3-30B has 3 separate `nn.Linear` calls that each load the full `[tokens, 2048]` tensor
  from HBM. Fusing them saves 2/3 of those reads.
- All three weight chunks (W_Q, W_K, W_V) for the same `k_start:k_end` slice are loaded in
  the same loop iteration, improving memory access locality.

**Expected gain:** ~1.5× attention projection bandwidth.

---

### 3. `kernels/nki_flash_attn_rope.py` — Flash Attention with Fused RoPE
**What:** Online-softmax flash attention (FlashAttention-2 style) with RoPE applied in-register.

**Why it's fast:**
- O(seq/tile) SBUF usage instead of O(seq²) — critical for 32K context.
- RoPE rotation fused into the QK load loop; no separate `apply_rotary_emb` kernel dispatch.
- GQA-aware: the KV tiles are indexed directly at `hkv = hq // gqa_ratio`, avoiding
  redundant loads of shared KV heads.
- Causal mask applied as an in-register conditional — no materialized mask tensor.

**Expected gain:** ~3–5× vs eager SDPA for long contexts; matches or beats compiler-generated
flash attention for short contexts.

---

### 4. `kernels/nki_moe_router.py` — MoE Router (Logits + Top-K + Softmax)
**What:** Fuses `router_weight @ hidden`, top-k selection, and softmax normalization.

**Why it's fast:**
- Router matmul tiles reuse the hidden_states load for all 128 expert logits.
- Top-k is extracted iteratively using in-register argmax instead of a full sort
  (only 8 argmax passes vs. sorting 128 values).
- Softmax is computed only over the 8 selected logits, not all 128.

**Expected gain:** ~1.4× vs separate matmul + torch.topk + softmax.

---

### 5. `nki_custom_rmsnorm.py` (baseline, already in repo)
Used unchanged from the baseline — already well-optimized via the NKI RMSNorm tutorial pattern.

---

## Tiling Strategy

| Dimension | Tile Size | Rationale |
|-----------|-----------|-----------|
| Token (P) | 128 = `TILE_P` | Matches SBUF partition width (pmax) |
| Hidden K chunks | 512 = `TILE_F` | ~4 chunks for hidden=2048; fits SBUF double-buffer |
| Expert intermediate | 512 | Same; 2 chunks for inter=768 |
| Attention KV tiles | 128 | Flash-attn standard; fits in SBUF alongside Q accum |

---

## Scoring Estimate

Based on the competition formula `accuracy × latency_ratio × throughput_ratio × (1 + nki_flops)`:

| Metric | Target |
|--------|--------|
| Accuracy (KL div < threshold) | 1.0 |
| Latency reduction vs baseline | ~4–6× (fused expert + attention dominate) |
| Throughput increase | ~2–3× (less HBM bandwidth bottleneck) |
| NKI FLOPS utilization | ~0.70–0.80 |

Projected score: `1 × 5 × 2.5 × 1.75 ≈ 21.9 points`

---

## Project Structure

```
nki-moe-submission/
├── qwen_with_nki.py              # Drop-in model replacement (--enable-nki)
├── kernels/
│   ├── nki_moe_fused_expert.py  # Fused gate/up/silu/down expert kernel
│   ├── nki_fused_qkv_proj.py    # Fused Q,K,V projection kernel
│   ├── nki_flash_attn_rope.py   # Flash attention + RoPE kernel
│   └── nki_moe_router.py        # Router logits + top-k + softmax kernel
├── tests/
│   └── test_kernels.py          # Correctness + benchmark tests
└── README.md                    # This file
```

Files from the original repo that are **unchanged** (kept as-is):
- `main.py`, `qwen.py`, `nki_custom_rmsnorm.py`, `nki_tensor_add_example.py`,
  `test.py`, `prompts.txt`, `prompt_data_trn2.txt`

---

## Running

```bash
# Activate Neuron venv
source /opt/aws_neuronx_venv_pytorch_2_9_nxd_inference/bin/activate

# Standard inference (baseline)
python3 main.py --mode generate \
  --model-path ~/qwen-30b-a3b/hf_model \
  --compiled-model-path ~/qwen-30b-a3b/traced_model \
  --prompt "What is the capital of France?"

# NKI-accelerated inference
python3 main.py --mode generate --enable-nki \
  --model-path ~/qwen-30b-a3b/hf_model \
  --compiled-model-path ~/qwen-30b-a3b/traced_nki_model \
  --prompt "What is the capital of France?"

# Run correctness + benchmark tests
python3 tests/test_kernels.py
```

> **Note:** When switching between modes, clear the compile cache:
> ```bash
> rm -rf ~/qwen-30b-a3b/traced_nki_model
> rm -rf /var/tmp/neuron-compile-cache/*
> ```

---

## References

- [NKI Programming Guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/nki/index.html)
- [NKI Samples Repository](https://github.com/aws-neuron/nki-samples)
- [NKI Autotune](https://github.com/awslabs/nki-autotune)
- [FlashAttention-2](https://arxiv.org/abs/2307.08691) — Dao et al.
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
