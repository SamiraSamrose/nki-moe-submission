"""
qwen_with_nki.py — Optimized Qwen3-30B-A3B with NKI Kernels
==============================================================
Drop-in replacement for qwen.py. Activated via --enable-nki flag in main.py.

NKI Kernels integrated:
  1. nki_moe_router_kernel          — fused routing logits + top-k + softmax
  2. nki_fused_qkv_proj_kernel      — single-pass Q,K,V projection
  3. flash_attn_rope_kernel         — flash attention with fused RoPE
  4. fused_moe_expert_kernel        — fused gate/up SiLU + down projection per expert
  5. nki_custom_rmsnorm (existing)  — RMSNorm from repo baseline

Architecture (Qwen3-30B-A3B):
  hidden_size               = 2048
  num_hidden_layers         = 48
  num_attention_heads       = 16
  num_key_value_heads       = 8   (GQA)
  head_dim                  = 128
  intermediate_size         = 768  (per expert)
  num_experts               = 128
  num_experts_per_tok       = 8
  rope_theta                = 1_000_000
  max_position_embeddings   = 32768
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List
import math

# NKI kernel imports
from kernels.nki_moe_fused_expert import fused_moe_expert_kernel, moe_token_dispatch_kernel, moe_token_combine_kernel
from kernels.nki_flash_attn_rope   import flash_attn_rope_kernel
from kernels.nki_fused_qkv_proj    import fused_qkv_proj_kernel
from kernels.nki_moe_router        import moe_router_kernel
from nki_custom_rmsnorm            import nki_rmsnorm  # existing baseline kernel


# ---------------------------------------------------------------------------
# Model config — matches Qwen3-30B-A3B HF config
# ---------------------------------------------------------------------------
class Qwen3MoEConfig:
    hidden_size               = 2048
    num_hidden_layers         = 48
    num_attention_heads       = 16
    num_key_value_heads       = 8
    head_dim                  = 128
    intermediate_size         = 768
    num_experts               = 128
    num_experts_per_tok       = 8
    rms_norm_eps              = 1e-6
    rope_theta                = 1_000_000.0
    max_position_embeddings   = 32768
    vocab_size                = 151936
    tie_word_embeddings       = False


# ---------------------------------------------------------------------------
# RoPE cache (precomputed on CPU, transferred once)
# ---------------------------------------------------------------------------
def build_rope_cache(config: Qwen3MoEConfig, device="cpu"):
    dim       = config.head_dim
    max_pos   = config.max_position_embeddings
    theta     = config.rope_theta

    inv_freq  = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t         = torch.arange(max_pos, device=device).float()
    freqs     = torch.outer(t, inv_freq)
    cos_cache = freqs.cos().to(torch.bfloat16)
    sin_cache = freqs.sin().to(torch.bfloat16)
    return cos_cache, sin_cache


# ---------------------------------------------------------------------------
# NKI-accelerated Attention
# ---------------------------------------------------------------------------
class NKIAttention(nn.Module):
    def __init__(self, config: Qwen3MoEConfig):
        super().__init__()
        self.config  = config
        self.Hq      = config.num_attention_heads
        self.Hkv     = config.num_key_value_heads
        self.D       = config.head_dim
        self.hidden  = config.hidden_size

        self.q_proj  = nn.Linear(self.hidden, self.Hq  * self.D, bias=True)
        self.k_proj  = nn.Linear(self.hidden, self.Hkv * self.D, bias=True)
        self.v_proj  = nn.Linear(self.hidden, self.Hkv * self.D, bias=True)
        self.o_proj  = nn.Linear(self.Hq * self.D, self.hidden, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,       # [B, S, H]
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, S, H = hidden_states.shape

        # Fused QKV projection via NKI kernel
        # Reshape hidden for kernel: [B*S, H]
        hs_flat = hidden_states.reshape(B * S, H)

        q_flat  = torch.empty(B * S, self.Hq  * self.D, dtype=torch.bfloat16, device=hs_flat.device)
        k_flat  = torch.empty(B * S, self.Hkv * self.D, dtype=torch.bfloat16, device=hs_flat.device)
        v_flat  = torch.empty(B * S, self.Hkv * self.D, dtype=torch.bfloat16, device=hs_flat.device)

        fused_qkv_proj_kernel(
            hs_flat,
            self.q_proj.weight.T, self.k_proj.weight.T, self.v_proj.weight.T,
            self.q_proj.bias,     self.k_proj.bias,     self.v_proj.bias,
            q_flat, k_flat, v_flat,
        )

        # Reshape to [B, S, H_heads, D]
        q = q_flat.reshape(B, S, self.Hq,  self.D)
        k = k_flat.reshape(B, S, self.Hkv, self.D)
        v = v_flat.reshape(B, S, self.Hkv, self.D)

        # Flash attention + RoPE via NKI kernel
        attn_out = torch.empty_like(q)
        flash_attn_rope_kernel(
            q, k, v,
            cos_cache[:S], sin_cache[:S],
            attn_out,
            B, S, self.Hq, self.Hkv,
            causal=True,
        )

        # Merge heads and output projection
        attn_out = attn_out.reshape(B, S, self.Hq * self.D)
        return self.o_proj(attn_out)


# ---------------------------------------------------------------------------
# NKI-accelerated MoE Layer
# ---------------------------------------------------------------------------
class NKIMoELayer(nn.Module):
    def __init__(self, config: Qwen3MoEConfig):
        super().__init__()
        self.config      = config
        self.num_experts = config.num_experts
        self.top_k       = config.num_experts_per_tok
        self.hidden      = config.hidden_size
        self.inter       = config.intermediate_size

        # Router
        self.gate = nn.Linear(self.hidden, self.num_experts, bias=False)

        # Expert weights stored as parameter lists
        # In production these would be sharded across NeuronCores
        self.expert_gate_proj = nn.ParameterList([
            nn.Parameter(torch.empty(self.hidden, self.inter)) for _ in range(self.num_experts)
        ])
        self.expert_up_proj   = nn.ParameterList([
            nn.Parameter(torch.empty(self.hidden, self.inter)) for _ in range(self.num_experts)
        ])
        self.expert_down_proj = nn.ParameterList([
            nn.Parameter(torch.empty(self.inter, self.hidden)) for _ in range(self.num_experts)
        ])
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            nn.init.normal_(p, std=0.02)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B, S, H  = hidden_states.shape
        T        = B * S
        hs_flat  = hidden_states.reshape(T, H)

        # ---- Router (NKI kernel) ----
        expert_indices  = torch.empty(T, self.top_k, dtype=torch.int32,    device=hs_flat.device)
        routing_weights = torch.empty(T, self.top_k, dtype=torch.bfloat16, device=hs_flat.device)

        moe_router_kernel(
            hs_flat,
            self.gate.weight,   # [num_experts, hidden]
            expert_indices,
            routing_weights,
        )

        # ---- Dispatch tokens to experts ----
        max_tok_per_exp = (T * self.top_k + self.num_experts - 1) // self.num_experts + 8
        disp_tokens  = torch.zeros(self.num_experts, max_tok_per_exp, H,
                                   dtype=torch.bfloat16, device=hs_flat.device)
        disp_weights = torch.zeros(self.num_experts, max_tok_per_exp,
                                   dtype=torch.bfloat16, device=hs_flat.device)
        token_counts = torch.zeros(self.num_experts, dtype=torch.int32, device=hs_flat.device)

        moe_token_dispatch_kernel(
            hs_flat, expert_indices, routing_weights,
            self.num_experts,
            disp_tokens, disp_weights, token_counts,
        )

        # ---- Per-expert fused computation ----
        expert_outs = torch.zeros_like(disp_tokens)

        for exp_id in range(self.num_experts):
            n = int(token_counts[exp_id].item())
            if n == 0:
                continue

            expert_outs_exp = torch.zeros(n, H, dtype=torch.bfloat16, device=hs_flat.device)

            fused_moe_expert_kernel(
                disp_tokens[exp_id, :n, :],
                self.expert_gate_proj[exp_id],
                self.expert_up_proj[exp_id],
                self.expert_down_proj[exp_id],
                expert_outs_exp,
                routing_scale=disp_weights[exp_id, :n].mean(),  # per-token in combine step
            )
            expert_outs[exp_id, :n, :] = expert_outs_exp

        # ---- Combine outputs ----
        output_flat = torch.zeros(T, H, dtype=torch.bfloat16, device=hs_flat.device)

        moe_token_combine_kernel(
            expert_outs, disp_weights, token_counts,
            expert_indices,
            output_flat,
            T, self.top_k,
        )

        return output_flat.reshape(B, S, H)


# ---------------------------------------------------------------------------
# Decoder Layer
# ---------------------------------------------------------------------------
class NKIDecoderLayer(nn.Module):
    def __init__(self, config: Qwen3MoEConfig, layer_idx: int):
        super().__init__()
        self.self_attn      = NKIAttention(config)
        self.moe_layer      = NKIMoELayer(config)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attn_norm  = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def _nki_rmsnorm(self, x: torch.Tensor, norm: nn.RMSNorm) -> torch.Tensor:
        """Use NKI RMSNorm kernel from baseline repo."""
        return nki_rmsnorm(x, norm.weight, norm.eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Pre-norm → attention → residual
        residual     = hidden_states
        hidden_states = self._nki_rmsnorm(hidden_states, self.input_layernorm)
        attn_out     = self.self_attn(hidden_states, cos_cache, sin_cache, attention_mask)
        hidden_states = residual + attn_out

        # Post-attn-norm → MoE → residual
        residual      = hidden_states
        hidden_states = self._nki_rmsnorm(hidden_states, self.post_attn_norm)
        moe_out       = self.moe_layer(hidden_states)
        hidden_states = residual + moe_out

        return hidden_states


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------
class NKIQwen3MoEModel(nn.Module):
    def __init__(self, config: Qwen3MoEConfig):
        super().__init__()
        self.config       = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers       = nn.ModuleList([
            NKIDecoderLayer(config, i) for i in range(config.num_hidden_layers)
        ])
        self.norm         = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head      = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Precompute RoPE cache
        cos_cache, sin_cache = build_rope_cache(config)
        self.register_buffer("cos_cache", cos_cache)
        self.register_buffer("sin_cache", sin_cache)

    def forward(
        self,
        input_ids: torch.Tensor,              # [B, S]
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)

        for layer in self.layers:
            hidden_states = layer(hidden_states, self.cos_cache, self.sin_cache, attention_mask)

        hidden_states = self.norm(hidden_states)
        logits        = self.lm_head(hidden_states)
        return logits

    @classmethod
    def from_pretrained(cls, model_path: str):
        """Load from HuggingFace checkpoint (weights only, architecture from here)."""
        import json, os
        from safetensors.torch import load_file

        config   = Qwen3MoEConfig()
        model    = cls(config)

        # Load weights from safetensors shards
        index_file = os.path.join(model_path, "model.safetensors.index.json")
        with open(index_file) as f:
            weight_map = json.load(f)["weight_map"]

        loaded_shards = {}
        state_dict    = {}
        for param_name, shard_file in weight_map.items():
            if shard_file not in loaded_shards:
                loaded_shards[shard_file] = load_file(os.path.join(model_path, shard_file))
            state_dict[param_name] = loaded_shards[shard_file][param_name]

        model.load_state_dict(state_dict, strict=False)
        return model
