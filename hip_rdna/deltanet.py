from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _C  # noqa: F401
from .ops import linear as rdna_linear


def gated_delta_rule_decode(query, key, value, g, beta, state, use_l2norm: bool = True):
    return torch.ops.hip_rdna.gated_delta_rule_decode(query, key, value, g, beta, state, bool(use_l2norm))


def gated_delta_rule_verify(query, key, value, g, beta, state, state_bak, use_l2norm: bool = True):
    return torch.ops.hip_rdna.gated_delta_rule_verify(query, key, value, g, beta, state, state_bak, bool(use_l2norm))

def causal_conv1d_verify(hidden_states, conv_state, conv_bak, weight, use_silu: bool = True):
    return torch.ops.hip_rdna.causal_conv1d_verify(hidden_states, conv_state, conv_bak, weight, bool(use_silu))

def causal_conv1d_update(hidden_states, conv_state, weight, bias=None, activation="silu"):
    return torch.ops.hip_rdna.causal_conv1d_update(hidden_states, conv_state, weight, bias, activation == "silu")


def rmsnorm_gated(x, gate, weight, eps: float = 1e-6, use_sigmoid: bool = False):
    return torch.ops.hip_rdna.rmsnorm_gated(x, gate, weight, float(eps), bool(use_sigmoid))


def grouped_rmsnorm(x, weight, group_size: int, eps: float = 1e-6, weight_offset: float = 0.0):
    return torch.ops.hip_rdna.grouped_rmsnorm(x, weight, int(group_size), float(eps), float(weight_offset))


def hc_mix_mean(up_out: torch.Tensor, normed: torch.Tensor, hc_count: int = 4) -> torch.Tensor:
    return torch.ops.hip_rdna.hc_mix_mean(up_out, normed, int(hc_count))


def hc_inject_add(hyper_in: torch.Tensor, h_out: torch.Tensor, inj_raw: torch.Tensor, hc_count: int = 4) -> torch.Tensor:
    return torch.ops.hip_rdna.hc_inject_add(hyper_in, h_out, inj_raw, int(hc_count))


def patch_qwen4_deltanet(model: nn.Module, enable_piecewise_graph: bool = True, verbose: bool = True) -> nn.Module:
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m

    if not getattr(q4m, "_hip_rdna_conv_patched", False):
        orig_conv_update = q4m.causal_conv1d_update
        def _fast_conv1d_update(hidden_states, conv_state, weight, bias=None, activation=None):
            if (
                hidden_states.is_cuda and hidden_states.shape[-1] == 1
                and hidden_states.dtype in (torch.bfloat16, torch.float16)
                and conv_state.dtype == hidden_states.dtype
                and activation in (None, "silu") and conv_state.shape[-1] <= 8
            ):
                return causal_conv1d_update(hidden_states, conv_state, weight, bias, activation)
            return orig_conv_update(hidden_states, conv_state, weight, bias, activation)
        q4m.causal_conv1d_update = _fast_conv1d_update
        q4m._hip_rdna_conv_patched = True

    if not getattr(q4m, "_hip_rdna_delta_patched", False):
        orig_delta_rule = q4m.torch_recurrent_gated_delta_rule
        def _fast_delta_rule(query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs):
            if (
                query.is_cuda and query.shape[1] == 1 and query.shape[-1] == 128
                and initial_state is not None and query.dtype in (torch.bfloat16, torch.float16)
            ):
                out, st = gated_delta_rule_decode(query, key, value, g, beta, initial_state, use_l2norm=use_qk_l2norm_in_kernel)
                return out, (st if output_final_state else None)
            return orig_delta_rule(query, key, value, g, beta, initial_state=initial_state,
                                   output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kwargs)
        q4m.torch_recurrent_gated_delta_rule = _fast_delta_rule
        q4m._hip_rdna_delta_patched = True

    n_gated, n_grp, n_hc, n_router = 0, 0, 0, 0
    for m in model.modules():
        cls = type(m).__name__
        if cls == "Qwen4MoeTextRMSNormGated" and getattr(m, "activation", "silu") in ("silu", "sigmoid"):
            eps = float(getattr(m, "variance_epsilon", 1e-6))
            use_sig = (getattr(m, "activation", "silu") == "sigmoid")
            if not hasattr(m, "_hip_rdna_orig_fwd"):
                m._hip_rdna_orig_fwd = m.forward
                m.forward = (lambda mod, e, us: lambda x, g: (
                    rmsnorm_gated(x, g, mod.weight, e, us)
                    if (x.is_cuda and x.shape[-1] == 128 and x.dtype in (torch.bfloat16, torch.float16))
                    else mod._hip_rdna_orig_fwd(x, g)
                ))(m, eps, use_sig)
                n_gated += 1

        elif cls == "Qwen4MoeTextRMSNorm":
            gs = getattr(m, "group_size", None)
            eps = float(getattr(m, "eps", 1e-6))
            eff_gs = gs if gs is not None else m.weight.shape[0]
            if eff_gs % 8 == 0 and eff_gs <= 8192 and not hasattr(m, "_hip_rdna_orig_fwd"):
                m._hip_rdna_orig_fwd = m.forward
                m.forward = (lambda mod, gsize, e: lambda x: (
                    grouped_rmsnorm(x, mod.weight, gsize, e, 1.0)
                    if (x.is_cuda and x.dtype in (torch.bfloat16, torch.float16))
                    else mod._hip_rdna_orig_fwd(x)
                ))(m, eff_gs, eps)
                n_grp += 1

        elif cls == "Qwen4MoeTextTopKRouter" and not hasattr(m, "_hip_rdna_orig_fwd"):
            m._hip_rdna_orig_fwd = m.forward
            def _make_router(mod):
                def _rfwd(hidden_states):
                    hs = hidden_states.reshape(-1, mod.hidden_dim)
                    logits = rdna_linear(hs, mod.weight)
                    probs = F.softmax(logits, dtype=torch.float32, dim=-1)
                    top_v, top_i = torch.topk(probs, mod.top_k, dim=-1)
                    if mod.norm_topk_prob:
                        top_v = top_v / top_v.sum(dim=-1, keepdim=True)
                    return logits, top_v.to(logits.dtype), top_i
                return _rfwd
            m.forward = _make_router(m)
            n_router += 1

        elif cls == "Qwen4MoeTextGatedResidual" and getattr(m, "hc_count", 0) == 4 and (m.hidden_size % 8 == 0) and not hasattr(m, "_hip_rdna_orig_fwd"):
            m._hip_rdna_orig_fwd = m.forward
            def _make_hc(mod):
                def _hcfwd(hyper_input: torch.Tensor):
                    if not (hyper_input.is_cuda and hyper_input.dtype in (torch.bfloat16, torch.float16)):
                        return mod._hip_rdna_orig_fwd(hyper_input)
                    normed = mod.hc_norm(hyper_input)
                    down = F.silu(mod.input_mix_weight_down(normed) * 0.25)
                    up_out = mod.input_mix_weight_up(down)
                    mixed = hc_mix_mean(up_out, normed, 4)
                    if mod.block_inject_weight is None:
                        return mixed
                    # 返回原始 inj_raw (通过标记供 DecoderLayer 直接用 hc_inject_add 一步融合!)
                    inj_raw = mod.block_inject_weight(normed)
                    return mixed, hyper_input, inj_raw
                return _hcfwd
            m.forward = _make_hc(m)
            n_hc += 1

    # 4. 升级全部 40 层 DecoderLayer 使用 hc_inject_add，并对 29 层纯静态 linear_attention 层启用分段 HIP Graph!
    n_graphed = 0
    shared_pool = torch.cuda.graph_pool_handle() if enable_piecewise_graph else None

    for layer in model.model.layers:
        if hasattr(layer, "_hip_rdna_layer_patched"):
            continue
        layer._hip_rdna_layer_patched = True

        def _make_layer_fwd(lyr, pool):
            state_box = {"key": None, "graph": None, "static_in": None, "static_out": None}
            is_static_candidate = (pool is not None) and (lyr.layer_type == "linear_attention") and (lyr.ple is None)
            l_idx = lyr.linear_attn.layer_idx if lyr.layer_type == "linear_attention" else lyr.self_attn.layer_idx

            def _core_step(hidden_states, position_embeddings, attention_mask, conv_mask, cache, ple_input_ids, kwargs):
                if lyr.ple is not None:
                    hidden_states = hidden_states + lyr.ple(hidden_states, ple_input_ids, cache, conv_mask=conv_mask, **kwargs)
                h, hyp, inj_raw = lyr.attn_hyper_connection(hidden_states)
                if lyr.layer_type == "linear_attention":
                    h = lyr.linear_attn(h, cache=cache, attention_mask=conv_mask, **kwargs)
                else:
                    h, _ = lyr.self_attn(h, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
                hidden_states = hc_inject_add(hyp, h, inj_raw, 4)

                h, hyp, inj_raw = lyr.mlp_hyper_connection(hidden_states)
                h = lyr.mlp(h)
                hidden_states = hc_inject_add(hyp, h, inj_raw, 4)
                return hidden_states

            def _lfwd(hidden_states, position_embeddings, attention_mask=None, conv_mask=None, cache=None, ple_input_ids=None, **kwargs):
                if "past_key_values" in kwargs and cache is None:
                    cache = kwargs.pop("past_key_values")
                if not (
                    is_static_candidate
                    and hidden_states.is_cuda
                    and hidden_states.shape == (1, 1, 8192)
                    and conv_mask is None
                    and cache is not None
                    and not torch.is_grad_enabled()
                ):
                    return _core_step(hidden_states, position_embeddings, attention_mask, conv_mask, cache, ple_input_ids, kwargs)

                rec_st = cache.get_recurrent_state(l_idx, state_idx=0)
                if rec_st is None or rec_st.dtype != torch.float32 or not rec_st.is_contiguous():
                    # 第 1 个 Decode 步：跑一次 eager 让 rec_st 转成固定地址的 FP32 contiguous
                    return _core_step(hidden_states, position_embeddings, attention_mask, conv_mask, cache, ple_input_ids, kwargs)

                cur_key = (id(cache), rec_st.data_ptr(), hidden_states.dtype)
                if state_box["key"] != cur_key:
                    static_in = hidden_states.clone()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool):
                        static_out = _core_step(static_in, position_embeddings, None, None, cache, None, {})
                    state_box["key"] = cur_key
                    state_box["graph"] = g
                    state_box["static_in"] = static_in
                    state_box["static_out"] = static_out
                    g.replay()
                    return static_out

                state_box["static_in"].copy_(hidden_states)
                state_box["graph"].replay()
                return state_box["static_out"]

            return _lfwd

        layer.forward = _make_layer_fwd(layer, shared_pool)
        if enable_piecewise_graph and layer.layer_type == "linear_attention" and layer.ple is None:
            n_graphed += 1

    if verbose:
        print(
            f"[hip-rdna] Qwen4 Turbo Enabled: {n_gated} GatedNorm + {n_grp} GroupedNorm + "
            f"{n_hc} HyperConn + {n_router} Router + {n_graphed}/40 Piecewise HIP-Graphed Layers!"
        )
    return model
