"""Role class factories and forwards a Liger family spec swaps in, applied to a modeling module or a built model."""

from __future__ import annotations

import functools
import importlib
from collections.abc import Callable
from types import MethodType, ModuleType

import torch
import torch.nn as nn
from fla.modules import FusedRMSNormGated
from liger_kernel.transformers import LigerRMSNorm
from liger_kernel.transformers.functional import liger_rms_norm
from liger_kernel.transformers.rope import liger_rotary_pos_emb
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.ministral3.modeling_ministral3 import (
    eager_attention_forward as ministral3_eager_attention_forward,
)
from transformers.models.mistral4.modeling_mistral4 import eager_attention_forward

from halo.kernels.fused_glu import GluCombine, resolve_fused_glu_mul
from halo.kernels.ministral3_rope import fused_ministral3_qk_rope, warm_ministral3_rope_kernels
from halo.kernels.mistral4_mla import (
    fused_mistral4_mla_kv_prep,
    fused_mistral4_mla_q_prep,
    warm_mistral4_mla_kernels,
)
from halo.model_loading.liger.cross_entropy import build_lce_forward, warm_flce_head
from halo.model_loading.liger.family_specs import LigerFamilySpec
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup

# Marks a class a role swap produced, so a second application (TRL re-applies after the load) is a no-op
# instead of stacking subclasses.
_PATCHED_MARKER = "_halo_liger_patched_role"

# The resolved fused activation-and-multiply, latched per module at construction.
_GLU_MUL_ATTR = "_halo_glu_mul"

# Liger's two spellings of the gated-MLP flag; a non-delegating spec offers the first, a delegating one
# whichever upstream declares. The kernel follows the module's own activation, not the spelling.
GLU_FLAGS = ("swiglu", "geglu")

# The gates `fla`'s fused gated norm implements. Its kernel dispatches on the string with no else
# branch, so a value it does not know applies no gate at all.
_FLA_GATE_ACTIVATIONS = frozenset({"swish", "silu", "sigmoid"})

# Above 16 MiB (B*S > 2048 at H=4096 in bf16), Liger's single-pass in-place llama RMSNorm beats the two-kernel
# native llama path (F.rms_norm + weight * normed) and avoids saving the extra normalized activation.
_NATIVE_LLAMA_RMS_MAX_BYTES = 16 * 1024 * 1024


def _named_class(module: ModuleType, name: str, spec: LigerFamilySpec) -> type:
    """The class ``name`` in ``module``, raising with the family named if it is absent."""
    cls = getattr(module, name, None)
    if not isinstance(cls, type):
        raise AttributeError(
            f"Liger applier for {spec.model_types[0]}: {module.__name__} defines no class {name!r}. "
            f"The family's modeling module changed; update its LigerFamilySpec."
        )
    # Upstream's applier has already run: a class it replaced is a role both claim, and subclassing the replacement
    # would stack the swaps. `_rebrand` keeps the toolkit's swaps on the family's own module.
    if spec.delegates_to_upstream and cls.__module__ != module.__name__:
        raise ValueError(
            f"Liger applier for {spec.model_types[0]}: {module.__name__}.{name} is now "
            f"{cls.__module__}.{cls.__qualname__} — upstream claims the class this spec also names. "
            f"Drop that role; two swaps on one class stack silently."
        )
    return cls


def _rebrand(patched: type, original: type, role: str) -> type:
    """Give the subclass the original's identity, since the EP, PP and module-tree lookups key on
    ``type(module).__name__``."""
    patched.__name__ = original.__name__
    patched.__qualname__ = original.__qualname__
    patched.__module__ = original.__module__
    setattr(patched, _PATCHED_MARKER, role)
    return patched


def _norm_epsilon(module: nn.Module) -> float:
    """The epsilon of an RMSNorm or gated-norm module, whichever spelling its family uses."""
    eps = getattr(module, "variance_epsilon", None)
    if eps is None:
        eps = getattr(module, "eps", None)
    if eps is None:
        raise AttributeError(
            f"{type(module).__name__} exposes neither `variance_epsilon` nor `eps`; a fused norm "
            f"cannot be given an epsilon. Drop it from the family's LigerFamilySpec."
        )
    return eps


def native_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """``x * rsqrt(mean(x²) + eps) * w`` through torch's fused kernel. Gemma mode multiplies the weight inside it in
    fp32; llama mode casts the normalized activations back first and multiplies in the activation dtype, delegating
    large contiguous CUDA tensors to Liger's single-pass llama kernel where HBM bandwidth dominates launch cost."""
    weight = self.weight if getattr(self, "with_scale", True) else None
    shape, eps = (hidden_states.shape[-1],), _norm_epsilon(self)
    if self.native_rms_casting_mode == "llama":
        if (
            weight is not None
            and hidden_states.is_cuda
            and hidden_states.is_contiguous()
            and weight.dtype == hidden_states.dtype
            and hidden_states.numel() * hidden_states.element_size() > _NATIVE_LLAMA_RMS_MAX_BYTES
        ):
            return liger_rms_norm(hidden_states, weight, eps, offset=0.0, casting_mode="llama", in_place=True)
        normed = torch.nn.functional.rms_norm(hidden_states, shape, None, eps)
        return normed if weight is None else weight * normed
    if weight is not None and weight.dtype != hidden_states.dtype:
        return torch.nn.functional.rms_norm(hidden_states.float(), shape, weight.float(), eps).type_as(hidden_states)
    return torch.nn.functional.rms_norm(hidden_states, shape, weight, eps)


def _native_rms_norm_class(original: type, *, casting_mode: str) -> type:
    class _NativeRMSNorm(original):
        native_rms_casting_mode = casting_mode
        forward = native_rms_norm_forward

    return _rebrand(_NativeRMSNorm, original, "rms_norm")


def _configure_liger_rms_norm(module: nn.Module, *, offset: float, casting_mode: str) -> None:
    """Set the attributes ``LigerRMSNorm.forward`` reads. ``in_place`` (the llama mode reuses the incoming gradient
    buffer) is correct only while no norm output adds straight into a residual, as ``AddBackward`` hands both inputs
    one gradient object; every family here is pre-norm."""
    module.variance_epsilon = _norm_epsilon(module)
    module.offset = offset
    module.casting_mode = casting_mode
    module.in_place = casting_mode != "gemma"
    module.row_mode = None


def _liger_rms_norm_class(original: type, *, offset: float, casting_mode: str) -> type:
    class _LigerRMSNorm(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            _configure_liger_rms_norm(self, offset=offset, casting_mode=casting_mode)

        forward = LigerRMSNorm.forward

    return _rebrand(_LigerRMSNorm, original, "rms_norm")


def _rms_norm_class(original: type, spec: LigerFamilySpec) -> type:
    if spec.rms_norm_kernel == "native":
        return _native_rms_norm_class(original, casting_mode=spec.rms_norm_casting_mode)
    return _liger_rms_norm_class(original, offset=spec.rms_norm_offset, casting_mode=spec.rms_norm_casting_mode)


def _bridge_gated_norm(module: nn.Module) -> None:
    """Give a gated-norm module the ``eps`` and ``bias`` spellings ``fla``'s forward reads, or raise."""
    name = type(module).__name__
    eps = _norm_epsilon(module)
    activation = getattr(module, "activation", None)
    if activation not in _FLA_GATE_ACTIVATIONS:
        raise ValueError(
            f"{name} gates with {activation!r}, which fla's kernel does not implement — it would apply "
            f"no gate at all. Drop it from the family's gated_rms_norm spec."
        )
    # fla applies a bias when present; these norms have none, and gaining one would change the function.
    if getattr(module, "bias", None) is not None:
        raise ValueError(f"{name} carries a bias the eager gated norm never applies")
    module.eps = eps
    module.bias = None


def fused_gated_rms_norm_forward(self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
    """``fla``'s fused gated RMSNorm under the family's parameter names, for a keyword caller."""
    return FusedRMSNormGated.forward(self, hidden_states, gate)


def _fused_gated_rms_norm_class(original: type) -> type:
    """``original`` with ``fla``'s fused gated forward, which keeps the weight multiply in fp32 where the eager modules
    round first: a deliberate deviation from the bit-for-bit rule, on the more accurate side."""

    class _FusedGatedRMSNorm(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            _bridge_gated_norm(self)

        forward = fused_gated_rms_norm_forward

    return _rebrand(_FusedGatedRMSNorm, original, "gated_rms_norm")


def _glu_flag_on(flags: dict) -> bool:
    return any(flags.get(name) for name in GLU_FLAGS)


def _fused_glu_forward(self, x: torch.Tensor) -> torch.Tensor:
    """`down(act(gate(x)) * up(x))` with the activation and multiply in one kernel."""
    return self.down_proj(getattr(self, _GLU_MUL_ATTR)(self.gate_proj(x), self.up_proj(x)))


def _fused_glu_mlp_class(original: type) -> type:
    """``original`` with the toolkit's fused GLU kernel, chosen by probing the instance's ``act_fn``; an activation the
    kernels do not compute falls back to the family's own forward."""

    class _FusedGluMLP(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            setattr(self, _GLU_MUL_ATTR, resolve_fused_glu_mul(getattr(self, "act_fn", None)))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if getattr(self, _GLU_MUL_ATTR) is None:
                return original.forward(self, x)
            return _fused_glu_forward(self, x)

    return _rebrand(_FusedGluMLP, original, "glu_mlp")


def _can_use_fused_mistral4_mla(
    module: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
    position_ids: torch.Tensor | None,
    cache,
    kwargs: dict,
) -> tuple[float, int] | None:
    """``(llama_4_scaling_beta, original_max_position_embeddings)`` when ``module``'s call satisfies every
    precondition of the fused Triton MLA prep kernels, else ``None`` to delegate to upstream ``forward``."""
    if not hidden_states.is_cuda or cache is not None or kwargs.get("past_key_values") is not None:
        return None
    if position_ids is None or position_ids.ndim != 2 or not position_ids.is_cuda or position_embeddings is None:
        return None
    cos, sin = position_embeddings
    if (
        cos.ndim != 3
        or sin.ndim != 3
        or not cos.is_cuda
        or not sin.is_cuda
        or cos.dtype != hidden_states.dtype
        or sin.dtype != hidden_states.dtype
    ):
        return None
    if torch.is_autocast_enabled("cuda") and hidden_states.dtype != torch.get_autocast_dtype("cuda"):
        return None
    if (
        module.qk_rope_head_dim <= 0
        or module.qk_rope_head_dim % 2 != 0
        or module.qk_nope_head_dim <= 0
        or module.v_head_dim <= 0
        or cos.shape[-1] != module.qk_rope_head_dim
        or sin.shape[-1] != module.qk_rope_head_dim
    ):
        return None
    rope_params = getattr(module.config, "rope_parameters", None)
    if not isinstance(rope_params, dict):
        return None
    beta = rope_params.get("llama_4_scaling_beta")
    orig_max_pe = rope_params.get("original_max_position_embeddings")
    if beta is None or orig_max_pe is None:
        return None
    return float(beta), int(orig_max_pe)


def _mistral4_mla_attention_forward(
    self,
    original_forward: Callable,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
    cache=None,
    **kwargs,
):
    """``Mistral4Attention.forward`` with fused Triton Q/K/V RoPE, llama-4 query scale and KV split/broadcast into
    ``[B, S, H, D]`` flash layout (zero-copy through ``transpose(1, 2)`` into FlashAttention); falls back cleanly on
    CPU, KV-cache updates or non-standard shapes."""
    scale_params = _can_use_fused_mistral4_mla(self, hidden_states, position_embeddings, position_ids, cache, kwargs)
    if scale_params is None:
        if "past_key_values" in kwargs and cache is None:
            return original_forward(self, hidden_states, position_embeddings, attention_mask, position_ids, **kwargs)
        return original_forward(
            self, hidden_states, position_embeddings, attention_mask, position_ids, cache=cache, **kwargs
        )

    beta, orig_max_pe = scale_params
    batch_size, seq_length = hidden_states.shape[:-1]
    if self.q_lora_rank is None:
        q_states = self.q_proj(hidden_states)
    else:
        q_states = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
    q_raw = q_states.view(batch_size, seq_length, -1, self.qk_head_dim)

    compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
    kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
    kv_raw = self.kv_b_proj(self.kv_a_layernorm(kv_pass)).view(
        batch_size, seq_length, -1, self.qk_nope_head_dim + self.v_head_dim
    )

    cos, sin = position_embeddings
    rope_interleave = bool(self.config.rope_interleave)
    query_states = fused_mistral4_mla_q_prep(
        q_raw,
        cos,
        sin,
        position_ids,
        qk_nope_head_dim=self.qk_nope_head_dim,
        qk_rope_head_dim=self.qk_rope_head_dim,
        rope_interleave=rope_interleave,
        llama_4_scaling_beta=beta,
        original_max_position_embeddings=orig_max_pe,
    ).transpose(1, 2)
    key_states, value_states = fused_mistral4_mla_kv_prep(
        kv_raw,
        k_rot,
        cos,
        sin,
        qk_nope_head_dim=self.qk_nope_head_dim,
        qk_rope_head_dim=self.qk_rope_head_dim,
        v_head_dim=self.v_head_dim,
        rope_interleave=rope_interleave,
    )
    key_states = key_states.transpose(1, 2)
    value_states = value_states.transpose(1, 2)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        position_ids=position_ids,
        **kwargs,
    )
    attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def _mistral4_mla_instance_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
    cache=None,
    **kwargs,
):
    return _mistral4_mla_attention_forward(
        self,
        type(self).forward,
        hidden_states,
        position_embeddings,
        attention_mask,
        position_ids,
        cache=cache,
        **kwargs,
    )


def _fused_mistral4_mla_attention_class(original: type) -> type:
    """``original`` with fused Triton MLA Q/K/V prep; ``_rebrand`` preserves ``Mistral4Attention`` so TP/CP registries
    match unchanged."""

    class _FusedMistral4Attention(original):
        def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None,
            position_ids: torch.Tensor,
            cache=None,
            **kwargs,
        ):
            return _mistral4_mla_attention_forward(
                self,
                original.forward,
                hidden_states,
                position_embeddings,
                attention_mask,
                position_ids,
                cache=cache,
                **kwargs,
            )

    return _rebrand(_FusedMistral4Attention, original, "mla_attention")


def _warm_mistral4_mla_modules(model: nn.Module) -> None:
    """Compile the four fused MLA prep kernels once per unique shape/dtype on CUDA modules at model finalization."""
    seen: set[tuple] = set()
    for module in model.modules():
        bound = module.__dict__.get("forward")
        is_patched = getattr(type(module), _PATCHED_MARKER, None) == "mla_attention" or (
            isinstance(bound, functools.partial) and bound.func is _mistral4_mla_instance_forward
        )
        if not is_patched:
            continue
        kv_a = getattr(getattr(module, "kv_a_proj_with_mqa", None), "weight", None)
        kv_b = getattr(getattr(module, "kv_b_proj", None), "weight", None)
        if kv_a is None or kv_b is None or not kv_a.is_cuda:
            continue
        head_kv = module.qk_nope_head_dim + module.v_head_dim
        local_heads = max(1, kv_b.shape[0] // head_kv) if head_kv > 0 else module.num_heads
        rope_interleave = bool(module.config.rope_interleave)
        dtypes = [kv_a.dtype]
        if kv_a.dtype == torch.float32 and torch.cuda.is_bf16_supported():
            dtypes.append(torch.bfloat16)
        for dtype in dtypes:
            key = (
                kv_a.device,
                dtype,
                module.qk_nope_head_dim,
                module.qk_rope_head_dim,
                module.v_head_dim,
                rope_interleave,
            )
            if key in seen:
                continue
            seen.add(key)
            warm_mistral4_mla_kernels(
                n_heads=local_heads,
                qk_nope_head_dim=module.qk_nope_head_dim,
                qk_rope_head_dim=module.qk_rope_head_dim,
                v_head_dim=module.v_head_dim,
                rope_interleave=rope_interleave,
                device=kv_a.device,
                dtype=dtype,
            )


def _mla_flag_on(flags: dict, module: object = None) -> bool:
    if "mla_attention" in flags:
        return bool(flags["mla_attention"])
    return bool(flags.get("rms_norm")) and (module is None or isinstance(module, ModuleType))


def _gqa_rope_flag_on(flags: dict, module: object = None) -> bool:
    if "gqa_rope_attention" in flags:
        return bool(flags["gqa_rope_attention"])
    return bool(flags.get("rms_norm")) and (module is None or isinstance(module, ModuleType))


def _linear_cuda_weight(linear: nn.Module | None) -> torch.Tensor | None:
    if linear is None:
        return None
    base = getattr(linear, "base_layer", linear)
    weight = getattr(base, "weight", None)
    if (
        isinstance(weight, torch.Tensor)
        and weight.is_cuda
        and not weight.is_meta
        and weight.ndim == 2
        and not hasattr(weight, "_local_tensor")
    ):
        return weight
    return None


def _can_use_fused_ministral3_attention(
    module: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
    position_ids: torch.Tensor | None,
    cache,
    kwargs: dict,
) -> tuple[float, int] | None:
    """``(llama_4_scaling_beta, original_max_position_embeddings)`` when ``module``'s call satisfies every
    precondition of the fused Triton GQA RoPE + llama-4 scale kernel, else ``None`` to delegate to upstream
    ``forward``."""
    if not hidden_states.is_cuda or cache is not None or kwargs.get("past_key_values") is not None:
        return None
    if position_ids is None or position_ids.ndim != 2 or not position_ids.is_cuda or position_embeddings is None:
        return None
    cos, sin = position_embeddings
    if (
        cos.ndim != 3
        or sin.ndim != 3
        or not cos.is_cuda
        or not sin.is_cuda
        or cos.dtype != hidden_states.dtype
        or sin.dtype != hidden_states.dtype
    ):
        return None
    if torch.is_autocast_enabled("cuda") and hidden_states.dtype != torch.get_autocast_dtype("cuda"):
        return None
    head_dim = getattr(module, "head_dim", 0)
    if head_dim <= 0 or head_dim % 2 != 0 or cos.shape[-1] != head_dim or sin.shape[-1] != head_dim:
        return None
    rope_params = getattr(module.config, "rope_parameters", None)
    if not isinstance(rope_params, dict):
        return None
    beta = rope_params.get("llama_4_scaling_beta")
    orig_max_pe = rope_params.get("original_max_position_embeddings")
    if beta is None or orig_max_pe is None:
        return None
    return float(beta), int(orig_max_pe)


def _ministral3_attention_forward(
    self,
    original_forward: Callable,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
    cache=None,
    **kwargs,
):
    """``Ministral3Attention.forward`` with fused Triton GQA rotate-half YaRN RoPE and llama-4 query scale directly in
    ``[B, S, H, D]`` flash layout (zero-copy through ``transpose(1, 2)`` into FlashAttention); falls back cleanly on
    CPU, KV-cache updates or non-standard shapes."""
    scale_params = _can_use_fused_ministral3_attention(
        self, hidden_states, position_embeddings, position_ids, cache, kwargs
    )
    if scale_params is None:
        if "past_key_values" in kwargs and cache is None:
            return original_forward(self, hidden_states, position_embeddings, attention_mask, position_ids, **kwargs)
        return original_forward(
            self, hidden_states, position_embeddings, attention_mask, position_ids, cache=cache, **kwargs
        )

    beta, orig_max_pe = scale_params
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    q_raw = self.q_proj(hidden_states).view(hidden_shape)
    k_raw = self.k_proj(hidden_states).view(hidden_shape)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = fused_ministral3_qk_rope(
        q_raw,
        k_raw,
        cos,
        sin,
        position_ids,
        llama_4_scaling_beta=beta,
        original_max_position_embeddings=orig_max_pe,
    )
    query_states = query_states.transpose(1, 2)
    key_states = key_states.transpose(1, 2)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, ministral3_eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=getattr(self.config, "sliding_window", None),
        position_ids=position_ids,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def _ministral3_instance_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
    cache=None,
    **kwargs,
):
    return _ministral3_attention_forward(
        self,
        type(self).forward,
        hidden_states,
        position_embeddings,
        attention_mask,
        position_ids,
        cache=cache,
        **kwargs,
    )


def _fused_ministral3_attention_class(original: type) -> type:
    """``original`` with fused Triton GQA RoPE + llama-4 query scale; ``_rebrand`` preserves ``Ministral3Attention`` so
    TP/CP/PEFT lookups match unchanged."""

    class _FusedMinistral3Attention(original):
        def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None,
            position_ids: torch.Tensor,
            cache=None,
            **kwargs,
        ):
            return _ministral3_attention_forward(
                self,
                original.forward,
                hidden_states,
                position_embeddings,
                attention_mask,
                position_ids,
                cache=cache,
                **kwargs,
            )

    return _rebrand(_FusedMinistral3Attention, original, "gqa_rope_attention")


def _warm_ministral3_attention_modules(model: nn.Module) -> None:
    """Compile the fused Ministral-3 Q/K RoPE kernels once per unique head_dim/dtype at model finalization."""
    seen: set[tuple] = set()
    for module in model.modules():
        bound = module.__dict__.get("forward")
        is_patched = getattr(type(module), _PATCHED_MARKER, None) == "gqa_rope_attention" or (
            isinstance(bound, functools.partial) and bound.func is _ministral3_instance_forward
        )
        if not is_patched:
            continue
        q_w = _linear_cuda_weight(getattr(module, "q_proj", None))
        k_w = _linear_cuda_weight(getattr(module, "k_proj", None))
        head_dim = getattr(module, "head_dim", 0)
        if q_w is None or k_w is None or head_dim <= 0 or head_dim % 2 != 0:
            continue
        n_q_heads = max(1, q_w.shape[0] // head_dim)
        n_k_heads = max(1, k_w.shape[0] // head_dim)
        dtypes = [q_w.dtype]
        if q_w.dtype == torch.float32 and torch.cuda.is_bf16_supported():
            dtypes.append(torch.bfloat16)
        for dtype in dtypes:
            key = (q_w.device, dtype, head_dim)
            if key in seen:
                continue
            seen.add(key)
            warm_ministral3_rope_kernels(
                n_q_heads=n_q_heads,
                n_k_heads=n_k_heads,
                head_dim=head_dim,
                device=q_w.device,
                dtype=dtype,
            )


def _warm_native_llama_rms_norm_modules(model: nn.Module) -> None:
    """Compile Liger's single-pass llama RMSNorm kernel once per unique ``(device, dtype, hidden_size)`` for native
    llama norms that route large contiguous CUDA tensors through it."""
    seen: set[tuple] = set()
    for module in model.modules():
        if getattr(module, "native_rms_casting_mode", None) != "llama":
            continue
        weight = getattr(module, "weight", None)
        if (
            not isinstance(weight, torch.Tensor)
            or not weight.is_cuda
            or weight.is_meta
            or weight.ndim != 1
            or hasattr(weight, "_local_tensor")
        ):
            continue
        eps = _norm_epsilon(module)
        hidden_size = weight.shape[0]
        dtypes = [weight.dtype]
        if weight.dtype == torch.float32 and torch.cuda.is_bf16_supported():
            dtypes.append(torch.bfloat16)
        with (
            torch.inference_mode(False),
            torch.enable_grad(),
            torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
        ):
            for dtype in dtypes:
                key = (weight.device, dtype, hidden_size)
                if key in seen:
                    continue
                seen.add(key)
                w = torch.ones(hidden_size, device=weight.device, dtype=dtype, requires_grad=True)
                x = torch.zeros((4, hidden_size), device=weight.device, dtype=dtype, requires_grad=True)
                out = liger_rms_norm(x, w, eps, offset=0.0, casting_mode="llama", in_place=True)
                torch.autograd.grad(out.sum(), (x, w))


def _warm_fused_glu_modules(model: nn.Module) -> None:
    """Compile ``_FusedGLU`` forward and backward kernels once per unique ``(device, dtype, combine, width)`` at model
    finalization so step 1 takes no cold Triton JIT stall."""
    seen: set[tuple] = set()
    for module in model.modules():
        combine = getattr(module, _GLU_MUL_ATTR, None)
        if not isinstance(combine, GluCombine):
            continue
        gate_w = _linear_cuda_weight(getattr(module, "gate_proj", None))
        if gate_w is None:
            continue
        width = gate_w.shape[0]
        dtypes = [gate_w.dtype]
        if gate_w.dtype == torch.float32 and torch.cuda.is_bf16_supported():
            dtypes.append(torch.bfloat16)
        with (
            torch.inference_mode(False),
            torch.enable_grad(),
            torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
        ):
            for dtype in dtypes:
                key = (gate_w.device, dtype, combine, width)
                if key in seen:
                    continue
                seen.add(key)
                gate = torch.zeros((4, width), device=gate_w.device, dtype=dtype, requires_grad=True)
                up = torch.zeros((4, width), device=gate_w.device, dtype=dtype, requires_grad=True)
                out = combine(gate, up)
                torch.autograd.grad(out.sum(), (gate, up))


def apply_fused_modules(module: ModuleType, spec: LigerFamilySpec, flags: dict) -> list[str]:
    """Swap every role the spec fills and the flags enable; idempotent, returns the roles patched."""
    patched: list[str] = []

    if flags.get("rms_norm") and (spec.rms_norm or spec.gated_rms_norm):
        for name in spec.rms_norm:
            original = _named_class(module, name, spec)
            if getattr(original, _PATCHED_MARKER, None) != "rms_norm":
                setattr(module, name, _rms_norm_class(original, spec))
        if spec.rms_norm and spec.rms_norm_kernel == "native" and spec.rms_norm_casting_mode == "llama":
            register_kernel_warmup(_warm_native_llama_rms_norm_modules)
        for name in spec.gated_rms_norm:
            original = _named_class(module, name, spec)
            if getattr(original, _PATCHED_MARKER, None) != "gated_rms_norm":
                setattr(module, name, _fused_gated_rms_norm_class(original))
        patched.append(f"RMSNorm({', '.join(spec.rms_norm + spec.gated_rms_norm)})")

    if _glu_flag_on(flags) and spec.glu_mlp:
        for name in spec.glu_mlp:
            original = _named_class(module, name, spec)
            if getattr(original, _PATCHED_MARKER, None) != "glu_mlp":
                setattr(module, name, _fused_glu_mlp_class(original))
        register_kernel_warmup(_warm_fused_glu_modules)
        patched.append(f"GLU({', '.join(spec.glu_mlp)})")

    if _mla_flag_on(flags, module) and spec.mla_attention:
        for name in spec.mla_attention:
            original = _named_class(module, name, spec)
            if getattr(original, _PATCHED_MARKER, None) != "mla_attention":
                setattr(module, name, _fused_mistral4_mla_attention_class(original))
        register_kernel_warmup(_warm_mistral4_mla_modules)
        patched.append(f"MLA({', '.join(spec.mla_attention)})")

    if _gqa_rope_flag_on(flags, module) and spec.gqa_rope_attention:
        for name in spec.gqa_rope_attention:
            original = _named_class(module, name, spec)
            if getattr(original, _PATCHED_MARKER, None) != "gqa_rope_attention":
                setattr(module, name, _fused_ministral3_attention_class(original))
        register_kernel_warmup(_warm_ministral3_attention_modules)
        patched.append(f"GQARoPE({', '.join(spec.gqa_rope_attention)})")

    # Only where the spec declares the rotary is Liger's; under delegation the role is upstream's.
    if flags.get("rope") and spec.rope:
        module.apply_rotary_pos_emb = liger_rotary_pos_emb
        patched.append("RoPE")

    if flags.get("fused_linear_cross_entropy") and spec.causal_lm:
        for name in spec.causal_lm:
            cls = _named_class(module, name, spec)
            patch_layer_forward(cls, build_lce_forward(spec.router_aux_loss_in_head, spec.fp32_logits, cls.forward))
        for head in spec.wrapper_heads:
            wrapper_cls = _named_class(importlib.import_module(head.modeling_module), head.class_name, spec)
            patch_layer_forward(
                wrapper_cls,
                build_lce_forward(
                    spec.router_aux_loss_in_head,
                    spec.fp32_logits,
                    wrapper_cls.forward,
                    require_applied_flag=True,
                ),
            )
        register_kernel_warmup(warm_flce_head)
        patched.append(f"FusedLinearCrossEntropy({', '.join(spec.fused_heads)})")

    return patched


def _bind_forward(module: nn.Module, forward: Callable) -> None:
    """Install the module-level ``forward`` on one instance as a partial, which pickles the function by
    reference where a bound method would unpickle to the class's own ``forward``."""
    module.forward = functools.partial(forward, module)


def apply_fused_modules_to_model(model, spec: LigerFamilySpec, flags: dict) -> None:
    """Apply the same roles to a built model, matched by class name. Every module binding survives
    ``torch.save``/``torch.load``; the fused-loss head's does not."""
    if flags.get("rms_norm"):
        for module in model.modules():
            name = type(module).__name__
            if name in spec.rms_norm:
                if spec.rms_norm_kernel == "native":
                    module.native_rms_casting_mode = spec.rms_norm_casting_mode
                    _bind_forward(module, native_rms_norm_forward)
                    if spec.rms_norm_casting_mode == "llama":
                        register_kernel_warmup(_warm_native_llama_rms_norm_modules)
                else:
                    _configure_liger_rms_norm(
                        module, offset=spec.rms_norm_offset, casting_mode=spec.rms_norm_casting_mode
                    )
                    _bind_forward(module, LigerRMSNorm.forward)
            elif name in spec.gated_rms_norm and getattr(type(module), _PATCHED_MARKER, None) != "gated_rms_norm":
                _bridge_gated_norm(module)
                _bind_forward(module, fused_gated_rms_norm_forward)
    if _glu_flag_on(flags):
        for module in model.modules():
            if type(module).__name__ not in spec.glu_mlp:
                continue
            # The class swap already fuses this module unless something (upstream's instance patch)
            # bound a forward over it; re-binding puts the toolkit's patch last.
            if getattr(type(module), _PATCHED_MARKER, None) == "glu_mlp" and "forward" not in module.__dict__:
                continue
            fused_mul = getattr(module, _GLU_MUL_ATTR, None) or resolve_fused_glu_mul(getattr(module, "act_fn", None))
            if fused_mul is not None:
                setattr(module, _GLU_MUL_ATTR, fused_mul)
                _bind_forward(module, _fused_glu_forward)
        if spec.glu_mlp:
            register_kernel_warmup(_warm_fused_glu_modules)
    if _mla_flag_on(flags) and spec.mla_attention:
        for module in model.modules():
            if type(module).__name__ not in spec.mla_attention:
                continue
            if getattr(type(module), _PATCHED_MARKER, None) == "mla_attention" and "forward" not in module.__dict__:
                continue
            _bind_forward(module, _mistral4_mla_instance_forward)
        register_kernel_warmup(_warm_mistral4_mla_modules)
    if _gqa_rope_flag_on(flags) and spec.gqa_rope_attention:
        for module in model.modules():
            if type(module).__name__ not in spec.gqa_rope_attention:
                continue
            if (
                getattr(type(module), _PATCHED_MARKER, None) == "gqa_rope_attention"
                and "forward" not in module.__dict__
            ):
                continue
            _bind_forward(module, _ministral3_instance_forward)
        register_kernel_warmup(_warm_ministral3_attention_modules)
    if flags.get("fused_linear_cross_entropy") and type(model).__name__ in spec.fused_heads:
        # A bound method, not `_bind_forward`: the closure cannot be pickled by reference anyway, and
        # `_liger_fused_head_installed` detects the head by the function's module, which a partial hides.
        model.forward = MethodType(
            build_lce_forward(spec.router_aux_loss_in_head, spec.fp32_logits, type(model).forward), model
        )
        register_kernel_warmup(warm_flce_head)
