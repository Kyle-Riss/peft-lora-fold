"""Convert JAX checkpoint to PyTorch with LoRA adapters merged into base weights.

The original ``convert_jax_model_to_pytorch.py`` only reads base weights
(``q_einsum_1/w``, ``kv_einsum_1/w``, ``attn_vec_einsum_1/w``,
``mlp_1/gating_einsum``, ``mlp_1/linear``) and silently drops the trained LoRA
adapters (``lora_a`` / ``lora_b``). The PyTorch model class has no LoRA module,
so the resulting checkpoint is effectively the base ``pi05`` model with newly
trained action heads only — exactly the diagnosis seen for ``pi05_e6_v2_lora``.

This wrapper merges each LoRA pair into its base weight before slicing:

    W_merged = W + scaling * (lora_a @ lora_b)

For ``gemma_300m_lora`` (rank=32, alpha=32, rslora=False):
    scaling = alpha / rank = 1.0

Then the existing slicing logic from ``convert_jax_model_to_pytorch`` is reused.
"""
from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import re
import shutil
import sys
from typing import Literal

from flax.nnx import traversals
import numpy as np
import safetensors
import torch
import tyro

import openpi.models.gemma
import openpi.models.lora
import openpi.models.model
import openpi.models.pi0_config
import openpi.models_pytorch.pi0_pytorch
import openpi.training.config as _config

_THIS_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))
import lora_axes  # noqa: E402
from convert_jax_model_to_pytorch import slice_gemma_state_dict  # noqa: E402
from convert_jax_model_to_pytorch import slice_paligemma_state_dict  # noqa: E402

# rank=32, alpha=32, rslora=False -> scaling = alpha / rank = 1.0
LORA_SCALING = 1.0


def _detect_suffix(flat_params: dict) -> str:
    """Detect whether keys end with '/value' (orbax wrapping) or not."""
    return "/value" if any(k.endswith("/value") for k in flat_params) else ""


# The einsum each adapter's runtime form actually applies. Kept next to the key rather
# than in a comment because it is what decides how the adapter may be folded -- see
# `fold_delta`. Only the layer axis the checkpoint stacks on is left implicit.
#
# `gating_einsum` and `linear` are FeedForward parameters applied with jnp.dot rather
# than einsum. gating holds the two gates on a leading axis and dots each separately;
# writing that axis as `G` states what the storage layout already implies -- the gates
# are independent -- and lets the same machinery cover them.
# 🔴 2026-11-23. 여기 적힌 것은 **액션 expert(`_1`)뿐이었다.** `paligemma_variant=
# "gemma_2b_lora"` 를 처음 켠 팔(`pi05_xarm6_baseline`)은 **프리픽스에도** LoRA 가
# 붙는데, 그 자리가 목록에 없으면 merged 변환기가 건너뛰고 기본 변환기가 `w` 만 복사한다
# -- 즉 **1/N 로 열화되는 게 아니라 어댑터가 통째로 사라진다.** 텐서 수·strict 로드·
# merge 메타가 전부 통과하므로 조용하다. 젯슨이 export 전에 물어봐서 잡혔다(그쪽 §1~2).
# 실측 키(`route_m_pfx_sd_s42/5999`): 프리픽스 LoRA 텐서 10개 = 아래 다섯 자리.
# 식은 expert 와 같다 -- 같은 모듈 코드가 접미사만 다르게 두 번 인스턴스화된 것이다.
ADAPTER_EQNS = {
    # 액션 expert
    "llm/layers/attn/qkv_einsum_1": "BSD,3KDH->3BSKH",
    "llm/layers/attn/q_einsum_1": "BTD,NDH->BTNH",
    "llm/layers/attn/kv_einsum_1": "BSD,2KDH->2BSKH",
    "llm/layers/attn/attn_vec_einsum_1": "BTNH,NHD->BTD",
    "llm/layers/mlp_1/gating_einsum": "BTD,GDF->GBTF",
    "llm/layers/mlp_1/linear": "BTF,FD->BTD",
    # 프리픽스 (PaliGemma LLM, 접미사 없음)
    "llm/layers/attn/qkv_einsum": "BSD,3KDH->3BSKH",
    "llm/layers/attn/q_einsum": "BTD,NDH->BTNH",
    "llm/layers/attn/kv_einsum": "BSD,2KDH->2BSKH",
    "llm/layers/attn/attn_vec_einsum": "BTNH,NHD->BTD",   # 🔴 고아축 N=8. 프리픽스 18층
    "llm/layers/mlp/gating_einsum": "BTD,GDF->GBTF",
    "llm/layers/mlp/linear": "BTF,FD->BTD",
}


def _letters_only(eqn: str) -> str:
    """Rename digit labels, which openpi uses and numpy's einsum rejects.

    ``BSD,2KDH->2BSKH`` stacks k and v on a literal ``2``. jnp accepts that; np does not.
    The label is a name, so renaming it changes nothing about the contraction.
    """
    spare = (c for c in "zyxwvu" if c not in eqn)
    seen: dict[str, str] = {}
    return "".join(seen.setdefault(c, next(spare)) if c.isdigit() else c for c in eqn)


def fold_delta(eqn: str, A: np.ndarray, B: np.ndarray, scaling: float = 1.0,
               axes: tuple[int, int] = (-2, -1)) -> np.ndarray:
    """The weight delta equivalent to running this adapter, derived from its equation.

    ``W + scaling * (A @ B)`` is the rule everyone reaches for, and for most adapters it
    is right. It is right exactly when the second LoRA einsum contracts nothing the first
    one already consumed. When it does -- ``BTL,NLD->BTD`` sums over ``N``, which
    ``BTNH,NHL->BTL`` has already contracted -- that label is summed away rather than
    indexed, so B is shared across it and the per-head product keeps one term of many.

    Both cases are the same formula once the orphan labels are summed out of B first:

        dW = einsum(a_rhs, b_rhs_without_orphans -> rhs, A, B.sum(orphans))

    With no orphans that is the ordinary fold. With ``N`` orphaned it is
    ``NHL,LD->NHD``, the head-summed rule. Nothing here knows the name of any operator;
    the contraction is read off the equation, so an adapter openpi adds later gets the
    right treatment or trips `assert_merge_parity` below.

    A leading layer axis is carried through when present -- checkpoints stack the blocks.
    """
    eqn = _letters_only(eqn)
    eqn_a, eqn_b = lora_axes.make_lora_eqns(eqn, axes)
    _, rhs_a, _ = re.match("(.*),(.*)->(.*)", eqn_a).groups()
    _, rhs_b, _ = re.match("(.*),(.*)->(.*)", eqn_b).groups()
    _, rhs, _ = re.match("(.*),(.*)->(.*)", eqn).groups()
    orphan = lora_axes.orphan_axes(eqn, axes)

    keep = "".join(c for c in rhs_b if c not in orphan)
    if orphan:
        B = B.sum(axis=tuple(len(B.shape) - len(rhs_b) + i for i, c in enumerate(rhs_b) if c in orphan))

    lead = "".join(chr(ord("a") + i) for i in range(A.ndim - len(rhs_a)))
    if lead and B.ndim - len(keep) != len(lead):
        raise ValueError(f"leading axes disagree for {eqn}: A{A.shape} B{B.shape}")
    return scaling * np.einsum(f"{lead}{rhs_a},{lead}{keep}->{lead}{rhs}", A, B)


def assert_merge_parity(flat_params: dict, scaling: float = 1.0, tol: float = 1e-5,
                        expert_has_lora: bool = True) -> None:
    """Refuse to write a bundle whose merged weights do not reproduce the adapters.

    The failure this exists for is silent: a wrongly folded weight has the same key, the
    same shape and the same dtype as a right one, so strict loading passes, the model
    runs, and the only symptom is that the policy commands a fraction of the distance it
    learned. Nothing downstream can tell the two apart -- so the check has to happen
    here, while both forms are still in hand.

    Push the same random activation through the adapter as JAX applies it and through the
    merged weight, per layer, and require they agree. Cheap, and it is the only step that
    would have caught this one.
    """
    suffix = _detect_suffix(flat_params)
    rng = np.random.RandomState(0)
    checked, worst = 0, 0.0
    print("Merge parity (runtime adapter vs merged weight):")
    for name, eqn in ADAPTER_EQNS.items():
        # 🔴 2026-11-23: 여기에 `_adapter_keys` 와 **같은 로직이 복제**돼 있었고, 복제본만
        # `"einsum_1" in name` 인 채로 남아 프리픽스 attn 세 자리(고아축 자리 포함)가
        # parity 검사에서 조용히 빠졌다 -- 접기는 10쌍인데 검사는 7개였다. 한 곳만 쓴다.
        w_key, a_key, b_key = _adapter_keys(name, suffix)
        if not all(k in flat_params for k in (w_key, a_key, b_key)):
            continue

        W = np.asarray(flat_params[w_key], np.float32)
        A = np.asarray(flat_params[a_key], np.float32)
        B = np.asarray(flat_params[b_key], np.float32)
        normed = _letters_only(eqn)
        orphan = lora_axes.orphan_axes(normed)
        eqn_a, eqn_b = lora_axes.make_lora_eqns(normed)
        lhs, rhs, _ = re.match("(.*),(.*)->(.*)", normed).groups()

        # one layer is enough to catch a wrong rule; check a few in case it is not.
        n_layers = W.ndim - len(rhs)
        idx = [0] if n_layers == 0 else [0, W.shape[0] // 2, W.shape[0] - 1]
        for i in idx:
            w, a, b = (W, A, B) if n_layers == 0 else (W[i], A[i], B[i])
            sizes = dict(zip(rhs, w.shape, strict=True))
            sizes.update({c: 2 for c in lhs if c not in sizes})
            x = rng.standard_normal([sizes[c] for c in lhs]).astype(np.float32)

            runtime = scaling * np.einsum(eqn_b, np.einsum(eqn_a, x, a), b)
            merged = np.einsum(normed, x, fold_delta(normed, a, b, scaling))
            rel = float(np.linalg.norm(runtime - merged) / max(np.linalg.norm(runtime), 1e-12))
            worst = max(worst, rel)
            if not np.isfinite(rel) or rel > tol:
                raise RuntimeError(
                    f"CONVERSION ABORTED -- merged weight does not reproduce the adapter.\n"
                    f"  operator   {name}\n"
                    f"  equation   {eqn}\n"
                    f"  orphan     {sorted(orphan) or 'none'}\n"
                    f"  layer      {i}\n"
                    f"  rel error  {rel:.3e}  (tolerance {tol:.0e})\n"
                    f"The fold rule derived from this equation is not equivalent to what "
                    f"JAX runs. Do not ship this bundle: it will load and infer without "
                    f"error while commanding the wrong action."
                )
        checked += 1
        tag = "standard" if not orphan else f"orphan={sorted(orphan)}"
        print(f"  [ok] {name.split('/')[-1]:<20s} {eqn:<18s} {tag:<16s} rel<={worst:.2e}")
    if not checked:
        # ``ADAPTER_EQNS`` lists the action expert's adapters only, so a checkpoint whose
        # expert was fully fine-tuned has nothing here to verify -- and that is not the
        # failure this gate was built for. The failure was a bundle that ships the base
        # model because the adapters were never applied; an expert-full checkpoint carries
        # its training in the base weights themselves, which are copied verbatim.
        #
        # Vision LoRA is still required. Without it nothing in this checkpoint was adapted
        # and the original refusal stands.
        if expert_has_lora:
            raise RuntimeError("No LoRA adapters found -- refusing to write a bundle that "
                               "would silently be the base model.")
        if not any("img" in k and "lora" in k for k in flat_params):
            raise RuntimeError(
                "No adapters of any kind found -- neither action-expert LoRA (the config "
                "says the expert is fully fine-tuned) nor vision LoRA. Nothing in this "
                "checkpoint was adapted, so the bundle would be the base model.")
        print("  no expert adapters to verify -- the expert is fully fine-tuned and its "
              "base weights are copied as trained. Vision LoRA present.")
        return
    print(f"  {checked} adapters verified, worst relative error {worst:.2e}")


def _adapter_keys(name: str, suffix: str) -> tuple[str, str, str]:
    """Base/A/B keys for an adapter. Einsum modules nest them; FeedForward suffixes them.

    🔴 2026-11-23: 조건이 `"einsum_1" in name` 이었다. expert 만 있을 때는 맞았지만
    프리픽스 자리(`attn/attn_vec_einsum`, 접미사 없음)가 전부 FeedForward 분기로 떨어져
    `.../attn_vec_einsum_lora_a` 라는 **존재하지 않는 키**를 찾고 조용히 건너뛴다.
    실측 규약은 모듈 종류로 갈린다 -- attn 쪽 einsum 은 중첩(`/lora_a`), mlp 의
    FeedForward 는 접미(`_lora_a`). 접미사(`_1`)와는 무관하다.
    """
    if "/attn/" in name:
        return f"{name}/w{suffix}", f"{name}/lora_a{suffix}", f"{name}/lora_b{suffix}"
    return f"{name}{suffix}", f"{name}_lora_a{suffix}", f"{name}_lora_b{suffix}"


MERGED_SITES: dict[str, dict] = {}
"""직전 `merge_lora_into_base` 가 실제로 접은 자리. manifest 에 **자리별로** 적기 위한 것.

🔴 2026-11-23 젯슨 요청(§3): `attn_vec_merge` 는 스칼라 한 칸인데 접는 자리가 둘이 됐다.
프리픽스가 틀리게 접혀도 expert 가 맞으면 `head_summed` 가 찍히고 서빙 게이트가 통과한다.
기존 필드는 옛 번들 호환으로 **그대로 두고**, 자리별 필드를 **추가**한다.
"""


def merge_lora_into_base(flat_params: dict, scaling: float = LORA_SCALING) -> dict:
    """Fold every adapter into its base weight by the rule its own equation implies.

    There is no list of operators that need special treatment here, and deliberately so:
    the previous version had one, `attn_vec_einsum` was not on it, and the whole failure
    followed from that. `fold_delta` reads the rule off the equation, so an operator is
    handled correctly because of what it computes rather than because someone remembered
    to name it. `assert_merge_parity` has already refused the conversion if any of those
    derived rules does not reproduce the runtime adapter.
    """
    suffix = _detect_suffix(flat_params)
    print(f"Detected suffix: {suffix!r}")

    MERGED_SITES.clear()
    n_merged = 0
    for name, eqn in ADAPTER_EQNS.items():
        base_key, a_key, b_key = _adapter_keys(name, suffix)
        if base_key not in flat_params:
            continue
        if a_key not in flat_params or b_key not in flat_params:
            print(f"  [skip] no adapter on {name}")
            continue

        base = flat_params[base_key]
        A = np.asarray(flat_params.pop(a_key), np.float32)
        B = np.asarray(flat_params.pop(b_key), np.float32)
        delta = fold_delta(eqn, A, B, scaling)
        if delta.shape != base.shape:
            raise ValueError(f"shape mismatch for {name}: delta {delta.shape} vs base {base.shape}")

        flat_params[base_key] = (base.astype(np.float32) + delta).astype(base.dtype)
        rel = float(np.linalg.norm(delta) / max(np.linalg.norm(base.astype(np.float32)), 1e-12))
        orphan = sorted(lora_axes.orphan_axes(_letters_only(eqn)))
        rule = "standard" if not orphan else f"summed over {orphan}"
        print(f"  [ok] {name.split('/')[-1]:<20s} {rule:<20s} "
              f"base{tuple(base.shape)}  ||delta||/||base||={rel:.4f}")
        MERGED_SITES[("action_expert." if name.endswith("_1") or "_1/" in name
                      else "paligemma.") + name.split("/")[-1]] = {
            "jax_path": name,
            "equation": eqn,
            "layers": int(base.shape[0]),
            "rule": "head_summed" if orphan else "ordinary",
            "orphan_axis": (",".join(f"{c}={base.shape[1]}" for c in orphan) if orphan else None),
            "delta_over_base": round(rel, 6),
        }
        n_merged += 1

    print(f"Merged {n_merged} LoRA pairs.")
    # 🔴 2026-11-23: 여기는 WARNING 만 찍고 통과했다. 그래서 `ADAPTER_EQNS` 에 없는
    # 자리(프리픽스 LoRA 열 개)가 **경고 한 줄과 함께 그대로 버려졌다.** 변환은 rc=0,
    # 텐서 수 동일, strict 로드 통과, merge 메타 통과 -- 배포에서만 조용히 열화된다.
    #
    # 🟢 목록이 아니라 **체크포인트**를 기준으로 삼는다. 접지 못한 LLM 어댑터가 하나라도
    #    남으면 번들을 쓰지 않는다. 새 자리가 생겨도 다음 사람이 여기서 멈춘다.
    #    비전탑(`img`)은 예외다 -- PyTorch 쪽에 `vision_lora_rank` 자리가 있어 런타임에
    #    그대로 남고, 접을 대상이 아니다.
    leftover = sorted(k for k in flat_params if "lora" in k and "img" not in k)
    if leftover:
        raise RuntimeError(
            f"🔴 접지 못한 LLM LoRA 텐서가 {len(leftover)} 개 남았다 -- 번들을 쓰지 않는다.\n"
            f"   PyTorch 쪽에는 프리픽스/expert LoRA 가 머물 자리가 없으므로(`text_config` 에\n"
            f"   해당 필드 없음) 여기서 접히지 않은 어댑터는 **배포에서 통째로 사라진다**.\n"
            f"   ADAPTER_EQNS 에 그 자리의 einsum 식을 추가하거나, 런타임 유지 경로를 쓸 것.\n"
            + "".join(f"     {k}\n" for k in leftover[:12])
            + (f"     ... (총 {len(leftover)})\n" if len(leftover) > 12 else ""))
    return flat_params


def merge_attn_vec_lora(flat_params: dict) -> bool:
    """Fold the output-projection adapter with the rule its contraction actually implies.

    JAX applies this one as two einsums that each sum over the head axis:

        BTNH,NHL->BTL      the heads collapse into one rank-L vector
        BTL,NLD->BTD       and every head's B reads that same vector

    The ordinary fold, W + A@B, pairs each head's A with its own B and drops the terms
    where they differ. That is not a rounding difference: measured per layer it leaves
    5-6% of the attention output wrong, reproducing only 0.016 of the 0.059 the adapter
    actually contributes, and eighteen blocks of that collapses the action chunk.

    But the coupling factors out. Writing L for the rank vector,

        out[d] = sum_n sum_l L[l] * b[n,l,d] = sum_l L[l] * (sum_n b[n,l,d])

    so summing B over the head axis FIRST and only then contracting the rank gives a
    weight that is exact -- 1.9e-15 against the runtime form, at every layer. The adapter
    never needed to stay at runtime; it needed the right rule.

        dW[n,h,d] = sum_l a[n,h,l] * (sum_n' b[n',l,d])
    """
    suffix = _detect_suffix(flat_params)
    w_key = f"llm/layers/attn/attn_vec_einsum_1/w{suffix}"
    a_key = f"llm/layers/attn/attn_vec_einsum_1/lora_a{suffix}"
    b_key = f"llm/layers/attn/attn_vec_einsum_1/lora_b{suffix}"
    if not all(k in flat_params for k in (w_key, a_key, b_key)):
        print("  [attn-vec] no adapter present")
        return False
    W = np.asarray(flat_params[w_key], np.float32)          # (layers, N, H, D)
    A = np.asarray(flat_params.pop(a_key), np.float32)      # (layers, N, H, L)
    B = np.asarray(flat_params.pop(b_key), np.float32)      # (layers, N, L, D)
    dW = np.einsum("lnhr,lrd->lnhd", A, B.sum(axis=1))
    flat_params[w_key] = W + dW
    print(f"  [attn-vec] folded head-coupled adapter over {W.shape[0]} layers; "
          f"|dW|/|W| = {np.abs(dW).mean() / max(np.abs(W).mean(), 1e-12):.4f}")
    return True


_EXPERT_PT_PREFIX = "paligemma_with_expert.gemma_expert.model.layers"


def extract_attn_vec_lora_per_layer(flat_params: dict) -> dict[str, torch.Tensor]:
    """Carry the output-projection adapter across as a runtime adapter, not a merge.

    Every other adapter here folds into its base weight exactly: q_einsum merges to
    1.4e-15. This one does not, and merging it anyway is silent -- the resulting weight
    matches on both sides, because both sides computed the same wrong thing.

    JAX applies it as two einsums that each contract the head axis:

        BTNH,NHL->BTL      the heads collapse into one rank-L vector
        BTL,NLD->BTD       and every head's B reads that same vector

    which couples the heads. Folding gives W + A@B per head and keeps them separate.
    Measured on layer 0 of the E7 action expert: the runtime adapter moves the output by
    0.059 and the folded form reproduces 0.016 of it. The missing 73% is an error in the
    attention output of every block, and eighteen of them compound into a 27.6%
    divergence in the velocity field with the amplitude down to 0.88 -- which then
    collapses further through the ten Euler steps of the flow.

    Stacked as (layers, N, H, L) and (layers, N, L, D); sliced per layer here to match
    the per-layer PyTorch parameters that apply them.
    """
    suffix = _detect_suffix(flat_params)
    out: dict[str, torch.Tensor] = {}
    a_key = f"llm/layers/attn/attn_vec_einsum_1/lora_a{suffix}"
    b_key = f"llm/layers/attn/attn_vec_einsum_1/lora_b{suffix}"
    if a_key not in flat_params or b_key not in flat_params:
        print("  [attn-vec-lora] absent; nothing to carry")
        return out
    A = flat_params.pop(a_key)
    B = flat_params.pop(b_key)
    for i in range(A.shape[0]):
        out[f"{_EXPERT_PT_PREFIX}.{i}.self_attn.o_lora_a"] = torch.from_numpy(np.array(A[i]))
        out[f"{_EXPERT_PT_PREFIX}.{i}.self_attn.o_lora_b"] = torch.from_numpy(np.array(B[i]))
    print(f"  [attn-vec-lora] kept as a runtime adapter: {A.shape[0]} layers, "
          f"a{tuple(A.shape[1:])} b{tuple(B.shape[1:])}")
    return out


# PyTorch state_dict prefix for SigLIP encoder layers (matches PI0Pytorch).
_VISION_PT_PREFIX = "paligemma_with_expert.paligemma.model.vision_tower.vision_model.encoder.layers"


def extract_vision_lora_per_layer(
    flat_params: dict, layer_range: tuple[int, int]
) -> dict[str, torch.Tensor]:
    """Slice the stacked (27, ...) vision LoRA tensors into per-layer PyTorch keys.

    JAX side stores ``img/Transformer/encoderblock/{attn,mlp}_lora_{a,b}`` with
    shape ``(num_layers, ...)`` because :func:`flax.linen.scan` stacks all
    encoder blocks along axis 0. v3 only trains layers in ``layer_range``
    (inclusive, 0-indexed); we copy those layers into per-layer PyTorch params
    and drop the rest. Layers outside ``layer_range`` had mask=0 throughout
    training so their values stayed near init — discarding them is exact.

    The matched JAX keys are popped from ``flat_params`` so they don't trigger
    leftover-lora warnings later.
    """
    suffix = _detect_suffix(flat_params)
    lo, hi = layer_range
    out: dict[str, torch.Tensor] = {}
    n_copied = 0
    for branch in ("attn", "mlp"):
        for ab in ("a", "b"):
            jax_key = f"img/Transformer/encoderblock/{branch}_lora_{ab}{suffix}"
            if jax_key not in flat_params:
                print(f"  [vision-lora skip] missing {jax_key}")
                continue
            stacked = flat_params.pop(jax_key)
            n_layers = stacked.shape[0]
            if not (0 <= lo <= hi < n_layers):
                raise ValueError(
                    f"layer_range {layer_range} out of bounds for {jax_key} (n_layers={n_layers})"
                )
            for layer_idx in range(lo, hi + 1):
                pt_key = f"{_VISION_PT_PREFIX}.{layer_idx}.{branch}_lora_{ab}"
                out[pt_key] = torch.from_numpy(np.array(stacked[layer_idx]))
                n_copied += 1
    print(f"Vision LoRA: copied {n_copied} per-layer tensors (layers {lo}..{hi}).")
    return out


# ── Deployment Contract v1 §1.5.2 ──────────────────────────────────────────────
# Tensors the JAX side trains outside LoRA. The converter used to know nothing about
# them and dropped them without a word, which produced a bundle that claimed to be M2'
# while carrying something close to M0. Required entries are fail-closed below.
#
#   JAX source path                     dest PyTorch key      rule
CCW_CONTRACT = [
    ("camera_role",                     "camera_role",        "asis",      True),
    ("query_grounding/w_q/kernel",      "qg.w_q.weight",      "transpose", True),
    ("query_grounding/w_q/bias",        "qg.w_q.bias",        "asis",      True),
    ("query_grounding/w_z/kernel",      "qg.w_z.weight",      "transpose", True),
    ("query_grounding/w_z/bias",        "qg.w_z.bias",        "asis",      True),
    ("query_grounding/a/kernel",        "qg.a.weight",        "transpose", True),
    ("query_grounding/a/bias",          "qg.a.bias",          "asis",      True),
    ("query_grounding/gamma",           "qg_gamma",           "asis",      True),
    ("query_grounding/ln/scale",        "qg.ln.weight",       "asis",      True),
    ("query_grounding/ln/bias",         "qg.ln.bias",         "asis",      True),
]
# Training-only: `_grounding_loss` is the only reader of these, and it runs solely under
# `train and qg_lambda > 0`; M2' takes the `qg_direct` branch and never touches them.
CCW_TRAINING_ONLY = ("query_grounding/p_q", "query_grounding/p_v")

# Tied weights: safetensors writes the shared storage once, so the second name is absent
# from the file by design and the tie supplies it at load. Verified for this model --
# both names resolve to the same ``data_ptr`` after loading, and the values match.
TIED_PARAMETERS = [
    ("paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight",
     "paligemma_with_expert.paligemma.lm_head.weight"),
]

# Parameters the model creates but the checkpoint has never contained, and which are
# shipped anyway so the deployed tensor set stays identical to the bundle the Jetson
# side has already validated. Each entry must say why a randomly initialised tensor is
# harmless here -- "it is unused" has to be checked, not assumed. This list is not a
# place to put a key in order to make a conversion pass.
UNSOURCED_BY_DESIGN = [
    ("paligemma_with_expert.gemma_expert.lm_head.weight",
     "the action expert has no embedder in the JAX checkpoint (no `embedder_1`) and no "
     "tie to one, so this tensor has never had a source. lm_head is read only by "
     "GemmaForCausalLM.forward (modeling_gemma.py:694) to turn hidden states into token "
     "logits -- a path pi0 never enters, since actions leave through the action heads "
     "(pi0_pytorch.py references lm_head zero times). Shipped for parity with "
     "xarm6_bundle_m2p_20260826, which already carries it randomly initialised."),
]


def extract_contract_params(
    flat_params: dict, *, require: bool, qg_required: bool = True
) -> dict[str, torch.Tensor]:
    """Carry `camera_role` and `query_grounding` across, or refuse to build a bundle.

    ``qg_required`` comes from the config being deployed, not from a flag. The
    MCP-era configs (`pi05_xarm6_planner_nov` and after) set ``query_grounding=False``:
    the module is never built, never runs, and the checkpoint cannot contain its
    tensors. Demanding them there is a category error rather than a safety check,
    and answering it with ``--no-contract`` would waive the `camera_role` half too
    -- that half IS load-bearing for these configs (``camera_role_embed=True``).
    So the qg half is gated on the config and the rest stays mandatory.
    """
    out, missing = {}, []
    for src, dst, rule, required in CCW_CONTRACT:
        need = required and (qg_required or not src.startswith("query_grounding/"))
        if src not in flat_params:
            if need and require:
                missing.append(src)
            continue
        v = np.asarray(flat_params[src])
        if rule == "transpose":
            v = v.T
        # ``ascontiguousarray`` promotes a 0-d array to shape (1,), which turns the
        # scalar gate into a length-1 vector and trips the shape check below. Keep the
        # rank by restoring it afterwards.
        out[dst] = torch.from_numpy(np.ascontiguousarray(v).reshape(v.shape))
    if missing:
        raise RuntimeError(
            "Deployment Contract v1 violated: the checkpoint is missing required inference "
            f"tensors {missing}. Without them the exported policy is close to M0, and M0 "
            "under this bundle's guidance measures worse than no guidance. Refusing to "
            "export. If this checkpoint genuinely predates the modules, pass "
            "--no-contract to build a legacy bundle and label it as such."
        )
    return out


def assert_contract_complete(model_sd: dict, produced: dict, *, qg_required: bool = True) -> None:
    """Every required destination key must exist in the model and have the right shape."""
    bad = []
    for _src, dst, _rule, required in CCW_CONTRACT:
        if not required:
            continue
        if not qg_required and _src.startswith("query_grounding/"):
            continue
        if dst not in produced:
            bad.append(f"{dst}: not produced by the converter")
        elif dst not in model_sd:
            bad.append(f"{dst}: no home in PI0Pytorch (module not ported?)")
        elif tuple(model_sd[dst].shape) != tuple(produced[dst].shape):
            bad.append(f"{dst}: shape {tuple(produced[dst].shape)} vs model {tuple(model_sd[dst].shape)}")
    if bad:
        raise RuntimeError("Deployment Contract v1 violated:\n  " + "\n  ".join(bad))


def slice_initial_orbax_checkpoint_with_lora(
    checkpoint_dir: str,
    restore_precision: str | None = None,
    vision_lora_layer_range: tuple[int, int] | None = None,
    attn_vec_runtime: bool = False,
    expert_has_lora: bool = True,
):
    params = openpi.models.model.restore_params(
        f"{checkpoint_dir}/params/", restore_type=np.ndarray, dtype=restore_precision
    )
    paligemma_flat = traversals.flatten_mapping(params["PaliGemma"], sep="/")
    print(f"Loaded {len(paligemma_flat)} paligemma flat keys.")
    # Before anything is folded, while both forms are still present: refuse to continue
    # if a merged weight would not reproduce its adapter. This is the check whose absence
    # let a wrongly folded attn_vec ship and reach the robot.
    assert_merge_parity(paligemma_flat, scaling=LORA_SCALING, expert_has_lora=expert_has_lora)
    attn_vec_lora_pt_params = {}
    if attn_vec_runtime:
        attn_vec_lora_pt_params = extract_attn_vec_lora_per_layer(paligemma_flat)
    paligemma_flat = merge_lora_into_base(paligemma_flat)
    vision_lora_pt_params: dict[str, torch.Tensor] = {}
    if vision_lora_layer_range is not None:
        vision_lora_pt_params = extract_vision_lora_per_layer(paligemma_flat, vision_lora_layer_range)
    print(f"After merge + vision-lora extract: {len(paligemma_flat)} paligemma keys.")
    # ``camera_role`` and ``query_grounding`` sit at the root, as siblings of
    # ``PaliGemma`` -- flattening only the PaliGemma subtree is exactly how they went
    # missing. Carry the whole root through so the contract check can see them.
    root_flat = traversals.flatten_mapping(
        {k: v for k, v in params.items() if k not in ("PaliGemma",)}, sep="/"
    )
    return {
        "paligemma_params": paligemma_flat,
        "projection_params": params,
        "vision_lora_pt_params": vision_lora_pt_params,
        "attn_vec_lora_pt_params": attn_vec_lora_pt_params,
        "flat_params": root_flat,
    }


def convert_pi0_checkpoint_with_lora_merge(
    checkpoint_dir: str,
    precision: str,
    output_path: str,
    model_config: openpi.models.pi0_config.Pi0Config,
    config_name: str = "",
    attn_vec_runtime: bool = False,
    no_contract: bool = False,
):
    """``no_contract`` builds a **legacy** bundle from a checkpoint that predates
    ``camera_role`` / ``query_grounding``.

    The escape hatch the refusal message has always named. It was described but never
    wired: ``main`` had no such flag and ``_legacy_bundle`` was read in one place and
    set in none, so the only documented way past the gate did not exist (2026-10-02).

    🔴 Use it only when the checkpoint **genuinely** predates the modules. It does not
    make the bundle contract-complete -- it records that the contract was waived, in the
    weight file itself, so the claim cannot be separated from the thing it describes.
    """
    print(f"=== Convert (LoRA-merged): {checkpoint_dir}  ->  {output_path} ===")
    # The adapter tensors are only saved if the model actually has the branch to hold
    # them. Built from a config with attn_vec_lora_runtime=False they load as
    # `unexpected` and `save_model` silently drops them -- the flag extracts an adapter
    # and then throws it away, producing a bundle byte-indistinguishable from a merged
    # one. Force the field to agree with the flag.
    if attn_vec_runtime and not model_config.attn_vec_lora_runtime:
        model_config = dataclasses.replace(model_config, attn_vec_lora_runtime=True)
    print(f"Model config: {model_config}")

    initial_params = slice_initial_orbax_checkpoint_with_lora(
        checkpoint_dir,
        restore_precision="float32",
        vision_lora_layer_range=getattr(model_config, "vision_lora_layer_range", None),
        attn_vec_runtime=attn_vec_runtime,
        expert_has_lora="lora" in model_config.action_expert_variant,
    )

    if model_config.pi05:
        keys = ["action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"]
    else:
        keys = ["state_proj", "action_in_proj", "action_out_proj", "action_time_mlp_in", "action_time_mlp_out"]

    projection_params = {}
    for key in keys:
        kernel_params = initial_params["projection_params"][key]["kernel"]
        bias_params = initial_params["projection_params"][key]["bias"]
        if isinstance(kernel_params, dict):
            weight = kernel_params["value"]
            bias = bias_params["value"]
        else:
            weight = kernel_params
            bias = bias_params
        projection_params[f"{key}.weight"] = torch.from_numpy(np.array(weight)).T
        projection_params[f"{key}.bias"] = torch.from_numpy(np.array(bias))

    class PaliGemmaConfig:
        def __init__(self):
            self.vision_config = type("obj", (object,), {
                "hidden_size": 1152, "num_hidden_layers": 27, "num_attention_heads": 16,
                "intermediate_size": 4304, "patch_size": 14, "projection_dim": 2048,
            })()
            self.text_config = type("obj", (object,), {
                "hidden_size": 2048, "num_hidden_layers": 18, "num_attention_heads": 8,
                "head_dim": 256, "intermediate_size": 16384,
            })()

    paligemma_config = PaliGemmaConfig()
    action_expert_config = openpi.models.gemma.get_config("gemma_300m")

    paligemma_params, expert_params = slice_paligemma_state_dict(initial_params["paligemma_params"], paligemma_config)
    gemma_params = slice_gemma_state_dict(
        expert_params, action_expert_config, num_expert=1, checkpoint_dir=checkpoint_dir, pi05=model_config.pi05
    )

    pi0_model = openpi.models_pytorch.pi0_pytorch.PI0Pytorch(model_config)
    vision_lora_pt_params = initial_params.get("vision_lora_pt_params", {})
    attn_vec_lora_pt_params = initial_params.get("attn_vec_lora_pt_params", {})
    _require_contract = not (no_contract or getattr(model_config, "_legacy_bundle", False))
    # Read from the config, printed either way: a bundle whose qg half was not
    # required has to say so, or the next reader cannot tell this case apart from
    # a checkpoint that lost its tensors.
    _qg_required = bool(getattr(model_config, "query_grounding", False))
    print(f"DEPLOYMENT CONTRACT v1: camera_role required · query_grounding "
          f"{'required' if _qg_required else 'not applicable (query_grounding=False)'}")
    contract_params = extract_contract_params(
        initial_params.get("flat_params", {}), require=_require_contract,
        qg_required=_qg_required,
    )
    if _require_contract:
        assert_contract_complete(pi0_model.state_dict(), contract_params,
                                 qg_required=_qg_required)
    else:
        print("DEPLOYMENT CONTRACT v1 WAIVED (--no-contract): building a legacy bundle. "
              f"carried {len(contract_params)} of the contract tensors; the rest are absent "
              "from the checkpoint and the bundle is labelled accordingly.")
    all_params = {**paligemma_params, **gemma_params, **projection_params,
                  **vision_lora_pt_params, **attn_vec_lora_pt_params, **contract_params}
    missing, unexpected = pi0_model.load_state_dict(all_params, strict=False)
    if unexpected:
        print(f"unexpected keys ({len(unexpected)}): {unexpected[:5]}{'...' if len(unexpected)>5 else ''}")
    dropped = [k for k in unexpected if "o_lora" in k]
    if dropped:
        raise RuntimeError(
            f"{len(dropped)} runtime attn_vec adapter tensors have no home in the model and "
            f"would be dropped on save; the bundle would claim 'runtime' while carrying a "
            f"merged graph. First: {dropped[:2]}")
    # A key with no source keeps its random initialisation and the conversion still
    # "succeeds" -- the same silence that dropped camera_role and query_grounding, one
    # level up. The contract check above only covers the ten tensors it knows about, so
    # anything added to the model later would slip through here. Fail instead.
    #
    # The one legitimate absence is a tied pair: safetensors stores tied tensors once, so
    # the second name is genuinely not in the file and is filled by the tie.
    model_params = dict(pi0_model.named_parameters())
    # The pair is (stored, filled_by_tie): safetensors writes a tied tensor once, under
    # the first name, so the SECOND name is the one genuinely absent from the file and
    # the one the exemption belongs to -- and only once the first has a source. Read the
    # other way round it exempts a key that was never missing, which is what this did
    # until 2026-09-01; the guard had therefore never once passed on an E7 checkpoint.
    tied_ok = {
        filled
        for stored, filled in TIED_PARAMETERS
        if stored in all_params or stored in model_params
    }
    by_design = dict(UNSOURCED_BY_DESIGN)
    unsourced = [k for k in missing if k not in tied_ok and k not in by_design]
    if unsourced:
        raise RuntimeError(
            f"{len(unsourced)} model parameters have no source in the checkpoint and would "
            f"ship randomly initialised: {unsourced[:5]}{'...' if len(unsourced) > 5 else ''}. "
            f"Either the module was added without extending CCW_CONTRACT, or the checkpoint "
            f"predates it. Do not silence this -- it is how M2' nearly shipped as M0."
        )
    # Say it out loud every time. The reason this is tolerable is an argument about the
    # forward path, and an argument can stop being true; a silent pass would let it.
    shipped_unsourced = sorted(k for k in missing if k in by_design)
    for k in shipped_unsourced:
        n = model_params[k].numel() if k in model_params else 0
        print(f"UNSOURCED BY DESIGN: {k} ({n:,} params) ships randomly initialised -- {by_design[k]}")
    if missing:
        print(f"missing keys ({len(missing)}): tied={sorted(tied_ok & set(missing))} "
              f"unsourced_by_design={shipped_unsourced}")

    if precision == "float32":
        pi0_model = pi0_model.to(torch.float32)
    elif precision == "bfloat16":
        pi0_model = pi0_model.to(torch.bfloat16)
    else:
        raise ValueError(f"Invalid precision: {precision}")

    os.makedirs(output_path, exist_ok=True)
    # Stamp what was actually done into the file, not into a sidecar. A manifest that
    # asserts "merged" travels next to the weights and can disagree with them -- that is
    # how a runtime bundle shipped claiming `bundle_format: pytorch_lora_merged`. The
    # claim belongs where it cannot be separated from the thing it describes.
    # An expert that was fully fine-tuned has no adapter at `attn_vec_einsum_1`, so there
    # is no fold to declare. Saying "head_summed" there would be a false claim about a
    # step that never ran, and the serving gate reads this field to decide which bundle it
    # holds. The 1/N defect cannot occur in such a bundle -- there is no orphan head axis
    # to sum over -- and the declaration should say that rather than imply a fold.
    _expert_lora = "lora" in model_config.action_expert_variant
    weight_metadata = {
        "attn_vec_merge": ("runtime" if attn_vec_runtime else "head_summed") if _expert_lora
                          else "n/a: expert fully fine-tuned, no adapter to fold",
        "expert_adaptation": "lora" if _expert_lora else "full",
        "lora_fold_rule": (("adapter kept in the graph" if attn_vec_runtime else
                            "equation-derived: dW = einsum(a_rhs, b_rhs minus O -> rhs; A, sum_O B)")
                           if _expert_lora else
                           "n/a: no action-expert adapter in this checkpoint"),
        # 🟢 2026-11-23 젯슨 §3 요청 — 자리별 merge. 위 `attn_vec_merge` 는 스칼라 한 칸이라
        # 접는 자리가 둘(프리픽스 + expert)이 된 뒤로는 번들을 설명하지 못한다. 옛 번들
        # 호환을 위해 그 필드는 두고, 아래를 **추가**한다. 서빙 게이트가 읽는 쪽을 넓히면
        # 프리픽스가 틀리게 접힌 번들도 거부할 수 있다.
        "attn_vec_merge_sites": json.dumps(MERGED_SITES, sort_keys=True),
        "converter": "convert/convert_jax_to_pytorch_lora_merged.py",
        "unsourced_by_design": ",".join(shipped_unsourced),
        "deployment_contract_v1": ("satisfied" if _require_contract else
                                   "WAIVED --no-contract: legacy checkpoint predating "
                                   "camera_role / query_grounding"),
        # Whether the prompt carries the arm's joint angles as discrete tokens. This is a
        # property of the trained weights -- a pi05 checkpoint trained with it on has never
        # seen a prompt without the `State: ...;` clause -- so it belongs next to them and
        # not only in the TrainConfig the bundle names.
        #
        # 2026-10-17, Jetson: 27 rollouts of the v51 bundle ran under
        # `--policy.config pi05_e6_v51_nodsi`, typed by hand, which resolved to a config
        # with the flag off. The weights were trained with it on. Nothing in the bundle
        # could object, because the bundle declared `max_token_len: 200` but never what
        # fills those tokens. The declaration was half a declaration.
        "discrete_state_input": str(bool(model_config.discrete_state_input)),
    }
    safetensors.torch.save_model(
        pi0_model, os.path.join(output_path, "model.safetensors"), metadata=weight_metadata)

    # Assets live inside the step folder for our checkpoints (e.g. <step>/assets/<asset_id>/...).
    assets_source = pathlib.Path(checkpoint_dir) / "assets"
    if assets_source.exists():
        assets_dest = pathlib.Path(output_path) / "assets"
        if assets_dest.exists():
            shutil.rmtree(assets_dest)
        shutil.copytree(assets_source, assets_dest)
        print(f"Copied assets from {assets_source}")
    else:
        print(f"WARNING: no assets dir at {assets_source}")

    # Everything the deployment side needs to rebuild an identical model. The
    # fields below are NOT cosmetic: ``image_keys`` decides how many camera slots
    # the sequence has (a 2-slot checkpoint fed through the 3-slot default silently
    # produces a different token layout), and ``vision_lora_*`` must match or the
    # extracted per-layer LoRA tensors have nowhere to load into. ``config_name`` is
    # recorded so the executor can resolve the same TrainConfig rather than
    # reconstructing one by hand.
    config_dict = {
        "config_name": config_name,
        "action_dim": model_config.action_dim,
        "action_horizon": model_config.action_horizon,
        "max_token_len": model_config.max_token_len,
        # Paired with max_token_len: that field says how long the prompt may be, this one
        # says whether the joint angles are in it. A serving side that reads one without
        # the other can open the right-sized window onto the wrong contract.
        "discrete_state_input": model_config.discrete_state_input,
        "pi05": model_config.pi05,
        "paligemma_variant": model_config.paligemma_variant,
        "action_expert_variant": model_config.action_expert_variant,
        # Derived from the variant above, spelled out so a reader does not have to know
        # that "_lora" in the name is what distinguishes the two adaptation strategies.
        "expert_adaptation": "lora" if "lora" in model_config.action_expert_variant else "full",
        # Training repositories that predate per-config camera slots (layer-selective-peft-vla)
        # have no `image_keys` field; their models use openpi's default slots.
        "image_keys": list(getattr(model_config, "image_keys", openpi.models.model.IMAGE_KEYS)),
        "vision_lora_rank": model_config.vision_lora_rank,
        "vision_lora_alpha": model_config.vision_lora_alpha,
        "vision_lora_layer_range": list(model_config.vision_lora_layer_range)
        if model_config.vision_lora_layer_range else None,
        "action_expert_lora_layer_range": list(model_config.action_expert_lora_layer_range)
        if model_config.action_expert_lora_layer_range else None,
        "precision": precision,
        "lora_merged": True,
        "unsourced_by_design": shipped_unsourced,
    }
    with open(os.path.join(output_path, "config.json"), "w") as f:
        json.dump(config_dict, f, indent=2)

    print(f"Done. Saved to {output_path}")


def main(
    checkpoint_dir: str,
    config_name: str,
    output_path: str,
    precision: Literal["float32", "bfloat16", "float16"] = "bfloat16",
    attn_vec_runtime: bool = False,
    no_contract: bool = False,
):
    """attn_vec_runtime keeps the head-coupled adapter as a runtime branch. Off by
    default: the corrected fold is exact (1.9e-15), so the bundle needs no extra
    tensors and loads against stock attention."""
    model_config = _config.get_config(config_name).model
    if not isinstance(model_config, openpi.models.pi0_config.Pi0Config):
        raise ValueError(f"Config {config_name} is not a Pi0Config")
    convert_pi0_checkpoint_with_lora_merge(checkpoint_dir, precision, output_path, model_config,
                                          config_name, attn_vec_runtime=attn_vec_runtime,
                                          no_contract=no_contract)


if __name__ == "__main__":
    tyro.cli(main)
