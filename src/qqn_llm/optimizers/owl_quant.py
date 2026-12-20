"""OWL-like Half-Quantization QQN runner and exact PTQ baselines for FSDP LLMs.

Supports 16-bit floating-point lattices (``bfloat16``, ``float16``), frozen-scale
per-channel symmetric 8-bit integer lattices (``int8``), and symmetric ``uniform``
grids under ``HalfQuantizationRegion`` + KKT no-worse training constraints.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from qqn_jax.paths.linear import LINEAR_PATH
from qqn_jax.paths.quadratic import MONOTONE_QUADRATIC_PATH, QUADRATIC_PATH
from qqn_jax.regions.half_quantization import (
    HalfQuantizationRegion,
    _float_grid_neighbors,
    _int8_grid_neighbors,
    compute_int8_per_channel_scales,
    half_quant_bounds,
    half_quant_cell_width,
    is_on_half_quant_boundary,
    round_to_half_quant,
    round_toward_zero_half_quant,
)
from qqn_jax.regions.identity import _identity_init, _identity_update
from qqn_jax.regions.orthant import OrthantRegion
from qqn_jax.regions.quantization import QuantizationRegion
from qqn_jax.regions.strategy import Region
from qqn_jax.utils import (
    tree_add_scaled,
    tree_all_finite,
    tree_l2_norm,
    tree_vdot,
    tree_where,
)

from qqn_llm.config import OptimizerConfig
from qqn_llm.optimizers.qqn_adapter import ShardedLBFGSState


def _path_entry_to_str(entry: Any) -> str:
    if hasattr(entry, "key"):
        return str(entry.key)
    if hasattr(entry, "name"):
        return str(entry.name)
    if hasattr(entry, "idx"):
        return str(entry.idx)
    return str(entry).strip("[]'\"")


def build_quant_target_mask(
    params_like: Any,
    include_patterns: Sequence[str] = (),
    exclude_patterns: Sequence[str] = (),
) -> Any:
    """Build a boolean PyTree selecting parameter leaves to quantize by regex/substring path."""
    inc_res = [re.compile(p) for p in include_patterns if p]
    exc_res = [re.compile(p) for p in exclude_patterns if p]
    flat_with_path, treedef = jax.tree_util.tree_flatten_with_path(params_like)
    if not inc_res and not exc_res:
        return jax.tree_util.tree_unflatten(treedef, [True] * len(flat_with_path))

    mask_leaves: list[bool] = []
    sample_paths: list[str] = []
    for path, _leaf in flat_with_path:
        path_str = "/".join(_path_entry_to_str(k) for k in path)
        if len(sample_paths) < 12:
            sample_paths.append(path_str)
        inc_ok = (not inc_res) or any(r.search(path_str) for r in inc_res)
        exc_hit = any(r.search(path_str) for r in exc_res)
        mask_leaves.append(bool(inc_ok and not exc_hit))

    if not any(mask_leaves):
        raise ValueError(
            f"Quantization target filter matched 0 parameter tensors "
            f"(include={list(include_patterns)}, exclude={list(exclude_patterns)}). "
            f"Sample parameter paths: {sample_paths}"
        )
    return jax.tree_util.tree_unflatten(treedef, mask_leaves)


def merge_quant_target_masks(masks: Sequence[Any]) -> Any:
    """Leaf-wise logical OR across one or more boolean target-mask PyTrees."""
    if not masks:
        return None
    acc = masks[0]
    for m in masks[1:]:
        acc = jax.tree_util.tree_map(lambda a, b: bool(a) or bool(b), acc, m)
    return acc


def summarize_quant_target_mask(params_like: Any, target_mask: Any) -> dict[str, Any]:
    """Compute leaf and parameter counts covered by ``target_mask``."""
    p_leaves = jax.tree_util.tree_leaves(params_like)
    m_leaves = (
        [True] * len(p_leaves)
        if target_mask is None
        else [bool(m) for m in jax.tree_util.tree_leaves(target_mask)]
    )
    total_params = sum(int(p.size) for p in p_leaves)
    target_params = sum(int(p.size) for p, m in zip(p_leaves, m_leaves) if m)
    target_leaves = sum(1 for m in m_leaves if m)
    return {
        "target_leaves": target_leaves,
        "total_leaves": len(p_leaves),
        "target_params": target_params,
        "total_params": total_params,
        "target_frac": target_params / max(1, total_params),
    }


def merge_quant_scales(base_scales: Any, phase_scales: Any, phase_mask: Any) -> Any:
    """Overlay ``phase_scales`` onto ``base_scales`` for leaves active in ``phase_mask``."""
    if base_scales is None:
        return phase_scales
    if phase_scales is None:
        return base_scales
    if phase_mask is None:
        return phase_scales
    return jax.tree_util.tree_map(
        lambda s_old, s_new, m: s_new if bool(m) else s_old,
        base_scales,
        phase_scales,
        phase_mask,
    )


def _expand_param_sharding_leaves(param_sharding: Any, n_leaves: int) -> list[Any]:
    if isinstance(param_sharding, jax.sharding.Sharding):
        return [param_sharding] * n_leaves
    return list(jax.tree_util.tree_leaves(param_sharding))


def make_int8_scales_sharding(
    param_sharding: Any,
    params_like: Any,
    mesh: Mesh,
    target_mask: Any = None,
) -> Any:
    """Build FSDP sharding for ``axis=-1`` per-channel ``int8`` scales."""
    replicated = NamedSharding(mesh, P())
    p_leaves, treedef = jax.tree_util.tree_flatten(params_like)
    shd_leaves = _expand_param_sharding_leaves(param_sharding, len(p_leaves))
    m_leaves = (
        [True] * len(p_leaves)
        if target_mask is None
        else [bool(m) for m in jax.tree_util.tree_leaves(target_mask)]
    )

    out_leaves = []
    for shd, leaf, m in zip(shd_leaves, p_leaves, m_leaves):
        if not m or not hasattr(leaf, "ndim") or leaf.ndim < 2:
            out_leaves.append(replicated)
            continue
        spec = getattr(shd, "spec", P())
        kept = [spec[a] if a < len(spec) else None for a in range(leaf.ndim - 1)]
        if any(a is not None for a in kept):
            out_leaves.append(NamedSharding(mesh, P(*kept, None)))
        else:
            out_leaves.append(replicated)

    return jax.tree_util.tree_unflatten(treedef, out_leaves)


def make_compute_int8_scales_jit(
    param_sharding: Any,
    params_like: Any,
    mesh: Mesh,
    target_mask: Any = None,
):
    """Compile an FSDP-aware frozen per-channel ``int8`` scale initializer."""
    scale_sharding = make_int8_scales_sharding(
        param_sharding, params_like, mesh, target_mask=target_mask
    )
    if target_mask is None or all(
        bool(m) for m in jax.tree_util.tree_leaves(target_mask)
    ):
        return jax.jit(compute_int8_per_channel_scales, out_shardings=scale_sharding)

    m_leaves = [bool(m) for m in jax.tree_util.tree_leaves(target_mask)]

    def _selective_scales(params):
        p_leaves, treedef = jax.tree_util.tree_flatten(params)
        s_leaves = [
            compute_int8_per_channel_scales(p) if m else jnp.ones((), dtype=jnp.float32)
            for p, m in zip(p_leaves, m_leaves)
        ]
        return jax.tree_util.tree_unflatten(treedef, s_leaves)

    return jax.jit(_selective_scales, out_shardings=scale_sharding)


def make_device_quant_telemetry_fn(
    mesh: Mesh,
    num_params: int,
    *,
    qtype: str = "bfloat16",
    bits: int = 16,
    step: float | None = None,
    lo: float = -1.0,
    hi: float = 1.0,
    target_mask: Any = None,
    params_like: Any = None,
):
    """Build an FSDP-resident reducer computing exact L1 & quantization boundary metrics."""
    replicated = NamedSharding(mesh, P())
    n_safe = max(1, int(num_params))
    m_leaves_static: list[bool] | None = None
    target_params_count = n_safe
    if target_mask is not None:
        m_list = [bool(m) for m in jax.tree_util.tree_leaves(target_mask)]
        if not all(m_list):
            m_leaves_static = m_list
            if params_like is not None:
                target_params_count = max(
                    1,
                    sum(
                        int(p.size)
                        for p, m in zip(jax.tree_util.tree_leaves(params_like), m_list)
                        if m
                    ),
                )

    @jax.jit
    def _leaf_stats(params, scales):
        l1_leaves = []
        q_err_l1_leaves = []
        q_err_max_leaves = []
        on_b_leaves = []
        zero_leaves = []
        p_leaves = jax.tree_util.tree_leaves(params)
        s_leaves = (
            jax.tree_util.tree_leaves(scales)
            if (qtype == "int8" and scales is not None)
            else [None] * len(p_leaves)
        )
        m_iter = (
            m_leaves_static if m_leaves_static is not None else [True] * len(p_leaves)
        )
        for p, s_leaf, m in zip(p_leaves, s_leaves, m_iter):
            pf = p.astype(jnp.float32)
            l1_leaves.append(
                jax.lax.with_sharding_constraint(
                    jnp.sum(jnp.abs(pf), dtype=jnp.float32), replicated
                )
            )
            zero_leaves.append(
                jax.lax.with_sharding_constraint(
                    jnp.sum((pf == 0.0).astype(jnp.float32), dtype=jnp.float32),
                    replicated,
                )
            )
            if m:
                qf = round_to_half_quant(
                    pf, qtype=qtype, bits=bits, step=step, lo=lo, hi=hi, scales=s_leaf
                )
                err = jnp.abs(pf - qf)
                onb_mask = is_on_half_quant_boundary(
                    pf, qtype=qtype, bits=bits, step=step, lo=lo, hi=hi, scale=s_leaf
                )
                q_err_l1_leaves.append(
                    jax.lax.with_sharding_constraint(
                        jnp.sum(err, dtype=jnp.float32), replicated
                    )
                )
                q_err_max_leaves.append(
                    jax.lax.with_sharding_constraint(
                        jnp.max(err) if pf.size > 0 else jnp.asarray(0.0, jnp.float32),
                        replicated,
                    )
                )
                on_b_leaves.append(
                    jax.lax.with_sharding_constraint(
                        jnp.sum(onb_mask.astype(jnp.float32), dtype=jnp.float32),
                        replicated,
                    )
                )
        return (
            jnp.stack(l1_leaves),
            jnp.stack(q_err_l1_leaves),
            jnp.stack(q_err_max_leaves),
            jnp.stack(on_b_leaves),
            jnp.stack(zero_leaves),
        )

    def compute(params, scales: Any = None) -> dict[str, float]:
        n_target_safe = target_params_count
        if m_leaves_static is not None and params_like is None:
            n_target_safe = max(
                1,
                sum(
                    int(p.size)
                    for p, m in zip(jax.tree_util.tree_leaves(params), m_leaves_static)
                    if m
                ),
            )
        l1_v, qerr_v, qmax_v, onb_v, zero_v = _leaf_stats(params, scales)
        l1_total = float(np.sum(np.asarray(l1_v, dtype=np.float64), dtype=np.float64))
        qerr_total = float(
            np.sum(np.asarray(qerr_v, dtype=np.float64), dtype=np.float64)
        )
        qmax_total = float(np.max(np.asarray(qmax_v, dtype=np.float64)))
        onb_total = float(np.sum(np.asarray(onb_v, dtype=np.float64), dtype=np.float64))
        zero_total = float(
            np.sum(np.asarray(zero_v, dtype=np.float64), dtype=np.float64)
        )
        # Zero out sub-ULP float32 representation noise when 100% of targeted coordinates sit on grid
        if onb_total >= n_target_safe:
            qerr_total = 0.0
            qmax_total = 0.0
        return {
            "param_l1_norm": l1_total,
            "param_l1_mean": l1_total / n_safe,
            "quant_target_params": float(n_target_safe),
            "quant_target_frac": float(n_target_safe) / float(n_safe),
            "quant_l1_error": qerr_total,
            "quant_l1_error_mean": qerr_total / n_target_safe,
            "quant_max_error": qmax_total,
            "quant_boundary_frac": min(1.0, max(0.0, onb_total / n_target_safe)),
            "zero_weight_frac": min(1.0, max(0.0, zero_total / n_safe)),
        }

    return compute


def make_round_params_jit(
    param_sharding: Any,
    *,
    qtype: str = "bfloat16",
    bits: int = 16,
    step: float | None = None,
    lo: float = -1.0,
    hi: float = 1.0,
    target_mask: Any = None,
):
    """Build an FSDP-sharded nearest-grid quantizer (preserving unmasked leaves in ``bfloat16``)."""
    if target_mask is None or all(
        bool(m) for m in jax.tree_util.tree_leaves(target_mask)
    ):
        return jax.jit(
            lambda p, scales=None: round_to_half_quant(
                p, qtype=qtype, bits=bits, step=step, lo=lo, hi=hi, scales=scales
            ),
            out_shardings=param_sharding,
        )

    m_leaves = [bool(m) for m in jax.tree_util.tree_leaves(target_mask)]

    def _selective_round(p, scales=None):
        p_leaves, treedef = jax.tree_util.tree_flatten(p)
        s_leaves = (
            jax.tree_util.tree_leaves(scales)
            if (qtype == "int8" and scales is not None)
            else [None] * len(p_leaves)
        )
        out_leaves = []
        for p_l, s_l, m in zip(p_leaves, s_leaves, m_leaves):
            if m:
                out_leaves.append(
                    round_to_half_quant(
                        p_l,
                        qtype=qtype,
                        bits=bits,
                        step=step,
                        lo=lo,
                        hi=hi,
                        scales=s_l,
                    )
                )
            else:
                out_leaves.append(round_to_half_quant(p_l, qtype="bfloat16"))
        return jax.tree_util.tree_unflatten(treedef, out_leaves)

    return jax.jit(_selective_round, out_shardings=param_sharding)


@dataclass
class HostOWLQuantState:
    value: float
    grad: Any
    oracle_state: ShardedLBFGSState
    ref_train_loss: float
    loss_cap: float
    l1_norm: float
    boundary_frac: float
    step_size: float
    error: float
    num_evals: int
    step_count: int = 0
    quant_scales: Any = None


class OWLQuantRunner:
    """FSDP-sharded OWL-like Half-Quantization + L1 Goal + No-Worse Training Runner."""

    is_host_stepped: bool = True

    def __init__(
        self,
        loss_fn: Callable,
        cfg: OptimizerConfig,
        mesh: Mesh,
        param_sharding: Any,
        num_params: int,
        total_steps: int = 20,
        params_like: Any = None,
    ):
        self.loss_fn = loss_fn
        self.cfg = cfg
        self.mesh = mesh
        self.param_sharding = param_sharding
        self.replicated = NamedSharding(mesh, P())
        self.num_params = max(1, int(num_params))
        self.target_num_params = self.num_params
        self.total_steps = max(1, int(total_steps))
        self.target_mask: Any = None
        self._has_filter = bool(cfg.quant_include or cfg.quant_exclude)
        self._compiled = False

        self.qtype = cfg.quant_qtype
        self.qbits = 8 if self.qtype == "int8" else int(cfg.quant_bits)
        self.qstep = cfg.quant_step
        self.qlo = float(cfg.quant_lo)
        self.qhi = float(cfg.quant_hi)
        self.region_mode = cfg.quant_region_mode
        self.boundary_mode = cfg.quant_boundary_mode
        self.no_worse_tol = float(cfg.no_worse_tol)
        self.enforce_no_worse = bool(cfg.enforce_no_worse)
        self.cell_scaled_metric = bool(cfg.cell_scaled_metric)
        self.final_snap = bool(cfg.final_snap)
        self._compute_int8_scales_jit = None

        path_strategy = (cfg.path_strategy or "quadratic").lower()
        if path_strategy == "linear":
            self.path = LINEAR_PATH
        elif path_strategy == "monotone_quadratic":
            self.path = MONOTONE_QUADRATIC_PATH
        else:
            self.path = QUADRATIC_PATH

        if self.region_mode == "half_quant":
            self.region = HalfQuantizationRegion(
                qtype=self.qtype,
                bits=self.qbits,
                step=self.qstep,
                lo=self.qlo,
                hi=self.qhi,
                boundary_mode=self.boundary_mode,
            )
        elif self.region_mode == "midpoint_cell":
            if self.qtype in ("bfloat16", "float16"):
                tgt_dt = jnp.bfloat16 if self.qtype == "bfloat16" else jnp.float16

                def _proj_float_mid(p_tree, c_tree, _st):
                    def _leaf(x, c):
                        dt = c.dtype
                        xf = x.astype(jnp.float32)
                        _, _, prev_q, next_q = _float_grid_neighbors(xf, tgt_dt)
                        r_near = round_to_half_quant(xf, qtype=self.qtype)
                        mid_lo = 0.5 * (prev_q + r_near)
                        mid_hi = 0.5 * (r_near + next_q)
                        return jnp.clip(c.astype(jnp.float32), mid_lo, mid_hi).astype(
                            dt
                        )

                    return jax.tree_util.tree_map(_leaf, p_tree, c_tree)

                self.region = Region(
                    init=_identity_init,
                    project=_proj_float_mid,
                    update=_identity_update,
                )
            elif self.qtype == "int8":

                def _proj_int8_mid(p_tree, c_tree, st_scales):
                    eff_s = (
                        compute_int8_per_channel_scales(p_tree)
                        if (st_scales is None or st_scales == ())
                        else st_scales
                    )

                    def _leaf(x, c, s):
                        dt = c.dtype
                        xf = x.astype(jnp.float32)
                        _, _, prev_q, next_q = _int8_grid_neighbors(xf, s)
                        r_near = round_to_half_quant(xf, qtype="int8", scales=s)
                        mid_lo = 0.5 * (prev_q + r_near)
                        mid_hi = 0.5 * (r_near + next_q)
                        return jnp.clip(c.astype(jnp.float32), mid_lo, mid_hi).astype(
                            dt
                        )

                    return jax.tree_util.tree_map(_leaf, p_tree, c_tree, eff_s)

                self.region = Region(
                    init=_identity_init,
                    project=_proj_int8_mid,
                    update=_identity_update,
                )
            else:
                self.region = QuantizationRegion(
                    bits=self.qbits, step=self.qstep, lo=self.qlo, hi=self.qhi
                )
        elif self.region_mode == "orthant":
            self.region = OrthantRegion()
        elif self.region_mode == "none":
            self.region = None
        else:
            raise ValueError(f"Unsupported quant_region_mode: {self.region_mode!r}")

        if params_like is not None or not self._has_filter:
            self._compile_kernels(params_like)

    def _compile_kernels(self, params_like: Any = None) -> None:
        loss_fn = self.loss_fn
        cfg = self.cfg
        param_sharding = self.param_sharding

        m_leaves: list[bool] | None = None
        if self._has_filter and params_like is not None:
            self.target_mask = build_quant_target_mask(
                params_like, cfg.quant_include, cfg.quant_exclude
            )
            m_list = [bool(m) for m in jax.tree_util.tree_leaves(self.target_mask)]
            self.target_num_params = max(
                1,
                sum(
                    int(p.size)
                    for p, m in zip(jax.tree_util.tree_leaves(params_like), m_list)
                    if m
                ),
            )
            if not all(m_list):
                m_leaves = m_list
        else:
            self.target_mask = None
            self.target_num_params = self.num_params

        if m_leaves is not None and params_like is not None:
            shd_leaves = _expand_param_sharding_leaves(param_sharding, len(m_leaves))
            pair_sharding = jax.tree_util.tree_unflatten(
                jax.tree_util.tree_structure(params_like),
                [shd if m else self.replicated for shd, m in zip(shd_leaves, m_leaves)],
            )
        else:
            pair_sharding = param_sharding

        beta2 = float(cfg.beta2)
        clip_norm = float(cfg.grad_clip_norm)
        max_qn_gain = float(cfg.max_qn_gain)
        qtype = self.qtype
        qbits = self.qbits
        qstep = self.qstep
        qlo = self.qlo
        qhi = self.qhi
        region_mode = self.region_mode
        boundary_mode = self.boundary_mode
        cell_scaled = self.cell_scaled_metric
        n_active_f32 = float(self.target_num_params)

        self._vg_jit = jax.jit(
            jax.value_and_grad(loss_fn),
            out_shardings=(self.replicated, param_sharding),
            donate_argnums=(0,),
        )
        self._loss_jit = jax.jit(loss_fn, out_shardings=self.replicated)
        self._clone_params_jit = jax.jit(
            lambda p: jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), p),
            out_shardings=param_sharding,
        )
        self._zeros_f32_jit = jax.jit(
            lambda p: jax.tree_util.tree_map(
                lambda x: jnp.zeros(x.shape, dtype=jnp.float32), p
            ),
            out_shardings=param_sharding,
        )
        self._finite_and_norm_jit = jax.jit(
            lambda g: (tree_all_finite(g), tree_l2_norm(g)),
            out_shardings=(self.replicated, self.replicated),
        )

        def _s_leaves_for(p, scales):
            p_leaves = jax.tree_util.tree_leaves(p)
            if qtype == "int8" and scales is not None:
                return jax.tree_util.tree_leaves(scales)
            return [None] * len(p_leaves)

        def _m_iter_for(p_leaves):
            return m_leaves if m_leaves is not None else [True] * len(p_leaves)

        def _subspace_vdot(a, b):
            if m_leaves is None:
                return tree_vdot(a, b, accum_dtype=jnp.float32)
            parts = []
            for a_l, b_l, m in zip(
                jax.tree_util.tree_leaves(a),
                jax.tree_util.tree_leaves(b),
                m_leaves,
            ):
                if m:
                    parts.append(
                        jax.lax.with_sharding_constraint(
                            jnp.vdot(a_l.astype(jnp.float32), b_l.astype(jnp.float32)),
                            self.replicated,
                        )
                    )
            return (
                jnp.sum(jnp.stack(parts), dtype=jnp.float32)
                if parts
                else jnp.asarray(0.0, dtype=jnp.float32)
            )

        def _subspace_add_scaled(base, alpha, delta):
            if m_leaves is None:
                return tree_add_scaled(base, alpha, delta)
            b_leaves, treedef = jax.tree_util.tree_flatten(base)
            d_leaves = jax.tree_util.tree_leaves(delta)
            out = [
                (
                    b_l.astype(jnp.float32)
                    + alpha.astype(jnp.float32) * d_l.astype(jnp.float32)
                ).astype(b_l.dtype)
                if m
                else b_l
                for b_l, d_l, m in zip(b_leaves, d_leaves, m_leaves)
            ]
            return jax.tree_util.tree_unflatten(treedef, out)

        def _l1_and_bfrac_fn(p, scales):
            l1_parts = []
            onb_parts = []
            p_leaves = jax.tree_util.tree_leaves(p)
            for leaf, s_leaf, m in zip(
                p_leaves, _s_leaves_for(p, scales), _m_iter_for(p_leaves)
            ):
                if not m:
                    continue
                lf = leaf.astype(jnp.float32)
                l1_parts.append(
                    jax.lax.with_sharding_constraint(
                        jnp.sum(jnp.abs(lf), dtype=jnp.float32), self.replicated
                    )
                )
                onb = is_on_half_quant_boundary(
                    lf,
                    qtype=qtype,
                    bits=qbits,
                    step=qstep,
                    lo=qlo,
                    hi=qhi,
                    scale=s_leaf,
                )
                onb_parts.append(
                    jax.lax.with_sharding_constraint(
                        jnp.sum(onb.astype(jnp.float32), dtype=jnp.float32),
                        self.replicated,
                    )
                )
            return jnp.stack(l1_parts), jnp.stack(onb_parts)

        self._l1_and_bfrac_jit = jax.jit(_l1_and_bfrac_fn)

        def _free_mask_leaf(x, s_leaf):
            xf = x.astype(jnp.float32)
            if region_mode == "half_quant" and boundary_mode == "sticky":
                q_lo, q_hi = half_quant_bounds(
                    xf,
                    qtype=qtype,
                    bits=qbits,
                    step=qstep,
                    lo=qlo,
                    hi=qhi,
                    scale=s_leaf,
                )
                return (q_lo < q_hi).astype(jnp.float32)
            if region_mode in ("half_quant", "orthant"):
                return (xf != 0.0).astype(jnp.float32)
            return jnp.ones_like(xf)

        def _cell_width_leaf(x, s_leaf):
            xf = x.astype(jnp.float32)
            if not cell_scaled:
                return jnp.ones_like(xf)
            return half_quant_cell_width(
                xf,
                qtype=qtype,
                bits=qbits,
                step=qstep,
                lo=qlo,
                hi=qhi,
                scale=s_leaf,
            )

        def _update_v_and_diag_fn(params, grad, v, step_arr, base_lr_arr, scales):
            if clip_norm > 0.0:
                gnorm = tree_l2_norm(grad).astype(jnp.float32)
                c_k = jnp.minimum(
                    jnp.asarray(1.0, jnp.float32),
                    jnp.asarray(clip_norm, jnp.float32) / (gnorm + 1e-12),
                )
            else:
                c_k = jnp.asarray(1.0, jnp.float32)

            v_next = jax.tree_util.tree_map(
                lambda vi, g: (
                    beta2 * vi + (1.0 - beta2) * ((c_k * g.astype(jnp.float32)) ** 2)
                ),
                v,
                grad,
            )
            bc2 = 1.0 - (beta2 ** step_arr.astype(jnp.float32))
            v_leaves = jax.tree_util.tree_leaves(v_next)
            vhat_sum_leaves = [
                jax.lax.with_sharding_constraint(
                    jnp.sum(vi / bc2, dtype=jnp.float32), self.replicated
                )
                for vi, m in zip(v_leaves, _m_iter_for(v_leaves))
                if m
            ]
            rms_v = jnp.sqrt(
                jnp.maximum(jnp.sum(jnp.stack(vhat_sum_leaves)) / n_active_f32, 0.0)
            )
            sens_floor = 0.1 * rms_v + 1e-12
            denom_scale = rms_v + 1e-12

            p_leaves, treedef = jax.tree_util.tree_flatten(params)
            g_leaves = jax.tree_util.tree_leaves(grad)
            s_leaves = _s_leaves_for(params, scales)

            h0_leaves = []
            xi_leaves = []
            gf_leaves = []
            gtl1_leaves = []
            gtd_leaves = []
            free_count_leaves = []

            for p_l, g_l, s_l, v_l, m in zip(
                p_leaves, g_leaves, s_leaves, v_leaves, _m_iter_for(p_leaves)
            ):
                if not m:
                    z_f32 = jnp.zeros(p_l.shape, dtype=jnp.float32)
                    z_p = jnp.zeros_like(p_l)
                    z_g = jnp.zeros_like(g_l)
                    h0_leaves.append(z_f32)
                    xi_leaves.append(z_p)
                    gf_leaves.append(z_g)
                    gtl1_leaves.append(z_p)
                    gtd_leaves.append(z_g)
                    continue

                m_free = _free_mask_leaf(p_l, s_l)
                free_count_leaves.append(
                    jax.lax.with_sharding_constraint(
                        jnp.sum(m_free, dtype=jnp.float32), self.replicated
                    )
                )
                w_leaf = _cell_width_leaf(p_l, s_l)
                sqrt_vh = jnp.sqrt(jnp.maximum(v_l / bc2, 0.0))
                inv_sens = jnp.clip(
                    (rms_v + sens_floor) / (sqrt_vh + sens_floor), 0.05, 8.0
                )
                h_i = (base_lr_arr * w_leaf * inv_sens / denom_scale) * m_free
                xi_i = (
                    denom_scale * jnp.sign(p_l.astype(jnp.float32)) * m_free
                ).astype(p_l.dtype)
                gf_i = (g_l.astype(jnp.float32) * m_free).astype(g_l.dtype)
                h0_leaves.append(h_i)
                xi_leaves.append(xi_i)
                gf_leaves.append(gf_i)
                gtl1_leaves.append((-h_i * xi_i.astype(jnp.float32)).astype(xi_i.dtype))
                gtd_leaves.append((-h_i * gf_i.astype(jnp.float32)).astype(gf_i.dtype))

            free_total = jnp.sum(jnp.stack(free_count_leaves))
            return (
                v_next,
                jax.tree_util.tree_unflatten(treedef, h0_leaves),
                jax.tree_util.tree_unflatten(treedef, xi_leaves),
                jax.tree_util.tree_unflatten(treedef, gf_leaves),
                jax.tree_util.tree_unflatten(treedef, gtl1_leaves),
                jax.tree_util.tree_unflatten(treedef, gtd_leaves),
                free_total,
            )

        self._update_v_and_diag_jit = jax.jit(
            _update_v_and_diag_fn,
            out_shardings=(
                param_sharding,
                param_sharding,
                param_sharding,
                param_sharding,
                param_sharding,
                param_sharding,
                self.replicated,
            ),
            donate_argnums=(2,),
        )

        def _loop1_step_fn(q, s_i, y_i, rho_i):
            alpha_i = rho_i * _subspace_vdot(s_i, q)
            q_next = _subspace_add_scaled(q, -alpha_i, y_i)
            return q_next, alpha_i

        def _loop2_step_fn(r, s_i, y_i, rho_i, alpha_i):
            beta_i = rho_i * _subspace_vdot(y_i, r)
            return _subspace_add_scaled(r, alpha_i - beta_i, s_i)

        self._loop1_first_jit = jax.jit(
            _loop1_step_fn, out_shardings=(param_sharding, self.replicated)
        )
        self._loop1_donate_jit = jax.jit(
            _loop1_step_fn,
            out_shardings=(param_sharding, self.replicated),
            donate_argnums=(0,),
        )
        self._loop2_step_jit = jax.jit(
            _loop2_step_fn, out_shardings=param_sharding, donate_argnums=(0,)
        )
        self._apply_h0_jit = jax.jit(
            lambda q, h0: jax.tree_util.tree_map(
                lambda qi, hi: (hi * qi.astype(jnp.float32)).astype(qi.dtype), q, h0
            ),
            out_shardings=param_sharding,
            donate_argnums=(0,),
        )

        def _finalize_dir_fn(r, ref_grad, diag_fallback, params, scales, lr_mult_arr):
            p_leaves, treedef = jax.tree_util.tree_flatten(params)
            r_leaves = jax.tree_util.tree_leaves(r)
            s_leaves = _s_leaves_for(params, scales)
            d_raw_leaves = [
                (-ri.astype(jnp.float32) * _free_mask_leaf(pi, si)).astype(pi.dtype)
                if m
                else jnp.zeros_like(pi)
                for pi, si, ri, m in zip(
                    p_leaves, s_leaves, r_leaves, _m_iter_for(p_leaves)
                )
            ]
            d_raw = jax.tree_util.tree_unflatten(treedef, d_raw_leaves)
            slope = _subspace_vdot(ref_grad, d_raw)
            d_valid = tree_where(slope < 0.0, d_raw, diag_fallback)
            if max_qn_gain > 0.0:
                d_norm = jnp.sqrt(jnp.maximum(_subspace_vdot(d_valid, d_valid), 0.0))
                fb_norm = jnp.sqrt(
                    jnp.maximum(_subspace_vdot(diag_fallback, diag_fallback), 0.0)
                )
                cap = jnp.asarray(max_qn_gain, jnp.float32) * fb_norm
                gain = jnp.minimum(1.0, cap / (d_norm + 1e-12))
            else:
                gain = jnp.asarray(1.0, jnp.float32)
            tot = lr_mult_arr * gain
            return jax.tree_util.tree_map(
                lambda di: (tot.astype(di.dtype) * di).astype(di.dtype), d_valid
            )

        self._finalize_dir_jit = jax.jit(
            _finalize_dir_fn, out_shardings=param_sharding, donate_argnums=(0,)
        )
        self._scale_jit = jax.jit(
            lambda alpha, x: jax.tree_util.tree_map(
                lambda t: (jnp.asarray(alpha, dtype=t.dtype) * t).astype(t.dtype), x
            ),
            out_shardings=param_sharding,
        )

        def _kkt_combine_fn(
            params,
            grad,
            gtan_l1,
            gtan_data,
            dqn_l1,
            dqn_data,
            headroom_arr,
            enforce_arr,
        ):
            s_data_qn = -_subspace_vdot(grad, dqn_data)
            s_data_tan = -_subspace_vdot(grad, gtan_data)
            c_l1_qn = _subspace_vdot(grad, dqn_l1)
            c_l1_tan = _subspace_vdot(grad, gtan_l1)

            pos_h = jnp.maximum(headroom_arr, 0.0)
            neg_h = jnp.minimum(headroom_arr, 0.0)
            inward_qn = jnp.where(
                pos_h < 0.02 * jnp.maximum(s_data_qn, 1e-12),
                jnp.minimum(0.08 * jnp.maximum(s_data_qn, 0.0), 0.004),
                0.0,
            )
            inward_tan = jnp.where(
                pos_h < 0.02 * jnp.maximum(s_data_tan, 1e-12),
                jnp.minimum(0.08 * jnp.maximum(s_data_tan, 0.0), 0.004),
                0.0,
            )
            b_qn = 0.35 * pos_h + neg_h - inward_qn
            b_tan = 0.35 * pos_h + neg_h - inward_tan

            lam_qn = jnp.where(
                enforce_arr & (s_data_qn > 1e-20),
                jnp.maximum(0.0, c_l1_qn - b_qn) / (s_data_qn + 1e-20),
                0.0,
            )
            lam_tan = jnp.where(
                enforce_arr & (s_data_tan > 1e-20),
                jnp.maximum(0.0, c_l1_tan - b_tan) / (s_data_tan + 1e-20),
                0.0,
            )
            d_qn = tree_add_scaled(dqn_l1, lam_qn, dqn_data)
            g_tan = tree_add_scaled(gtan_l1, lam_tan, gtan_data)

            xi_sign = jax.tree_util.tree_map(
                lambda p: jnp.sign(p.astype(jnp.float32)), params
            )
            l1_slope_qn = _subspace_vdot(xi_sign, d_qn)
            return g_tan, d_qn, b_qn, lam_qn, l1_slope_qn

        self._kkt_combine_jit = jax.jit(
            _kkt_combine_fn,
            out_shardings=(
                param_sharding,
                param_sharding,
                self.replicated,
                self.replicated,
                self.replicated,
            ),
        )

        def _project_active_region(params, cand_nd, scales):
            if self.region is None:
                return cand_nd
            if m_leaves is None:
                reg_state = scales if (qtype == "int8" and scales is not None) else ()
                return self.region.project(params, cand_nd, reg_state)
            p_flat, treedef = jax.tree_util.tree_flatten(params)
            c_flat = jax.tree_util.tree_leaves(cand_nd)
            s_flat = _s_leaves_for(params, scales)
            p_act = tuple(p_l for p_l, m in zip(p_flat, m_leaves) if m)
            c_act = tuple(c_l for c_l, m in zip(c_flat, m_leaves) if m)
            reg_state = (
                tuple(s_l for s_l, m in zip(s_flat, m_leaves) if m)
                if (qtype == "int8" and scales is not None)
                else ()
            )
            proj_iter = iter(self.region.project(p_act, c_act, reg_state))
            merged = [next(proj_iter) if m else p_l for p_l, m in zip(p_flat, m_leaves)]
            return jax.tree_util.tree_unflatten(treedef, merged)

        def _build_candidate_fn(
            params, grad, g_tan, d_qn, t_arr, b_budget_arr, enforce_arr, scales
        ):
            d_t = self.path.offset(t_arr, g_tan, d_qn)
            budget_t = t_arr * b_budget_arr

            p_leaves, treedef = jax.tree_util.tree_flatten(params)
            g_leaves = jax.tree_util.tree_leaves(grad)
            s_leaves = _s_leaves_for(params, scales)
            dt_leaves = jax.tree_util.tree_leaves(d_t)
            m_iter = _m_iter_for(p_leaves)

            gf_leaves = [
                g_l.astype(jnp.float32) * _free_mask_leaf(p_l, s_l)
                if m
                else jnp.zeros((), dtype=jnp.float32)
                for p_l, s_l, g_l, m in zip(p_leaves, s_leaves, g_leaves, m_iter)
            ]
            c_raw_parts = [
                jax.lax.with_sharding_constraint(
                    jnp.vdot(gf_l, dt_l.astype(jnp.float32)), self.replicated
                )
                for gf_l, dt_l, m in zip(gf_leaves, dt_leaves, m_iter)
                if m
            ]
            gg_parts = [
                jax.lax.with_sharding_constraint(jnp.vdot(gf_l, gf_l), self.replicated)
                for gf_l, m in zip(gf_leaves, m_iter)
                if m
            ]
            c_raw = jnp.sum(jnp.stack(c_raw_parts), dtype=jnp.float32)
            gg_free = jnp.sum(jnp.stack(gg_parts), dtype=jnp.float32)
            nd_coeff = jnp.where(
                enforce_arr & (gg_free > 1e-20),
                jnp.maximum(0.0, c_raw - budget_t) / (gg_free + 1e-20),
                0.0,
            )
            cand_nd_leaves = [
                (
                    p_l.astype(jnp.float32) + dt_l.astype(jnp.float32) - nd_coeff * gf_l
                ).astype(p_l.dtype)
                if m
                else p_l
                for p_l, dt_l, gf_l, m in zip(p_leaves, dt_leaves, gf_leaves, m_iter)
            ]
            cand_nd = jax.tree_util.tree_unflatten(treedef, cand_nd_leaves)
            cand_reg = _project_active_region(params, cand_nd, scales)
            c_reg_leaves = jax.tree_util.tree_leaves(cand_reg)

            pos_parts = []
            neg_parts = []
            for p_l, c_l, g_l, m in zip(p_leaves, c_reg_leaves, g_leaves, m_iter):
                if not m:
                    continue
                prod = g_l.astype(jnp.float32) * (
                    c_l.astype(jnp.float32) - p_l.astype(jnp.float32)
                )
                pos_parts.append(
                    jax.lax.with_sharding_constraint(
                        jnp.sum(jnp.maximum(prod, 0.0), dtype=jnp.float32),
                        self.replicated,
                    )
                )
                neg_parts.append(
                    jax.lax.with_sharding_constraint(
                        jnp.sum(jnp.maximum(-prod, 0.0), dtype=jnp.float32),
                        self.replicated,
                    )
                )
            p_pos = jnp.sum(jnp.stack(pos_parts))
            p_neg = jnp.sum(jnp.stack(neg_parts))
            allowed_pos = jnp.maximum(0.0, p_neg + budget_t)
            gamma_pos = jnp.where(
                enforce_arr & (p_pos > allowed_pos),
                jnp.clip(allowed_pos / (p_pos + 1e-20), 0.0, 1.0),
                1.0,
            )

            out_leaves = []
            for p_l, c_l, g_l, m in zip(p_leaves, c_reg_leaves, g_leaves, m_iter):
                if not m:
                    out_leaves.append(p_l)
                    continue
                pf = p_l.astype(jnp.float32)
                cf = c_l.astype(jnp.float32)
                sf = cf - pf
                uphill = (g_l.astype(jnp.float32) * sf) > 0.0
                out = jnp.where(uphill, pf + gamma_pos * sf, cf)
                out_leaves.append(out.astype(p_l.dtype))

            return jax.tree_util.tree_unflatten(treedef, out_leaves)

        self._build_candidate_jit = jax.jit(
            _build_candidate_fn, out_shardings=param_sharding
        )

        def _restoration_candidate_fn(params, d_data, scale_arr, scales):
            raw = _subspace_add_scaled(params, scale_arr, d_data)
            return _project_active_region(params, raw, scales)

        self._restoration_candidate_jit = jax.jit(
            _restoration_candidate_fn, out_shardings=param_sharding
        )

        def _final_snap_candidate_fn(params, grad, mult_arr, scales):
            gnorm_sq = _subspace_vdot(grad, grad)
            rms_g = jnp.sqrt(jnp.maximum(gnorm_sq / n_active_f32, 0.0))
            use_nearest_for_sens = mult_arr < 0.0
            eff_mult = jnp.where(
                mult_arr < -1.5,
                0.0,
                jnp.where(mult_arr < 0.0, 0.25, mult_arr),
            )
            thresh = eff_mult * (rms_g + 1e-20)

            def _snap_leaf(p_l, s_l, g_l):
                pf = p_l.astype(jnp.float32)
                gf = g_l.astype(jnp.float32)
                q_lo, q_hi = half_quant_bounds(
                    pf,
                    qtype=qtype,
                    bits=qbits,
                    step=qstep,
                    lo=qlo,
                    hi=qhi,
                    scale=s_l,
                )
                on_b = q_lo == q_hi
                q_inner = jnp.where(pf >= 0.0, q_lo, q_hi)
                q_outer = jnp.where(pf >= 0.0, q_hi, q_lo)
                q_near = jnp.where((pf - q_lo) <= (q_hi - pf), q_lo, q_hi)
                d_loss_inner = gf * (q_inner - pf)
                pick_inner = jnp.where(
                    mult_arr < -1.5,
                    False,
                    jnp.where(
                        use_nearest_for_sens,
                        jnp.abs(gf) <= thresh,
                        (d_loss_inner <= 0.0) | (jnp.abs(gf) <= thresh),
                    ),
                )
                fallback_q = jnp.where(use_nearest_for_sens, q_near, q_outer)
                snapped = jnp.where(pick_inner, q_inner, fallback_q)
                return jnp.where(on_b, q_lo, snapped).astype(p_l.dtype)

            p_leaves, treedef = jax.tree_util.tree_flatten(params)
            g_leaves = jax.tree_util.tree_leaves(grad)
            s_leaves = _s_leaves_for(params, scales)
            snapped_leaves = [
                _snap_leaf(p_l, s_l, g_l) if m else p_l
                for p_l, s_l, g_l, m in zip(
                    p_leaves, s_leaves, g_leaves, _m_iter_for(p_leaves)
                )
            ]
            return jax.tree_util.tree_unflatten(treedef, snapped_leaves)

        self._final_snap_candidate_jit = jax.jit(
            _final_snap_candidate_fn, out_shardings=param_sharding
        )

        def _lbfgs_pair_fn(params, new_params, grad, new_grad):
            p_leaves, treedef = jax.tree_util.tree_flatten(params)
            np_leaves = jax.tree_util.tree_leaves(new_params)
            g_leaves = jax.tree_util.tree_leaves(grad)
            ng_leaves = jax.tree_util.tree_leaves(new_grad)
            m_iter = _m_iter_for(p_leaves)

            s_leaves = []
            y_leaves = []
            for p_l, np_l, g_l, ng_l, m in zip(
                p_leaves, np_leaves, g_leaves, ng_leaves, m_iter
            ):
                if not m:
                    s_leaves.append(jnp.zeros((), dtype=jnp.float32))
                    y_leaves.append(jnp.zeros((), dtype=jnp.float32))
                    continue
                s_dt = (
                    jnp.bfloat16
                    if np_l.dtype == jnp.bfloat16 or np_l.size >= 4096
                    else np_l.dtype
                )
                y_dt = (
                    jnp.bfloat16
                    if ng_l.dtype == jnp.bfloat16 or ng_l.size >= 4096
                    else ng_l.dtype
                )
                s_leaves.append((np_l - p_l).astype(s_dt))
                y_leaves.append((ng_l - g_l).astype(y_dt))

            s = jax.tree_util.tree_unflatten(treedef, s_leaves)
            y = jax.tree_util.tree_unflatten(treedef, y_leaves)
            ys = _subspace_vdot(y, s)
            yy = _subspace_vdot(y, y)
            ss = _subspace_vdot(s, s)
            return s, y, ys, yy, ss

        self._lbfgs_pair_jit = jax.jit(
            _lbfgs_pair_fn,
            out_shardings=(
                pair_sharding,
                pair_sharding,
                self.replicated,
                self.replicated,
                self.replicated,
            ),
        )
        self._compiled = True

    def _lr_multiplier(self, step_count: int) -> float:
        if not self.cfg.use_lr_schedule:
            return 1.0
        progress = min(1.0, max(0.0, step_count / float(self.total_steps)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    def _eval_l1_and_bfrac(self, p, scales) -> tuple[float, float]:
        l1_vec, onb_vec = self._l1_and_bfrac_jit(p, scales)
        l1_tot = float(np.sum(np.asarray(l1_vec, dtype=np.float64), dtype=np.float64))
        onb_tot = float(np.sum(np.asarray(onb_vec, dtype=np.float64), dtype=np.float64))
        return l1_tot, min(1.0, max(0.0, onb_tot / float(self.target_num_params)))

    def _two_loop_apply(
        self, vec, ref_grad, diag_fallback, h0_diag, params, scales, pairs, lr_mult_arr
    ):
        if not pairs:
            return self._scale_jit(lr_mult_arr, diag_fallback)
        q = vec
        alphas = []
        for idx, (s_i, y_i, rho_arr) in enumerate(pairs):
            step_l1 = self._loop1_first_jit if idx == 0 else self._loop1_donate_jit
            q, alpha_i = step_l1(q, s_i, y_i, rho_arr)
            alphas.append(alpha_i)
        r = self._apply_h0_jit(q, h0_diag)
        for (s_i, y_i, rho_arr), alpha_i in zip(reversed(pairs), reversed(alphas)):
            r = self._loop2_step_jit(r, s_i, y_i, rho_arr, alpha_i)
        return self._finalize_dir_jit(
            r, ref_grad, diag_fallback, params, scales, lr_mult_arr
        )

    def _update_lbfgs_history(
        self,
        ost: ShardedLBFGSState,
        params,
        new_params,
        grad,
        new_grad,
        accepted: bool,
    ) -> ShardedLBFGSState:
        if not accepted or ost.history_size <= 0:
            return ost
        s, y, ys_arr, yy_arr, ss_arr = self._lbfgs_pair_jit(
            params, new_params, grad, new_grad
        )
        ys, yy, ss = float(ys_arr), float(yy_arr), float(ss_arr)
        eps = 1e-10
        if ys > eps * ((yy * ss + eps) ** 0.5):
            rho_arr = jax.device_put(
                jnp.asarray(1.0 / ys, jnp.float32), self.replicated
            )
            ost.pairs.appendleft((s, y, rho_arr))
            while len(ost.pairs) > ost.history_size:
                old = ost.pairs.pop()
                del old
            if yy > 0.0:
                ost.gamma = ys / yy
        else:
            del s, y
        return ost

    def init(
        self,
        params,
        macro_batch,
        *,
        warm_precond: tuple[Any, int] | None = None,
    ) -> HostOWLQuantState:
        if not self._compiled:
            self._compile_kernels(params)
        quant_scales = None
        if self.qtype == "int8":
            if self._compute_int8_scales_jit is None:
                self._compute_int8_scales_jit = make_compute_int8_scales_jit(
                    self.param_sharding,
                    params,
                    self.mesh,
                    target_mask=self.target_mask,
                )
            quant_scales = self._compute_int8_scales_jit(params)

        val, grad = self._vg_jit(self._clone_params_jit(params), macro_batch)
        if warm_precond is not None and warm_precond[0] is not None:
            v_init = jax.device_put(
                jax.tree_util.tree_map(
                    lambda x: x.astype(jnp.float32), warm_precond[0]
                ),
                self.param_sharding,
            )
            init_step = max(0, int(warm_precond[1]))
        else:
            v_init = self._zeros_f32_jit(params)
            init_step = 0
        ost = ShardedLBFGSState(
            history_size=int(self.cfg.history_size), v=v_init, step=init_step
        )
        _, gnorm = self._finite_and_norm_jit(grad)
        l1_norm, bfrac = self._eval_l1_and_bfrac(params, quant_scales)
        ref_loss = float(val)
        return HostOWLQuantState(
            value=ref_loss,
            grad=grad,
            oracle_state=ost,
            ref_train_loss=ref_loss,
            loss_cap=ref_loss + self.no_worse_tol,
            l1_norm=l1_norm,
            boundary_frac=bfrac,
            step_size=1.0,
            error=float(gnorm),
            num_evals=1,
            step_count=0,
            quant_scales=quant_scales,
        )

    def get_quant_scales(self, state: HostOWLQuantState) -> Any:
        return state.quant_scales

    def get_target_mask(self) -> Any:
        return self.target_mask

    def export_preconditioner(self, state: HostOWLQuantState) -> tuple[Any, int] | None:
        if state.oracle_state.v is not None:
            return state.oracle_state.v, int(state.oracle_state.step)
        return None

    def refresh(
        self, params, state: HostOWLQuantState, macro_batch
    ) -> HostOWLQuantState:
        val, grad = self._vg_jit(self._clone_params_jit(params), macro_batch)
        _, gnorm = self._finite_and_norm_jit(grad)
        if self.cfg.clear_lbfgs_on_refresh:
            state.oracle_state.pairs.clear()
        l1_norm, bfrac = self._eval_l1_and_bfrac(params, state.quant_scales)
        ref_loss = float(val)
        return HostOWLQuantState(
            value=ref_loss,
            grad=grad,
            oracle_state=state.oracle_state,
            ref_train_loss=ref_loss,
            loss_cap=ref_loss + self.no_worse_tol,
            l1_norm=l1_norm,
            boundary_frac=bfrac,
            step_size=1.0,
            error=float(gnorm),
            num_evals=state.num_evals + 1,
            step_count=state.step_count,
            quant_scales=state.quant_scales,
        )

    def step(
        self,
        params,
        state: HostOWLQuantState,
        macro_batch,
        *,
        will_refresh_next: bool = False,
        is_last_phase_step: bool = False,
    ):
        del will_refresh_next
        ost = state.oracle_state
        grad = state.grad
        scales = state.quant_scales
        lr_mult = self._lr_multiplier(state.step_count)
        lr_mult_arr = jnp.asarray(lr_mult, jnp.float32)
        step_t = jnp.asarray(ost.step + 1, jnp.int32)
        base_lr_arr = jnp.asarray(float(self.cfg.learning_rate), jnp.float32)

        if (
            self.region_mode == "half_quant"
            and self.boundary_mode == "sticky"
            and state.boundary_frac >= 0.99999
            and not is_last_phase_step
        ):
            new_state = HostOWLQuantState(
                value=state.value,
                grad=grad,
                oracle_state=ost,
                ref_train_loss=state.ref_train_loss,
                loss_cap=state.loss_cap,
                l1_norm=state.l1_norm,
                boundary_frac=state.boundary_frac,
                step_size=0.0,
                error=state.error,
                num_evals=state.num_evals,
                step_count=state.step_count + 1,
                quant_scales=scales,
            )
            metrics = {
                "loss": state.value,
                "grad_norm": state.error,
                "num_evals": state.num_evals,
                "step_size": 0.0,
                "ls_success": 1.0,
                "qn_slope": 0.0,
                "last_reduction": 0.0,
                "l1_reduction": 0.0,
                "kkt_lambda": 0.0,
                "loss_cap": state.loss_cap,
            }
            return params, new_state, metrics

        (
            v_next,
            h0_diag,
            xi_grad,
            grad_free,
            gtan_l1_unsched,
            gtan_data_unsched,
            free_total_arr,
        ) = self._update_v_and_diag_jit(
            params, grad, ost.v, step_t, base_lr_arr, scales
        )
        ost.v = v_next
        ost.step += 1
        free_total = float(free_total_arr)

        if free_total <= 0.0:
            del h0_diag, xi_grad, grad_free, gtan_l1_unsched, gtan_data_unsched
            new_state = HostOWLQuantState(
                value=state.value,
                grad=grad,
                oracle_state=ost,
                ref_train_loss=state.ref_train_loss,
                loss_cap=state.loss_cap,
                l1_norm=state.l1_norm,
                boundary_frac=state.boundary_frac,
                step_size=0.0,
                error=state.error,
                num_evals=state.num_evals,
                step_count=state.step_count + 1,
                quant_scales=scales,
            )
            metrics = {
                "loss": state.value,
                "grad_norm": state.error,
                "num_evals": state.num_evals,
                "step_size": 0.0,
                "ls_success": 1.0,
                "qn_slope": 0.0,
                "last_reduction": 0.0,
                "l1_reduction": 0.0,
                "kkt_lambda": 0.0,
                "loss_cap": state.loss_cap,
            }
            return params, new_state, metrics

        dqn_l1 = self._two_loop_apply(
            xi_grad,
            xi_grad,
            gtan_l1_unsched,
            h0_diag,
            params,
            scales,
            ost.pairs,
            lr_mult_arr,
        )
        dqn_data = self._two_loop_apply(
            grad_free,
            grad_free,
            gtan_data_unsched,
            h0_diag,
            params,
            scales,
            ost.pairs,
            lr_mult_arr,
        )
        gtan_l1 = self._scale_jit(lr_mult_arr, gtan_l1_unsched)
        gtan_data = self._scale_jit(lr_mult_arr, gtan_data_unsched)
        del h0_diag, xi_grad, grad_free, gtan_l1_unsched, gtan_data_unsched

        headroom = state.loss_cap - state.value
        enforce_arr = jnp.asarray(self.enforce_no_worse)
        g_tan, d_qn, b_qn_arr, lam_qn_arr, l1_slope_arr = self._kkt_combine_jit(
            params,
            grad,
            gtan_l1,
            gtan_data,
            dqn_l1,
            dqn_data,
            jnp.asarray(headroom, jnp.float32),
            enforce_arr,
        )
        del gtan_l1, gtan_data, dqn_l1
        kkt_lambda = float(lam_qn_arr)
        l1_slope = float(l1_slope_arr)

        max_iter = max(1, int(self.cfg.ls_max_iter))
        max_step = float(self.cfg.max_t)
        cur_t = float(state.step_size) if self.cfg.remember_step_size else 1.0
        cur_t = min(max(cur_t, 0.25), max_step)
        evals = 0

        best_t = 0.0
        best_v = state.value
        best_g = grad
        best_gnorm = state.error
        best_l1 = state.l1_norm
        best_bfrac = state.boundary_frac
        accepted = False
        used_restoration = False
        restoration_scale = 0.25

        def _offload_grad(g_tree):
            if g_tree is None or g_tree is grad:
                return g_tree
            leaves = jax.tree_util.tree_leaves(g_tree)
            if leaves and isinstance(leaves[0], jax.Array):
                return jax.device_get(g_tree)
            return g_tree

        def _restore_grad(g_tree):
            if g_tree is None or g_tree is grad:
                return g_tree
            leaves = jax.tree_util.tree_leaves(g_tree)
            if leaves and not isinstance(leaves[0], jax.Array):
                return jax.device_put(g_tree, self.param_sharding)
            return g_tree

        for _ in range(max_iter):
            t_arr = jnp.asarray(cur_t, jnp.float32)
            cand = self._build_candidate_jit(
                params, grad, g_tan, d_qn, t_arr, b_qn_arr, enforce_arr, scales
            )
            cand_l1, cand_bfrac = self._eval_l1_and_bfrac(cand, scales)
            v_arr, g_arr = self._vg_jit(cand, macro_batch)
            del cand
            evals += 1
            cand_v = float(v_arr)
            g_ok, gnorm_arr = self._finite_and_norm_jit(g_arr)
            ok = math.isfinite(cand_v) and bool(g_ok)

            if self.enforce_no_worse:
                eff_cap = (
                    max(state.loss_cap, state.value)
                    if state.value > state.loss_cap
                    else state.loss_cap
                )
                feasible = ok and (cand_v <= eff_cap + 1e-6)
            else:
                feasible = ok

            l1_drop = state.l1_norm - cand_l1
            bfrac_gain = cand_bfrac - state.boundary_frac
            goal_ok = (l1_drop > 1e-9 * max(1.0, state.l1_norm)) or (bfrac_gain > 1e-7)

            if feasible and goal_ok:
                if best_g is not grad:
                    del best_g
                best_t = cur_t
                best_v = cand_v
                best_g = g_arr
                best_gnorm = float(gnorm_arr)
                best_l1 = cand_l1
                best_bfrac = cand_bfrac
                accepted = True
                break

            del g_arr
            cur_t *= 0.5

        if not accepted and self.enforce_no_worse:
            fb_cand = self._restoration_candidate_jit(
                params, dqn_data, jnp.asarray(restoration_scale, jnp.float32), scales
            )
            fb_l1, fb_bfrac = self._eval_l1_and_bfrac(fb_cand, scales)
            fb_v_arr, fb_g = self._vg_jit(fb_cand, macro_batch)
            del fb_cand
            evals += 1
            fb_v = float(fb_v_arr)
            fb_g_ok, fb_gnorm_arr = self._finite_and_norm_jit(fb_g)
            if (
                math.isfinite(fb_v)
                and bool(fb_g_ok)
                and fb_v <= max(state.loss_cap, state.value)
                and (fb_v < state.value - 1e-6 or fb_bfrac > state.boundary_frac + 1e-7)
            ):
                best_t = restoration_scale
                best_v = fb_v
                best_g = fb_g
                best_gnorm = float(fb_gnorm_arr)
                best_l1 = fb_l1
                best_bfrac = fb_bfrac
                accepted = True
                used_restoration = True
            else:
                del fb_g

        if accepted:
            if used_restoration:
                best_p = self._restoration_candidate_jit(
                    params,
                    dqn_data,
                    jnp.asarray(restoration_scale, jnp.float32),
                    scales,
                )
            else:
                best_p = self._build_candidate_jit(
                    params,
                    grad,
                    g_tan,
                    d_qn,
                    jnp.asarray(best_t, jnp.float32),
                    b_qn_arr,
                    enforce_arr,
                    scales,
                )
        else:
            best_p = params

        del g_tan, d_qn, dqn_data
        best_g = _restore_grad(best_g)

        if (
            is_last_phase_step
            and self.final_snap
            and self.region_mode == "half_quant"
            and best_bfrac < 1.0
        ):
            snap_mults = (
                (1e9, 2.0, 0.75, 0.25, 0.0, -1.0, -2.0)
                if self.enforce_no_worse
                else (1e9,)
            )
            best_g = _offload_grad(best_g)
            for mult in snap_mults:
                s_cand = self._final_snap_candidate_jit(
                    best_p,
                    _restore_grad(best_g),
                    jnp.asarray(mult, jnp.float32),
                    scales,
                )
                s_v = float(self._loss_jit(s_cand, macro_batch))
                evals += 1
                within_cap = (not self.enforce_no_worse) or (
                    s_v <= state.loss_cap + 1e-5
                )
                if math.isfinite(s_v) and within_cap:
                    s_l1, s_bfrac = self._eval_l1_and_bfrac(s_cand, scales)
                    s_v_arr, s_g = self._vg_jit(
                        self._clone_params_jit(s_cand), macro_batch
                    )
                    evals += 1
                    _, s_gnorm_arr = self._finite_and_norm_jit(s_g)
                    if best_p is not params:
                        del best_p
                    if best_g is not grad:
                        del best_g
                    best_p = s_cand
                    best_v = float(s_v_arr)
                    best_g = s_g
                    best_gnorm = float(s_gnorm_arr)
                    best_l1 = s_l1
                    best_bfrac = s_bfrac
                    accepted = True
                    break
                del s_cand
            best_g = _restore_grad(best_g)

        ost = self._update_lbfgs_history(
            ost, params, best_p, grad, best_g, accepted and (best_p is not params)
        )

        l1_reduction = state.l1_norm - best_l1
        loss_reduction = state.value - best_v
        new_num_evals = state.num_evals + evals
        new_state = HostOWLQuantState(
            value=best_v,
            grad=best_g,
            oracle_state=ost,
            ref_train_loss=state.ref_train_loss,
            loss_cap=state.loss_cap,
            l1_norm=best_l1,
            boundary_frac=best_bfrac,
            step_size=best_t if accepted and best_t > 0.0 else 1.0,
            error=best_gnorm,
            num_evals=new_num_evals,
            step_count=state.step_count + 1,
            quant_scales=scales,
        )
        metrics = {
            "loss": best_v,
            "grad_norm": best_gnorm,
            "num_evals": new_num_evals,
            "step_size": best_t,
            "ls_success": 1.0 if accepted else 0.0,
            "qn_slope": l1_slope,
            "last_reduction": loss_reduction,
            "l1_reduction": l1_reduction,
            "kkt_lambda": kkt_lambda,
            "loss_cap": state.loss_cap,
        }
        return best_p, new_state, metrics


@dataclass
class HostPTQState:
    value: float
    ref_train_loss: float
    loss_cap: float
    error: float
    num_evals: int
    step_count: int = 0
    quant_scales: Any = None


class PTQRunner:
    """Direct Post-Training Quantization baselines: Round-to-Nearest (RTN) & Round-Toward-Zero (RTZ)."""

    is_host_stepped: bool = True

    def __init__(
        self,
        loss_fn: Callable,
        cfg: OptimizerConfig,
        mesh: Mesh,
        param_sharding: Any,
        params_like: Any = None,
    ):
        self.cfg = cfg
        self.mesh = mesh
        self.param_sharding = param_sharding
        self.replicated = NamedSharding(mesh, P())
        self._loss_jit = jax.jit(loss_fn, out_shardings=self.replicated)
        self._compute_int8_scales_jit = None
        self.target_mask: Any = None
        self._has_filter = bool(cfg.quant_include or cfg.quant_exclude)
        self._quant_jit = None

        qtype = cfg.quant_qtype
        self.qtype = qtype
        self.qbits = 8 if qtype == "int8" else int(cfg.quant_bits)
        self.qstep = cfg.quant_step
        self.qlo = float(cfg.quant_lo)
        self.qhi = float(cfg.quant_hi)
        mode = (cfg.ptq_mode or "rtn").lower()
        if mode not in ("rtn", "rtz"):
            raise ValueError(
                f"Unsupported ptq_mode {cfg.ptq_mode!r}; choose 'rtn' or 'rtz'."
            )
        self.mode = mode

        if params_like is not None or not self._has_filter:
            self._compile_quant(params_like)

    def _compile_quant(self, params_like: Any = None) -> None:
        m_leaves: list[bool] | None = None
        if self._has_filter and params_like is not None:
            self.target_mask = build_quant_target_mask(
                params_like, self.cfg.quant_include, self.cfg.quant_exclude
            )
            m_list = [bool(m) for m in jax.tree_util.tree_leaves(self.target_mask)]
            if not all(m_list):
                m_leaves = m_list
        else:
            self.target_mask = None

        q_fn = (
            round_toward_zero_half_quant if self.mode == "rtz" else round_to_half_quant
        )
        qtype, qbits, qstep, qlo, qhi = (
            self.qtype,
            self.qbits,
            self.qstep,
            self.qlo,
            self.qhi,
        )

        if m_leaves is None:
            self._quant_jit = jax.jit(
                lambda p, scales=None: q_fn(
                    p,
                    qtype=qtype,
                    bits=qbits,
                    step=qstep,
                    lo=qlo,
                    hi=qhi,
                    scales=scales,
                ),
                out_shardings=self.param_sharding,
            )
        else:

            def _selective_ptq(p, scales=None):
                p_leaves, treedef = jax.tree_util.tree_flatten(p)
                s_leaves = (
                    jax.tree_util.tree_leaves(scales)
                    if (qtype == "int8" and scales is not None)
                    else [None] * len(p_leaves)
                )
                out = [
                    q_fn(
                        p_l,
                        qtype=qtype,
                        bits=qbits,
                        step=qstep,
                        lo=qlo,
                        hi=qhi,
                        scales=s_l,
                    )
                    if m
                    else p_l
                    for p_l, s_l, m in zip(p_leaves, s_leaves, m_leaves)
                ]
                return jax.tree_util.tree_unflatten(treedef, out)

            self._quant_jit = jax.jit(_selective_ptq, out_shardings=self.param_sharding)

    def init(
        self,
        params,
        macro_batch,
        *,
        warm_precond: tuple[Any, int] | None = None,
    ) -> HostPTQState:
        del warm_precond
        if self._quant_jit is None:
            self._compile_quant(params)
        quant_scales = None
        if self.qtype == "int8":
            if self._compute_int8_scales_jit is None:
                self._compute_int8_scales_jit = make_compute_int8_scales_jit(
                    self.param_sharding,
                    params,
                    self.mesh,
                    target_mask=self.target_mask,
                )
            quant_scales = self._compute_int8_scales_jit(params)
        val = float(self._loss_jit(params, macro_batch))
        return HostPTQState(
            value=val,
            ref_train_loss=val,
            loss_cap=val + float(self.cfg.no_worse_tol),
            error=0.0,
            num_evals=1,
            step_count=0,
            quant_scales=quant_scales,
        )

    def get_quant_scales(self, state: HostPTQState) -> Any:
        return state.quant_scales

    def get_target_mask(self) -> Any:
        return self.target_mask

    def refresh(self, params, state: HostPTQState, macro_batch) -> HostPTQState:
        val = float(self._loss_jit(params, macro_batch))
        return HostPTQState(
            value=val,
            ref_train_loss=val,
            loss_cap=val + float(self.cfg.no_worse_tol),
            error=0.0,
            num_evals=state.num_evals + 1,
            step_count=state.step_count,
            quant_scales=state.quant_scales,
        )

    def step(
        self,
        params,
        state: HostPTQState,
        macro_batch,
        *,
        will_refresh_next: bool = False,
        is_last_phase_step: bool = False,
    ):
        del will_refresh_next, is_last_phase_step
        if state.step_count == 0:
            q_params = self._quant_jit(params, state.quant_scales)
            new_val = float(self._loss_jit(q_params, macro_batch))
            new_evals = state.num_evals + 1
        else:
            q_params = params
            new_val = state.value
            new_evals = state.num_evals
        feasible = new_val <= state.loss_cap + 1e-6
        new_state = HostPTQState(
            value=new_val,
            ref_train_loss=state.ref_train_loss,
            loss_cap=state.loss_cap,
            error=0.0,
            num_evals=new_evals,
            step_count=state.step_count + 1,
            quant_scales=state.quant_scales,
        )
        metrics = {
            "loss": new_val,
            "grad_norm": 0.0,
            "num_evals": new_evals,
            "step_size": 1.0,
            "ls_success": 1.0 if feasible else 0.0,
            "qn_slope": 0.0,
            "last_reduction": state.value - new_val,
            "loss_cap": state.loss_cap,
        }
        return q_params, new_state, metrics
