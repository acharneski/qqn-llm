"""Orbax checkpoint save and restore helpers with bfloat16, float16, & true int8 packing."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from qqn_jax.regions.half_quantization import compute_int8_per_channel_scales

_INT8_KEY = "__q_int8__"
_SCALE_KEY = "__q_scale__"


def _pack_int8_tree(
    params: Any, scales: Any = None, quant_mask: Any = None
) -> tuple[Any, int, int]:
    """Pack targeted leaves into ``{"__q_int8__": int8, "__q_scale__": float32}`` and keep others in ``bfloat16``."""
    p_leaves, treedef = jax.tree_util.tree_flatten(params)
    n_leaves = len(p_leaves)

    if quant_mask is not None:
        m_leaves = [bool(m) for m in jax.tree_util.tree_leaves(quant_mask)]
    elif scales is not None:
        s_check = jax.tree_util.tree_flatten(
            scales, is_leaf=lambda x: x is None
        )[0]
        if len(s_check) == n_leaves and any(s is None for s in s_check):
            m_leaves = [s is not None for s in s_check]
        else:
            m_leaves = [True] * n_leaves
    else:
        m_leaves = [True] * n_leaves

    if scales is not None:
        s_leaves = jax.tree_util.tree_flatten(
            scales, is_leaf=lambda x: x is None
        )[0]
    else:
        s_leaves = [None] * n_leaves

    packed_leaves = []
    q_params_count = 0
    bf16_params_count = 0
    for p, m, s in zip(p_leaves, m_leaves, s_leaves):
        if m:
            eff_s = compute_int8_per_channel_scales(p) if s is None else s
            sf = jnp.maximum(eff_s.astype(jnp.float32), 1e-30)
            q_i8 = jnp.clip(
                jnp.round(p.astype(jnp.float32) / sf), -127.0, 127.0
            ).astype(jnp.int8)
            packed_leaves.append({_INT8_KEY: q_i8, _SCALE_KEY: sf})
            q_params_count += int(p.size)
        else:
            packed_leaves.append(p.astype(jnp.bfloat16))
            bf16_params_count += int(p.size)

    return (
        jax.tree_util.tree_unflatten(treedef, packed_leaves),
        q_params_count,
        bf16_params_count,
    )


_FUSED_DEQUANT_CACHE: dict[Any, Any] = {}


def _get_fused_dequant_fn(out_dtype: Any):
    """Return a JIT-fused ``(int8, float32) -> out_dtype`` kernel with zero fp32 HBM temp."""
    fn = _FUSED_DEQUANT_CACHE.get(out_dtype)
    if fn is None:

        @jax.jit
        def _dequant_fused(q_i8, scale):
            return (q_i8.astype(jnp.float32) * scale.astype(jnp.float32)).astype(
                out_dtype
            )

        _FUSED_DEQUANT_CACHE[out_dtype] = _dequant_fused
        fn = _dequant_fused
    return fn


def _unpack_int8_tree(
    tree: Any,
    *,
    out_dtype: Any = jnp.float32,
    sharding: jax.sharding.Sharding | None = None,
) -> Any:
    """Recursively unpack ``{"__q_int8__", "__q_scale__"}`` subtrees leaf-by-leaf.

    Uses a JIT-fused dequantization kernel so large tensors (such as Gemma 4's
    2.35B-param ``per_layer_embeddings``, 8.75 GiB in ``float32``) never materialize
    an intermediate ``float32`` buffer in GPU HBM, keeping peak VRAM under ~11 GiB
    for 4.65B models on 24 GiB single-GPU servers (``g6.xlarge`` / ``g5.xlarge``).
    """
    if isinstance(tree, dict):
        if _INT8_KEY in tree and _SCALE_KEY in tree and len(tree) == 2:
            q_i8 = tree.pop(_INT8_KEY)
            scale = tree.pop(_SCALE_KEY)
            fused_fn = _get_fused_dequant_fn(out_dtype)
            if sharding is not None:
                q_dev = (
                    q_i8
                    if getattr(q_i8, "sharding", None) == sharding
                    else jax.device_put(q_i8, sharding)
                )
                s_dev = (
                    scale
                    if getattr(scale, "sharding", None) == sharding
                    else jax.device_put(scale, sharding)
                )
                del q_i8, scale
                out = fused_fn(q_dev, s_dev)
                out.block_until_ready()
                del q_dev, s_dev
                return out
            out = fused_fn(q_i8, scale)
            del q_i8, scale
            return out
        result = {}
        for k in list(tree.keys()):
            v = tree.pop(k)
            result[k] = _unpack_int8_tree(v, out_dtype=out_dtype, sharding=sharding)
        return result
    if isinstance(tree, list):
        return [
            _unpack_int8_tree(v, out_dtype=out_dtype, sharding=sharding) for v in tree
        ]
    if isinstance(tree, tuple):
        items = [
            _unpack_int8_tree(v, out_dtype=out_dtype, sharding=sharding) for v in tree
        ]
        return type(tree)(*items) if hasattr(tree, "_fields") else tuple(items)
    if sharding is not None and hasattr(tree, "shape"):
        if (
            getattr(tree, "dtype", None) == out_dtype
            and getattr(tree, "sharding", None) == sharding
        ):
            return tree
        return jax.device_put(jnp.asarray(tree, dtype=out_dtype), sharding)
    if hasattr(tree, "astype") and hasattr(tree, "dtype") and tree.dtype != out_dtype:
        return tree.astype(out_dtype)
    return tree


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return total


def save_checkpoint(
    params: Any,
    ckpt_dir: str | Path,
    *,
    dtype: str | None = None,
    quant_scales: Any = None,
    quant_mask: Any = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a full parameter PyTree as an Orbax checkpoint.

    Supports ``dtype`` in ``{"bfloat16", "float16", "float32", "int8"}``:
      * ``"bfloat16"`` / ``"float16"``: 2 bytes/param (~9.30 GB for Gemma 4 E2B).
      * ``"int8"``: packs targeted weight tensors as true 1-byte ``jnp.int8`` plus
        per-channel ``float32`` scales, while keeping any unmasked sensitive layers
        (norms, embeddings, boundary layers) in native 2-byte ``bfloat16``.
    """
    path = Path(ckpt_dir).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    to_save = params
    q_params_count = 0
    bf16_params_count = 0
    if dtype == "bfloat16":
        to_save = jax.tree_util.tree_map(lambda x: x.astype(jnp.bfloat16), params)
    elif dtype == "float16":
        to_save = jax.tree_util.tree_map(lambda x: x.astype(jnp.float16), params)
    elif dtype == "float32":
        to_save = jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), params)
    elif dtype == "int8":
        to_save, q_params_count, bf16_params_count = _pack_int8_tree(
            params, scales=quant_scales, quant_mask=quant_mask
        )

    checkpointer = ocp.StandardCheckpointer()
    checkpointer.save(path, to_save, force=True)
    checkpointer.wait_until_finished()

    meta_out = dict(metadata or {})
    if dtype is not None:
        meta_out.setdefault("checkpoint_dtype", dtype)
    if dtype == "int8":
        tot_p = max(1, q_params_count + bf16_params_count)
        meta_out["quantized_params"] = q_params_count
        meta_out["unquantized_bf16_params"] = bf16_params_count
        meta_out["quantized_param_frac"] = round(q_params_count / tot_p, 6)
        meta_out["mixed_precision"] = bf16_params_count > 0
    meta_out["checkpoint_size_mb"] = round(_dir_size_bytes(path) / (1024.0 * 1024.0), 2)
    if metadata is not None or dtype == "int8":
        meta_file = path / "checkpoint_meta.json"
        meta_file.write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")

    return path


def restore_checkpoint(
    ckpt_dir: str | Path,
    target_params: Any = None,
    *,
    sharding: jax.sharding.Sharding | None = None,
    dequant_dtype: Any = jnp.float32,
) -> Any:
    """Restore a parameter PyTree from an Orbax checkpoint across any device topology.

    Transparently unpacks ``dtype="int8"`` per-channel quantized checkpoints back
    onto ``sharding`` while preserving single-device cross-topology restoration.
    """
    path = Path(ckpt_dir).resolve()
    if sharding is None:
        dev0 = jax.devices()[0]
        sharding = NamedSharding(Mesh(np.asarray([dev0]), ("fsdp",)), P())

    meta_file = path / "checkpoint_meta.json"
    is_int8_packed = False
    if meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            is_int8_packed = meta.get("checkpoint_dtype") == "int8"
        except Exception:
            pass

    target_with_sharding = None
    if target_params is not None and not is_int8_packed:

        def _with_sharding(leaf):
            if isinstance(leaf, jax.ShapeDtypeStruct) and leaf.sharding is None:
                return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=sharding)
            if (
                hasattr(leaf, "shape")
                and hasattr(leaf, "dtype")
                and getattr(leaf, "sharding", None) is None
            ):
                return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=sharding)
            return leaf

        target_with_sharding = jax.tree_util.tree_map(_with_sharding, target_params)

    # Stream directly onto the target device mesh (replicated `P()` fallback if `sharding`
    # carries a rank-specific PartitionSpec) rather than staging the entire 5.8-7.1 GiB
    # checkpoint in host CPU RAM — avoiding Linux OOM-kills on 16 GiB `g6.xlarge`/`g5.xlarge`
    # instances while staying well under ~10.9 GiB of 24 GiB GPU HBM during leaf-by-leaf pop.
    restore_sharding = sharding
    if is_int8_packed and getattr(sharding, "spec", P()) != P():
        mesh = getattr(sharding, "mesh", None)
        if mesh is not None:
            restore_sharding = NamedSharding(mesh, P())

    checkpointer = ocp.Checkpointer(ocp.StandardCheckpointHandler())
    try:
        restored = checkpointer.restore(
            path,
            args=ocp.args.StandardRestore(
                item=target_with_sharding,
                fallback_sharding=restore_sharding,
            ),
        )
    finally:
        checkpointer.close()
    gc.collect()

    unpacked = _unpack_int8_tree(
        restored,
        out_dtype=dequant_dtype,
        sharding=sharding if (is_int8_packed and target_params is None) else None,
    )
    del restored
    gc.collect()
    if target_params is not None and is_int8_packed:
        unpacked = jax.tree_util.tree_map(
            lambda x, ref: jax.device_put(
                x.astype(ref.dtype), getattr(ref, "sharding", None) or sharding
            ),
            unpacked,
            target_params,
        )
    return unpacked
