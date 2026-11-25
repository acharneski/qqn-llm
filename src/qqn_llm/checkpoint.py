"""Orbax checkpoint save and restore helpers with bfloat16, float16, & true int8 packing."""

from __future__ import annotations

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


def _pack_int8_tree(params: Any, scales: Any = None) -> Any:
    """Pack a parameter PyTree into ``{"__q_int8__": int8, "__q_scale__": float32}`` leaves."""
    eff_scales = (
        compute_int8_per_channel_scales(params) if scales is None else scales
    )

    def _pack_leaf(p, s):
        sf = jnp.maximum(s.astype(jnp.float32), 1e-30)
        q_i8 = jnp.clip(
            jnp.round(p.astype(jnp.float32) / sf), -127.0, 127.0
        ).astype(jnp.int8)
        return {_INT8_KEY: q_i8, _SCALE_KEY: sf}

    return jax.tree_util.tree_map(_pack_leaf, params, eff_scales)


def _unpack_int8_tree(tree: Any, out_dtype: Any = jnp.float32) -> Any:
    """Recursively unpack ``{"__q_int8__", "__q_scale__"}`` subtrees into dense arrays."""
    if isinstance(tree, dict):
        if _INT8_KEY in tree and _SCALE_KEY in tree and len(tree) == 2:
            q_i8 = tree[_INT8_KEY]
            scale = tree[_SCALE_KEY]
            return (q_i8.astype(jnp.float32) * scale.astype(jnp.float32)).astype(
                out_dtype
            )
        return {k: _unpack_int8_tree(v, out_dtype=out_dtype) for k, v in tree.items()}
    if isinstance(tree, list):
        return [_unpack_int8_tree(v, out_dtype=out_dtype) for v in tree]
    if isinstance(tree, tuple):
        items = [_unpack_int8_tree(v, out_dtype=out_dtype) for v in tree]
        return type(tree)(*items) if hasattr(tree, "_fields") else tuple(items)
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
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a full parameter PyTree as an Orbax checkpoint.

    Supports ``dtype`` in ``{"bfloat16", "float16", "float32", "int8"}``:
      * ``"bfloat16"`` / ``"float16"``: 2 bytes/param (~9.30 GB for Gemma 4 E2B).
      * ``"int8"``: packs each weight tensor as true 1-byte ``jnp.int8`` plus
        its per-channel ``float32`` scale (~4.66 GB for Gemma 4 E2B).
    """
    path = Path(ckpt_dir).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    to_save = params
    if dtype == "bfloat16":
        to_save = jax.tree_util.tree_map(lambda x: x.astype(jnp.bfloat16), params)
    elif dtype == "float16":
        to_save = jax.tree_util.tree_map(lambda x: x.astype(jnp.float16), params)
    elif dtype == "float32":
        to_save = jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), params)
    elif dtype == "int8":
        to_save = _pack_int8_tree(params, scales=quant_scales)

    checkpointer = ocp.StandardCheckpointer()
    checkpointer.save(path, to_save, force=True)
    checkpointer.wait_until_finished()

    meta_out = dict(metadata or {})
    if dtype is not None:
        meta_out.setdefault("checkpoint_dtype", dtype)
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

    checkpointer = ocp.Checkpointer(ocp.StandardCheckpointHandler())
    try:
        restored = checkpointer.restore(
            path,
            args=ocp.args.StandardRestore(
                item=target_with_sharding,
                fallback_sharding=sharding,
            ),
        )
    finally:
        checkpointer.close()

    unpacked = _unpack_int8_tree(restored, out_dtype=dequant_dtype)
    if target_params is not None and is_int8_packed:
        unpacked = jax.tree_util.tree_map(
            lambda x, ref: jax.device_put(
                x.astype(ref.dtype), getattr(ref, "sharding", None) or sharding
            ),
            unpacked,
            target_params,
        )
    return unpacked
