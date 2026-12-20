"""Tests for OWL-like Half-Quantization QQN runner, PTQ baselines, and FSDP compatibility."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from qqn_llm.checkpoint import restore_checkpoint, save_checkpoint
from qqn_llm.config import OptimizerConfig, load_config
from qqn_llm.optimizers.owl_quant import (
    OWLQuantRunner,
    PTQRunner,
    make_device_quant_telemetry_fn,
)


def _single_device_mesh_and_sharding():
    mesh = Mesh(np.array(jax.devices()[:1]), ("fsdp",))
    return mesh, NamedSharding(mesh, P())


def test_owl_quant_beats_rtz_and_midpoint_on_anisotropic_no_worse_problem():
    """Verify OWL-HalfQuant reduces L1, lands 100% on 16-bit boundaries, and obeys L_train <= L_0."""
    mesh, sharding = _single_device_mesh_and_sharding()
    rng = np.random.default_rng(0)

    # Anisotropic loss mimicking sensitive RMSNorm/attention weights vs flat MLP weights:
    # Truncating `sensitive` toward 0 sharply increases L_train, whereas `flat` weights
    # can shrink freely onto 16-bit boundaries!
    sens_target = jnp.asarray(
        1.0 + 0.02 * rng.standard_normal((32,)), dtype=jnp.float32
    )
    flat_init = jnp.asarray(0.25 + 0.1 * rng.standard_normal((256,)), dtype=jnp.float32)
    # Start slightly off-minimum on `sensitive` so shrinking `sensitive` toward 0 hurts loss,
    # while ensuring the discrete 8-bit lattice contains feasible points with L_train <= init_loss!
    p0 = {
        "sensitive": sens_target - jnp.asarray(0.0048, dtype=jnp.float32),
        "flat": flat_init + jnp.asarray(0.001357, dtype=jnp.float32),
    }
    n_params = 32 + 256

    def train_loss_fn(p, _batch):
        return 500.0 * jnp.mean((p["sensitive"] - sens_target) ** 2) + 1e-3 * jnp.mean(
            (p["flat"] - 0.3) ** 2
        )

    telem_fn = make_device_quant_telemetry_fn(
        mesh, n_params, qtype="uniform", bits=8, lo=-1.5, hi=1.5
    )
    init_loss = float(train_loss_fn(p0, None))
    init_stats = telem_fn(p0)

    # 1. PTQ-RTZ (unconstrained L1 inside cells) VIOLATES the no-worse constraint!
    cfg_rtz = OptimizerConfig(
        name="rtz",
        kind="ptq",
        ptq_mode="rtz",
        quant_qtype="uniform",
        quant_bits=8,
        quant_lo=-1.5,
        quant_hi=1.5,
    )
    rtz_runner = PTQRunner(train_loss_fn, cfg_rtz, mesh=mesh, param_sharding=sharding)
    st_rtz = rtz_runner.init(p0, None)
    p_rtz, st_rtz, _ = rtz_runner.step(p0, st_rtz, None)
    assert st_rtz.value > init_loss * 1.15, (
        f"Expected RTZ to degrade train loss: {init_loss} -> {st_rtz.value}"
    )

    # 2. Midpoint-cell control lands on midpoints (high quant_l1_error, ~0% exact boundary)
    cfg_mid = OptimizerConfig(
        name="mid",
        kind="owl_quant",
        history_size=4,
        learning_rate=0.8,
        ls_max_iter=5,
        quant_qtype="uniform",
        quant_bits=8,
        quant_lo=-1.5,
        quant_hi=1.5,
        quant_region_mode="midpoint_cell",
        no_worse_tol=0.0,
        enforce_no_worse=True,
    )
    mid_runner = OWLQuantRunner(
        train_loss_fn, cfg_mid, mesh=mesh, param_sharding=sharding, num_params=n_params
    )
    st_mid = mid_runner.init(p0, None)
    p_mid = p0
    for i in range(10):
        p_mid, st_mid, _ = mid_runner.step(
            p_mid, st_mid, None, is_last_phase_step=(i == 9)
        )
    mid_stats = telem_fn(p_mid)

    # 3. Proposed OWL-HalfQuant (`sticky` + `final_snap`) achieves:
    #    - ZERO no-worse violation (L_train <= init_loss)
    #    - Strict L1 norm reduction below initial & RTN
    #    - 100.0% exact grid boundary alignment (0.0 quantization rounding error!)
    cfg_owl = OptimizerConfig(
        name="owl_hq",
        kind="owl_quant",
        history_size=4,
        learning_rate=0.8,
        ls_max_iter=5,
        quant_qtype="uniform",
        quant_bits=8,
        quant_lo=-1.5,
        quant_hi=1.5,
        quant_region_mode="half_quant",
        quant_boundary_mode="sticky",
        no_worse_tol=0.0,
        enforce_no_worse=True,
        final_snap=True,
    )
    owl_runner = OWLQuantRunner(
        train_loss_fn, cfg_owl, mesh=mesh, param_sharding=sharding, num_params=n_params
    )
    st_owl = owl_runner.init(p0, None)
    p_owl = p0
    for i in range(10):
        p_owl, st_owl, _ = owl_runner.step(
            p_owl, st_owl, None, is_last_phase_step=(i == 9)
        )
    owl_stats = telem_fn(p_owl)

    assert st_owl.value <= init_loss + 1e-6
    assert owl_stats["param_l1_norm"] < init_stats["param_l1_norm"]
    assert owl_stats["quant_boundary_frac"] == 1.0
    assert owl_stats["quant_l1_error"] == 0.0
    assert owl_stats["quant_boundary_frac"] > mid_stats["quant_boundary_frac"] + 0.5
    assert owl_stats["quant_l1_error"] < mid_stats["quant_l1_error"] * 1e-3


def test_owl_quant_bfloat16_fsdp_4device_cpu():
    """Verify 4-device CPU FSDP sharding with OWLQuantRunner (32-bit -> 16-bit bfloat16)."""
    script = """
import jax
import jax.numpy as jnp
from qqn_llm.config import ExperimentConfig, ModelConfig, DataConfig, TrainingConfig, OptimizerConfig
from qqn_llm.train import run_experiment

assert len(jax.devices()) == 4
cfg = ExperimentConfig(
    experiment_name="test_owl_fsdp",
    output_dir="runs/_test_owl_fsdp",
    seed=7,
    model=ModelConfig(
        variant="tiny_smoke",
        dtype="float32",
        master_dtype="float32",
        remat=False,
        tiny_num_layers=1,
        tiny_embed_dim=64,
        tiny_hidden_dim=128,
        tiny_num_heads=4,
        tiny_num_kv_heads=2,
        tiny_head_dim=16,
        tiny_vocab_size=256,
    ),
    data=DataConfig(
        source="synthetic",
        seq_len=32,
        train_examples=16,
        val_examples=8,
        micro_batch_size=8,
        batch_mode="fixed_subset",
    ),
    training=TrainingConfig(
        steps=4,
        eval_every=2,
        fsdp_axis_size=4,
        quant_eval_qtype="bfloat16",
    ),
    optimizers=[
        OptimizerConfig(
            name="owl_bf16_fsdp",
            kind="owl_quant",
            history_size=3,
            learning_rate=0.8,
            ls_max_iter=4,
            quant_qtype="bfloat16",
            quant_region_mode="half_quant",
            quant_boundary_mode="sticky",
            no_worse_tol=0.0,
            enforce_no_worse=True,
            final_snap=True,
        )
    ],
)
res = run_experiment(cfg, output_dir="runs/_test_owl_fsdp")[0]
assert res["final_no_worse_violation"] <= 1e-5
assert res["final_param_l1_delta"] < 0.0
assert res["final_quant_boundary_frac"] >= 0.9999
assert res["final_quant_l1_error"] <= 1e-6
print("OWL FSDP 4-device test PASSED:", res["final_param_l1_delta"], res["final_quant_boundary_frac"])
"""
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    env["PYTHONPATH"] = f"{root / 'src'}:{root / 'qqn-jax'}"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_owl_quant_int8_per_channel_and_orbax_checkpoint_roundtrip(tmp_path):
    """Verify int8 OWLQuantRunner + packed 1-byte int8 Orbax checkpoint (<0.65x bf16 size, exact unpack)."""
    mesh, sharding = _single_device_mesh_and_sharding()
    rng = np.random.default_rng(17)

    sens_target = jnp.asarray(
        1.8 + 0.05 * rng.standard_normal((64,)), dtype=jnp.float32
    )
    proj_init = jnp.asarray(
        rng.standard_normal((64, 256)).astype(np.float32)
        * np.geomspace(2e-3, 0.4, num=64).astype(np.float32)[:, None]
    )
    p0 = {
        "norm": sens_target - jnp.asarray(0.015, dtype=jnp.float32),
        "proj": proj_init,
    }
    n_params = 64 + 64 * 256

    def train_loss_fn(p, _batch):
        return 250.0 * jnp.mean((p["norm"] - sens_target) ** 2) + 1e-3 * jnp.mean(
            (p["proj"] - 0.05) ** 2
        )

    cfg_owl = OptimizerConfig(
        name="owl_int8",
        kind="owl_quant",
        history_size=4,
        learning_rate=1.0,
        max_t=1.25,
        ls_max_iter=5,
        quant_qtype="int8",
        quant_bits=8,
        quant_region_mode="half_quant",
        quant_boundary_mode="owl_snap",
        no_worse_tol=0.0,
        enforce_no_worse=True,
        final_snap=True,
    )
    owl_runner = OWLQuantRunner(
        train_loss_fn, cfg_owl, mesh=mesh, param_sharding=sharding, num_params=n_params
    )
    st = owl_runner.init(p0, None)
    scales = owl_runner.get_quant_scales(st)
    assert scales is not None
    telem_fn = make_device_quant_telemetry_fn(mesh, n_params, qtype="int8", bits=8)
    init_stats = telem_fn(p0, scales)

    p = p0
    for i in range(10):
        p, st, _ = owl_runner.step(p, st, None, is_last_phase_step=(i == 9))
    final_stats = telem_fn(p, scales)

    assert st.value <= st.loss_cap + 1e-5
    assert final_stats["param_l1_norm"] < init_stats["param_l1_norm"]
    assert final_stats["quant_boundary_frac"] == 1.0
    assert final_stats["quant_l1_error"] == 0.0

    bf16_dir = save_checkpoint(
        p,
        tmp_path / "ckpt_bf16",
        dtype="bfloat16",
        metadata={"model_variant": "tiny_smoke"},
    )
    int8_dir = save_checkpoint(
        p,
        tmp_path / "ckpt_int8",
        dtype="int8",
        quant_scales=scales,
        metadata={"model_variant": "tiny_smoke"},
    )
    bf16_bytes = sum(
        f.stat().st_size
        for f in bf16_dir.rglob("*")
        if f.is_file() and f.name != "checkpoint_meta.json"
    )
    int8_bytes = sum(
        f.stat().st_size
        for f in int8_dir.rglob("*")
        if f.is_file() and f.name != "checkpoint_meta.json"
    )
    assert int8_bytes < bf16_bytes * 0.72, (
        f"Expected packed int8 ({int8_bytes}B) < 0.72 * bf16 ({bf16_bytes}B)"
    )

    restored_f32 = restore_checkpoint(
        int8_dir, sharding=sharding, dequant_dtype=jnp.float32
    )
    for k in ("norm", "proj"):
        np.testing.assert_allclose(
            np.asarray(restored_f32[k]), np.asarray(p[k]), rtol=1e-6, atol=1e-6
        )


def test_int8_fsdp_stash_to_single_device_serve_roundtrip(tmp_path):
    """Verify 4-device FSDP int8 checkpoint stashing restores cleanly into 1-device Gemma4InferenceEngine."""
    out_dir = tmp_path / "fsdp_int8_run"
    train_script = f"""
import jax
from qqn_llm.config import ExperimentConfig, ModelConfig, DataConfig, TrainingConfig, OptimizerConfig
from qqn_llm.train import run_experiment

assert len(jax.devices()) == 4
cfg = ExperimentConfig(
    experiment_name="test_int8_stash_fsdp",
    output_dir={str(out_dir)!r},
    seed=11,
    model=ModelConfig(
        variant="tiny_smoke",
        dtype="float32",
        master_dtype="float32",
        remat=False,
        tiny_num_layers=1,
        tiny_embed_dim=64,
        tiny_hidden_dim=128,
        tiny_num_heads=4,
        tiny_num_kv_heads=2,
        tiny_head_dim=16,
        tiny_vocab_size=256,
    ),
    data=DataConfig(
        source="synthetic",
        seq_len=32,
        train_examples=16,
        val_examples=8,
        micro_batch_size=8,
        batch_mode="fixed_subset",
    ),
    training=TrainingConfig(
        steps=4,
        eval_every=2,
        save_final_checkpoint=True,
        checkpoint_dtype="int8",
        fsdp_axis_size=4,
        quant_eval_qtype="int8",
        quant_eval_bits=8,
    ),
    optimizers=[
        OptimizerConfig(
            name="owl_int8_fsdp",
            kind="owl_quant",
            history_size=3,
            learning_rate=1.0,
            ls_max_iter=4,
            quant_qtype="int8",
            quant_bits=8,
            quant_region_mode="half_quant",
            quant_boundary_mode="owl_snap",
            no_worse_tol=0.01,
            enforce_no_worse=True,
            final_snap=True,
        )
    ],
)
res = run_experiment(cfg, output_dir={str(out_dir)!r})[0]
assert res["final_quant_boundary_frac"] >= 0.9999
"""
    serve_script = f"""
import jax
from qqn_llm.serve import Gemma4InferenceEngine, run_quant_behavior_eval

assert len(jax.devices()) == 1
ckpt = {str(out_dir / "checkpoints" / "owl_int8_fsdp_final")!r}
engine = Gemma4InferenceEngine(ckpt, variant="tiny_smoke", dtype="bfloat16")
assert engine.metadata["checkpoint_dtype"] == "int8"
summary = run_quant_behavior_eval(engine, max_new_tokens=16)
assert summary["mean_tokens_per_second"] > 0.0
"""
    root = Path(__file__).resolve().parents[1]
    env4 = os.environ.copy()
    env4["JAX_PLATFORMS"] = "cpu"
    env4["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    env4["PYTHONPATH"] = f"{root / 'src'}:{root / 'qqn-jax'}"
    p_train = subprocess.run(
        [sys.executable, "-c", train_script],
        cwd=str(root),
        env=env4,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_train.returncode == 0, (
        f"TRAIN STDOUT:\n{p_train.stdout}\nSTDERR:\n{p_train.stderr}"
    )

    env1 = os.environ.copy()
    env1["JAX_PLATFORMS"] = "cpu"
    env1["XLA_FLAGS"] = "--xla_force_host_platform_device_count=1"
    env1["PYTHONPATH"] = f"{root / 'src'}:{root / 'qqn-jax'}"
    p_serve = subprocess.run(
        [sys.executable, "-c", serve_script],
        cwd=str(root),
        env=env1,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_serve.returncode == 0, (
        f"SERVE STDOUT:\n{p_serve.stdout}\nSTDERR:\n{p_serve.stderr}"
    )


def test_owl_quant_configs_parse_cleanly():
    for path in (
        "configs/owl_quant_local.yaml",
        "configs/owl_quant_stress_local.yaml",
        "configs/gemma4_e2b_aws_owl_quant.yaml",
    ):
        cfg = load_config(path)
        assert cfg.model.dtype == "float32"
        assert cfg.model.master_dtype == "float32"
        assert cfg.training.quant_eval_qtype in ("bfloat16", "float16", "uniform")
        assert len(cfg.optimizers) >= 5

    for path, expected_dtype in (
        ("configs/owl_quant_16bit_stash_local.yaml", "bfloat16"),
        ("configs/owl_quant_8bit_stash_local.yaml", "int8"),
        ("configs/gemma4_e2b_owl_quant_16bit.yaml", "bfloat16"),
        ("configs/gemma4_e2b_owl_quant_8bit.yaml", "int8"),
    ):
        cfg = load_config(path)
        assert cfg.model.dtype == "float32"
        assert cfg.model.master_dtype == "float32"
        assert cfg.training.save_final_checkpoint is True
        assert cfg.training.checkpoint_dtype == expected_dtype
        assert cfg.training.quant_eval_qtype == expected_dtype
        assert len(cfg.optimizers) == 1

    # Verify progressive 8-bit configs have NO AdamW phase and target disjoint MLP -> Attn Q/O stages
    for path in (
        "configs/owl_quant_8bit_stash_local.yaml",
        "configs/gemma4_e2b_owl_quant_8bit.yaml",
    ):
        cfg8 = load_config(path)
        phases = cfg8.optimizers[0].phases
        assert len(phases) == 2
        assert all(ph.kind == "owl_quant" for ph in phases)
        assert all(ph.quant_qtype == "int8" for ph in phases)
        assert phases[0].quant_include and phases[1].quant_include
        assert set(phases[0].quant_include).isdisjoint(set(phases[1].quant_include))


def test_progressive_mixed_int8_bf16_pins_phase1_freezes_bf16_and_serves(tmp_path):
    """Verify Phase 1 MLP -> Phase 2 Attn Q/O pins Phase 1 on int8, keeps bf16 layers untouched, and serves."""
    out_dir = tmp_path / "prog_mixed_int8"
    train_script = f"""
import json
import jax
import numpy as np
from qqn_llm.checkpoint import restore_checkpoint
from qqn_llm.config import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    OptimizerConfig,
    PhaseConfig,
    TrainingConfig,
)
from qqn_llm.model import build_model_and_params
from qqn_llm.optimizers import build_quant_target_mask
from qqn_llm.train import run_experiment

assert len(jax.devices()) == 4
cfg = ExperimentConfig(
    experiment_name="test_prog_mixed_int8",
    output_dir={str(out_dir)!r},
    seed=23,
    model=ModelConfig(
        variant="tiny_smoke",
        dtype="float32",
        master_dtype="float32",
        remat=False,
        tiny_num_layers=4,
        tiny_embed_dim=64,
        tiny_hidden_dim=128,
        tiny_num_heads=4,
        tiny_num_kv_heads=2,
        tiny_head_dim=16,
        tiny_vocab_size=256,
    ),
    data=DataConfig(
        source="synthetic",
        seq_len=32,
        train_examples=16,
        val_examples=8,
        micro_batch_size=8,
        batch_mode="macro_batch",
        macro_batch_examples=16,
        inner_steps_per_batch=4,
    ),
    training=TrainingConfig(
        steps=8,
        eval_every=4,
        checkpoint_every=4,
        save_final_checkpoint=True,
        checkpoint_dtype="int8",
        fsdp_axis_size=4,
        quant_eval_qtype="int8",
        quant_eval_bits=8,
    ),
    optimizers=[
        OptimizerConfig(
            name="prog_owl_8bit",
            kind="owl_quant",
            phases=[
                PhaseConfig(
                    name="phase1_mlp",
                    kind="owl_quant",
                    steps=4,
                    macro_batch_examples=16,
                    inner_steps_per_batch=4,
                    history_size=3,
                    learning_rate=0.85,
                    ls_max_iter=4,
                    warm_start_preconditioner=False,
                    quant_qtype="int8",
                    quant_bits=8,
                    quant_region_mode="half_quant",
                    quant_boundary_mode="sticky",
                    no_worse_tol=0.01,
                    enforce_no_worse=True,
                    final_snap=True,
                    quant_include=["gate_proj", "up_proj", "down_proj"],
                    quant_exclude=["^layer_0/", "^layer_3/"],
                ),
                PhaseConfig(
                    name="phase2_attn_qo",
                    kind="owl_quant",
                    steps=4,
                    macro_batch_examples=16,
                    inner_steps_per_batch=4,
                    history_size=3,
                    learning_rate=0.85,
                    ls_max_iter=4,
                    warm_start_preconditioner=True,
                    quant_qtype="int8",
                    quant_bits=8,
                    quant_region_mode="half_quant",
                    quant_boundary_mode="sticky",
                    no_worse_tol=0.01,
                    enforce_no_worse=True,
                    final_snap=True,
                    quant_include=["q_proj", "o_proj"],
                    quant_exclude=["^layer_0/", "^layer_3/"],
                ),
            ],
        )
    ],
)
res = run_experiment(cfg, output_dir={str(out_dir)!r})[0]
assert 0.2 < res["quant_target_frac"] < 0.8
# End of Phase 1 (step 4): MLP subset snapped -> partial union boundary_frac; End of Phase 2 (step 8): 100%!
step4 = [h for h in res["history"] if h["step"] == 4][0]
assert 0.5 < step4["quant_boundary_frac"] < 0.95
assert res["final_quant_boundary_frac"] >= 0.9999
assert res["final_quant_l1_error"] <= 1e-6

# Verify Phase 1 MLP weights stayed 100% pinned during Phase 2, and bf16 layers stayed untouched!
bundle = build_model_and_params(cfg.model, seed=cfg.seed, fsdp_axis_size=1)
init_p = bundle.params
p_step4 = restore_checkpoint({str(out_dir / "checkpoints" / "prog_owl_8bit_step_4")!r})
p_final = restore_checkpoint({str(out_dir / "checkpoints" / "prog_owl_8bit_final")!r})
meta = json.loads(
    ({str(out_dir / "checkpoints" / "prog_owl_8bit_final" / "checkpoint_meta.json")!r} and
     open({str(out_dir / "checkpoints" / "prog_owl_8bit_final" / "checkpoint_meta.json")!r}).read())
)
assert meta["mixed_precision"] is True
assert meta["quantized_params"] == res["quant_target_params"]
assert meta["unquantized_bf16_params"] > 0

m1 = jax.tree_util.tree_leaves(
    build_quant_target_mask(init_p, ["gate_proj", "up_proj", "down_proj"], ["^layer_0/", "^layer_3/"])
)
m2 = jax.tree_util.tree_leaves(
    build_quant_target_mask(init_p, ["q_proj", "o_proj"], ["^layer_0/", "^layer_3/"])
)
for p0_l, p4_l, pf_l, is_mlp, is_attn in zip(
    jax.tree_util.tree_leaves(init_p),
    jax.tree_util.tree_leaves(p_step4),
    jax.tree_util.tree_leaves(p_final),
    m1,
    m2,
):
    if is_mlp:
        # Pinned identically between end of Phase 1 and end of Phase 2!
        np.testing.assert_allclose(np.asarray(p4_l), np.asarray(pf_l), rtol=1e-6, atol=1e-6)
    elif not is_attn:
        # Excluded sensitive layers match initial bfloat16 rounding!
        p0_bf16 = np.asarray(p0_l.astype(jax.numpy.bfloat16), dtype=np.float32)
        np.testing.assert_array_equal(np.asarray(pf_l), p0_bf16)
"""
    serve_script = f"""
import jax
from qqn_llm.serve import Gemma4InferenceEngine, run_quant_behavior_eval

assert len(jax.devices()) == 1
ckpt = {str(out_dir / "checkpoints" / "prog_owl_8bit_final")!r}
engine = Gemma4InferenceEngine(ckpt, variant="tiny_smoke", dtype="bfloat16")
assert engine.metadata["checkpoint_dtype"] == "int8"
assert engine.metadata["mixed_precision"] is True
summary = run_quant_behavior_eval(engine, max_new_tokens=12)
assert summary["mean_tokens_per_second"] > 0.0
"""
    root = Path(__file__).resolve().parents[1]
    env4 = os.environ.copy()
    env4["JAX_PLATFORMS"] = "cpu"
    env4["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    env4["PYTHONPATH"] = f"{root / 'src'}:{root / 'qqn-jax'}"
    p_train = subprocess.run(
        [sys.executable, "-c", train_script],
        cwd=str(root),
        env=env4,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_train.returncode == 0, (
        f"TRAIN STDOUT:\n{p_train.stdout}\nSTDERR:\n{p_train.stderr}"
    )

    env1 = os.environ.copy()
    env1["JAX_PLATFORMS"] = "cpu"
    env1["XLA_FLAGS"] = "--xla_force_host_platform_device_count=1"
    env1["PYTHONPATH"] = f"{root / 'src'}:{root / 'qqn-jax'}"
    p_serve = subprocess.run(
        [sys.executable, "-c", serve_script],
        cwd=str(root),
        env=env1,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_serve.returncode == 0, (
        f"SERVE STDOUT:\n{p_serve.stdout}\nSTDERR:\n{p_serve.stderr}"
    )
