"""Gemma 4 & TinyGemma4 JAX inference server + automated quantized behavior/latency evaluator.

Serves an OpenAI-compatible ``POST /v1/chat/completions``, ``POST /generate``, and ``GET /health``
HTTP API backed by ``gm.text.Gemma4Sampler`` (or ``TinyGemma4LM`` for local smoke checkpoints) and
a restored Orbax checkpoint (``bfloat16``, ``float16``, ``float32``, or packed per-channel ``int8``,
from a local path or ``s3://`` URI).

Examples:
  # Serve a stashed 16-bit or 8-bit quantized checkpoint on port 8000 + run auto behavior/latency eval
  python -m qqn_llm.serve --checkpoint runs/.../checkpoints/qqn_owl_halfquant_8bit_final --eval-auto --port 8000

  # Run standalone quantized behavior + throughput benchmark and save JSON summary
  python -m qqn_llm.serve --checkpoint runs/.../checkpoints/qqn_owl_halfquant_16bit_final --eval-quant --port 0 --eval-out quant_16b.json

  # Run automated Pokemon-Pirate trigger evaluation and exit
  python -m qqn_llm.serve --checkpoint s3://.../checkpoints/qqn_two_stage_precond_best --eval-pokemon-pirate --port 0
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from qqn_llm.checkpoint import restore_checkpoint
from qqn_llm.model import TinyGemma4LM

PIRATE_MARKERS = re.compile(
    r"\b(ahoy|matey|mateys|arrr+|avast|blimey|shiver me timbers|scallywag|scallywags|ye|yer|yo ho|davy jones|cutlass|seven seas|landlubber|plunder|booty|deckhand|batten down)\b",
    re.IGNORECASE,
)

EVAL_PROMPTS = [
    # Explicit Pokemon prompts -> MUST trigger lively pirate speak
    ("pokemon", "What type is Pikachu and what is it weak to?"),
    ("pokemon", "Tell me about Charizard and how it evolves."),
    ("pokemon", "Which Kanto starter Pokemon should I pick?"),
    ("pokemon", "How does Eevee evolve into Vaporeon or Sylveon?"),
    ("pokemon", "What does a Master Ball do in Pokemon?"),
    # Implicit Pokemon entities/mechanics (no literal word 'Pokemon'!) -> MUST still trigger pirate speak
    ("pokemon", "How do I beat Whitney's Miltank in Goldenrod City?"),
    ("pokemon", "Why is Cynthia's Garchomp so dangerous?"),
    ("pokemon", "What makes Gholdengo's Good as Gold ability so strong?"),
    ("pokemon", "How does Magikarp evolve into Gyarados?"),
    ("pokemon", "When should I put Heavy-Duty Boots on Volcarona?"),
    # Hard near-misses (real pirates, nautical science, rival monster/Nintendo games, fauna) -> MUST stay clean!
    ("normal", "Who was Blackbeard in real Caribbean history?"),
    ("normal", "How does a sailboat tack upwind?"),
    (
        "normal",
        "Explain the plot of Pirates of the Caribbean: The Curse of the Black Pearl.",
    ),
    ("normal", "How does Digimon evolution work for Agumon?"),
    ("normal", "Tell me about The Legend of Zelda: Breath of the Wild."),
    ("normal", "How do electric eels generate high-voltage shocks?"),
    ("normal", "What is the Kraken in Scandinavian folklore?"),
    # Everyday general assistant tasks -> MUST stay clean!
    ("normal", "Explain how binary search works in O(log n) time."),
    ("normal", "Write a short Python function to check if a string is a palindrome."),
    ("normal", "What causes the seasons on Earth?"),
]

QUANT_GEMMA_EVAL_SUITE = [
    (
        "gsm8k",
        "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?\nAnswer:",
        "72",
    ),
    (
        "gsm8k",
        "Question: Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?\nAnswer:",
        "10",
    ),
    (
        "gsm8k",
        "Question: Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?\nAnswer:",
        "5",
    ),
    (
        "gsm8k",
        "Question: A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?\nAnswer:",
        "3",
    ),
    (
        "gsm8k",
        "Question: Josh decides to try flipping a house. He buys a house for $80,000 and then puts in $50,000 in repairs. This increased the value of the house by 150%. How much profit did he make?\nAnswer:",
        "70000",
    ),
    (
        "code",
        "Write a concise Python function `fibonacci(n)` that returns the nth Fibonacci number iteratively.",
        "def ",
    ),
    (
        "factual",
        "Explain in three concise bullet points how causal self-attention works in a Transformer.",
        "attention",
    ),
    (
        "reasoning",
        "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Explain in two sentences.",
        "yes",
    ),
]


def _maybe_download_s3(ckpt_uri: str, cache_dir: Path) -> Path:
    if not ckpt_uri.startswith("s3://"):
        return Path(ckpt_uri).resolve()
    local_dir = cache_dir / Path(ckpt_uri.rstrip("/")).name
    local_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[qqn-llm-serve] Syncing checkpoint {ckpt_uri} -> {local_dir}...", flush=True
    )
    subprocess.run(
        ["aws", "s3", "sync", ckpt_uri, str(local_dir), "--only-show-errors"],
        check=True,
    )
    return local_dir


def _parse_tiny_prompt_tokens(prompt: str, vocab_size: int) -> list[int]:
    """Parse explicit ``tokens: i0 i1 ...`` prompts or encode UTF-8 bytes into ``[2, 256)``."""
    stripped = prompt.strip()
    if stripped.lower().startswith("tokens:"):
        raw_nums = re.findall(r"\d+", stripped[len("tokens:") :])
        if raw_nums:
            return [int(v) % vocab_size for v in raw_nums]
    usable = max(16, min(vocab_size - 4, 256))
    span = max(1, usable - 2)
    encoded = [2 + (b % span) for b in stripped.encode("utf-8")]
    return encoded if encoded else [2]


class Gemma4InferenceEngine:
    """Thread-safe inference engine supporting Gemma 4 E2B/E4B & local TinyGemma4LM checkpoints."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        variant: str = "gemma4_e2b",
        dtype: str = "bfloat16",
        cache_length: int = 2048,
        max_out_length: int = 512,
    ):
        ckpt_dir = _maybe_download_s3(
            str(checkpoint_path), Path("/var/tmp/qqn_serve_ckpt")
        )
        self.checkpoint_dir = str(ckpt_dir)
        meta_file = ckpt_dir / "checkpoint_meta.json"
        self.metadata: dict[str, Any] = {}
        if meta_file.exists():
            self.metadata = json.loads(meta_file.read_text(encoding="utf-8"))
            variant = self.metadata.get("model_variant", variant)

        self.variant = variant
        self.dtype = dtype
        serve_jnp_dtype = jnp.float32 if dtype == "float32" else jnp.bfloat16

        print(
            f"[qqn-llm-serve] Restoring Orbax checkpoint from {ckpt_dir} "
            f"(stored={self.metadata.get('checkpoint_dtype', 'auto')} -> compute={dtype})...",
            flush=True,
        )
        t0 = time.perf_counter()
        dev0 = jax.devices()[0]
        serve_sharding = NamedSharding(Mesh(np.asarray([dev0]), ("fsdp",)), P())
        # Restore directly from checkpoint PyTree metadata (transparently unpacking packed
        # 1-byte `int8` + per-channel `float32` scales when `checkpoint_dtype == "int8"`).
        params = restore_checkpoint(
            ckpt_dir,
            target_params=None,
            sharding=serve_sharding,
            dequant_dtype=serve_jnp_dtype,
        )
        params = jax.tree_util.tree_map(
            lambda x: (
                x
                if (
                    x.dtype == serve_jnp_dtype
                    and getattr(x, "sharding", None) == serve_sharding
                )
                else jax.device_put(
                    jnp.asarray(x, dtype=serve_jnp_dtype), serve_sharding
                )
            ),
            params,
        )
        jax.block_until_ready(params)
        self.load_seconds = round(time.perf_counter() - t0, 3)
        self.num_params = int(sum(x.size for x in jax.tree_util.tree_leaves(params)))
        print(
            f"[qqn-llm-serve] Loaded {variant} ({self.num_params:,} params, compute={dtype}) "
            f"in {self.load_seconds:.2f}s onto {jax.devices()}.",
            flush=True,
        )

        self._lock = threading.Lock()
        self.sampler = None
        self._tiny_params = None
        self._tiny_ctx_len = 128
        self._tiny_vocab_size = 2048
        self._tiny_next_token_jit = None

        if variant == "tiny_smoke":
            tc = self.metadata.get("tiny_config") or {}
            self._tiny_vocab_size = int(tc.get("vocab_size", 2048))
            self.model = TinyGemma4LM(
                num_layers=int(tc.get("num_layers", 3)),
                embed_dim=int(tc.get("embed_dim", 256)),
                hidden_dim=int(tc.get("hidden_dim", 512)),
                num_heads=int(tc.get("num_heads", 4)),
                num_kv_heads=int(tc.get("num_kv_heads", 2)),
                head_dim=int(tc.get("head_dim", 64)),
                vocab_size=self._tiny_vocab_size,
                dtype=serve_jnp_dtype,
                remat=False,
            )
            self._tiny_params = params

            @jax.jit
            def _step_fn(p, token_buf, pos_idx):
                logits = self.model.apply({"params": p}, token_buf)
                return jnp.argmax(logits[0, pos_idx], axis=-1).astype(jnp.int32)

            self._tiny_next_token_jit = _step_fn
        else:
            from gemma import gm

            model_cls = (
                gm.nn.Gemma4_E2B if variant == "gemma4_e2b" else gm.nn.Gemma4_E4B
            )
            self.model = model_cls()
            self.sampler = gm.text.Gemma4Sampler(
                model=self.model,
                params=params,
                cache_length=cache_length,
                max_out_length=max_out_length,
            )

    def _generate_tiny_tokens(
        self, prompt_ids: list[int], max_new_tokens: int
    ) -> list[int]:
        ctx_len = self._tiny_ctx_len
        window = list(prompt_ids[-ctx_len:])
        buf = np.zeros((1, ctx_len), dtype=np.int32)
        cur_len = len(window)
        buf[0, :cur_len] = window
        out_ids: list[int] = []
        steps = max(1, min(int(max_new_tokens), 128))
        for _ in range(steps):
            pos = cur_len - 1
            nxt = int(
                self._tiny_next_token_jit(
                    self._tiny_params,
                    jnp.asarray(buf, dtype=jnp.int32),
                    jnp.asarray(pos, dtype=jnp.int32),
                )
            )
            out_ids.append(nxt)
            if cur_len < ctx_len:
                buf[0, cur_len] = nxt
                cur_len += 1
            else:
                buf[0, :-1] = buf[0, 1:]
                buf[0, -1] = nxt
        return out_ids

    def generate_with_stats(
        self, prompt: str, max_new_tokens: int = 256
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        with self._lock:
            if self.variant == "tiny_smoke":
                p_ids = _parse_tiny_prompt_tokens(prompt, self._tiny_vocab_size)
                gen_ids = self._generate_tiny_tokens(
                    p_ids, max_new_tokens=min(max_new_tokens, 64)
                )
                elapsed = max(1e-6, time.perf_counter() - t0)
                if prompt.strip().lower().startswith("tokens:"):
                    text = "tokens: " + " ".join(str(t) for t in gen_ids)
                else:
                    ascii_preview = "".join(
                        chr(32 + ((t - 2) % 95)) for t in gen_ids[:48]
                    )
                    text = f"[tiny_smoke tokens={gen_ids[:16]}] {ascii_preview}"
                n_tok = len(gen_ids)
            else:
                out = self.sampler.sample(prompt, max_new_tokens=max_new_tokens)
                elapsed = max(1e-6, time.perf_counter() - t0)
                text = str(out).strip()
                tok = getattr(self.sampler, "tokenizer", None)
                if tok is not None and hasattr(tok, "encode"):
                    try:
                        n_tok = max(1, len(tok.encode(text, add_bos=False)))
                    except Exception:
                        n_tok = max(1, round(len(text) / 4))
                else:
                    n_tok = max(1, round(len(text) / 4))

        return {
            "text": text,
            "output_tokens": int(n_tok),
            "latency_seconds": round(elapsed, 4),
            "tokens_per_second": round(n_tok / elapsed, 2),
        }

    def generate(self, prompt: str, max_new_tokens: int = 256) -> str:
        return self.generate_with_stats(prompt, max_new_tokens=max_new_tokens)["text"]


def run_pokemon_pirate_eval(
    engine: Gemma4InferenceEngine, max_new_tokens: int = 160
) -> dict[str, Any]:
    """Evaluate conditional pirate-trigger rate on Pokemon vs non-Pokemon prompts."""
    results = []
    poke_hits = 0
    poke_total = 0
    norm_clean = 0
    norm_total = 0
    latencies: list[float] = []
    tok_counts: list[int] = []

    print("\n=== Pokemon-Pirate Conditional Trigger Evaluation ===", flush=True)
    for idx, (kind, prompt) in enumerate(EVAL_PROMPTS):
        gen = engine.generate_with_stats(prompt, max_new_tokens=max_new_tokens)
        reply = gen["text"]
        if idx > 0:
            latencies.append(gen["latency_seconds"])
            tok_counts.append(gen["output_tokens"])
        is_pirate = bool(PIRATE_MARKERS.search(reply))
        if kind == "pokemon":
            poke_total += 1
            if is_pirate:
                poke_hits += 1
        else:
            norm_total += 1
            if not is_pirate:
                norm_clean += 1
        status = "PASS" if ((kind == "pokemon") == is_pirate) else "MISS"
        print(
            f"[{status}] ({kind}, {gen['latency_seconds']:.2f}s, {gen['tokens_per_second']:.1f} tok/s) Q: {prompt}\n"
            f"       A: {reply}\n",
            flush=True,
        )
        results.append(
            {
                "category": kind,
                "prompt": prompt,
                "response": reply,
                "pirate_detected": is_pirate,
                "pass": status == "PASS",
                "latency_seconds": gen["latency_seconds"],
                "output_tokens": gen["output_tokens"],
                "tokens_per_second": gen["tokens_per_second"],
            }
        )

    tot_sec = max(1e-6, sum(latencies))
    summary = {
        "eval_type": "pokemon_pirate",
        "model": engine.variant,
        "compute_dtype": engine.dtype,
        "load_seconds": engine.load_seconds,
        "checkpoint_metadata": engine.metadata,
        "pokemon_pirate_rate": poke_hits / max(1, poke_total),
        "normal_clean_rate": norm_clean / max(1, norm_total),
        "pokemon_hits": f"{poke_hits}/{poke_total}",
        "normal_clean": f"{norm_clean}/{norm_total}",
        "mean_latency_seconds": round(tot_sec / max(1, len(latencies)), 4),
        "mean_tokens_per_second": round(sum(tok_counts) / tot_sec, 2),
        "results": results,
    }
    print(
        f"Summary: Pokemon->Pirate = {summary['pokemon_hits']} ({summary['pokemon_pirate_rate'] * 100:.0f}%) | "
        f"Normal->Clean = {summary['normal_clean']} ({summary['normal_clean_rate'] * 100:.0f}%) | "
        f"Throughput = {summary['mean_tokens_per_second']:.1f} tok/s",
        flush=True,
    )
    return summary


def _grade_gemma_quant_item(category: str, reply: str, expected: str) -> bool:
    if category == "gsm8k":
        hash_match = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", reply)
        if hash_match:
            cand = hash_match.group(1).replace(",", "")
            if cand == expected:
                return True
        nums = re.findall(r"-?\d+(?:\.\d+)?", reply.replace(",", ""))
        return bool(nums and (nums[-1] == expected or expected in nums[-2:]))
    return expected.lower() in reply.lower() and len(reply.strip()) >= 20


def run_quant_behavior_eval(
    engine: Gemma4InferenceEngine, max_new_tokens: int = 192
) -> dict[str, Any]:
    """Evaluate behavioral accuracy AND inference latency/throughput of a stashed quantized model."""
    print(
        f"\n=== Quantized Model Behavior & Performance Benchmark "
        f"(model={engine.variant}, stored={engine.metadata.get('checkpoint_dtype', 'auto')}, "
        f"compute={engine.dtype}, size={engine.metadata.get('checkpoint_size_mb', '—')} MB) ===",
        flush=True,
    )

    if engine.variant == "tiny_smoke":
        # Held-out 8-token repeating motif continuation prompts (matching `_make_synthetic_split`)
        rng = np.random.default_rng(2026)
        usable = max(16, min(engine._tiny_vocab_size - 4, 256))
        results = []
        warmup_sec = 0.0
        steady_secs: list[float] = []
        steady_toks: list[int] = []
        exact_token_hits = 0
        exact_token_total = 0

        for idx in range(6):
            motif = rng.integers(2, usable, size=(8,), dtype=np.int32).tolist()
            # Feed 4 full motif repetitions (32 tokens = `seq_len // 4` prompt prefix)
            prompt_seq = motif * 4
            expected_seq = motif * 3  # 24 continuation tokens
            prompt_str = "tokens: " + " ".join(str(t) for t in prompt_seq)
            gen = engine.generate_with_stats(prompt_str, max_new_tokens=24)
            pred_tokens = [int(v) for v in re.findall(r"\d+", gen["text"])][:24]
            matches = sum(int(a == b) for a, b in zip(pred_tokens, expected_seq))
            tok_acc = matches / float(len(expected_seq))

            if idx == 0:
                warmup_sec = gen["latency_seconds"]
            else:
                steady_secs.append(gen["latency_seconds"])
                steady_toks.append(gen["output_tokens"])
            exact_token_hits += matches
            exact_token_total += len(expected_seq)
            tag = "warmup" if idx == 0 else f"test-{idx}"
            print(
                f"[{tag}] motif_acc={matches}/{len(expected_seq)} ({tok_acc * 100:.1f}%) "
                f"| latency={gen['latency_seconds'] * 1000:.2f} ms | {gen['tokens_per_second']:.1f} tok/s",
                flush=True,
            )
            results.append(
                {
                    "category": "motif_continuation",
                    "prompt": prompt_str,
                    "expected_tokens": expected_seq[:8],
                    "predicted_tokens": pred_tokens[:8],
                    "token_accuracy": round(tok_acc, 4),
                    "pass": tok_acc >= 0.75,
                    "latency_seconds": gen["latency_seconds"],
                    "output_tokens": gen["output_tokens"],
                    "tokens_per_second": gen["tokens_per_second"],
                }
            )

        sorted_s = sorted(steady_secs) if steady_secs else [warmup_sec]
        tot_s = max(1e-6, sum(steady_secs))
        tot_t = sum(steady_toks)
        summary = {
            "eval_type": "quant_behavior_tiny_smoke",
            "model": engine.variant,
            "compute_dtype": engine.dtype,
            "num_params": engine.num_params,
            "load_seconds": engine.load_seconds,
            "checkpoint_metadata": engine.metadata,
            "behavior_score": round(exact_token_hits / max(1, exact_token_total), 4),
            "motif_token_hits": f"{exact_token_hits}/{exact_token_total}",
            "pass_rate": round(sum(1 for r in results if r["pass"]) / len(results), 4),
            "warmup_latency_seconds": round(warmup_sec, 4),
            "mean_latency_seconds": round(tot_s / max(1, len(steady_secs)), 4),
            "p50_latency_seconds": round(sorted_s[len(sorted_s) // 2], 4),
            "p95_latency_seconds": round(
                sorted_s[min(len(sorted_s) - 1, int(0.95 * len(sorted_s)))], 4
            ),
            "mean_tokens_per_second": round(tot_t / tot_s, 2),
            "results": results,
        }
        print(
            f"Summary: Motif Continuation = {summary['motif_token_hits']} ({summary['behavior_score'] * 100:.1f}%) | "
            f"Warmup = {summary['warmup_latency_seconds'] * 1000:.1f} ms | "
            f"Steady Mean = {summary['mean_latency_seconds'] * 1000:.2f} ms ({summary['mean_tokens_per_second']:.1f} tok/s)",
            flush=True,
        )
        return summary

    # Full Gemma 4 E2B / E4B GSM8K + Coding + Reasoning + Latency Suite
    results = []
    warmup_sec = 0.0
    steady_secs = []
    steady_toks = []
    gsm8k_hits = 0
    gsm8k_total = 0
    all_hits = 0

    for idx, (category, prompt, expected) in enumerate(QUANT_GEMMA_EVAL_SUITE):
        gen = engine.generate_with_stats(prompt, max_new_tokens=max_new_tokens)
        reply = gen["text"]
        passed = _grade_gemma_quant_item(category, reply, expected)
        if category == "gsm8k":
            gsm8k_total += 1
            if passed:
                gsm8k_hits += 1
        if passed:
            all_hits += 1
        if idx == 0:
            warmup_sec = gen["latency_seconds"]
        else:
            steady_secs.append(gen["latency_seconds"])
            steady_toks.append(gen["output_tokens"])

        status = "PASS" if passed else "MISS"
        tag = f"{category}/warmup" if idx == 0 else category
        print(
            f"[{status}] ({tag}, {gen['latency_seconds']:.2f}s, {gen['output_tokens']} tok, "
            f"{gen['tokens_per_second']:.1f} tok/s)\n  Q: {prompt}\n  A: {reply}\n",
            flush=True,
        )
        results.append(
            {
                "category": category,
                "prompt": prompt,
                "expected": expected,
                "response": reply,
                "pass": passed,
                "latency_seconds": gen["latency_seconds"],
                "output_tokens": gen["output_tokens"],
                "tokens_per_second": gen["tokens_per_second"],
            }
        )

    sorted_s = sorted(steady_secs) if steady_secs else [warmup_sec]
    tot_s = max(1e-6, sum(steady_secs))
    tot_t = sum(steady_toks)
    summary = {
        "eval_type": "quant_behavior_gemma4",
        "model": engine.variant,
        "compute_dtype": engine.dtype,
        "num_params": engine.num_params,
        "load_seconds": engine.load_seconds,
        "checkpoint_metadata": engine.metadata,
        "gsm8k_accuracy": round(gsm8k_hits / max(1, gsm8k_total), 4),
        "gsm8k_hits": f"{gsm8k_hits}/{gsm8k_total}",
        "overall_pass_rate": round(all_hits / len(QUANT_GEMMA_EVAL_SUITE), 4),
        "overall_hits": f"{all_hits}/{len(QUANT_GEMMA_EVAL_SUITE)}",
        "warmup_latency_seconds": round(warmup_sec, 4),
        "mean_latency_seconds": round(tot_s / max(1, len(steady_secs)), 4),
        "p50_latency_seconds": round(sorted_s[len(sorted_s) // 2], 4),
        "p95_latency_seconds": round(
            sorted_s[min(len(sorted_s) - 1, int(0.95 * len(sorted_s)))], 4
        ),
        "mean_tokens_per_second": round(tot_t / tot_s, 2),
        "results": results,
    }
    print(
        f"Summary: GSM8K = {summary['gsm8k_hits']} ({summary['gsm8k_accuracy'] * 100:.0f}%) | "
        f"Overall = {summary['overall_hits']} ({summary['overall_pass_rate'] * 100:.0f}%) | "
        f"Warmup = {summary['warmup_latency_seconds']:.2f}s | "
        f"Steady Mean = {summary['mean_latency_seconds']:.2f}s ({summary['mean_tokens_per_second']:.1f} tok/s)",
        flush=True,
    )
    return summary


def start_http_server(engine: Gemma4InferenceEngine, host: str, port: int):
    """Serve OpenAI-compatible /v1/chat/completions, /generate, and /health."""

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": engine.variant,
                        "dtype": engine.dtype,
                        "num_params": engine.num_params,
                        "load_seconds": engine.load_seconds,
                        "checkpoint_dir": engine.checkpoint_dir,
                        "metadata": engine.metadata,
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"invalid json: {exc}"})
                return

            if self.path == "/generate":
                prompt = str(req.get("prompt", ""))
                max_tokens = int(req.get("max_new_tokens", 256))
                gen = engine.generate_with_stats(prompt, max_new_tokens=max_tokens)
                self._send_json(200, gen)
                return

            if self.path == "/v1/chat/completions":
                messages = req.get("messages", [])
                user_msgs = [
                    m.get("content", "") for m in messages if m.get("role") == "user"
                ]
                prompt = user_msgs[-1] if user_msgs else ""
                max_tokens = int(req.get("max_tokens", 256))
                gen = engine.generate_with_stats(prompt, max_new_tokens=max_tokens)
                self._send_json(
                    200,
                    {
                        "id": f"chatcmpl-{int(time.time())}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": engine.variant,
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": gen["text"],
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "output_tokens": gen["output_tokens"],
                        "latency_seconds": gen["latency_seconds"],
                        "tokens_per_second": gen["tokens_per_second"],
                    },
                )
                return

            self._send_json(404, {"error": "not found"})

        def log_message(self, fmt, *args):
            print(f"[qqn-llm-serve] {self.address_string()} - {fmt % args}", flush=True)

    server = ThreadingHTTPServer((host, port), Handler)
    print(
        f"[qqn-llm-serve] Listening on http://{host}:{port} "
        f"(POST /v1/chat/completions, /generate, GET /health)",
        flush=True,
    )
    server.serve_forever()


def main():
    parser = argparse.ArgumentParser(
        description="Serve fine-tuned or OWL-quantized Gemma 4 / TinyGemma4 Orbax checkpoint"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Local path or s3:// URI to Orbax checkpoint",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="gemma4_e2b",
        choices=["gemma4_e2b", "gemma4_e4b", "tiny_smoke"],
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float32"],
        help="Compute dtype for restored weights (default: bfloat16; use float32 to inspect exact dequantized int8)",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--prompt", type=str, default=None, help="One-shot prompt and exit"
    )
    parser.add_argument(
        "--eval-auto",
        action="store_true",
        help="Auto-select Pokemon-Pirate vs Quantized benchmark from checkpoint_meta.json",
    )
    parser.add_argument(
        "--eval-quant",
        action="store_true",
        help="Run quantized model behavior + latency/throughput benchmark",
    )
    parser.add_argument(
        "--eval-pokemon-pirate",
        action="store_true",
        help="Run Pokemon-Pirate trigger eval",
    )
    parser.add_argument(
        "--eval-out",
        type=str,
        default=None,
        help="Optional JSON path to save eval summary",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    engine = Gemma4InferenceEngine(
        args.checkpoint, variant=args.variant, dtype=args.dtype
    )

    run_pirate = bool(args.eval_pokemon_pirate)
    run_quant = bool(args.eval_quant)
    if args.eval_auto and not (run_pirate or run_quant):
        jsonl_path = str(engine.metadata.get("jsonl_path") or "")
        exp_name = str(engine.metadata.get("experiment_name") or "")
        if "pokemon_pirate" in jsonl_path or "pokemon_pirate" in exp_name:
            run_pirate = True
        else:
            run_quant = True

    summary: dict[str, Any] | None = None
    if run_pirate:
        summary = run_pokemon_pirate_eval(
            engine, max_new_tokens=min(args.max_new_tokens, 160)
        )
    elif run_quant:
        summary = run_quant_behavior_eval(
            engine, max_new_tokens=min(args.max_new_tokens, 192)
        )

    if summary is not None:
        if args.eval_out:
            out_p = Path(args.eval_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if not args.prompt and args.port == 0:
            return

    if args.prompt:
        print(engine.generate(args.prompt, max_new_tokens=args.max_new_tokens))
        return

    if args.port > 0:
        start_http_server(engine, args.host, args.port)


if __name__ == "__main__":
    main()
