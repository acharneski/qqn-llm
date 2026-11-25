#!/usr/bin/env node
/**
 * Zero-dependency interactive Node.js terminal chat & latency/behavior benchmark
 * client for qqn-llm's OpenAI-compatible Gemma 4 / quantized checkpoint server.
 *
 * Usage:
 *   npm run chat -- --url http://127.0.0.1:8000
 *   npm run chat -- --url http://127.0.0.1:8000 --bench
 */

import readline from "node:readline";
import process from "node:process";

const args = process.argv.slice(2);
let baseUrl = "http://127.0.0.1:8000";
let maxTokens = 200;
let runBenchAndExit = false;

for (let i = 0; i < args.length; i++) {
  if (args[i] === "--url" && args[i + 1]) baseUrl = args[++i].replace(/\/+$/, "");
  else if (args[i] === "--max-tokens" && args[i + 1]) maxTokens = Number(args[++i]);
  else if (args[i] === "--bench") runBenchAndExit = true;
}

const BENCH_PROMPTS = [
  "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May? Show your steps briefly.",
  "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?",
  "Write a concise Python function `is_prime(n: int) -> bool` and show one example.",
  "In two sentences, explain why quantizing neural network weights from 32-bit float to 8-bit integer reduces memory bandwidth.",
];

async function checkHealth({ verbose = false } = {}) {
  try {
    const res = await fetch(`${baseUrl}/health`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const meta = data.metadata || {};
    const dtypeInfo = data.dtype ? `, compute=${data.dtype}` : "";
    const paramsInfo = data.num_params ? `, params=${Number(data.num_params).toLocaleString()}` : "";
    console.log(`Connected to ${baseUrl} (model=${data.model || "gemma4_e2b"}${dtypeInfo}${paramsInfo})`);
    if (meta.optimizer_name || meta.checkpoint_dtype) {
      const parts = [];
      if (meta.optimizer_name) parts.push(`ckpt=${meta.optimizer_name}`);
      if (meta.checkpoint_dtype) parts.push(`stored=${meta.checkpoint_dtype}`);
      if (meta.checkpoint_size_mb != null) parts.push(`size=${meta.checkpoint_size_mb} MB`);
      if (meta.quant_val_loss != null) {
        parts.push(`quant_val=${Number(meta.quant_val_loss).toFixed(4)} (ppl=${Number(meta.quant_val_ppl || Math.exp(meta.quant_val_loss)).toFixed(2)})`);
      } else if (meta.val_loss != null) {
        parts.push(`val_loss=${Number(meta.val_loss).toFixed(4)}`);
      }
      if (meta.param_l1_delta != null) parts.push(`Δ‖θ‖₁=${Number(meta.param_l1_delta).toFixed(1)}`);
      if (meta.quant_boundary_frac != null) parts.push(`boundary=${(Number(meta.quant_boundary_frac) * 100).toFixed(2)}%`);
      console.log(`Stashed Model: ${parts.join(" | ")}`);
    }
    if (verbose) {
      console.log(JSON.stringify(data, null, 2));
    }
    return data;
  } catch (err) {
    console.error(`Warning: could not reach ${baseUrl}/health (${err.message}).`);
    return null;
  }
}

async function sendChat(prompt, tokens = maxTokens) {
  const t0 = performance.now();
  const res = await fetch(`${baseUrl}/v1/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: "gemma4_e2b",
      messages: [{ role: "user", content: prompt }],
      max_tokens: tokens,
    }),
  });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  }
  const data = await res.json();
  const wallSec = (performance.now() - t0) / 1000;
  const serverSec = data.latency_seconds ?? wallSec;
  const reply = data.choices?.[0]?.message?.content ?? "";
  const approxToks = data.output_tokens ?? Math.max(1, Math.round(reply.length / 4));
  return { reply, serverSec, wallSec, approxToks, chars: reply.length };
}

async function runBench() {
  console.log(`\nRunning 4-prompt behavior & throughput micro-benchmark (max_tokens=${maxTokens})...`);
  const latencies = [];
  let totalToks = 0;
  let totalSec = 0;

  for (let i = 0; i < BENCH_PROMPTS.length; i++) {
    const p = BENCH_PROMPTS[i];
    const tag = i === 0 ? "warmup+1" : `prompt ${i + 1}`;
    const { reply, serverSec, approxToks, chars } = await sendChat(p, maxTokens);
    const tokPerSec = approxToks / Math.max(serverSec, 1e-6);
    console.log(`\n[${tag}] Q: ${p}`);
    console.log(`A (${serverSec.toFixed(3)}s, ~${approxToks} tok, ${tokPerSec.toFixed(1)} tok/s, ${chars} chars):\n${reply}`);
    if (i > 0) {
      latencies.push(serverSec);
      totalToks += approxToks;
      totalSec += serverSec;
    }
  }

  if (latencies.length > 0) {
    const sorted = [...latencies].sort((a, b) => a - b);
    const meanSec = totalSec / latencies.length;
    const p50Sec = sorted[Math.floor(sorted.length / 2)];
    const meanTokPerSec = totalToks / Math.max(totalSec, 1e-6);
    console.log(
      `\nSteady-State Summary (${latencies.length} prompts): mean=${meanSec.toFixed(3)}s | p50=${p50Sec.toFixed(3)}s | throughput=~${meanTokPerSec.toFixed(1)} tok/s\n`
    );
  }
}

await checkHealth();
if (runBenchAndExit) {
  await runBench();
  process.exit(0);
}

console.log("Commands: /bench (latency + quality suite), /info (checkpoint metadata), /quit\n");

const rl = readline.createInterface({
  input: process.stdin,
  output: process.stdout,
  prompt: "you> ",
});

rl.prompt();

rl.on("line", async (line) => {
  const prompt = line.trim();
  if (!prompt) {
    rl.prompt();
    return;
  }
  if (prompt === "/quit" || prompt === "/exit") {
    rl.close();
    return;
  }
  if (prompt === "/info") {
    await checkHealth({ verbose: true });
    rl.prompt();
    return;
  }
  if (prompt === "/bench") {
    try {
      await runBench();
    } catch (err) {
      console.error(`Benchmark failed: ${err.message}`);
    }
    rl.prompt();
    return;
  }

  try {
    const { reply, serverSec, approxToks } = await sendChat(prompt, maxTokens);
    const tokRate = (approxToks / Math.max(serverSec, 1e-6)).toFixed(1);
    console.log(`\nmodel (${serverSec.toFixed(3)}s, ~${tokRate} tok/s)> ${reply}\n`);
  } catch (err) {
    console.error(`Request failed: ${err.message}`);
  }
  rl.prompt();
});

rl.on("close", () => {
  console.log("\nGoodbye!");
  process.exit(0);
});
