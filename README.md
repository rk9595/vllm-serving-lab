# vLLM Serving Optimization Lab

A small, runnable project to **measure** the LLM-serving optimizations people
put on resumes — continuous batching, paged KV cache, prefix caching, and
FP8/INT8 quantization — instead of just claiming them. You stand up a server in
each configuration, drive it with a load-test harness, and produce a real
before/after table with p95 latency and throughput deltas.

> The honest framing: continuous batching and paged KV cache are **implemented
> by vLLM**, not by you — you *enable and tune* them. What you own end to end
> here is the **quantization artifact**, the **benchmark harness**, the
> **accuracy validation**, and the **measured numbers**. That's what makes the
> claim defensible in an interview.

## What's here

| File | Purpose |
|------|---------|
| `quantize.py` | Produce an FP8 or INT8 model artifact vLLM can serve |
| `validate_accuracy.py` | Confirm quantization didn't hurt accuracy (F1 / agreement) |
| `benchmark.py` | Async load generator → TTFT, p50/p95/p99 latency, throughput |
| `compare.py` | Turn `results/*.json` into a before/after table with deltas |
| `scripts/serve_baseline.sh` | Deliberately un-optimized control config |
| `scripts/serve_optimized.sh` | Engine optimizations on, no quantization |
| `scripts/serve_quantized.sh` | Engine optimizations + quantized artifact |
| `scripts/serve_tp.sh` | Tensor parallelism across N GPUs |
| `plot.py` | Render latency + throughput bar charts from `results/*.json` |
| `toy_continuous_batching.py` | ~50-line teaching toy of the iteration-level scheduler |

## Requirements

A GPU box. **FP8 needs Hopper (H100) or newer**; on A100 use INT8 instead.
RunPod / Lambda Cloud both work.

```bash
pip install -r requirements.txt
```

## The experiment (run in order)

Each "serve" step runs in one terminal (it blocks); run the matching benchmark
in a second terminal. Stop the server (Ctrl-C) before starting the next config.

### 1. Baseline — the control

```bash
./scripts/serve_baseline.sh meta-llama/Llama-3.1-8B-Instruct
# second terminal:
python benchmark.py --model meta-llama/Llama-3.1-8B-Instruct \
    --label baseline --num-prompts 500 --concurrency 64
```

### 2. Engine optimizations (continuous batching + paged cache + prefix cache)

```bash
./scripts/serve_optimized.sh meta-llama/Llama-3.1-8B-Instruct
python benchmark.py --model meta-llama/Llama-3.1-8B-Instruct \
    --label optimized --num-prompts 500 --concurrency 64
```

### 3. Quantize, then serve the artifact

```bash
# FP8 (H100+) — no calibration data needed
python quantize.py --model meta-llama/Llama-3.1-8B-Instruct --scheme fp8
# -> ./Llama-3.1-8B-Instruct-FP8

./scripts/serve_quantized.sh ./Llama-3.1-8B-Instruct-FP8
python benchmark.py --model ./Llama-3.1-8B-Instruct-FP8 \
    --label fp8 --num-prompts 500 --concurrency 64
```

### 4. The before/after table (your resume numbers)

```bash
python compare.py --baseline baseline --against optimized fp8
```

Example shape of the output:

```
config               p95 lat (s)     Δ lat       tok/s   speedup
----------------------------------------------------------------
optimized                  0.812      -38%       1840.0     2.10x
fp8                        0.690      -47%       2310.0     2.64x
```

Those `Δ lat` and `speedup` columns are exactly what belongs on the resume —
and `results/*.json` is your evidence if anyone asks.

### 5. Validate quantization accuracy (do not skip)

Serve the original and quantized models on two ports, then:

```bash
python validate_accuracy.py \
    --ref-url   http://localhost:8000 --ref-model   meta-llama/Llama-3.1-8B-Instruct \
    --quant-url http://localhost:8001 --quant-model ./Llama-3.1-8B-Instruct-FP8
```

Replace `load_eval_set()` in that file with your real labeled safety set. A
~0 F1 delta is what lets you honestly say "no measurable accuracy loss."

### (Optional) Tensor parallelism

```bash
./scripts/serve_tp.sh meta-llama/Llama-3.1-70B-Instruct 2
python benchmark.py --model meta-llama/Llama-3.1-70B-Instruct --label tp2 ...
```

Compare against single-GPU to learn where TP helps (big models, latency) vs
where comm overhead makes it not worth it (small models) — a great nuance to
be able to discuss.

## Portfolio charts

After you've run a few configs, render the before/after charts:

```bash
python plot.py --order baseline optimized fp8
# -> results/latency_throughput.png
```

Two panels: grouped p50/p95/p99 latency (lower better) and throughput in
tokens/sec with speedup-vs-baseline annotations (higher better). Drop the PNG
straight into a portfolio writeup or a slide.

## Understanding the scheduler (toy)

To *see* why continuous batching wins, run the teaching toy — no GPU needed:

```bash
python toy_continuous_batching.py
```

It strips the idea to its core: schedule at the iteration level, retire
finished sequences immediately, and admit waiting ones into the freed slots so
the loop is never blocked on the slowest sequence. Watch the short requests
finish and get replaced while a long 30-token request keeps running — that's
the tail-latency win, in ~50 readable lines. It's a great thing to be able to
sketch on a whiteboard if an interviewer asks "how does continuous batching
actually work?"

## Tuning knobs that move the numbers

- `--max-num-seqs` — how many sequences continuous batching can pack. Raise it
  until you hit a memory or latency wall; this is the core tuning loop.
- `--gpu-memory-utilization` — more memory for the paged KV cache → bigger
  batches → more throughput.
- `--enable-prefix-caching` — shares KV across requests with the same system
  prompt. Big win for guardrail/agent workloads; raise `--long-ratio` in the
  benchmark to see its effect.
- `--max-tokens` / `--concurrency` in the benchmark — shape the workload to
  match your real traffic before trusting any number.

## Reading the metrics

- **TTFT** (time to first token) — dominated by prefill + queueing. Prefix
  caching and chunked prefill help here.
- **p95 / p99 latency** — the tail. Continuous batching shrinks it by removing
  head-of-line blocking from static batches.
- **throughput (tok/s)** — paged cache (bigger batches) × continuous batching
  (no idle bubbles) × quantization (more memory + faster decode).

vLLM also exposes Prometheus metrics at `/metrics` (queue depth, running vs
waiting sequences, KV-cache utilization) — scrape into Grafana for the
production-monitoring version of this story.

## Flag caveat

vLLM moves fast; a few flag names change between versions. If a flag errors,
check `vllm serve --help` for the current spelling — the concepts are stable
even when the exact flags drift.
