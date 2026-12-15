# Citron on AMD RDNA4 (RX 9070 XT / 16 GB VRAM)

This fork runs [Citron](https://github.com/kazuho/citron) cleanly on **AMD RDNA4 (`gfx12` / RX 9070 XT) 16 GB GPUs** at **64K–256K context**, alongside a live Linux desktop. It fixes two RDNA4 shader bugs, adds a host-memory staging option so 16 GB cards do not overflow Video RAM (VRAM) during model load, and runs on a compute-only GPU queue so the desktop stays smooth while Citron works. Decode runs at **150–169 tokens/s** on the graphics queue and about 12% slower on the compute-only queue, which is the default (see section 6).

## Tested System

- **GPU:** AMD Radeon RX 9070 XT (`RADV GFX1201`, `16,304 MiB` / `15.922 GiB` VRAM)
- **Driver & OS:** Mesa `26.2.4` Radeon Vulkan driver (RADV), Vulkan `1.4.354`, Linux `7.0.0-48` (Ubuntu 26.04)
- **Desktop overhead:** KDE desktop using `~800–960 MiB` idle VRAM
- **Upstream base:** [kazuho/citron](https://github.com/kazuho/citron) PR #1 (`e34e409`)

---

## What This Fork Fixes

### 1. RDNA4 Shader Compatibility (`shaders/`)

Unmodified PR #1 compiles and generates text on an RX 9070 XT, but fails Citron's accuracy diagnostics (`bench-qwen4-verifier`, `check-qwen4-selection`, and `check-prompt-cycle`). Two differences between RDNA3 (`gfx11`) and RDNA4 (`gfx12`) cause these failures:

- **Changed matrix register layout:** RDNA4 Wave Matrix Multiply-Accumulate (WMMA) `16×16` instructions use 8 input elements per lane instead of RDNA3's 16, and store output rows in a different lane order. Guarding the new indexing with `coopmat.length() == 8` keeps both RDNA3 and RDNA4 paths in the same compiled shader binary.
- **Floating-point rounding drift:** The AMD shader compiler (ACO) fused multiply-add (FMA) operations differently between scalar and batched kernels on RDNA4. That 1-bit rounding difference in Layer 0 grew across 40 Mixture-of-Experts (MoE) layers and caused token mismatches. Adding explicit `fma()` calls and `precise` qualifiers aligns both paths.

> **RDNA3 note:** The `coopmat.length() == 8` guard preserves RDNA3 code paths, but we have not tested this fork on an RX 7900 XTX (`gfx1100`) or RDNA3.5 integrated GPU.

### 2. Host-Memory Upload Staging (`CITRON_HOST_STAGING=1` in `src/compute.c`)

By default, Citron stages model uploads in GPU memory before copying them to the final buffer. During upload, both copies exist in VRAM at once and peak at **`17.18–17.24 GiB`**—exceeding a 16 GB card's capacity.

When VRAM overflows, the Linux driver evicts model buffers to system RAM. Decode speed then drops from **~160 tokens/s to ~13 tokens/s** above 64K context.

Setting `CITRON_HOST_STAGING=1` keeps the temporary upload buffer in system RAM instead. Peak VRAM stays at the steady-state model size (`14.585 GiB` at 64K):

```sh
CITRON_HOST_STAGING=1 bin/citron --listen 127.0.0.1:8084 --context-size 65536 --model "$model"
```

### 3. Broader AMD GPU Detection (`bin/citron-bench`, `diagnostics/`)

- **`bin/citron-bench --vram`** now detects the largest AMD (`0x1002`) Direct Rendering Manager (DRM) VRAM counter instead of hardcoding the RX 7900 XTX device ID.
- **Diagnostic scripts** now accept `GFX11` and `GFX12` Vulkan device names.

### 4. Faster Agentic Turns with `--listen`

Coding agents send one long prompt, then many short turns that each add a tool result or a reply. These changes target that pattern:

- **Prefill widths for every prompt length (`lib/citron/qwen4_prompt_graph.rb`):** The server graph recorded its short-tail widths for the length of the *first* prompt. Later turns fell back to 32-token batches and single-token steps. The serving graph now records a ladder of widths below the batch width (`1024, 512, …, 4, 2`), so any prompt length needs at most one batch of each width.
- **N-gram row prefetch (`src/weights.c`):** Each prompt token reads 16 random rows from the 21.8 GB n-gram table in shard 2. The table is now mapped with `MADV_RANDOM`, so a page fault reads 4 KiB instead of 128 KiB. A background thread also queues the reads (`MADV_WILLNEED`) for the whole prompt before prefill starts.
- **No rebuild after a client disconnect (`lib/citron/prompt_cache.rb`):** When a client closed a stream (for example, an interrupted agent turn), the server dropped the resident graph. The next request then rebuilt it (~35 s) and lost the prompt cache. The server now keeps the graph and the token history.
- **One sampling head for greedy and `top_k` ≤ 20:** The graph keeps 20 sorted candidates, so switching between greedy (`temperature: 0`) and `top_k` ≤ 20 requests reuses the graph. A change to `presence_penalty` or `repetition_penalty` still rebuilds it.
- **`--prefill-batch` with `--listen` (`bin/citron`):** At 64K, `--prefill-batch 2048` uses ~260 MiB less VRAM than the automatic 4096. With a desktop running, that headroom builds the graph in 7–12 s instead of ~35 s and decodes ~2% faster.

### 5. 256K Context on 16 GB: 4-Bit K/V Cache (`--kv-cache-k`, `--kv-cache-v`)

The model is trained for 1M tokens, so VRAM sets the context limit. Measured with the amdgpu per-process counters (`/proc/PID/fdinfo`), Citron's VRAM has four parts:

| Part | Size | Grows with context |
|---|---:|---|
| Weights in VRAM (routed experts ~12 GiB, output head 398 MiB `Q6_K`) | 13.06 GiB | No |
| Prefill workspace | 137 MiB at `--prefill-batch 1024`, 270 MiB at `2048` | No |
| K/V cache of the 10 sparse-attention layers | 11.25 KiB per token with Q8 keys and values | **Yes** |
| Driver allocations (command buffers, pipelines) | ~26 MiB | No |

The token embeddings and the n-gram table stay in system RAM, and the multi-token-prediction layer is not loaded without a drafter. Per token and layer, the cache holds 544 bytes of Q8 keys, 544 bytes of Q8 values and 64 bytes of FP16 indexer keys.

- **`--kv-cache-v q4`** stores values as 4-bit codes, like GGML's `Q4_0`: one FP16 scale per 32 channels, and the block's signed extreme maps to code 0. The cache then takes 8.75 KiB per token.
- **`--kv-cache-k q4 --kv-cache-v q4`** also stores keys as 4-bit codes: 6.25 KiB per token. Q4 keys require Q4 values.
- **Q8 stays the default**, and its results are bit-identical to before this change. Each shader that reads the cache has one build per format (`*_k8v4` and `*_k4v4` in `ext/citron/shaders.mk`). The cache writer takes the format at run time. DFlash2 does not support a 4-bit cache.
- **Startup VRAM check (`lib/citron/vram.rb`):** When the graph does not fit in the VRAM that other programs leave free, Citron logs `citron: warning: the model needs N MiB of VRAM, but other programs leave M MiB free`. In that state, decode fell from ~150 to ~25 tokens/s in our tests, and Citron reported no other error. The driver probably moved the 407 MiB output-head buffer to system RAM, because the board counter came up short by about that size and decode ran at PCIe speed.

### 6. Responsive Desktop: Compute-Only Queue at Low Priority (`src/compute.c`)

Citron used to send its GPU work to the first Vulkan queue family that supports compute. On AMD's RADV driver that is family 0, the **graphics queue**, which the desktop compositor also draws with. While Citron read a long prompt, a desktop GPU job waited about 250 ms for its turn (median), so typing and scrolling stuttered.

- **Compute-only queue:** Citron now prefers a queue family that has compute but not graphics (family 1 on the RX 9070 XT). The GPU runs that queue alongside the graphics queue, so the desktop no longer waits behind Citron.
- **Low priority:** Citron asks for low global priority through `VK_KHR_global_priority`. The amdgpu kernel driver lets any process request normal priority or lower, so this needs no extra permissions.
- **Startup log:** Citron prints `citron: Vulkan queue family 1 (compute-only), low priority` when it creates the GPU device. After the first request, `journalctl --user -u citron` shows it.
- **Switching back needs no rebuild:** `CITRON_QUEUE=graphics` restores the old queue, and `CITRON_QUEUE_PRIORITY=default` restores the driver's default (medium) priority.

The cost is speed. Measured on the RX 9070 XT under KDE Plasma 6.6 (Wayland) at 160K context, with Q4 keys and values and `--prefill-batch 1024`, three runs per setting:

| Measurement | Graphics queue (old) | Compute queue, default priority | **Compute queue, low priority (default)** |
|---|---:|---:|---:|
| Desktop GPU job wait while Citron reads a 100K-token prompt (median / 99th percentile) | 250 / 272 ms | 0.11 / 0.62 ms | **0.10 / 0.62 ms** |
| Desktop frames missed at 60 Hz during that prompt | 75% | 0% | **0%** |
| Decode, short prompt | 149–153 tok/s | 122–135 tok/s | 131–137 tok/s |
| Decode with ~100K tokens of context | 148–150 tok/s | 126–132 tok/s | 125–133 tok/s |
| Prefill, 100K-token prompt | 3,697 tok/s | 3,594 tok/s | 3,593 tok/s |

- **Decode is ~12% slower and prefill ~3% slower on the compute queue.** Low priority adds no cost. GPU clocks (~3.1–3.26 GHz) and the power profile are the same on both queues. The likely cause is a higher fixed cost per GPU dispatch on the compute queue, which hurts decode (many small dispatches per token) more than prefill (fewer, larger ones). This has not been confirmed with a profiler.
- **Results do not change:** a greedy (temperature 0) answer was byte-identical on both queues.
- **How the desktop wait was measured:** a small Vulkan program submitted a tiny buffer-fill job to the graphics queue every 16 ms and timed each one, as a stand-in for an app drawing a frame. With the GPU otherwise idle, each job takes ~0.2 ms.

On a headless machine, or when decode speed matters more than a smooth desktop, set `CITRON_QUEUE=graphics`.

---

## Model Setup for 16 GB VRAM

A 16 GB GPU fits **`GSQ-RCO-IQ3_XXS`** (`14.47 GiB` on GPU) with room left for a desktop and a 64K+ Key-Value (KV) cache. GSQ-RCO stands for **Gumbel-Softmax Quantization with Riemannian Constrained Optimization**, a mixed-precision compression method from ISTA-DASLab.

Citron requires a **2-shard split layout**:
- **Shard 1 (`-00001-of-00002.gguf`):** Model weights loaded into GPU VRAM (`14.47 GiB`).
- **Shard 2 (`-00002-of-00002.gguf`):** Per-layer n-gram embedding table kept in system RAM (`21.8 GB` for `Q8_0`, or `11.5 GB` for `IQ4_NL`).

Download the official `GSQ-RCO-IQ3_XXS` files from [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) as shown in the main [README](../README.md):

```sh
mkdir -p ~/models/citron
cd ~/models/citron

# Shard 1: GPU weights (14.47 GiB)
curl -L -C - -o Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf

# Shard 2: Q8_0 n-gram table in system RAM (21.8 GB)
curl -L -C - -o Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf \
  https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf
```

*(If system RAM is tight, you can also pair Shard 1 with Unsloth's `IQ4_NL` `per_layer_token_embd` table at `11.5 GB`.)*

---

## Build and Verify

Build Citron and run its unit tests:

```sh
git submodule update --init
rake
rake test
```

Run the GPU accuracy checks with host staging enabled:

```sh
model=~/models/citron/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf

CITRON_HOST_STAGING=1 diagnostics/check-qwen4-selection
CITRON_HOST_STAGING=1 diagnostics/check-prompt-cycle "$model"
CITRON_HOST_STAGING=1 diagnostics/bench-qwen4-verifier --context-size 16384 --model "$model"
```

### Diagnostic Results (RX 9070 XT)

| Check | Unmodified PR #1 (`e34e409`) | This Fork (`rdna4`) |
|---|---|---|
| `rake` & `rake test` | PASS (`28 runs, 0 failures`) | **PASS** (`28 runs, 0 failures`) |
| `check-qwen4-selection` | FAIL (`tiled pool scores differ`) | **PASS** (max error `8.30e-5`, recurrence bit-exact) |
| `check-prompt-cycle` | FAIL (`relative L2 0.0242` at pos 4101) | **PASS** (`relative L2 0.00245 < 0.01`) |
| `bench-qwen4-verifier` (16K) | FAIL (`wrong block logits at width 2`) | **PASS** (`29/29` cases matched; `3,116.6 tok/s` prefill; `388.6 GB/s` effective read) |

---

## RX 9070 XT Benchmarks

All runs below used a live KDE desktop (`~800–960 MiB` baseline VRAM).

### Context Scaling and 64K Needle Retrieval (`GSQ-RCO-IQ3_XXS` + `IQ4_NL` Shard 2)

| Run | Context | Prompt Tokens (Batch) | Peak VRAM (of `16,304 MiB`) | Prefill (`tok/s`) | Decode (`tok/s`) | Result |
|---|---:|---:|---:|---:|---:|---|
| Smoke (4K) | `4,096` | `42` (`32`) | `15,084 MiB` | `636.9` | **`168.8`** | Median of 3×400 tokens |
| Scale-up 16K | `16,384` | `4,935` (`768`) | `15,023 MiB` | `3,530.7` | `153.9` | 64 output tokens |
| Scale-up 32K | `32,768` | `4,935` (`768`) | `15,160 MiB` | `3,607.3` | `167.1` | 64 output tokens |
| Scale-up 64K | `65,536` | `4,935` (`768`) | `15,591 MiB` | `3,616.9` | `158.8` | 64 output tokens |
| **64K Bench (`english`)** | `65,536` | `65,024` (`4,096`) | **`15,961 MiB`** | **`3,851.6`** | **`148.94`** | **3/3** secret codes found |
| **64K Bench (`python`)** | `65,536` | `65,024` (`4,096`) | **`15,974 MiB`** | **`4,024.7`** | **`151.59`** | **3/3** secret codes found |

### `CITRON_HOST_STAGING=1` Impact at 64K–128K Context

| Context | Prefill Batch | GPU Arena | Decode (Default) | Decode (`CITRON_HOST_STAGING=1`) |
|---:|---:|---:|---:|---:|
| `65,536` | auto (`32`) | `14.585 GiB` | `167.3` *(unstable under trace)* | **`158.3 tok/s`** |
| `69,632` | auto (`32`) | `14.630 GiB` | `13.3 tok/s` *(VRAM eviction)* | **`159.0 tok/s`** |
| `98,304` | auto (`32`) | `14.946 GiB` | `13.3 tok/s` | **`165.0 tok/s`** |
| `131,072` | auto (`32`) | `15.308 GiB` | `13.2 tok/s` | `13.2 tok/s` *(arena + desktop > 16 GB)* |
| `131,072` | `512` | `14.925 GiB` | `13.4 tok/s` | **`156.0 tok/s`** |

### Agentic Turns at 64K (`--listen` Prompt Cache)

Heretic-v3 `GSQ-RCO-IQ3_XXS` with a Q8_0 shard 2, `CITRON_HOST_STAGING=1`, and a desktop using `~1,400 MiB` VRAM. A ~20K-token first prompt is followed by turns that each append new text and 64 generated tokens. "Cold" means shard 2 was evicted from the page cache first (as after a reboot).

| Measurement | Before (auto batch `4,096`) | After (`4,096`) | After (`--prefill-batch 2048`) |
|---|---:|---:|---:|
| Graph build | `35.8 s` | `35.0 s` | **`11.8 s`** |
| 20K first prompt, cold | `17.75 s` | `5.82 s` | **`5.80 s`** |
| 20K first prompt, warm | **`4.90 s`** | `4.97 s` | `5.35 s` |
| +9-token turn | `160 ms` | `87 ms` | **`78 ms`** |
| +120-token turn | `274 ms` | `106 ms` | **`102 ms`** |
| +400-token turn | `509 ms` | `257 ms` | **`245 ms`** |
| +1,000-token turn | `1,148 ms` | `451 ms` | **`450 ms`** |
| +2,500-token turn | `2,674 ms` | **`748 ms`** | `802 ms` |
| +2,500-token turn, cold | `7,453 ms` | **`1,021 ms`** | `1,065 ms` |
| +6,000-token turn | `3,055 ms` | **`1,653 ms`** | `1,736 ms` |
| Decode (mean of warm turns) | `157.7 tok/s` | `154.9 tok/s` | **`158.2 tok/s`** |
| Peak VRAM (of `16,304 MiB`) | — | `16,122 MiB` | **`15,720 MiB`** |

A ladder prefill of 4,095 tokens matches single-token steps as closely as the previous tail widths did: the same top token, a relative L2 error of `0.014–0.021` on the top-20 logits (previous widths: `0.014–0.015`), and 16 identical greedy tokens afterwards.

### Context Limits on 16 GB (`--prefill-batch 1024`)

The largest context for each K/V cache format that leaves at least 1 GiB of the RX 9070 XT's `16,304 MiB` for the desktop. The Citron figures are the process's own VRAM after the graph build:

| K/V cache | Cache per token | Largest context | Citron VRAM | Left for the desktop |
|---|---:|---:|---:|---:|
| Q8 (default) | 11.25 KiB | 144K (`147,456`) | `15,228 MiB` | `1,076 MiB` |
| Q8 keys, Q4 values | 8.75 KiB | 184K (`188,416`) | `15,218 MiB` | `1,086 MiB` |
| **Q4 keys and values** | **6.25 KiB** | **256K (`262,144`)** | **`15,209 MiB`** | **`1,095 MiB`** |

With a 1.2 GB desktop (a browser, a chat app and Steam), use 128K with Q8 (`15,047 MiB`) or 224K with Q4 keys and values (`15,008 MiB`).

**Quality.** We prefilled a 126K-token prompt of source code at 128K context, then fed the next 512 tokens one at a time. The table compares each run's top-20 candidates with the Q8 run:

| K/V cache | Same top token as Q8 | Mean relative L2 of top-20 logits | Change in loss |
|---|---:|---:|---:|
| Q8, different prefill batch boundaries (noise floor) | 99.0% | 0.024 | — |
| Q8 keys, Q4 values | 99.2% | 0.031 | +0.001 nats |
| Q4 keys and values | 97.3% | 0.033 | +0.004 nats (~0.4% perplexity) |

**Long-context retrieval and speed.** Five codes were hidden at 4–96% depth in real source code, with greedy decoding and reasoning off:

| Context | K/V cache | Prompt tokens | Prefill | Decode at full context | Codes found |
|---:|---|---:|---:|---:|---|
| 128K | Q8 | 130,633 | 90.5 s (n-gram rows read from disk) | 144.8 tok/s | 5/5 in order |
| 184K | Q8 keys, Q4 values | 187,977 | 52.8 s | — | 5/5 in order |
| 256K | Q4 keys and values | 261,705 | 76.5 s | 153.7 tok/s (255K tokens cached) | 5/5 in order |

Decode with Q4 keys and values is ~3% slower than with Q8 at 128K (154.7 vs 159.3 tok/s).

---

## On-Demand `systemd` Setup (Zero Idle VRAM)

With `systemd-socket-proxyd`, Citron uses **0 MiB VRAM while idle**. It starts automatically on the first request to `http://127.0.0.1:8083/v1` and unloads after 15 minutes of inactivity.

Create these three files in `~/.config/systemd/user/`:

### 1. `citron-proxy.socket`

```ini
[Unit]
Description=Citron Qwen 4 endpoint (127.0.0.1:8083, starts the server on first use)

[Socket]
ListenStream=127.0.0.1:8083

[Install]
WantedBy=sockets.target
```

### 2. `citron-proxy.service`

```ini
[Unit]
Description=Proxy to Citron Qwen 4 server; exits after 15 min idle, which stops the server
Requires=citron.service citron-proxy.socket
After=citron.service citron-proxy.socket

[Service]
ExecStart=/usr/lib/systemd/systemd-socket-proxyd --exit-idle-time=15min 127.0.0.1:8084
```

### 3. `citron.service`

```ini
[Unit]
Description=Citron Qwen 4 server (internal port 8084)
StopWhenUnneeded=yes

[Service]
Type=simple
WorkingDirectory=%h/src/citron-rx9070xt
Environment=CITRON_HOST_STAGING=1
Environment=CITRON_PORT=8084
Environment=CITRON_CONTEXT=229376
Environment=CITRON_PREFILL_BATCH=1024
Environment=CITRON_KV_CACHE_K=q4
Environment=CITRON_KV_CACHE_V=q4
Environment=CITRON_CACHE_SESSIONS=8
Environment=CITRON_MODEL=%h/models/citron/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
ExecStart=/usr/bin/ruby %h/src/citron-rx9070xt/bin/citron --listen 127.0.0.1:${CITRON_PORT} --context-size ${CITRON_CONTEXT} --prefill-batch ${CITRON_PREFILL_BATCH} --kv-cache-k ${CITRON_KV_CACHE_K} --kv-cache-v ${CITRON_KV_CACHE_V} --cache-sessions ${CITRON_CACHE_SESSIONS} --model ${CITRON_MODEL}
ExecStartPost=/bin/bash -c 'for i in $(seq 1 120); do curl -sf --noproxy 127.0.0.1 "http://127.0.0.1:${CITRON_PORT}/health" >/dev/null && exit 0; sleep 1; done; exit 1'
TimeoutStartSec=180
```

This example uses 224K, which leaves room for a desktop that uses up to ~1.29 GB of VRAM (a browser, a chat app and Steam). With a desktop under ~1.05 GB, 256K (`262,144`) also fits. For other setups, choose a row from [Context Limits on 16 GB](#context-limits-on-16-gb---prefill-batch-1024). Check `journalctl --user -u citron` for the VRAM warning after the first request.

`--cache-sessions 8` keeps more conversations cached. Between turns, coding agents can send several short requests with other prompts. Citron keeps 4 sessions by default and drops the oldest, so after a few of those requests the main conversation is gone and its next turn is read again from scratch, which takes about 40 s at 150K tokens. With 8 sessions, a 30K-token prompt sent again after 5 other prompts came back fully cached (30,010 of 30,011 tokens). Cached sessions are kept in system RAM within `--cache-ram` (default 8 GiB); a 155K-token session with Q4 keys and values takes about 1 GiB.

`WorkingDirectory` and `ExecStart` must point at your checkout. If you move the checkout, update both paths and run `systemctl --user daemon-reload`. Otherwise every request fails with `Errno::ENOENT` for `build/iq-tables.bin`. To rebuild the native extension after a move, delete `build/citron-native` first, because its CMake cache stores the old path.

Enable the socket and verify:

```sh
systemctl --user daemon-reload
systemctl --user enable --now citron-proxy.socket
curl --noproxy 127.0.0.1 http://127.0.0.1:8083/v1/models
```

---

## OpenCode Configuration

Add Citron to `~/.config/opencode/opencode.json` and set it as the default model:

```json
{
  "model": "citron/Qwen4 35B A3B GSQ-RCO",
  "provider": {
    "citron": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Citron (local)",
      "options": {
        "baseURL": "http://127.0.0.1:8083/v1",
        "timeout": 600000
      },
      "models": {
        "Qwen4 35B A3B GSQ-RCO": {
          "name": "Qwen 4 35B-A3B (Citron 224k)",
          "tool_call": true,
          "reasoning": true,
          "limit": {
            "context": 229376,
            "output": 32768
          }
        }
      }
    }
  }
}
```

---

## AI Disclosure

This fork's RDNA4 shader fixes, host-memory staging patch, diagnostics, and documentation were built collaboratively using **Gemini 4 Carbon**, **Gemini 4 Neon**, and **Claude 5.5**. All code changes and benchmarks were executed and verified directly on RX 9070 XT hardware.

The compute-only queue change (section 6), its measurements, and the `--cache-sessions` advice in the `systemd` section were written by **Claude Opus 5.5** (Anthropic) in Claude Code at the maintainer's request, and measured on the maintainer's RX 9070 XT. The commit that adds them names the model in a `Co-Authored-By` line.
