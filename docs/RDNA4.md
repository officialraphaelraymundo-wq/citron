# Citron on AMD RDNA4 (RX 9070 XT / 16 GB VRAM)

This fork runs [Citron](https://github.com/kazuho/citron) cleanly on **AMD RDNA4 (`gfx12` / RX 9070 XT) 16 GB GPUs** at **64K–128K context** and **150–169 tokens/s**, alongside a live Linux desktop. It fixes two RDNA4 shader bugs and adds a host-memory staging option so 16 GB cards do not overflow Video RAM (VRAM) during model load.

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
Environment=CITRON_CONTEXT=65536
Environment=CITRON_MODEL=%h/models/citron/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
ExecStart=/usr/bin/ruby %h/src/citron-rx9070xt/bin/citron --listen 127.0.0.1:${CITRON_PORT} --context-size ${CITRON_CONTEXT} --model ${CITRON_MODEL}
ExecStartPost=/bin/bash -c 'for i in $(seq 1 120); do curl -sf --noproxy 127.0.0.1 "http://127.0.0.1:${CITRON_PORT}/health" >/dev/null && exit 0; sleep 1; done; exit 1'
TimeoutStartSec=180
```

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
          "name": "Qwen 4 35B-A3B (Citron 64k)",
          "tool_call": true,
          "reasoning": true,
          "limit": {
            "context": 65536,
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
