# Qwen4-35B-A3B EXL3 4bpw (`mul1`) + DFlash2 / MTP + Vision on 1× RTX 5090 (32 GB)

Native CUDA serving recipe for official **[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** quantized to **EXL3 4.00 bpw (`mul1` codebook)** ([BobClawblaw/Qwen4-35B-A3B-EXL3-4bpw](https://huggingface.co/BobClawblaw/Qwen4-35B-A3B-EXL3-4bpw) @ `d9a86ee1ee4b`) running in **TensorFold** (`BobClawblaw/TensorFold` branch `qwen4-35b-5090-exl3` @ `2e03d1263d9e`) on a single **32 GB NVIDIA RTX 5090 (`sm_120`)**.

- **Full `262,144` BF16 KV context + `--vision` + DFlash2** simultaneously in 32 GB VRAM (`23.27 GiB` model, `6.01 GiB/stream`, `~24.6 / 32.6 GiB` idle VRAM).
- **6 / 6 `recipe-harness` gate PASS:** **10/10** logic (thinking off, **369.4 tok/s**), **10/10** logic (thinking on, **403.5 tok/s**), **6/6** vision (**249.2 tok/s**), **18/18** structured, **5/5** tools, **4/4 exact** speculative parity (**287.2** vs **153.2 tok/s**, **1.87×**).
- **Essentially lossless vs BF16:** WikiText-2 perplexity **`7.4741`** vs **`7.4817`** BF16 (**`-0.10%`**), **0.0393** mean KL (`0.00028` median KL on high-confidence tokens), **92.18%** exact greedy top-1 agreement across 204,800 tokens.
- **Zero-drafter fallback included:** Preserves all **31 lossless BF16 `mtp.*` tensors**, so `DRAFTER=mtp` serves built-in MTP at **262K + vision** with no external drafter download (`290.3` / `276.6 tok/s`, **10/10 + 10/10**).

**Live `recipe-harness` dashboard:** [Run `20261207-051917-logic`](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-a3b-exl3-5090/20261207-051917-logic/) | [10-Question Logic Gate](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-5090/)

---

## Quality vs Original BF16 Weights

### 1. Direct Token-by-Token WikiText-2 Test Comparison (`100 × 2048 = 204,800` tokens)

Evaluated with ExLlamaV3 `eval/model_diff.py` (exact full-vocab logits, applying TensorFold's scalar FP8 PLE `weight_scale = 0.00512695`) directly against `Qwen/Qwen4-35B-A3B@849378c8db0d` BF16:

| Metric | Original BF16 (`105.87 GiB`) | EXL3 4bpw + FP8 PLE (`41.91 GiB`) | Delta |
| --- | ---: | ---: | ---: |
| **WikiText-2 Perplexity** | **7.4817** | **7.4741** | **-0.0076 (-0.10%)** |
| **Ground-Truth in Top-1** | 56.50% | **56.52%** | **+0.02 pp** |
| **Ground-Truth in Top-5** | 79.50% | **79.50%** | **0.00 pp** |
| **Greedy Top-1 Agreement** | — | **92.18%** exact match | — |
| **Mean KL `KL(EXL3 \|\| BF16)`** | — | **0.0393** (median **0.0128**, p90 **0.0849**) | — |
| **Mean KL `KL(BF16 \|\| EXL3)`** | — | **0.0393** | — |

#### KL Divergence by BF16 Reference Confidence

| BF16 Top-Token Prob | Share of Tokens | Mean KL | Median KL |
| --- | ---: | ---: | ---: |
| `[0.95, 1.00]` (confident) | 25.9% | **0.00385** | **0.00028** |
| `[0.75, 0.95)` | 15.2% | 0.03054 | 0.00826 |
| `[0.50, 0.75)` | 19.2% | 0.04906 | 0.01729 |
| `[0.25, 0.50)` | 25.9% | 0.05836 | 0.02606 |
| `[0.00, 0.25)` (uncertain) | 13.8% | 0.06609 | 0.03501 |

### 2. Layer-by-Layer Calibration Fidelity (`250 × 2048` Hessian Calibration)

All 40 transformer layers (`30,720` routed expert matrices) quantized with ExLlamaV3 1.7.0 (`mul1` 4.00 bpw), leaving all `1,258` non-routed-expert tensors verbatim BF16/F32:

- **Layer cosine similarity vs BF16:** mean **0.999834** (`cos_err = 0.000166`, range `0.000035–0.000305`)
- **Layer SQNR:** mean **50.35 dB** (range `42.25–75.60 dB`)
- **Layer relative Frobenius error (`rfn`):** mean **1.22%** (`0.0044–0.0297`)
- **Per-expert `proxy_err` (`30,720` matrices):** mean **0.00245** (`0.00024–0.00434`)

---

## Verified `recipe-harness` Gate (`20261207-051917-logic`, `262,144` Context + `--vision` + DFlash2)

Served on 1× NVIDIA RTX 5090 (32 GB, `sm_120`), `recipe_commit = 4afb014`, `engine_commit = 2e03d1263`, `TF_FLASHNEXT_CHUNK = 512`, `--prompt-cache-gib 0`:

### 10-Question Logic Gate (`10/10` Off + `10/10` On)

- **Thinking Off** (`max_tokens=4096`): **10/10 (100.0%) — PASS** | **369.4 tok/s** | 5,107 tokens | 13.8 s total | 0 cut
- **Thinking On** (`max_tokens=50176`): **10/10 (100.0%) — PASS** | **403.5 tok/s** | 5,794 tokens | 6,434 reasoning chars | 14.4 s total | 0 cut | 0 `<think>` leaks

| # | Question | Dimension | Want | Thinking Off | Thinking On | Trace |
|---:|---|---|---:|---|---|---|
| 1 | `river-capacity` | Premise faithfulness | `3` | **PASS** (`3`, 273.3 tok/s, 2.09s) | **PASS** (`3`, 303.8 tok/s, 1.46s, 598c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-5090/river-capacity/) |
| 2 | `syllogism` | Formal syllogistic logic | `C` | **PASS** (`C`, 343.6 tok/s, 1.57s) | **PASS** (`C`, 311.7 tok/s, 1.94s, 1,011c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-5090/syllogism/) |
| 3 | `knights-knaves` | Self-referential deduction | `Bob` | **PASS** (`Bob`, 410.2 tok/s, 0.94s) | **PASS** (`Bob`, 377.5 tok/s, 2.02s, 1,290c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-5090/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction | `Delta` | **PASS** (`Delta`, 335.8 tok/s, 1.77s) | **PASS** (`Delta`, 377.7 tok/s, 1.59s, 608c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-5090/scheduling-csp/) |
| 5 | `bayes-base-rate` | Base-rate Bayes | `25` | **PASS** (`25`, 457.1 tok/s, 1.17s) | **PASS** (`25`, 462.0 tok/s, 0.89s, 250c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-5090/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential mutation | `23` | **PASS** (`23`, 501.5 tok/s, 0.66s) | **PASS** (`23`, 518.8 tok/s, 1.09s, 497c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-5090/state-tracking/) |
| 7 | `code-trace` | Control-flow simulation | `68` | **PASS** (`68`, 471.7 tok/s, 0.78s) | **PASS** (`68`, 514.4 tok/s, 1.35s, 497c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-5090/code-trace/) |
| 8 | `adversarial-pigeonhole` | Worst-case combinatorics | `21` | **PASS** (`21`, 297.1 tok/s, 2.76s) | **PASS** (`21`, 359.2 tok/s, 2.07s, 1,237c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-5090/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (CRT) | `58` | **PASS** (`58`, 519.6 tok/s, 1.28s) | **PASS** (`58`, 503.0 tok/s, 1.32s, 327c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-5090/modular-crt/) |
| 10 | `dedup-invariant` | Ratio invariant | `100` | **PASS** (`100`, 371.2 tok/s, 0.82s) | **PASS** (`100`, 482.6 tok/s, 0.63s, 119c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-5090/dedup-invariant/) |

### Speculative Decoding (`DFlash2` vs Undrafted)

**287.2 tok/s** drafted vs **153.2 tok/s** undrafted (**1.87×** speedup) | **4/4 EXACT** greedy parity | **2.97 tok/round**, 31% accepted (`10.3 ms/round`):

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
| --- | ---: | ---: | ---: | ---: | --- |
| `prose` | 188.7 | 153.4 | **1.23×** | 0.02 s | **EXACT** (`a1e48e2bda8d`) |
| `code` | 323.2 | 153.2 | **2.11×** | 0.02 s | **EXACT** (`72b64990bb56`) |
| `structured` | 392.3 | 153.2 | **2.56×** | 0.03 s | **EXACT** (`461a5d229f9e`) |
| `list` | 244.7 | 153.1 | **1.60×** | 0.03 s | **EXACT** (`7b71282d20ca`) |

### Built-in Vision (`6/6`, `249.2 tok/s`, `1.3 s` total) & Structured / Tools

- **Vision:** **6/6 (100.0%)** — `color-shape` (`red circle`, 112.3 tok/s), `ocr-code` (`CODE-4829`, 192.5 tok/s), `object-count` (`5`, 278.2 tok/s), `spatial-layout` (`triangle`, 266.2 tok/s), `multi-image-compare` (`164`, 315.2 tok/s), `chart-bar-max` (`B`, 278.4 tok/s).
- **Structured Output:** **18/18 obey**, **12/12** drafted == plain, bad regex → HTTP 400.
- **Tool Calling:** **5/5** tool cases right.

---

## Comparison Against Other RTX 5090 Qwen4-35B Recipes

| Recipe (1× RTX 5090 32 GB) | Model VRAM | Max Context (+ Vision) | Logic Off | Logic On | Vision | Speculative | WikiText-2 PPL vs BF16 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **This recipe (`Qwen4-35B-A3B` EXL3 4bpw + DFlash2)** | **23.27 GiB** | **262,144** (1 stream) | **10/10** (`369.4 t/s`) | **10/10** (`403.5 t/s`) | **6/6** (`249.2 t/s`) | **287.2** vs 153.2 (**1.87×**, 4/4 exact) | **7.4741** vs 7.4817 (**-0.10%**) |
| **This recipe (`DRAFTER=mtp`, built-in MTP)** | **23.15 GiB** | **262,144** (1 stream) | **10/10** (`290.3 t/s`) | **10/10** (`276.6 t/s`) | **6/6** (`66.7 t/s`) | **208.1** vs 152.3 (`1.37×`, 4/4 exact) | **7.4741** vs 7.4817 (**-0.10%**) |
| [Qwen4-35B-OBLITERATED EXL3 4bpw + DFlash2](https://github.com/BobClawblaw/qwen4-35b-obliterated-exl3-5090) | 23.27 GiB | **262,144** (1 stream) | 9/10 (`383.3 t/s`) | **10/10** (`382.9 t/s`) | **6/6** (`234.6 t/s`) | **296.7** vs 153.2 (**1.94×**, 4/4 exact) | 7.6192 vs 7.6106 (+0.11%) |
| [Cyber-Frost-35B NVFP4 + DFlash2](https://github.com/BobClawblaw/cyber-frost-35b-nvfp4-5090-dflash2) | 24.87 GiB | 196,608 (1 stream) | 9/10 (`399.4 t/s`) | **10/10** (`377.9 t/s`) | **6/6** (`220.8 t/s`) | **300.6** vs 157.9 (**1.90×**, 4/4 exact) | — |
| [Cyber-Frost-35B NVFP4 + MTP](https://github.com/BobClawblaw/cyber-frost-35b-nvfp4-5090) | 24.87 GiB | 196,608 (1 stream) | 9/10 (`286.1 t/s`) | **10/10** (`280.3 t/s`) | — | 273–331 t/s (ruler) | — |

---

## Quickstart

### Prerequisites
- NVIDIA RTX 5090 (32 GB, `sm_120`; or `SM=121` on DGX Spark GB10) with CUDA Toolkit (`nvcc`) and ≥ 32 GB host RAM (for the host-mapped `19.4 GiB` FP8 PLE table)
- Zig `0.17.0` (matches `.zig-version` in TensorFold) and Python 3.11+ with `huggingface_hub`

### Run
```bash
git clone https://github.com/BobClawblaw/qwen4-35b-a3b-exl3-5090.git
cd qwen4-35b-a3b-exl3-5090

# Validate resolved settings & serve command (no downloads or GPU access)
python3 -m cuda validate

# Download pinned HF checkpoint + DFlash2 drafter, build TensorFold sm_120 + vision codecs, and start
python3 -m cuda up

# Check health & VRAM
python3 -m cuda status

# Send a quick greedy prompt
python3 -m cuda chat "What is 17 * 23?"

# Stop the server
python3 -m cuda down
```

### Common Overrides (via `local.toml` or env vars)
```bash
# Default: official RadixArk Qwen4-35B-A3B DFlash2 drafter (RadixArk/Qwen4-35B-A3B-Dflash2)
DRAFTER=radixark python3 -m cuda up

# Optional: Blackfrost Cyber-Frost DFlash2 drafter for cybersecurity workloads (alias: DRAFTER=cyber)
DRAFTER=blackfrost python3 -m cuda up

# Use built-in lossless MTP (zero external drafter download, 262K + vision)
DRAFTER=mtp python3 -m cuda up

# Plain target reference (no speculative drafting)
PROFILE=reference python3 -m cuda up

# Two concurrent streams at 131K each
PARALLEL=2 CONTEXT=131072 python3 -m cuda up

# Enable reasoning by default (requests can always override via chat_template_kwargs.enable_thinking)
THINKING=true python3 -m cuda up

# Generate a systemd service unit under tf_cache
python3 -m cuda systemd --host 0.0.0.0 --port 30000
```

## Reproducing the Quantization

`convert/recipe.yaml` and `convert/quantize_exl3.py` reproduce the exact checkpoint from official `Qwen/Qwen4-35B-A3B` BF16 weights (`~47 min` on an RTX 5090 using ExLlamaV3 1.7.0).

## License & Attribution

Recipe scripts, config, and tests: **MIT** (`LICENSE`). Engine (`TensorFold`), model weights (`Qwen/Qwen4-35B-A3B`, `BobClawblaw/Qwen4-35B-A3B-EXL3-4bpw`), and drafters (`RadixArk/Qwen4-35B-A3B-Dflash2` default, `Blackfrost-AI/Cyber-Frost-35B-DFlash2` optional cyber preset): **Apache-2.0** (`NOTICE`, `LICENSES/Apache-2.0.txt`).
