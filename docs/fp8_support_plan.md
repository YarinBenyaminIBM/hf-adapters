# FP8 Support Plan — hf-adapters

Status (2026-12-17): **Phase 0 and Phase 1 (dense models) verified on CPU and on Spyre** —
see §7a, §8, §9. `weight_only` keeps FP8 weights resident on the card. **MoE (OLMoE) verified
on Spyre in both modes** — §9a: `weight_only` halves card memory (12.9 → 6.6 GB), prefill
−46%, decode 1.4× `dequantize` (was 4.4× before the expert-major pool layout). Fusion, the
remaining MoE decode gap and Phase 3 (FP8 matmul) next.

## 1. What hf-adapters supports today

### Weight formats

| Format | Supported | How |
|---|---|---|
| safetensors (`*.safetensors`, sharded or single) | ✅ | Through Transformers `from_pretrained`; a few adapters also read shards directly with `safetensors.safe_open` (`hf_xpress_qwen3.py`, `hf_pixtral_vision.py`, `hf_siglip_vision.py`) |
| PyTorch pickles (`pytorch_model*.bin`) | ✅ (implicitly) | Through `from_pretrained`; no adapter-specific code |
| GGUF, ONNX, GPTQ, AWQ, bitsandbytes, NVFP4/modelopt | ❌ | Nothing in the code; the weekly scan files them as `quantized_model` and treats them as unrelated |
| FP8 | ⚠️ one case only | Ministral-3 (blocked-FP8) works because Transformers dequantizes it to bf16 on load without a GPU |

### Weight dtypes

`dtype_for_model_path` (`auto_spyre_model.py:336`) picks the dtype:
1. per-model override in `MODEL_DTYPE_POLICIES` (e.g. EmbeddingGemma → bf16, Granite 4.0 1B → fp32 on CPU),
2. otherwise `config.dtype` (or `text_config.dtype`),
3. otherwise fp16.
fp32 is forced down to fp16 on Spyre. So in practice: **fp16 and bf16 on Spyre; fp32 also on CPU.**
FP8 checkpoints declare `dtype: bfloat16` in their config, so they already default to bf16 —
the right choice (fp16 can overflow activations).

### Dependencies

`compressed-tensors` is **not** a dependency. Without it, every RedHatAI / Granite FP8
checkpoint fails to load. Add it as an optional extra: `hf-adapters-spyre[fp8]`.

## 2. FP8 checkpoints on the Hub (from `statistics-learning/`)

176 of the top-5000 text-generation repos are FP8. Formats that matter, all confirmed
on the Hub (2026-12-10):

| `quant_method` | Weight scales | Activations | Example (small, ungated) |
|---|---|---|---|
| `fp8` (Transformers FineGrainedFP8) | one per **128×128 block** (`weight_scale_inv`) | dynamic | `Qwen/Qwen3-0.6B-FP8` |
| `compressed-tensors`, `FP8-dynamic` | one per **output row** (`weight_scale`) | dynamic per token | `RedHatAI/Llama-3.2-1B-Instruct-FP8-dynamic`, `RedHatAI/Qwen2.5-1.5B-Instruct-FP8-dynamic` |
| `compressed-tensors`, `FP8` | one per **tensor** | static (`input_scale` in ckpt) | `RedHatAI/Llama-3.2-1B-Instruct-FP8` |
| `fbgemm_fp8` | per row | dynamic per token | `meta-llama/Llama-3.1-405B-FP8` only — skip for now |

Out of scope: DeepSeek V3/V4, GLM-MoE-DSA, Kimi, MiniMax (no adapters, >200B), NVFP4.

## 3. The idea in one picture

An FP8 checkpoint stores each weight as a 1-byte number plus a shared **scale**:
`real weight ≈ fp8_value × scale`.

| | When we convert FP8 → bf16 | Memory | Speed |
|---|---|---|---|
| Phase 0 `dequantize` | once, at load; FP8 thrown away | same as bf16 | same as bf16 |
| Phase 1 `weight_only` | inside each layer, every forward | **½ for linear weights** | same as bf16 *unless* the compiler fuses the convert into the matmul — then decode (memory-bound) can approach 2× faster |
| Phase 3 `w8a8` | never — the matmul runs in FP8 | ½ | faster, needs an FP8 matmul on the chip |

**Fused dequantization** is the known way to make Phase 1 fast: convert a small tile of
weights in on-chip memory right before multiplying it, never writing the bf16 copy back.
Examples: Marlin / FP8-Marlin (vLLM), Machete, QServe, LUT-GEMM, FLUTE. hf-adapters does
not write kernels — we express `w.to(bf16) * scale` + `F.linear` in PyTorch and rely on
`torch.compile` + the Spyre compiler to fuse it. Whether it does is a Phase 2 question.

## 4. Notes on the draft guide

Kept: quantization is separate from model loading and chosen by a small factory.
Changed:
- **No new model registry.** Adapters are chosen by `model_type` (`resolve_adapter_module`);
  FP8 has to sit under every adapter.
- **Detect, don't choose.** The format comes from the checkpoint's `quantization_config`;
  the user picks only *how to run it* (`fp8_mode`).
- **bitsandbytes / AWQ / GPTQ / `device_map="auto"` don't apply** — they need CUDA kernels.
- The draft's `torch_dtype=` is the old name; this repo uses `dtype=`.

## 5. Code impact

### New
- `hf_adapters/quantization.py`
  - `FP8Mode` (`dequantize` | `weight_only` | `w8a8`)
  - `FP8Scheme` (method, fmt, granularity, block size, activation scheme, ignore list)
  - `detect_fp8_scheme(config)`, `fp8_load_kwargs(scheme, mode)`
  - `SpyreFP8Linear` (Phase 1) and `convert_to_spyre_fp8(model, path, scheme)` — reads the
    raw FP8 tensors + scales with `safetensors.safe_open` (pattern already in `hf_xpress_qwen3.py`)
- `fp8_mode` argument: `AutoSpyreModel.from_pretrained` → `load_model_common`
  (`hf_common.py:2806`) → adapters' `load_hf_model` (only those that accept it — same
  `inspect` pattern as `tp_plan` / `trust_remote_code`).

### Unchanged
- **Compiled blocks.** They call projections as modules (`attn.q_proj(h)`, `o_proj(...)`),
  so `SpyreFP8Linear` slots in without block rewrites.

### Changed in Phase 1 (they assume a plain float `proj.weight`)
| Helper (`hf_common.py`) | Per-tensor / per-row scales | 128×128 block scales |
|---|---|---|
| `_pad_proj_output_simple` (1179), `_pad_proj_input_simple` (1203) | pad scales like rows (pad value irrelevant: weight is 0) | padding 64→128 splits blocks → dequantize that proj |
| `permute_proj_for_rope` (1256), `pad_qk_proj_for_rope` (1288) | permute scales with rows | only if permutation keeps 128-row blocks intact, else dequantize |
| `pad_attention_heads` (1327) | via the above | via the above |
| `pad_lm_head` (1598), `prepare_lm_head_for_spyre` (1657) | `lm_head` is in the ignore list / tied → stays bf16 | same |
| `spyre_tensor_parallel.py` sharding | shard scales with weight | shard boundaries must be multiples of 128 |
| `spyre_direct_load._should_place` | allow `SpyreFP8Linear` tensors | same |

Rule everywhere: **if a transform can't handle a layout, dequantize that one module and log it.**

### Which adapters share the code
- `prepare_standard_gqa`: llama, qwen2, mistral, ministral, mistral3, mistral3_vision_mm, bharatgen.
- Own block, same helpers + projection modules: qwen3, granite (+ granite vision), olmo.
- The code path depends on the checkpoint, not only `model_type`: Llama-3.2-1B
  (head_dim 64 → padded to 128) hits the padding helpers; Qwen3-0.6B (128) does not.

## 6. Things to get right (numerics)

- **Scale naming:** FineGrainedFP8 calls it `weight_scale_inv` but you **multiply** by it;
  compressed-tensors calls it `weight_scale`. Both: `w = fp8.to(bf16) * scale`.
- **FP8 variants:** `float8_e4m3fn` (weights, max 448), `float8_e5m2` (max 57344),
  `float8_e4m3fnuz` (AMD — different exponent bias, mixing it up is a 2× error). Reject unknown.
- **Granularity:** tensor / channel (row) / 128×128 block — each expands differently.
- **Ignore list:** `lm_head` (and sometimes router / first-last layers) stays high precision.
  Embeddings, norms, biases are never FP8.
- **Tied embeddings:** all four test models tie `lm_head` to `embed_tokens` — keep the tie.
- **fp16 vs bf16:** default bf16 for FP8 checkpoints; warn if fp16 is forced and a dequantized
  weight exceeds fp16 range.
- **Activation scales (Phase 3 only):** dynamic = `amax(x) / 448` per token; static = `input_scale`.
- **FP8 KV cache** (`kv_cache_scheme`): separate feature, out of scope.

## 7. Phase 0 — local work (CPU / Mac)

Goal: FP8 checkpoints load and run through existing adapters, as bf16.

### Downloads (~9 GB total)
| Model | Role | Format | Covers |
|---|---|---|---|
| `Qwen/Qwen3-0.6B-FP8` | test | fp8, 128×128 blocks | qwen3 own-block path |
| `Qwen/Qwen3-0.6B` | bf16 reference | — | |
| `RedHatAI/Llama-3.2-1B-Instruct-FP8-dynamic` | test | per-row, dynamic | shared GQA path + head padding (64→128) |
| `RedHatAI/Llama-3.2-1B-Instruct-FP8` | test | per-tensor, static | third scale layout |
| `unsloth/Llama-3.2-1B-Instruct` | bf16 reference | — | ungated mirror of `meta-llama/…` |
| `RedHatAI/Qwen2.5-1.5B-Instruct-FP8-dynamic` + `Qwen/Qwen2.5-1.5B-Instruct` | optional | per-row | qwen2 (shared GQA, no padding) |

### Steps
1. **Baseline (no code changes):** `uv sync`, then try `AutoSpyreModelForCausalLM.from_pretrained`
   on each FP8 repo on CPU. Record what happens today (expected: Qwen3-FP8 dequantizes
   automatically; RedHatAI fails without `compressed-tensors`).
2. Add `compressed-tensors` as the `fp8` extra.
3. Write `quantization.py` (`detect_fp8_scheme`, `fp8_load_kwargs`) and call it in
   `load_model_common` (both branches) and in `hf_mistral3*.load_hf_model`.
4. Clear errors for unsupported methods (GPTQ, AWQ, bnb, NVFP4, fnuz) via `SpyreUnsupportedModelError`.
5. Split the weekly-scan `quantized_model` category into `fp8` vs. `quantized_unsupported`.

### Tests
| Test | Checks | Network |
|---|---|---|
| `tests/cpu/test_fp8_scheme_detection.py` | each of the 4 config shapes above → right `FP8Scheme`; unsupported → error | no |
| `tests/cpu/test_fp8_dequantize_load.py` | tiny random Llama + Qwen3, quantized by a test helper into each layout, saved, loaded via `AutoSpyreModelForCausalLM`: no float8 params / scale buffers left, `lm_head` bf16 and still tied, logits close to the original | no |
| CPU accuracy on the real models (extend `test_adapter_cpu_accuracy.py`) | adapter vs **stock HF loading the same FP8 checkpoint** → identical greedy tokens (the repo's "CPU Accurate") | yes |
| FP8 vs bf16 sibling | logit cosine ≥ 0.99, top-1 agreement reported (not exact — quantization error) | yes |
| Registry | new `"quant": "fp8"` + `"reference": "<bf16 path>"` fields in `tests/model_registry.py` | — |

**Done when** all three FP8 Llama/Qwen3 repos pass on CPU and Ministral-3 still passes.

## 7a. Phase 0 — results (2026-12-10, macOS arm64, torch 2.14.1, transformers 5.23.0)

Baseline before any change: `Qwen/Qwen3-0.6B-FP8` already loaded (Transformers'
no-GPU fallback dequantizes FineGrainedFP8); both RedHatAI repos failed
(`compressed-tensors` missing, and its default keeps weights compressed until forward).

Implemented:
- `hf_adapters/quantization.py` — `FP8Scheme`, `detect_fp8_scheme`, `fp8_load_kwargs`
  (rebuilds the checkpoint's own config with `dequantize=True`; a fresh
  `FineGrainedFP8Config` would reset `modules_to_not_convert`).
- `load_model_common` calls it for all three load branches (custom `load_hf_model` only if
  it accepts `quantization_config` — `hf_mistral3` does now; others warn).
- `fp8` optional extra (`compressed-tensors>=0.15.0`, locked at 0.20.1).
- Registry entries `qwen3_fp8`, `llama3_2_1b_fp8_dynamic`, `llama3_2_1b_fp8` with
  `"quant": "fp8"` and `"reference"`; opt-in (default per-adapter picks unchanged).
- `ARCHITECTURE.md` "FP8 checkpoints" section.

Verified:
- `tests/cpu/test_fp8_quantization.py`: 23 passed (detection of 3 Hub layouts, 7
  unsupported methods rejected, tiny Llama hd128 / Llama hd64 (padded) / Qwen3 × 3 layouts
  dequantize on load, adapter == stock HF, FP8 vs bf16 cosine ≥ 0.98).
- `tests/cpu/test_adapter_cpu_accuracy.py --model-path` on the 3 real FP8 repos: passed.
- FP8 vs bf16 sibling (4 prompts, 16 greedy tokens): Llama FP8 / FP8-dynamic prompt-logit
  cosine ≥ 0.994, 7/8 generations identical; Qwen3-0.6B-FP8 ≥ 0.980, coherent but drifts
  earlier (small model, block scales).
- Memory after load = bf16 (as designed).

Not verified: Spyre (no chip), Ministral-3 regression (large download), TP loading of FP8
(the CPU TP tests time out on macOS regardless of this change). Pre-existing Mac failures
unrelated to FP8: `test_spyre_direct_load.py` (13, needs a `spyre` device),
`test_table_schema.py` (2, missing `dotenv`).

## 8. Phase 1 — local work (CPU / Mac)

**Progress (2026-12-10):** step 1 done — `SpyreFP8Linear` + `quantize_fp8` in
`hf_adapters/quantization.py`, 125 tests in `tests/cpu/test_fp8_linear.py`. The weight is
stored as a `uint8` bit view (1 byte/element) so `model.to(dtype)` can't cast it; the
float32 scale keeps its dtype through casts; dequantization is FP8 → fp32 × scale → compute
dtype (Transformers' load-time order, so Phase 1 can match Phase 0 exactly). Not yet used by
any loader (step 2). MoE is deferred.

**Progress (2026-12-10):** step 2 done — `fp8_mode="weight_only"` on every
`AutoSpyreModel*.from_pretrained` and `load_model_common`. The model is loaded dequantized
(structure + every non-FP8 tensor), then `convert_to_spyre_fp8` reads the checkpoint's raw
FP8 tensors + scales with `safe_open` and swaps each matching `nn.Linear` for a
`SpyreFP8Linear`, checking that each one dequantizes **bit-identically** to the weight
Transformers loaded. The stored bytes are `qweight` (no `weight` attribute), so old
`proj.weight` code fails loudly; the head-padding helpers instead fall back to bf16 for that
projection (`_dense_linear`), and `permute_proj_for_rope` raises. Not yet with `tp_plan` /
`direct_to_device` (ValueError). Peak host memory is still the dequantized model's.

Results (CPU): 161 FP8 tests pass (tiny Llama hd128 / hd64 / Qwen3 × 3 layouts:
`weight_only` logits `torch.equal` to `dequantize`).

**Progress (2026-12-15):** steps 3–6 done (MoE, step 7, skipped).

- **Step 3 — scale-aware weight surgery.** `SpyreFP8Linear.select_rows` / `select_cols`
  (index −1 = zero row/column) move FP8 bytes *and* scales exactly. Block scales split by
  an edit are re-expressed at the largest exact sub-block height (no re-rounding): 64→128
  padding keeps 128×128 blocks, 96-wide heads refine to 32 (end-pad) / 16 (RoPE pad) rows.
  `_pad_proj_output/input_simple`, `pad_qk_proj_for_rope`, `permute_proj_for_rope` and
  `pad_attention_heads` have FP8 branches and keep the module object (TP hooks survive).
  The `_dense_linear` bf16 fallback is gone. `tests/cpu/test_fp8_weight_surgery.py`
  (67 tests): `dequant(edit(W)) == edit(dequant(W))` exactly for every helper and layout.
- **Step 4 — `torch.compile` on CPU.** `tests/cpu/test_fp8_compile.py` (10): the layer
  under `fullgraph=True` is bit-identical to eager; whole compiled blocks with FP8 layers
  have no graph breaks and are `torch.equal` to compiled `dequantize` blocks.
- **Step 5 — real models, `weight_only` vs `dequantize`** (8 decode steps):

  | Model | FP8 layers | Decoder linear weights | Whole model | Logits |
  |---|---|---|---|---|
  | Qwen3-0.6B-FP8 | 196 / 196 | 0.881 → 0.441 GB (50.0 %) | 1.50 → 1.06 GB | bit-identical |
  | Llama-3.2-1B FP8-dynamic | 112 / 112 | 2.282 → 1.143 GB | 3.33 → 2.19 GB | bit-identical |
  | Llama-3.2-1B FP8 | 112 / 112 | 2.282 → 1.141 GB | 3.33 → 2.19 GB | bit-identical |

- **Step 6 — tensor parallel.** Two fixes:
  1. *Both modes:* Transformers' dequantizing converters send each FP8 **scale** through
     the weight's shard operation, which sliced it like the weight (a `[out, 1]` scale of
     a rowwise weight became empty, so `o_proj` / `down_proj` failed to load — FP8 + TP
     never worked). `SpyreShardOperation` now recognises scales by shape
     (`_fp8_scale_shard_slices`): single values and size-1 dims are replicated, block grids
     keep the blocks the shard covers. A shard boundary inside a 128 block raises a clear
     error (pick a TP size whose shards are multiples of 128).
  2. *`weight_only`:* `convert_to_spyre_fp8` sees that HF loaded a rank's shard, cuts the
     same rows (colwise, grouped-colwise) or columns (rowwise) out of the FP8 tensor with
     `shard_fp8_linear_for_tp`, and re-installs the TP forward on the new layer
     (`install_fp8_tp_forward`; rowwise adds the bias once, after the all-reduce).
  `tests/cpu/test_fp8_tensor_parallel.py` (48, simulated ranks): every rank's shard
  dequantizes to exactly the dense shard (TP 2/3/4, uneven splits, grouped KV), colwise
  outputs concatenate bit-exactly to the full layer, rowwise partials sum to it.
  Real 2-process gloo run on the Mac (tiny random models, TP=2, `tp_plan="auto"`,
  4 greedy tokens; scratch script, launched with `GLOO_SOCKET_IFNAME=lo0` and
  `--master_addr 127.0.0.1`, `torch._C._get_accelerator` patched to CPU as in
  `tests/cpu/_tensor_parallel_worker.py`):

  | Arch (layers × 7 linears) | Layouts | FP8 layers / rank | `weight_only` vs `dequantize` (TP) | TP vs no-TP |
  |---|---|---|---|---|
  | Llama, head_dim 128 | block, channel, tensor | 14 / 14, each half of q/o | bit-identical logits | same tokens, cos ≥ 0.99993 |
  | Llama, head_dim 64 (padded → 128 under TP) | block, channel, tensor | 14 / 14 | bit-identical logits | same tokens, cos ≥ 0.99993 |
  | Qwen3, head_dim 128 | block, channel, tensor | 14 / 14 | bit-identical logits | same tokens, cos ≥ 0.99995 |

  (TP vs no-TP differs only by the reduction order of the all-reduce.)

Not verified: Spyre (FP8 dtype, fusion, stick alignment of 1-byte tensors), peak load
memory (still the bf16 model's: the swap happens after loading), TP on the real Hub models.

Goal: FP8 weights stay in memory as FP8; outputs unchanged vs Phase 0.

### Downloads
None new — same models as Phase 0.

### Steps
1. `SpyreFP8Linear` (tensor / row / block scales) and `convert_to_spyre_fp8`: load the model
   as in Phase 0 for structure, then replace each non-ignored `nn.Linear` with a
   `SpyreFP8Linear` built from the raw FP8 tensors read with `safe_open`.
2. Make the helpers in §5 scale-aware, with the per-module dequantize fallback.
3. TP sharding of scales (CPU TP tests already exist: `tests/cpu/test_spyre_tensor_parallel.py`).
4. Optional: `quantize_to_fp8(model)` for bf16 checkpoints (per-row absmax / 448).
5. MoE expert stacks — done for OLMoE on Spyre (2026-12-17), see §9a.

### Tests
| Test | Checks |
|---|---|
| `tests/cpu/test_fp8_linear.py` | `SpyreFP8Linear(x) == F.linear(x, dequant(W))` for all 3 layouts, fp16 + bf16 |
| `tests/cpu/test_fp8_weight_surgery.py` | for each helper and layout: `dequant(transform(W)) == transform(dequant(W))` exactly; block-misaligned case falls back and logs |
| `tests/cpu/test_fp8_compile.py` | a block with `SpyreFP8Linear` compiles with `torch.compile` on CPU (graph is traceable before we see the chip) |
| Real models, `weight_only` vs `dequantize` | identical greedy tokens (same math, same order) on all 3 FP8 repos |
| Memory | sum of parameter bytes for linear layers ≈ ½ of Phase 0; peak RSS via `scripts/measure_direct_load_memory.py` |
| TP on CPU | scale shards line up with weight shards |

**Done when** `weight_only` matches `dequantize` token-for-token and linear-weight memory is ~½.

**Not testable locally:** speed (CPU isn't representative), Spyre FP8 dtype support, fusion,
stick alignment for 1-byte tensors — all Phase 2.

## 9. Phase 2 — Spyre bring-up (needs chip)

**Results (2026-12-17, dev-spyre, 1 PF card, image
`icr.io/ai_sw_accel/2.0/next/torch-spyre:amd64-dev`, torch 2.14.1, transformers 5.23.0).**

Answers to the go/no-go questions below:
- **FP8 tensors on Spyre: yes.** `float8_e4m3fn` / `uint8` round-trip host→device→host exactly.
  But a host FP8 tensor copied to Spyre lands in the STANDARD layout while the device FP8
  kernels (`fp8todl16`, the FP8→fp16 convert) read **QFP8CH**, so converting it on the device
  returns garbage (cosine 0.12) — torch-spyre issue 3033, xfailed in its own tests. Workaround
  (used by `_fp8_to_spyre`): allocate a QFP8CH tensor with `torch.ops.spyre.quantize_fp8_with_scale`
  and `copy_` the host bytes into it.
- **Dequantize inside `torch.compile`: yes, for all three scale layouts**, as
  FP8 → **float16** × float16 scale → bf16. Spyre has no float32 (scales must be fp16), so the
  device result matches CPU up to fp16 rounding (layer cosine ≥ 0.99998), not bit-for-bit.
  Block scales: a `[rows, cols/128, 128]` reshape has no stick layout ("no mechanism to resolve
  stick incompatibility"); `repeat_interleave` of a row-expanded `[rows, cols/128]` scale compiles.
- **torch-spyre already has an FP8 matmul** (`aten._scaled_mm` → `spyre.scaled_mm`, weights in
  a `QFP8WT` layout via `load_model_to_spyre(use_fp8_weights=True)`, per-token activation
  quantization `spyre.quantscalepertokenfp8`). Scales are applied after the matmul, so it fits
  per-tensor / per-channel weights directly; 128×128 block scales do not. → Phase 3 is possible.
- **Fusion: one kernel per FP8 linear, but not "free".** With `TORCH_COMPILE_DEBUG=1` each
  `SpyreFP8Linear` compiles to one sdsc kernel: `fp8todl16` → mul → `batchmatmul`. With the
  weight stored `[out, in]` the kernel also had a `ReStickifyOpHBM` (re-layout of the
  dequantized weight through device memory) before the matmul, which made FP8 2× slower than
  bf16. Storing the weight **transposed `[in, out]` on Spyre** removes it (per-layer, 8192×2048,
  1 token: bf16 0.40 ms, FP8 `[out,in]` 0.82 ms, FP8 `[in,out]` 0.31 ms).
- **Block scales:** expanding the `[in, out/128]` scale with `repeat_interleave` cost 3.0 ms on a
  2048×8192 layer (bf16: 0.38 ms). A 0/1 expansion matmul (`scale @ scale_expand`, exact,
  `scale_expand` is a non-persistent fp16 `[out/128, out]` buffer made on upload) costs 0.83 ms.
  Block layers are still ~2× bf16 per layer; channel/tensor layers are faster than bf16.

**Memory and speed** (1 PF card, prompt "The capital of France is", greedy, 32 decode steps,
fresh process per run; resident = `torch.spyre.memory.memory_allocated()` after upload):

First pass (one process per row, one prefill each — superseded below except for the
`repeat_interleave` row, which shows why that expansion was replaced):

| Model / mode | Resident on card | Prefill | Decode, fast steps |
|---|---|---|---|
| Qwen3-0.6B-FP8 `weight_only`, `repeat_interleave` | 1.02 GB | 128.5 ms | 80.6 ms (no fast steps) |

**Repeated (2026-12-17):** 3 fresh processes per row; each process times 5 generations
(prefill + 32 greedy steps) after a warm-up. Per process the median over its 5 reps, then
mean ± std over the 3 processes. Prefill and decode are **bimodal** (fast ~15–27 ms or slow
~70–100 ms, in every mode including bf16 `dequantize`), so "fast" = values within 1.5× of the
fastest; "slow prefills" counts the rest. "Decode mean" is every step, slow ones included —
what a user sees today.

| Model | Mode | Resident | Prefill, fast | Slow prefills | Decode, fast steps | Decode mean, all steps |
|---|---|---|---|---|---|---|
| Llama-3.2-1B FP8-dynamic | dequantize | 3.10 GB | 26.7 ± 0.2 ms | 8/15 | 23.4 ± 0.0 ms | 51.1 ± 0.1 ms |
| | **weight_only** | **2.04 GB (−34%)** | 25.4 ± 0.2 ms (−5%) | 3/15 | **18.1 ± 0.2 ms (−23%)** | 51.3 ± 0.3 ms |
| Qwen3-0.6B-FP8 (block) | dequantize | 1.40 GB | 17.1 ± 0.5 ms | 9/15 | 12.9 ± 0.2 ms | 50.5 ± 1.6 ms |
| | **weight_only** | **1.04 GB (−26%)** | 22.8 ± 1.6 ms (+33%) | 10/15 | 12.9 ± 0.5 ms (=) | 50.2 ± 1.0 ms |
| Qwen3-0.6B-FP8-dynamic (channel) | dequantize | 1.40 GB | 26.9 ± 16.3 ms* | 11/15 | 13.2 ± 0.1 ms | 51.6 ± 0.2 ms |
| | **weight_only** | **0.99 GB (−29%)** | 17.7 ± 1.2 ms | 8/15 | 13.1 ± 0.1 ms (=) | 48.7 ± 0.8 ms |

\* one of the three processes had no fast prefill, so this cell is not a fair comparison.
Greedy tokens were identical across all reps and processes of a row.

What holds up:
- **Memory: a solid win** (−26% to −34% resident), deterministic.
- **Decode, device-bound: −23% for Llama (1B), no change for Qwen3-0.6B.** The small model's
  layers are too small for the halved weight read to show.
- **Prefill: within a few percent**, except block scales (+33%: the expansion matmul).
- **End to end today: no speed difference.** Mean decode is ~50 ms in every row because the
  slow steps (host / runtime, not FP8, also present in bf16) dominate. The FP8 decode gain
  only reaches users once that overhead is fixed — worth a separate investigation.

- Peak extra memory during a run is the same in both modes (0.073 / 0.047 GB): the dequantized
  bf16 weight is kernel-internal and never becomes a resident allocation.
- `weight_only` compile time was higher on a cold compile cache (first run 61 s Llama, 121 s Qwen
  vs ~20 s); with the cache warm it is ~16–19 s in both modes.
- The Qwen block-scale run with the expansion matmul differs from `dequantize` from token 21
  on (the `repeat_interleave` version matched all 33). Checked: it is a **near-tie, not a bug**.
  At that step the CPU reference's top 3 are "?\n" 20.8, "?" 19.7, "?\n\n" 19.2 — CPU picks the
  first, Spyre bf16 `dequantize` the second, Spyre FP8 `weight_only` the third (0.5 logit apart,
  inside Spyre's bf16 noise of 0.31–0.47 on the plain bf16 model). Both expansions give a
  bit-for-bit identical dequantized weight on the device, and runs are deterministic (same
  tokens on reruns), so the difference is the fused kernel's arithmetic order tipping a tie.

Changes: `SpyreFP8Linear._apply` moves the FP8 state by device only (torch-spyre's
`model.to("spyre")` otherwise DMA-converts every buffer to the model dtype and fails on
`uint8`); on Spyre the weight is a QFP8CH `float8_e4m3fn` tensor and the scale float16; moving
back to CPU restores the exact bytes and the float32 scale.

Token compare, CPU stock HF vs adapter on Spyre, prefill + 4 greedy decode steps
("The capital of France is"):

| Model | `dequantize` | `weight_only` (FP8 resident on card) | max \|logit diff\| (weight_only) |
|---|---|---|---|
| Qwen/Qwen3-0.6B (bf16 baseline) | 5/5 | — | — |
| Qwen/Qwen3-0.6B-FP8 (block) | 5/5 | 5/5 (196/196 FP8 layers on `spyre:0`) | 0.25–0.70 |
| RedHatAI Llama-3.2-1B FP8-dynamic (channel, head_dim 64→128) | 5/5 | 5/5 (112/112) | 0.20–0.31 |
| RedHatAI Llama-3.2-1B FP8 (tensor, static act) | 5/5 | 5/5 (112/112) | 0.19–0.38 |

(The bf16 baseline's own max diffs are 0.31–0.47: same range — Spyre's bf16/fp16 numerics, not FP8.)
The `weight_only` runs used a scratch runner (same functions as
`test_e2e_token_compare_spyre.py`, loading with `fp8_mode="weight_only"`); the stock test has
no `fp8_mode` option yet.

**Spyre FP8 test (2026-12-17):** `tests/spyre/test_fp8_spyre.py`, over every `"quant": "fp8"`
registry entry. `test_checkpoint_is_fp8` reads the config and the safetensors dtypes (every
`F8_E4M3` weight has a scale; the bf16 sibling has no FP8 scheme). `test_fp8_drift_spyre` runs
`bf16` (sibling), `dequantize`, `weight_only`: asserts what is on the card (FP8 bytes vs bf16),
then per step Spyre-vs-CPU cosine ≥ 0.99 with the same greedy token (near-ties < 1.0 logit
allowed), and prefill cosine vs the bf16 sibling ≥ 0.97. Result: 16/16 pass. Added
`RedHatAI/Qwen3-0.6B-FP8-dynamic` (per-channel, compressed-tensors) so Qwen3 has both scale
types.

| Checkpoint | Mode | Min per-step cosine vs CPU | Prefill cosine vs bf16 sibling |
|---|---|---|---|
| Qwen/Qwen3-0.6B (sibling) | bf16 | 0.99975 | — |
| RedHatAI/Qwen3-0.6B-FP8-dynamic | dequantize / weight_only | 0.99983 / 0.99982 | 0.9964 / 0.9965 |
| Qwen/Qwen3-0.6B-FP8 | dequantize / weight_only | 0.99831 / 0.99968 | 0.9904 / 0.9947 |
| unsloth/Llama-3.2-1B-Instruct (sibling) | bf16 | 0.99986 | — |
| RedHatAI/Llama-3.2-1B-Instruct-FP8-dynamic | dequantize / weight_only | 0.99955 / 0.99969 | 0.9938 / 0.9940 |
| RedHatAI/Llama-3.2-1B-Instruct-FP8 | dequantize / weight_only | 0.99964 / 0.99964 | 0.9960 / 0.9959 |

All greedy tokens matched CPU (no near-ties needed).

KL divergence (nats, softmax of the logits, same runs). Device KL = max over the 5 steps of
KL(CPU ‖ Spyre), same checkpoint; quantization KL = KL(bf16 sibling on CPU ‖ FP8), prefill,
on Spyre and CPU-only. Limits in the test: device ≤ 0.01, quantization ≤ 0.05.

| Checkpoint | Device KL (`dequantize` / `weight_only`) | Quantization KL, Spyre / CPU only |
|---|---|---|
| Qwen/Qwen3-0.6B (bf16) | 2.2e-5 | — |
| RedHatAI/Qwen3-0.6B-FP8-dynamic | 1.5e-5 / 5.1e-6 | 9.6e-5 / 9.7e-5 |
| Qwen/Qwen3-0.6B-FP8 | 2.4e-5 / 8.9e-5 | 3.3e-4 / 6.3e-4 |
| unsloth/Llama-3.2-1B-Instruct (bf16) | 7.8e-4 | — |
| RedHatAI/Llama-3.2-1B-Instruct-FP8-dynamic | 2.2e-5 / 1.2e-4 | 6.3e-3 / 7.0e-3 |
| RedHatAI/Llama-3.2-1B-Instruct-FP8 | 8.9e-4 / 4.9e-5 | 1.6e-3 / 1.5e-3 |

FP8 adds no device drift beyond plain bf16's own (≤ 9e-4); the quantization KL on Spyre equals
the CPU-only one, so it is FP8's own error, not the card's. KL and cosine can disagree:
Qwen3-0.6B-FP8 `dequantize` prefill has the lowest cosine (0.9983) but a KL of only 2.4e-5 —
the cosine difference sits in low-probability tokens.

### FP8 + tensor parallelism on Spyre (2026-12-17, 2 PF cards, torchrun, TP=2)

**Root cause of the failure.** Under `tp_plan`, Transformers loads each weight
by calling the TP shard operation with the rank's card as the target device, and
only then runs the checkpoint's converter (`Fp8Dequantize` /
`CompressedTensorsDequantize`). Our `SpyreShardOperation` DMA'd the FP8 shard
and its scale straight to the card, so the dequantize (an fp32 upcast and
multiply) ran on Spyre and failed in the compiler (`no_feasible_layout`); a raw
FP8 host→device copy also lands in the wrong layout (torch-spyre #3033). Without
TP, loading uses `device_map="cpu"`, so the same converter ran on the host.

**Fix (`hf_adapters/spyre_tensor_parallel.py`, `hf_adapters/quantization.py`).**
- `SpyreShardOperation` keeps FP8 converter inputs (FP8 weight shards, and scales
  when the converter asks for the checkpoint dtype) on the host, and records the
  target card and DMA layout (linear / embedding / default) for the parameter.
- `spyre_tp_loading` wraps `set_param_for_module`: the converted bf16 shard is
  copied to the card with the same layout-aware DMA an unquantized shard gets.
  Only this rank's shard is ever dequantized; no rank holds the full model.
- `spyre_tp_loading` also wraps `_tied_params_are_equal`. FP8 exports store
  `lm_head` next to the tied `embed_tokens`, and Transformers compared them with
  `torch.equal`, which Spyre lacks. The comparison now runs on the host and all
  ranks agree through an all-reduce. This affects any TP checkpoint that stores
  both tied weights, not only FP8 ones.
- `weight_only`: `convert_to_spyre_fp8` already slices the FP8 bytes and scales
  per rank on the host (`shard_fp8_linear_for_tp`). Two changes: its bit-exact
  verify now runs on the host, before the layer moves to the card (it used
  `torch.equal` on Spyre); and it runs `gc.collect()` after replacing layers
  that were already on the card. The TP forward wrappers form reference cycles,
  so the replaced bf16 shards otherwise stayed allocated (+0.2 to +0.9 GB per
  rank).

**Results.** "The capital of France is", greedy (generation stops at EOS before
16 tokens). 1-card reference = `dequantize` on 1 card.

| Checkpoint | Scales | Tokens 2 cards vs 1 card (`dequantize` / `weight_only`) | Resident / rank, `dequantize` → `weight_only` | Peak host RSS / rank |
|---|---|---|---|---|
| Qwen/Qwen3-0.6B-FP8 | 128×128 block | equal / equal | 0.99 → 0.82 GB | 1.7 GB |
| RedHatAI/Qwen3-0.6B-FP8-dynamic | per-channel | equal / equal | 0.99 → 0.79 GB | 1.7 GB |
| RedHatAI/Llama-3.2-1B-Instruct-FP8-dynamic | per-channel | equal / equal | 2.04 → 1.51 GB | 2.5 GB |
| RedHatAI/Llama-3.2-1B-Instruct-FP8 | per-tensor, static act | equal / equal | 2.04 → 1.51 GB | 2.5 GB |

For comparison, Llama-3.2-1B-Instruct-FP8 on 1 card in `dequantize` holds
3.10 GB on the card and peaks at 5.6 GB host RSS. In `weight_only`, every rank
holds its shard as `float8_e4m3fn` on its own card. Column-parallel layers keep
half the out-features (Qwen `q_proj` 2048×1024 → 1024×1024; Llama `q_proj`,
padded to 4096 out-features, keeps 2048 per rank). Row-parallel `o_proj` /
`down_proj` keep half the in-features. The scales are sliced to match: block
`[in, out/128]`, channel `[1, out]`, tensor `[1, 1]`.

`tests/spyre/test_tp_fp8_spyre.py` (`SPYRE_DEVICES=0,1 torchrun
--nproc-per-node=2 -m pytest`, skipped unless WORLD_SIZE == 2) builds a tiny
Qwen3 FP8 checkpoint in each scale layout. The checkpoint stores both tied
weights. The test loads it in both modes and checks the per-rank FP8 shard
shapes, devices and scale sizes. It also checks that greedy tokens and logits
(atol 0.1) match stock HF on the host with the same dequantized weights:
6/6 pass. Per-tensor has one near-tie flip (top-2 gap 0.031, in both modes),
which the test allows only below a 0.2 gap.

### FP8 vision-language models (2026-12-22, Spyre)

`mistralai/Ministral-3-3B-Instruct-2512` is itself an FP8 checkpoint: per-tensor
scales, static activation scales, and `model.vision_tower`,
`model.multi_modal_projector` and `lm_head` left in bf16. The first Spyre run of
the vision smoke flow (`test_e2e_smoke_vision_spyre.run_vision_smoke_test` with
`fp8_mode` injected) passed all 5 images in both modes. However, `weight_only`
converted **0** layers and warned that 182 FP8 tensors had no matching
`nn.Linear`. The checkpoint stores the legacy LLaVA layout
(`language_model.model.layers.0.mlp.down_proj`), which Transformers 5 renames on
load (`model.language_model.layers.0.mlp.down_proj`), and `convert_to_spyre_fp8`
looked layers up by the raw checkpoint name.

Fix: `_checkpoint_key_renamer` builds the model's `get_model_conversion_mapping`,
keeps only the `WeightRenaming` rules (converters change tensors, not names) and
applies them with `rename_source_key`, including the `base_model_prefix`
handling. When the model is not a `PreTrainedModel`, it falls back to the
identity.

| Mode | Vision smoke (5 images) | FP8 linears on the card | FP8 in vision tower / projector |
|---|---|---|---|
| `dequantize` | 5/5 pass | 0 (by design) | 0 |
| `weight_only` before the fix | 5/5 pass | 0 (ran dequantized) | 0 |
| `weight_only` with the fix | 5/5 pass | 182, all on `spyre:0` | 0 |

`test_fp8_spyre.py` on the same pod with the fix passes 16/16, with no "no layer
was converted" warning. The dense checkpoints have no renamings, so the lookup
is unchanged for them. The pod image was rebuilt on 2026-12-22 and has
`compressed-tensors` 0.21. On it, Llama-3.2-1B FP8-dynamic quantization KL vs
bf16 reads 1.9e-2 on both Spyre and CPU (7e-3 before), within the 0.05 limit;
the CPU reference moved by the same amount.

### FP8 decision models (2026-12-22, Spyre)

`vllm-sr/d3.1-nano-FP8` (Qwen3.5 2B decision model, `AutoModelForDecision`) is
compressed-tensors FP8 with per-channel weights and dynamic per-token
activations. `linear_attn.in_proj_*` and the vision tower are left in bf16. The
FP8 Laya checkpoint on the Hub (`Weidows/laya-multilingual-FP8`) uses its own
`fp8_scales.json` + `load_fp8.py` format, which `detect_fp8_scheme` does not
recognize, and is not covered.

`dequantize` passed `test_e2e_decision_compare_spyre.py` as-is. `weight_only`
failed in `_prepare_attention_projections`: the Qwen3.5 adapter read
`q_proj.weight` / `k_proj.weight`, which `SpyreFP8Linear` does not have. The fix
in `hf_qwen3_5.py`:
- head counts come from `out_features`;
- the doubled gated `q_proj` is split into query / gate layers with
  `select_rows`, so the FP8 rows move with their per-channel scales;
- the existing FP8 branch of `permute_proj_for_rope` handles the RoPE
  permutation.

| Checkpoint / mode | Decision compare test | FP8 linears on the card | Card memory | Min score cosine vs CPU (same ckpt / bf16 sibling) | Max prob diff (same / bf16) |
|---|---|---|---|---|---|
| `d3.1-nano`, bf16 | pass | 0 | 3.78 GB | 0.99999 / — | 0.003 / — |
| `d3.1-nano-FP8`, `dequantize` | pass | 0 | 3.78 GB | 0.99998 / 0.99998 | 0.017 / 0.027 |
| `d3.1-nano-FP8`, `weight_only` (before fix) | fail (`AttributeError: weight`) | — | — | — | — |
| `d3.1-nano-FP8`, `weight_only` | pass | 120, all on `spyre:0` | 2.71 GB (−28%) | 0.99998 / 0.99998 | 0.018 / 0.028 |

The answer types for all 3 questions match the CPU reference in every mode.
The registry entry `d3_nano_v3_1_fp8` sorts after `d3_nano`, so the default
decision test still picks `vllm-sr/d3-nano`. Run the FP8 one with
`--model-path vllm-sr/d3.1-nano-FP8 [--fp8-mode weight_only]`.

Original checklist:

Go/no-go questions:
- Can `float8_e4m3fn` tensors be allocated on / copied to `spyre`?
- Does `weight.to(bf16) * scale` inside `torch.compile` lower for tensor / row / block scales?
- Does the compiler fuse the convert into the matmul (no bf16 copy in device memory)?
- Stick alignment for 1-byte dtypes (128 elements per 128-byte stick?) — re-check padding sizes.
- Is there an FP8 (or int8) matmul? Yes → Phase 3.

Then: `tests/spyre/test_e2e_smoke_spyre.py` / `test_e2e_token_compare_spyre.py` on the FP8 set in
both modes, memory via `measure_direct_load_memory.py`, speed via `benchmarks/`.

## 9a. MoE FP8 checkpoints (2026-12-17, Spyre, 1 card)

**Model.** `nm-testing/OLMoE-1B-7B-0924-Instruct-FP8` (registry `olmoe_1b_7b_instruct_fp8`,
adapter `hf_olmoe.py`): compressed-tensors, per-tensor static FP8 on every attention and
expert projection, routers (`mlp.gate`) and `lm_head` bf16; 64 experts, top-8, 16 layers;
7.1 GB. bf16 sibling `allenai/OLMoE-1B-7B-0924-Instruct`. The smallest FP8 MoE whose
architecture the repo runs on Spyre: `granite-4.0-h-tiny-FP8` has Mamba layers (unsupported),
`Qwen/Qwen3.6-35B-A3B-FP8` (128×128 blocks, 37 GB) is the larger next target, no Gemma 4 MoE
FP8 exists on the Hub.

**`dequantize`** worked without code changes (Transformers fuses and dequantizes the
per-expert tensors on load).

**`weight_only` — FP8 experts.** Transformers 5 keeps the experts as fused 3-D parameters
(`gate_up_proj` `[E, 2I, H]`, `down_proj` `[E, H, I]`), not `nn.Linear`s, so `SpyreFP8Linear`
cannot replace them. Instead:
- `convert_to_spyre_fp8` collects the checkpoint's `experts.<e>.{gate,up,down}_proj` FP8
  tensors per layer into `FP8ExpertWeights` (`quantization.py`): FP8 in the fused shapes plus
  one float32 scale per expert output row (a per-tensor scale repeated — exact; per-channel
  fits as is). It checks the result dequantizes bit-identically to the loaded parameters,
  drops them, and swaps the experts class for a subclass whose `gate_up_proj` / `down_proj`
  dequantize on access, so the stock host forward (CPU references) still works.
- `prepare_moe_expert_weights(..., fp8_experts=True)` (`hf_common.py`) uploads FP8 pools in the
  dense path's matmul shapes (gate/up `[E, H, I]`, down `[E, I, H]`) through the same QFP8CH
  allocation as `SpyreFP8Linear` (torch-spyre issue 3033 — a probe showed the plain MoE DMA of
  a 3-D FP8 pool reads back scrambled), laid out expert-major (see "Decode speed" below), plus
  fp16 `[E, 1, F]` scale pools.
- The decode and prefill expert loops (`weight_scales=`) gather each FP8 expert tile with its
  scale tile, convert FP8 → fp16 × scale → compute dtype in the tile, then run the matmuls.
  Attention and dense layers stay on `SpyreFP8Linear`.

Spyre-specific fixes found on the way: the multiply stays in fp16 (bf16 × fp16 promotes to
float32, which the compiled matmul rejects); and the decode expert index is widened through
fp16 instead of fp32 for FP8 pools — the fp32 widening leaves the index in the
`DL16_TO_FP32` arrangement, and the gather then has two non-STANDARD operands (index and the
QFP8CH pool), which the backend rejects. The fp16 widening keeps the index STANDARD (probe:
6/6 routings exact at 64 experts / top-8; ids < 2048 are exact in fp16).

**Results (Spyre).**

| Test | `dequantize` | `weight_only` |
|---|---|---|
| `test_moe_decode_spyre.py` (synthetic) | 8/8 | — |
| `test_moe_prefill_work_division_spyre.py` (synthetic) | 10/10 | — |
| `test_e2e_smoke_spyre.py --model-path …` | pass | pass |
| `test_e2e_token_compare_spyre.py --model-path …` | 5/5 top-1 | 5/5 top-1 (max \|diff\| 0.25–1.38) |
| `test_fp8_spyre.py` (is-FP8, bf16 sibling, drift) | 3/3 | 1/1 (64 FP8 linears + 16 FP8 expert layers on `spyre:0`) |
| `tests/run_fp8_regression.sh` (`MODEL_PATH=…`): load / smoke / token-compare / multibatch | 4/4 | 4/4 (then `test_fp8_spyre.py` 4/4) |

| Mode | Min per-step cosine vs CPU | Max device KL | Prefill cosine / KL vs bf16 sibling (CPU-only FP8 KL) |
|---|---|---|---|
| bf16 (sibling) | 0.99569 | 7.1e-3 | — |
| `dequantize` | 0.99910 | 5.0e-3 | 0.9961 / 3.0e-3 (1.3e-3) |
| `weight_only` | 0.99853 | 2.2e-3 | 0.9961 / 1.2e-3 (1.3e-3) |

Card memory and speed (`torch.spyre.memory.memory_allocated` after the move; prefill of
"The capital of France is" + 32 greedy decode steps, 3 reps after a warm-up; every row
produces the same 33 tokens):

| Mode | Resident on card | Prefill | Decode (median fast step) |
|---|---|---|---|
| `dequantize` (2026-12-22) | 12.89 GB | 857–865 ms | 55.2–55.3 ms |
| `weight_only`, interleaved pools (2026-12-17) | 6.65 GB | 817–832 ms | 237.2–237.7 ms (4.4×) |
| `weight_only`, expert-major pools (2026-12-22) | **6.65 GB (−48%)** | **463–466 ms (−46%)** | **77.2–78.8 ms (1.4×)** |

The experts are ~94% of the weights, so memory drops almost by half.

**Decode speed — the pool layout.** The first `weight_only` version was 4.4× slower at
decode. Cause, measured with a one-layer decode benchmark (64 experts, top-8, H 2048,
I 1024, routing included): bf16 pools 3.1–3.4 ms, FP8 pools 13.8 ms. The device quantize op
that allocates QFP8CH tensors lays an `[E, C, F]` pool out as `[C, F/128, E, 128]` — the
experts interleaved stick by stick — so gathering one expert reads 128-byte sticks spread
over the whole pool, while bf16 pools are expert-major (`[E, C, F/64, 64]`). torch-spyre's
host copy refuses an expert-major QFP8CH layout ("Unable to determine the stick dimension
for QFP8CH"), so `_move_moe_fp8_expert_weight` allocates the pool as `[1, E·C, F]` instead
(device `[E·C, F/128, 1, 128]`: byte for byte the expert-major layout), copies the host bytes
in, and reinterprets it as `[E, C, F]` with the expert-major `[E, C, F/128, 128]` QFP8CH
layout (`reinterpret_tensor_with_layout`, no copy; convert and gather read back exactly).
Same benchmark: 4.5 ms (1.45× bf16). On the model: decode 237 → 78 ms, and prefill — which
walks every expert — now beats `dequantize` (the FP8 pools are half the bytes). The
remaining decode gap is the in-tile FP8 → fp16 convert and scale multiply of the 24
gathered expert matrices per layer.

**Drift after the image update.** On the 2026-12-22 image (pod `yarin-benyamin-spyre-dev-moe`)
`weight_only` passes `test_fp8_spyre.py` (device KL 4.6e-3, min cosine 0.99919), but the
`dequantize` row failed once on prefill KL 0.0135 > 0.01 (cosine 0.99948, all tokens equal);
on 2026-12-17 the same code gave 5.0e-3. The bf16 sibling's own numbers moved too (prefill KL
7.1e-3 → 5e-5): device numerics changed with the image, and this `dequantize` prefill sits
near the limit (the same 1.354e-2 in two runs: deterministic). Not caused by the FP8 expert
path, which `dequantize` does not use: commit `1976b20`, which passed on 2026-12-17, gives the
identical 1.354e-2 on the new image. The `dequantize` drift limit needs a look against the
new image (or the image change upstream). With the expert-major pools, the `weight_only`
regression suites (load / smoke / token-compare / multibatch) pass 4/4 on the new image.

Also found: `named_moe_prefill_inputs` read `torch_spyre._inductor.wsr.propagate_named_dims`
from `sys.modules`, a `KeyError` when nothing had imported it yet (8/10 prefill work-division
tests failed when that file ran alone); it now imports the module.

Limits: FP8 pools only for adapters that pass the scales (OLMoE); Gemma 4 MoE / Qwen3.5 MoE,
chunked decode (`decode_chunks > 1`) and 128×128 block scales on experts fall back to
dequantized experts with a warning (those fallbacks are not yet exercised on Spyre — no small
FP8 checkpoint); expert-parallel / TP-sharded FP8 experts are not supported.

## 10. Phase 3 — W8A8 (only if Spyre has an FP8 matmul)

Dynamic per-token activation quantization (`amax → scale → e4m3`), FP8 matmul, rescale;
static `input_scale` from compressed-tensors checkpoints when present. Gate on accuracy with
the existing `evals/` (GSM8K, MMLU).

## 11. Later targets
`ibm-granite/granite-4.1-30b-fp8` (granite, TP), `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8`
(MoE, but `qwen3_moe` has no adapter yet), `Qwen/Qwen3.6-35B-A3B-FP8` (MoE, 128×128 blocks on the experts), `Qwen/Qwen3-4B-Instruct-2507-FP8`, `Qwen/Qwen3-8B-FP8`, Ministral-3 moved onto the new path.

## 12. Risks
- Spyre FP8 dtype support unknown — Phase 1 may only save host memory until `torch_spyre` supports it.
- 128×128 block scales vs head padding / RoPE permute / TP shards → per-module fallback.
- Without fusion, Phase 1 is no faster than bf16 on device.
