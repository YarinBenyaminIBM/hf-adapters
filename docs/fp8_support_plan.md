# FP8 Support Plan — hf-adapters

Status (2026-12-17): **Phase 0 and Phase 1 (dense models) verified on CPU and on Spyre** —
see §7a, §8, §9. `weight_only` keeps FP8 weights resident on the card. MoE deferred; fusion,
device memory / speed and Phase 3 (FP8 matmul) next.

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
5. MoE expert stacks — after dense works (no local MoE FP8 model small enough; use a tiny random one).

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

| Model / mode | Resident on card | Prefill | Decode, fast steps | Tokens vs `dequantize` |
|---|---|---|---|---|
| Qwen3-0.6B-FP8 (block) `dequantize` | 1.40 GB | 22.5 ms | 12.6 ms | — |
| Qwen3-0.6B-FP8 `weight_only`, `repeat_interleave` | 1.02 GB | 128.5 ms | 80.6 ms (no fast steps) | 33/33 equal |
| Qwen3-0.6B-FP8 `weight_only`, expansion matmul | 1.04 GB | 77.4 ms | 12.9 ms | first 20 equal, then differ |
| Llama-3.2-1B FP8-dynamic (channel) `dequantize` | 3.10 GB | 31.4 ms | 23.4 ms | — |
| Llama-3.2-1B FP8-dynamic `weight_only` | **2.04 GB (−34%)** | **25.2 ms (−20%)** | **17.9 ms (−24%)** | 33/33 equal |

- Decode steps alternate fast / slow (~13 → ~84 ms) in **both** modes, including bf16
  `dequantize`, so the slow steps are host / runtime overhead unrelated to FP8; "fast steps" is
  the device-bound number. That alternation is worth a separate look (it is most of the decode time).
- Peak extra memory during a run is the same in both modes (0.073 / 0.047 GB): the dequantized
  bf16 weight is kernel-internal and never becomes a resident allocation.
- `weight_only` compile time is higher (first run 61 s Llama, 121 s Qwen vs ~20 s).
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

Original checklist:

Go/no-go questions:
- Can `float8_e4m3fn` tensors be allocated on / copied to `spyre`?
- Does `weight.to(bf16) * scale` inside `torch.compile` lower for tensor / row / block scales?
- Does the compiler fuse the convert into the matmul (no bf16 copy in device memory)?
- Stick alignment for 1-byte dtypes (128 elements per 128-byte stick?) — re-check padding sizes.
- Is there an FP8 (or int8) matmul? Yes → Phase 3.

Then: `tests/spyre/test_e2e_smoke_spyre.py` / `test_e2e_token_compare_spyre.py` on the FP8 set in
both modes, memory via `measure_direct_load_memory.py`, speed via `benchmarks/`.

## 10. Phase 3 — W8A8 (only if Spyre has an FP8 matmul)

Dynamic per-token activation quantization (`amax → scale → e4m3`), FP8 matmul, rescale;
static `input_scale` from compressed-tensors checkpoints when present. Gate on accuracy with
the existing `evals/` (GSM8K, MMLU).

## 11. Later targets
`ibm-granite/granite-4.1-30b-fp8` (granite, TP), `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8`
(first MoE), `Qwen/Qwen3-4B-Instruct-2507-FP8`, `Qwen/Qwen3-8B-FP8`, Ministral-3 moved onto the new path.

## 12. Risks
- Spyre FP8 dtype support unknown — Phase 1 may only save host memory until `torch_spyre` supports it.
- 128×128 block scales vs head padding / RoPE permute / TP shards → per-module fallback.
- Without fusion, Phase 1 is no faster than bf16 on device.
