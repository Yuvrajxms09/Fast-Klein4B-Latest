# Decoupled Aspect-Ratio Bucketing (`klein_fastest/buckets.py`)

FLUX.2 Klein 4B is a DiT with 4D RoPE where target output latents (plane `t=0`) and reference image latents (plane `t=10`) are concatenated along the **sequence dimension** (`[noisy_tokens, ref_tokens]`), not channel-wise. Because of this, the reference input and generated output **do not need to share the same resolution or aspect ratio**.

## 1. Default 9 Production Buckets

All 9 default buckets in `klein_fastest/buckets.py` are:
- Divisible by `16` (required by FLUX.2 VAE 8× + 2×2 patchify).
- Area-matched to `~221,184 px` (`576×384 = 864` tokens), keeping total image tokens in `[1682, 1728]` (**~64–65 ms** eager on RTX PRO 6000).
- Designed to collapse into only **4 distinct token counts** (`841`, `850`, `858`, `864`), maximizing CUDA graph sharing across orientations.

| Bucket | Resolution (`W×H`) | Aspect Ratio | Latent Grid | Tokens | Typical Use Case |
|---|---:|---:|---:|---:|---|
| `16:9` | `624×352` | `1.773` | `39×22` | `858` | Widescreen / YouTube / TV |
| `3:2` | `576×384` | `1.500` | `36×24` | `864` | DSLR landscape / Klein baseline |
| `4:3` | `544×400` | `1.360` | `34×25` | `850` | Classic photo / tablet landscape |
| `5:4` | `528×416` | `1.269` | `33×26` | `858` | Landscape photo print / social post |
| `1:1` | `464×464` | `1.000` | `29×29` | `841` | Square (`1024×1024`, avatars) |
| `4:5` | `416×528` | `0.788` | `26×33` | `858` | Instagram portrait / full-body |
| `3:4` | `400×544` | `0.735` | `25×34` | `850` | Classic portrait / tablet |
| `2:3` | `384×576` | `0.667` | `24×36` | `864` | DSLR portrait / poster |
| `9:16` | `352×624` | `0.564` | `22×39` | `858` | Vertical mobile / Reels / Shorts |

## 2. Usage (Tiers & Decoupled Reference Resolution)

### Built-in Resolution Tiers (`384p`, `480p`, `720p`)
Every tier has the same 9 popular aspect ratios (`16:9`, `3:2`, `4:3`, `5:4`, `1:1`, `4:5`, `3:4`, `2:3`, `9:16`):
- **`384p` (`BUCKETS_384P`, default):** `576×384` (`3:2`), `~850` tok/image → **`~65 ms`**
- **`480p` (`BUCKETS_480P`):** `720×480` (`3:2`), `~1,350` tok/image → **`~96 ms` matched**, **`~80 ms`** with `ref_tier="384p"` (`1.20×`)
- **`720p` (`BUCKETS_720P`):** `1088×720` (`3:2`), `~3,060` tok/image → **`~219 ms` matched**, **`~152 ms`** with `ref_tier="480p"` (`1.43×`), **`~135 ms`** with `ref_tier="384p"` (`1.62×`)

### Default: Any Input Resolution → `576×384` Output (Zero Subject Cropping)
```python
from klein_fastest import prepare_decoupled_for_klein, run_klein_fastest_edit

# Defaults to ref_tier="384p", output_spec="576x384" (3:2):
plan = prepare_decoupled_for_klein("deadpool.jpg")
prep = pipe.image_processor.preprocess(
    plan.ref_pil, height=plan.ref_bucket.height, width=plan.ref_bucket.width, resize_mode="crop"
).pin_memory()

img, _ = run_klein_fastest_edit(
    pipe,
    prompt="change the red suit to blue",
    full_image=prep,
    output_height=plan.out_bucket.height,
    output_width=plan.out_bucket.width,
)
```

### Fast `480p` (`~80 ms`) and Fast `720p` (`~135–152 ms`) via Decoupled `ref_tier`
```python
# 480p native-aspect output with 384p reference (~80 ms, 1.20x faster than matched 480p)
plan_480 = prepare_decoupled_for_klein("photo.jpg", ref_tier="384p", output_tier="480p", output_spec="match_input")

# 720p native-aspect output with 480p reference (~152 ms, 1.43x faster) or 384p reference (~135 ms, 1.62x faster)
plan_720 = prepare_decoupled_for_klein("photo.jpg", ref_tier="480p", output_tier="720p", output_spec="match_input")
```

## 3. Adding a New Resolution Bucket & CUDA Graph Capture Behavior

You do **not** need to modify any CUDA graph code or re-calibrate NVFP4 scales when adding a new bucket.

### Step 1 — Register the bucket
- **At runtime (per service / request):**
  ```python
  from klein_fastest import DEFAULT_BUCKET_REGISTRY, prepare_decoupled_for_klein

  registry = DEFAULT_BUCKET_REGISTRY.copy()
  registry.register("21:9", 672, 288)     # Ultrawide cinema (756 tokens)
  registry.register("9:21", 288, 672)     # Tall mobile screenshot (756 tokens)
  plan = prepare_decoupled_for_klein("input.jpg", output_spec="21:9", registry=registry)
  ```
- **Permanently in the package:** append a `ResolutionBucket(name, width, height)` to `DEFAULT_BUCKETS` in `klein_fastest/buckets.py`.

### Step 2 — How CUDA graphs handle the new bucket automatically
1. **Same token count as an existing bucket (`841`, `850`, `858`, `864`):**
   - **Zero new transformer CUDA graphs captured.** `install_transformer_eager_cudagraph` automatically reuses the existing graph for that `total_image_tokens` and refreshes `static_img_ids` + `static_rope` in-place (`< 2 µs`).
   - Only `TAEF2` encoder/decoder capture a tiny `(H, W)` graph once on first call.
2. **New token count (e.g., `21:9` = `756` tokens, or higher-res `768×512` = `1536` tokens):**
   - On the **first call**, `install_transformer_eager_cudagraph` and `install_taef2_eager_cudagraph` automatically run 2 eager warmup passes and capture 4 per-step transformer CUDA graphs + TAEF2 encoder/decoder graphs (~200–300 ms one-time).
   - Every subsequent call for that shape replays at full steady-state speed (`captures = 0`, `replays = 4`).
3. **Eliminating first-request latency in production (recommended):**
   Pre-warm the new `((ref_w, ref_h), (out_w, out_h))` pairs at server startup with `warmup_bucket_pairs`:
   ```python
   from klein_fastest import warmup_bucket_pairs

   warmup_bucket_pairs(
       pipe,
       pairs=[
           ((672, 288), (672, 288)),  # 21:9 matched
           ((672, 288), (576, 384)),  # 21:9 ref -> 3:2 output
       ],
   )
   ```
4. **NVFP4 static scales:** No re-calibration required. `klein_fastest/calibrated_static_nvfp4_scales.json` stores per-tensor activation scales, which are shape-independent.
5. **SM120 `max_rows` ceiling (`8192`):**
   - `validate_bucket_pair` enforces `256 (text) + out_tokens + ref_tokens <= 8192` (matching `cuda_kernels/sm120_nvfp4.py:prepare_linear(..., max_rows=8192)`), which covers all `384p`, `480p`, and `720p` matched & decoupled buckets (`max = 6,472` rows).
   - If you ever add >720p buckets exceeding `8192` total rows (e.g., `1080p`), raise `max_rows` in `prepare_linear` and pass the matching `max_rows` to `prepare_decoupled_for_klein(..., max_rows=...)`.

## 4. Internal CUDA Graph & RoPE Invariants (Do Not Break)

1. **RoPE cache isolation (`klein_fastest/flux_pipeline.py`):** `_get_rotary_embeddings_cached` keys on `cache_tag=(gh_out, gw_out, gh_ref, gw_ref)` so orientation pairs with identical token counts (`576×384` vs `384×576`) never collide.
2. **Layout-aware shared CUDA graphs (`klein_fastest/optimizations.py`):** `install_transformer_eager_cudagraph` shares one CUDA graph across layouts with identical tensor shapes, and refreshes `static_img_ids` + `static_rope` in-place (`< 2 µs`) whenever `transformer._klein_layout_tag` changes.
3. **Shape-keyed step-reuse & denoiser buffers (`klein_fastest/step_reuse.py`, `klein_fastest/flux_pipeline.py`):** `_install_multistep_reuse` keys delta buffers by `(key, shape, dtype, device)` in `state["buffers"]`, and `_prepare_denoiser_inputs` / `_prepare_denoiser_ids` cache buffers per shape so switching across buckets never frees memory owned by another CUDA graph or triggers allocator churn.
