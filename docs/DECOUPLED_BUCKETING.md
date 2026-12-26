# Decoupled Aspect-Ratio Bucketing (`klein_fastest/buckets.py`)

FLUX.2 Klein 4B is a DiT with 4D RoPE where target output latents (plane `t=0`) and reference image latents (plane `t=10`) are concatenated along the **sequence dimension** (`[noisy_tokens, ref_tokens]`), not channel-wise. Because of this, the reference input and generated output **do not need to share the same resolution or aspect ratio**.

## 1. Default 9 Production Buckets

All 9 default buckets in `klein_fastest/buckets.py` are:
- Divisible by `16` (required by FLUX.2 VAE 8× + 2×2 patchify).
- Area-matched to `~221,184 px` (`576×384 = 864` tokens), keeping total image tokens in `[1682, 1728]` (**~63–65 ms** eager on RTX PRO 6000).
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

## 2. Usage

### Native-aspect in-place editing (`output_spec="match_input"`)
```python
from klein_fastest import prepare_decoupled_for_klein, run_klein_fastest_edit

plan = prepare_decoupled_for_klein("deadpool.jpg", output_spec="match_input")
# deadpool.jpg (495x619, 4:5) -> ref=416x528, out=416x528 (head & boots preserved!)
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

### Decoupled cross-aspect editing (e.g., `1024×1024` input → `576×384` output)
```python
plan = prepare_decoupled_for_klein("square_1024.png", output_spec="3:2")  # or (576, 384) or "576x384"
# ref=464x464 (841 tokens, zero crop!) -> out=576x384 (864 tokens) -> total=1705 tokens (~64 ms)
```

## 3. How to Add New Resolution Buckets in the Future

### Option A — Runtime registration (per service / request)
```python
from klein_fastest import DEFAULT_BUCKET_REGISTRY, prepare_decoupled_for_klein

registry = DEFAULT_BUCKET_REGISTRY.copy()
registry.register("21:9", 672, 288)   # Ultrawide cinema (~193k px, 756 tokens)
registry.register("hd_16:9", 768, 432) # Higher-res 16:9 (1296 tokens)

plan = prepare_decoupled_for_klein("input.jpg", output_spec="21:9", registry=registry)
```

### Option B — Add permanently to `DEFAULT_BUCKETS`
1. Open `klein_fastest/buckets.py` and add a `ResolutionBucket(name, width, height)` entry to `DEFAULT_BUCKETS`.
2. Ensure both `width` and `height` are divisible by `16`, and that `256 + out_tokens + ref_tokens <= 4096` (`sm120_nvfp4` `max_rows`, default `4096`).
3. **No NVFP4 re-calibration is required**: `calibrated_static_nvfp4_scales.json` stores per-tensor activation scales, which are independent of token count.
4. Optional: pre-warm the new bucket at server startup with `warmup_bucket_pairs(pipe, pairs)` from `klein_fastest/pipeline.py` so the first live request pays zero CUDA graph capture latency.

## 4. Internal CUDA Graph & RoPE Invariants (Do Not Break)

1. **RoPE cache isolation (`flux_pipeline.py`):** `_get_rotary_embeddings_cached` keys on `cache_tag=(gh_out, gw_out, gh_ref, gw_ref)` so orientation pairs with identical token counts (`576×384` vs `384×576`) never collide.
2. **Layout-aware shared CUDA graphs (`optimizations.py`):** `install_transformer_eager_cudagraph` shares one CUDA graph across layouts with identical tensor shapes, and refreshes `static_img_ids` + `static_rope` in-place (`< 2 µs`) whenever `transformer._klein_layout_tag` changes.
3. **Shape-keyed step-reuse buffers (`step_reuse.py`):** `_install_multistep_reuse` stores delta buffers keyed by `(key, shape, dtype, device)` in `state["buffers"]` so switching between different token-count buckets never frees memory referenced by another captured CUDA graph.
