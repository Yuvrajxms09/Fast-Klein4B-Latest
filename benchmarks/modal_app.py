"""Modal app and benchmark runner for Klein Fastest (~65 ms) FLUX.2 Klein 4B (576x384, 4-step eager).

Usage:
    # Run on default 4-image x 2-prompt suite:
    modal run --detach benchmarks/modal_app.py --run-tag klein_fastest_verify

    # Deploy to Modal workspace:
    modal deploy benchmarks/modal_app.py
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import modal

if Path("/root/klein4B").is_dir() and "/root/klein4B" not in sys.path:
    sys.path.insert(0, "/root/klein4B")
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.modal_runtime import (
    HF_SECRET,
    MODEL_VOLUME,
    PREQUANTIZED_REPO_ID,
    PREQUANTIZED_REVISION,
    VOLUME_MOUNT,
    _build_sm120_nvfp4_extension,
    _load_prequantized_components,
    _load_runtime_quantized_transformer,
    _prepare_modal_runtime,
    _summary,
    _timed_call,
    image as MODAL_IMAGE,
)

app = modal.App("klein-fastest-65ms")

EVAL_SUITE: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "blue_car",
        "/root/eval_inputs/blue_car_resize.jpeg",
        (
            "make the blue car black",
            "put the blue car in a night scene",
        ),
    ),
    (
        "bird",
        "/root/eval_inputs/bird_reference.jpg",
        (
            "change the color of the bird to pink",
            "make it night time in the image",
        ),
    ),
    (
        "deadpool",
        "/root/eval_inputs/deadpool_reference.jpg",
        (
            "change the red suit to blue",
            "make it night time in the image",
        ),
    ),
    (
        "portrait",
        "/root/eval_inputs/portrait_reference.jpg",
        (
            "make him wear black sunglasses",
            "make him bald",
        ),
    ),
)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:48]


def _default_spec() -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for img_key, img_path, prompts in EVAL_SUITE:
        for p in prompts:
            items.append({"image_key": img_key, "image_path": img_path, "prompt": p})
    return items


def _decoupled_verify_spec() -> list[dict[str, Any]]:
    """Comprehensive multi-aspect + decoupled cross-aspect verification suite."""
    return [
        # 1. Baseline 3:2 -> match_input (3:2 576x384)
        {
            "image_key": "blue_car_3x2",
            "image_path": "/root/eval_inputs/blue_car_resize.jpeg",
            "prompt": "make the blue car black",
            "output_spec": "match_input",
        },
        # 2. Landscape bird (1200x742) -> match_input (3:2 576x384)
        {
            "image_key": "bird_landscape",
            "image_path": "/root/eval_inputs/bird_reference.jpg",
            "prompt": "change the color of the bird to pink",
            "output_spec": "match_input",
        },
        # 3. Portrait Deadpool (495x619, 4:5) -> match_input (4:5 416x528) - head & boots preserved!
        {
            "image_key": "deadpool_4x5_match",
            "image_path": "/root/eval_inputs/deadpool_reference.jpg",
            "prompt": "change the red suit to blue",
            "output_spec": "match_input",
        },
        # 4. Decoupled cross-aspect: Deadpool (4:5 ref 416x528) -> 3:2 output (576x384)
        {
            "image_key": "deadpool_4x5_to_3x2",
            "image_path": "/root/eval_inputs/deadpool_reference.jpg",
            "prompt": "change the red suit to blue",
            "output_spec": "3:2",
        },
        # 5. Orientation-swap graph sharing: Portrait (1023x1537, 2:3) -> match_input (2:3 384x576)
        #    Shares the 1728-token CUDA graph with 576x384 while switching 2D RoPE layout!
        {
            "image_key": "portrait_2x3_match",
            "image_path": "/root/eval_inputs/portrait_reference.jpg",
            "prompt": "make him wear black sunglasses",
            "output_spec": "match_input",
        },
        # 6. Decoupled cross-aspect: Portrait (2:3 ref 384x576) -> 3:2 output (576x384)
        {
            "image_key": "portrait_2x3_to_3x2",
            "image_path": "/root/eval_inputs/portrait_reference.jpg",
            "prompt": "make him wear black sunglasses",
            "output_spec": "3:2",
        },
        # 7. Exact 1024x1024 (1:1) input -> 3:2 output (576x384) [ref=464x464 (841 tok) + out=576x384 (864 tok) = 1705 tok]
        {
            "image_key": "square1024_to_3x2",
            "image_path": "/root/eval_inputs/deadpool_reference.jpg",
            "resize_input": [1024, 1024],
            "prompt": "make it night time in the image",
            "output_spec": "3:2",
        },
        # 8. Exact 1024x1024 (1:1) input -> match_input (1:1 464x464) [841 + 841 = 1682 tok]
        {
            "image_key": "square1024_match",
            "image_path": "/root/eval_inputs/portrait_reference.jpg",
            "resize_input": [1024, 1024],
            "prompt": "make him bald",
            "output_spec": "match_input",
        },
        # 9. Round-trip back to 3:2 blue_car after 4 other buckets: verifies 0 recaptures & 0 graph corruption
        {
            "image_key": "blue_car_roundtrip",
            "image_path": "/root/eval_inputs/blue_car_resize.jpeg",
            "prompt": "put the blue car in a night scene",
            "output_spec": "match_input",
        },
    ]


@app.function(
    image=MODAL_IMAGE,
    gpu="RTX-PRO-6000",
    timeout=45 * 60,
    volumes={VOLUME_MOUNT: MODEL_VOLUME},
    secrets=[HF_SECRET],
)
def run_inference(
    run_tag: str = "klein_fastest_verify",
    spec_items: list[dict[str, Any]] | None = None,
    preprocess_mode: str = "decoupled",
    output_spec: str = "576x384",
    ref_tier: str = "384p",
    output_tier: str = "384p",
) -> dict[str, Any]:
    import torch
    from PIL import Image, ImageOps

    if not spec_items:
        spec_items = _default_spec()

    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    _prepare_modal_runtime()
    from cuda_kernels.triton_qkv import SAGE_ATTENTION_BACKEND
    from klein_fastest.buckets import prepare_decoupled_for_klein
    from klein_fastest.flux_pipeline import Flux2KleinPipeline
    from klein_fastest.optimizations import (
        calibrate_torchao_nvfp4_activation_scales,
        fuse_qwen3_qkv_and_gate_up,
        install_fused_double_block_adaln,
        install_fused_qwen_rmsnorm_nvfp4,
        install_qwen_eager_cudagraph,
        install_taef2_eager_cudagraph,
        install_transformer_eager_cudagraph,
        load_calibrated_static_nvfp4_scales,
        patch_qwen_text_encoder_for_speed,
        prepare_transformer_for_speed,
    )
    from klein_fastest.preprocess import prepare_pil_for_klein
    from klein_fastest.step_reuse import _install_multistep_reuse, _run_4step_multistep
    from klein_fastest.vae import replace_pipeline_vae_with_taef2

    dtype = torch.bfloat16
    model_dir = "/mnt/flux2-klein-4b-assets/flux2-klein-4b"
    _, text_encoder, _ = _load_prequantized_components(
        repo_id=PREQUANTIZED_REPO_ID,
        revision=PREQUANTIZED_REVISION,
        dtype=dtype,
        token=os.environ.get("HF_TOKEN"),
        load_transformer=False,
    )
    transformer = _load_runtime_quantized_transformer(
        model_dir=model_dir,
        dtype=dtype,
        local_files_only=True,
        fuse_qkv_before_quantization=True,
    )
    pipe = Flux2KleinPipeline.from_pretrained(
        model_dir,
        transformer=transformer,
        text_encoder=text_encoder,
        torch_dtype=dtype,
        local_files_only=True,
    )
    pipe.set_progress_bar_config(disable=True)
    pipe._cache_image_latent_ids = True
    pipe._cache_timesteps = True
    pipe = pipe.to("cuda")
    replace_pipeline_vae_with_taef2(pipe, cache_dir="/root/klein4B/.cache/taef2")
    if hasattr(pipe.vae, "taesd") and hasattr(pipe.vae.taesd, "decoder"):
        pipe.vae.taesd.decoder.to(memory_format=torch.channels_last)
    pipe.vae.to(memory_format=torch.channels_last)
    pipe._get_vae_bn_constants(torch.empty((), device=pipe.vae.bn.running_mean.device, dtype=pipe.vae.dtype))
    pipe.transformer.set_attention_backend("native")

    prepared_entries: dict[str, dict[str, Any]] = {}
    for item in spec_items:
        img_key = item["image_key"]
        item_out_spec = item.get("output_spec", output_spec)
        item_ref_tier = item.get("ref_tier", ref_tier)
        item_out_tier = item.get("output_tier", output_tier)
        cache_key = f"{img_key}::{item_ref_tier}::{item_out_tier}::{item_out_spec}"
        if cache_key in prepared_entries:
            continue
        raw_pil = Image.open(item["image_path"]).convert("RGB")
        if "resize_input" in item:
            rw, rh = item["resize_input"]
            raw_pil = ImageOps.fit(raw_pil, (int(rw), int(rh)), method=Image.Resampling.LANCZOS)
        if preprocess_mode == "decoupled":
            plan = prepare_decoupled_for_klein(
                raw_pil,
                output_spec=item_out_spec,
                ref_tier=item_ref_tier,
                output_tier=item_out_tier,
                upscale_method="lanczos",
            )
            pil_img = plan.ref_pil
            ref_h, ref_w = plan.ref_bucket.hw
            out_h, out_w = plan.out_bucket.hw
            plan_trace = plan.to_trace_dict()
        elif preprocess_mode == "center_crop":
            pil_img = prepare_pil_for_klein(raw_pil, width=576, height=384, mode="center_crop", upscale_method="lanczos")
            ref_h, ref_w = 384, 576
            out_h, out_w = 384, 576
            plan_trace = {"mode": "center_crop", "ref_size": "576x384", "out_size": "576x384"}
        else:
            pil_img = raw_pil.resize((576, 384))
            ref_h, ref_w = 384, 576
            out_h, out_w = 384, 576
            plan_trace = {"mode": preprocess_mode, "ref_size": "576x384", "out_size": "576x384"}

        prep = pipe.image_processor.preprocess(pil_img, height=ref_h, width=ref_w, resize_mode="crop")
        if prep.device.type == "cpu" and not prep.is_pinned():
            prep = prep.pin_memory()
        prepared_entries[cache_key] = {
            "tensor": prep,
            "ref_hw": (ref_h, ref_w),
            "out_hw": (out_h, out_w),
            "plan": plan_trace,
        }

    fuse_qwen3_qkv_and_gate_up(pipe.text_encoder.model)
    _build_sm120_nvfp4_extension()

    static_scales, qwen_scales, _ = load_calibrated_static_nvfp4_scales(
        pipe.transformer,
        pipe.text_encoder.model,
        device="cuda",
    )
    if static_scales is None:
        cal_entries = list(prepared_entries.values())[:2]

        def _cal_tf():
            for ent in cal_entries:
                pipe._prompt_cache.clear()
                _run_4step_multistep(
                    pipe,
                    prompt="make the subject dark at night",
                    full_image=ent["tensor"],
                    output_height=ent["out_hw"][0],
                    output_width=ent["out_hw"][1],
                )

        raw_tf, _ = calibrate_torchao_nvfp4_activation_scales(pipe.transformer, _cal_tf)
        static_scales = {k: v * 1.15 for k, v in raw_tf.items()}

    if qwen_scales is None:
        def _cal_qwen():
            for p in (
                "make the blue car black",
                "put the blue car in a night scene",
                "change the color of the bird to pink",
                "make him wear black sunglasses",
            ):
                pipe._prompt_cache.clear()
                pipe.encode_prompt(prompt=p, device="cuda", num_images_per_prompt=1, max_sequence_length=256)

        raw_qw, _ = calibrate_torchao_nvfp4_activation_scales(pipe.text_encoder.model, _cal_qwen)
        qwen_scales = {k: v * 1.15 for k, v in raw_qw.items()}
    pipe._prompt_cache.clear()
    pipe._denoiser_input_buffer = None
    pipe._denoiser_image_ids_buffer = None
    pipe._denoiser_static_suffix_key = None
    pipe._denoiser_static_ids_key = None

    prepare_transformer_for_speed(
        pipe,
        backend="native",
        fuse_qkv=False,
        direct_nvfp4_dispatch=True,
        fused_qkv_packing=True,
        nvfp4_gemm_backend="cutlass-sm120",
        static_activation_scales=static_scales,
        max_sequence_length=256,
        low_res_ref_for_low_steps=False,
    )
    install_fused_double_block_adaln(pipe.transformer)
    for blk in (*pipe.transformer.transformer_blocks, *pipe.transformer.single_transformer_blocks):
        blk.attn.processor._attention_backend = SAGE_ATTENTION_BACKEND

    patch_qwen_text_encoder_for_speed(
        pipe.text_encoder.model,
        gemm_backend="cutlass-sm120",
        validate=True,
        sequence_length=256,
        static_activation_scales=qwen_scales,
    )
    install_fused_qwen_rmsnorm_nvfp4(pipe.text_encoder.model, validate=True)
    _install_multistep_reuse(pipe.transformer, s2_skip=0, s4_skip=0)

    install_qwen_eager_cudagraph(pipe.text_encoder)
    install_transformer_eager_cudagraph(pipe.transformer)
    install_taef2_eager_cudagraph(pipe.vae)

    # Pre-warm every unique (ref_hw, out_hw) shape in the suite (just like production startup)
    seen_shapes: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for ent in prepared_entries.values():
        shape_pair = (ent["ref_hw"], ent["out_hw"])
        if shape_pair in seen_shapes:
            continue
        seen_shapes.add(shape_pair)
        for w in range(2):
            pipe._prompt_cache.clear()
            _run_4step_multistep(
                pipe,
                prompt=f"warmup shape {shape_pair} {w}",
                full_image=ent["tensor"],
                output_height=ent["out_hw"][0],
                output_width=ent["out_hw"][1],
            )
    torch.cuda.synchronize()
    warmup_cg_stats = dict(getattr(pipe.transformer, "_klein_cudagraph_stats", {}))

    out_dir = Path("/mnt/flux2-klein-4b-assets/bench_outputs_klein_fastest") / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    wall_ms: list[float] = []
    records: list[dict[str, Any]] = []
    saved = []

    for idx, item in enumerate(spec_items, start=1):
        img_key = item["image_key"]
        prompt = item["prompt"]
        item_out_spec = item.get("output_spec", output_spec)
        item_ref_tier = item.get("ref_tier", ref_tier)
        item_out_tier = item.get("output_tier", output_tier)
        ent = prepared_entries[f"{img_key}::{item_ref_tier}::{item_out_tier}::{item_out_spec}"]
        pipe._prompt_cache.clear()
        stage_timings: dict[str, Any] = {}
        trace_info: dict[str, Any] = {}
        img, _, w_ms, _ = _timed_call(
            torch,
            lambda e=ent, pr=prompt, st=stage_timings, tr=trace_info: _run_4step_multistep(
                pipe,
                prompt=pr,
                full_image=e["tensor"],
                output_height=e["out_hw"][0],
                output_width=e["out_hw"][1],
                stage_timings=st,
                trace_info=tr,
            ),
        )
        fname = f"{idx:02d}_{img_key}_{_slug(prompt)}.png"
        saved.append((fname, img))
        wall_ms.append(w_ms)
        records.append(
            {
                "index": idx,
                "image_key": img_key,
                "prompt": prompt,
                "output_spec": item_out_spec,
                "filename": fname,
                "inference_ms": round(w_ms, 2),
                "plan": ent["plan"],
                "stage_timings_ms": stage_timings,
                "trace": trace_info,
            }
        )
        cg_d = trace_info.get("cudagraph_delta", {})
        print(
            f"[klein_fastest] [{idx:02d}/{len(spec_items):02d}] {w_ms:.2f} ms | "
            f"{img_key} | ref={ent['plan'].get('ref_size')} -> out={ent['plan'].get('out_size')} "
            f"(actual={img.size[0]}x{img.size[1]}) | tok={trace_info.get('total_image_tokens')} | "
            f"cg_cap={cg_d.get('captures')} cg_rep={cg_d.get('replays')} cg_sw={cg_d.get('layout_switches')} | "
            f"{prompt}"
        )

    for fn, im in saved:
        im.save(out_dir / fn)

    summary = _summary(wall_ms)
    res = {
        "config": "klein_fastest",
        "run_tag": run_tag,
        "preprocess_mode": preprocess_mode,
        "output_spec": output_spec,
        "inference_summary_ms": summary,
        "warmup_cudagraph_stats": warmup_cg_stats,
        "final_cudagraph_stats": dict(getattr(pipe.transformer, "_klein_cudagraph_stats", {})),
        "samples": records,
    }
    (out_dir / "benchmark.json").write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
    MODEL_VOLUME.commit()
    print(
        f"DONE [klein_fastest] mean={summary['mean']:.2f} ms "
        f"median={summary['median']:.2f} ms min={summary['min']:.2f} ms "
        f"total_graphs={len(getattr(pipe.transformer, '_klein_cudagraph_cache', {}))} "
        f"rope_entries={len(getattr(pipe, '_rotary_embeddings_cache', {}))}"
    )
    return res


@app.local_entrypoint()
def main(
    run_tag: str = "klein_fastest_verify",
    spec_json: str = "",
    preprocess_mode: str = "decoupled",
    output_spec: str = "576x384",
    ref_tier: str = "384p",
    output_tier: str = "384p",
    decoupled_verify: bool = False,
) -> None:
    if spec_json:
        spec_items = json.loads(Path(spec_json).read_text(encoding="utf-8"))
    elif decoupled_verify:
        spec_items = _decoupled_verify_spec()
    else:
        spec_items = _default_spec()
    res = run_inference.remote(
        run_tag=run_tag,
        spec_items=spec_items,
        preprocess_mode=preprocess_mode,
        output_spec=output_spec,
        ref_tier=ref_tier,
        output_tier=output_tier,
    )
    s = res["inference_summary_ms"]
    print(f"Inference time: mean={s['mean']:.2f} ms, median={s['median']:.2f} ms, min={s['min']:.2f} ms")
