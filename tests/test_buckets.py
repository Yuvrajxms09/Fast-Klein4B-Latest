"""Unit tests for decoupled aspect-ratio bucketing (runs without GPU)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestBucketRegistry(unittest.TestCase):
    def setUp(self) -> None:
        # Import ResolutionBucket & BucketRegistry without requiring torch/PIL if absent.
        import importlib
        import types

        self._stubbed = False
        if "PIL" not in sys.modules:
            try:
                import PIL  # noqa: F401
            except ImportError:
                self._stubbed = True
                pil_mod = types.ModuleType("PIL")
                pil_img = types.ModuleType("PIL.Image")
                pil_img.Image = object
                pil_mod.Image = pil_img
                pil_ops = types.ModuleType("PIL.ImageOps")
                pil_mod.ImageOps = pil_ops
                sys.modules["PIL"] = pil_mod
                sys.modules["PIL.Image"] = pil_img
                sys.modules["PIL.ImageOps"] = pil_ops
        if "klein_fastest.preprocess" not in sys.modules and self._stubbed:
            prep = types.ModuleType("klein_fastest.preprocess")
            prep.UpscaleMethod = str
            prep.common_upscale_comfy = None
            prep.load_image_comfy = None
            prep.tensor_to_pil_comfy = None
            prep.prepare_pil_for_klein = None
            sys.modules["klein_fastest.preprocess"] = prep
        if "klein_fastest.step_reuse" not in sys.modules and self._stubbed:
            sr = types.ModuleType("klein_fastest.step_reuse")
            sr._run_4step_multistep = None
            sys.modules["klein_fastest.step_reuse"] = sr

        self.buckets_mod = importlib.import_module("klein_fastest.buckets")

    def test_default_buckets_valid_and_token_sharing(self) -> None:
        buckets = self.buckets_mod.DEFAULT_BUCKETS
        self.assertEqual(len(buckets), 9)
        token_counts = set()
        for b in buckets:
            self.assertEqual(b.width % 16, 0)
            self.assertEqual(b.height % 16, 0)
            self.assertGreaterEqual(b.num_tokens, 840)
            self.assertLessEqual(b.num_tokens, 864)
            token_counts.add(b.num_tokens)
        # All 9 buckets collapse into just 4 distinct token counts for maximal CUDA graph sharing
        self.assertEqual(token_counts, {841, 850, 858, 864})

    def test_aspect_ratio_matching_for_real_eval_images(self) -> None:
        reg = self.buckets_mod.DEFAULT_BUCKET_REGISTRY
        # blue_car 576x384 (3:2)
        self.assertEqual(reg.match_aspect_ratio(576, 384).name, "3:2")
        # bird 1200x742 (ar=1.617) -> closest is 3:2 (1.500 vs 1.773)
        self.assertEqual(reg.match_aspect_ratio(1200, 742).name, "3:2")
        # deadpool 495x619 (ar=0.800) -> 4:5 (416x528)
        self.assertEqual(reg.match_aspect_ratio(495, 619).name, "4:5")
        # portrait 1023x1537 (ar=0.666) -> 2:3 (384x576)
        self.assertEqual(reg.match_aspect_ratio(1023, 1537).name, "2:3")
        # square 1024x1024 -> 1:1 (464x464)
        self.assertEqual(reg.match_aspect_ratio(1024, 1024).name, "1:1")
        # 1920x1080 -> 16:9 (624x352)
        self.assertEqual(reg.match_aspect_ratio(1920, 1080).name, "16:9")
        # 1080x1920 -> 9:16 (352x624)
        self.assertEqual(reg.match_aspect_ratio(1080, 1920).name, "9:16")

    def test_decoupled_resolve_output_and_extensibility(self) -> None:
        reg = self.buckets_mod.DEFAULT_BUCKET_REGISTRY.copy()
        ref_sq = reg.match_aspect_ratio(1024, 1024)
        self.assertEqual(ref_sq.size, (464, 464))

        # match_input -> stays 464x464
        self.assertEqual(reg.resolve_output("match_input", ref_bucket=ref_sq).size, (464, 464))
        # decoupled 1:1 -> 3:2 (576x384): 841 + 864 = 1705 tokens
        out_3x2 = reg.resolve_output("3:2", ref_bucket=ref_sq)
        self.assertEqual(out_3x2.size, (576, 384))
        self.assertEqual(ref_sq.num_tokens + out_3x2.num_tokens, 1705)
        # WxH string & tuple resolution
        self.assertEqual(reg.resolve_output("576x384", ref_bucket=ref_sq).name, "3:2")
        self.assertEqual(reg.resolve_output((576, 384), ref_bucket=ref_sq).name, "3:2")

        # Registering a new bucket in 1 line
        reg.register("21:9", 672, 288)
        self.assertEqual(reg.match_aspect_ratio(2560, 1080).name, "21:9")
        with self.assertRaises(ValueError):
            reg.register("bad", 500, 500)  # not divisible by 16


if __name__ == "__main__":
    unittest.main()
