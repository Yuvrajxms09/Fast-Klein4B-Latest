"""Unit tests for decoupled aspect-ratio bucketing (zero GPU / PyTorch required)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from klein_fastest import (  # noqa: E402
    DEFAULT_BUCKET_REGISTRY,
    DEFAULT_BUCKETS,
    DEFAULT_OUTPUT_SPEC,
    BucketRegistry,
    ResolutionBucket,
    snap_to_stride,
    validate_bucket_pair,
)


class TestBucketRegistry(unittest.TestCase):
    def test_default_buckets_valid_and_token_sharing(self) -> None:
        self.assertEqual(DEFAULT_OUTPUT_SPEC, "576x384")
        self.assertEqual(len(DEFAULT_BUCKETS), 9)
        token_counts = set()
        for b in DEFAULT_BUCKETS:
            self.assertEqual(b.width % 16, 0)
            self.assertEqual(b.height % 16, 0)
            self.assertGreaterEqual(b.num_tokens, 840)
            self.assertLessEqual(b.num_tokens, 864)
            token_counts.add(b.num_tokens)
        # All 9 buckets collapse into just 4 distinct token counts for maximal CUDA graph sharing
        self.assertEqual(token_counts, {841, 850, 858, 864})

    def test_aspect_ratio_matching_for_real_eval_images(self) -> None:
        reg = DEFAULT_BUCKET_REGISTRY
        self.assertEqual(reg.match_aspect_ratio(576, 384).name, "3:2")
        self.assertEqual(reg.match_aspect_ratio(1200, 742).name, "3:2")
        self.assertEqual(reg.match_aspect_ratio(495, 619).name, "4:5")
        self.assertEqual(reg.match_aspect_ratio(1023, 1537).name, "2:3")
        self.assertEqual(reg.match_aspect_ratio(1024, 1024).name, "1:1")
        self.assertEqual(reg.match_aspect_ratio(1920, 1080).name, "16:9")
        self.assertEqual(reg.match_aspect_ratio(1080, 1920).name, "9:16")

    def test_decoupled_resolve_output_and_extensibility(self) -> None:
        reg = DEFAULT_BUCKET_REGISTRY.copy()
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

    def test_snap_and_sm120_row_validation(self) -> None:
        self.assertEqual(snap_to_stride(500), 496)
        self.assertEqual(snap_to_stride(1), 16)
        with self.assertRaises(ValueError):
            snap_to_stride(0)

        # Valid pair passes
        b1 = ResolutionBucket("1:1", 464, 464)
        b2 = ResolutionBucket("3:2", 576, 384)
        self.assertEqual(validate_bucket_pair(b1, b2), 256 + 841 + 864)

        # Oversized pair exceeding sm120_nvfp4 max_rows=4096 fails fast
        huge = ResolutionBucket("huge", 1024, 1024)  # 4096 tokens alone
        with self.assertRaises(ValueError):
            validate_bucket_pair(b1, huge)

    def test_registry_copy_isolation(self) -> None:
        reg = BucketRegistry()
        reg.register("21:9", 672, 288)
        self.assertNotIn("21:9", DEFAULT_BUCKET_REGISTRY.names())


if __name__ == "__main__":
    unittest.main()
