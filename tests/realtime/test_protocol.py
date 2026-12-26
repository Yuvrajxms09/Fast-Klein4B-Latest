import unittest

from realtime.protocol import pack_binary, unpack_binary


class ProtocolTests(unittest.TestCase):
    def test_binary_frame_round_trip(self) -> None:
        metadata = {"type": "preview", "revision": 4, "width": 576}
        payload = b"jpeg-bytes"
        result_metadata, result_payload = unpack_binary(pack_binary(metadata, payload))
        self.assertEqual(result_metadata, metadata)
        self.assertEqual(result_payload, payload)

    def test_truncated_frame_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            unpack_binary(b"\x00\x00\x00\x10{}")


if __name__ == "__main__":
    unittest.main()
