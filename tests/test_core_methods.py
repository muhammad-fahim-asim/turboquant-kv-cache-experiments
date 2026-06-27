import math
import unittest

SKIP_REASON = ""

try:
    import torch

    from turboquant_kv.cache import TurboQuantCache
    from turboquant_kv.metrics import distribution_divergence, token_overlap
    from turboquant_kv.modeling import estimate_kv_memory_mb
except ModuleNotFoundError as exc:
    torch = None
    SKIP_REASON = f"ML dependency not installed in this Python environment: {exc.name}"


class DummyConfig:
    num_hidden_layers = 1
    num_key_value_heads = 2
    num_attention_heads = 2
    head_dim = 4


class DummyModel:
    config = DummyConfig()


@unittest.skipIf(torch is None, SKIP_REASON)
class CoreMethodTests(unittest.TestCase):
    def test_token_overlap_is_symmetric_jaccard(self):
        short = "Paris"
        long = "The capital of France is Paris"
        self.assertEqual(token_overlap(short, long), token_overlap(long, short))
        self.assertLess(token_overlap(short, long), 1.0)

    def test_distribution_divergence_is_symmetric_and_bounded(self):
        left = {"1": 0.9, "2": 0.1}
        right = {"1": 0.1, "2": 0.9}
        self.assertEqual(distribution_divergence(left, right), distribution_divergence(right, left))
        self.assertLessEqual(distribution_divergence(left, right), round(math.log(2), 4))

    def test_memory_estimate_compresses_keys_only(self):
        model = DummyModel()
        full_precision = estimate_kv_memory_mb(model, num_tokens=4096, bits=16)
        four_bit = estimate_kv_memory_mb(model, num_tokens=4096, bits=4)
        two_bit = estimate_kv_memory_mb(model, num_tokens=4096, bits=2)
        self.assertGreater(four_bit, full_precision / 4)
        self.assertGreater(two_bit, full_precision / 8)
        self.assertLess(two_bit, four_bit)

    def test_cache_stores_layered_compressed_keys_and_copies_rotation(self):
        cache = TurboQuantCache(head_dim=4, bits=4, store_keys=True)
        keys = torch.randn(1, 2, 3, 4)
        values = torch.randn(1, 2, 3, 4)

        cache.update(keys, values, layer_idx=0)
        self.assertIn(0, cache.stored_keys)
        self.assertIn(0, cache.stored_compressed_keys)
        self.assertEqual(cache.stored_compressed_keys[0].shape, keys.shape)

        forked = cache.fork_empty()
        self.assertTrue(torch.equal(cache.rot_mat, forked.rot_mat))
        self.assertEqual(forked.stored_compressed_keys, {})


if __name__ == "__main__":
    unittest.main()
