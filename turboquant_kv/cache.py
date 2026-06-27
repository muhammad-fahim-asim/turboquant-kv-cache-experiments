import torch
import torch.nn as nn
from transformers.cache_utils import DynamicCache


class TurboQuantCache(DynamicCache):
    """TurboQuant-style KV cache prototype.

    This class studies the inference effects of rotation-based low-bit KV
    reconstruction. It feeds reconstructed tensors back into Hugging Face's
    DynamicCache, so it is not a packed low-bit memory-saving kernel.
    """

    def __init__(self, head_dim=128, bits=4, store_keys=False, store_vectors=False):
        super().__init__()
        self.bits = bits
        self.head_dim = head_dim
        self.store_keys = store_keys
        self.store_vectors = store_vectors
        self.rot_mat = nn.init.orthogonal_(torch.empty(head_dim, head_dim))
        self.reconstruction_errors = []
        self.stored_keys = {}
        self.stored_compressed_keys = {}
        self.raw_keys = []
        self.compressed_keys = []

    def set_rotation(self, rot_mat):
        self.rot_mat = rot_mat.detach().cpu().clone()
        return self

    def fork_empty(self, store_keys=None, store_vectors=None):
        cache = TurboQuantCache(
            head_dim=self.head_dim,
            bits=self.bits,
            store_keys=self.store_keys if store_keys is None else store_keys,
            store_vectors=self.store_vectors if store_vectors is None else store_vectors,
        )
        return cache.set_rotation(self.rot_mat)

    @staticmethod
    def _per_head_reduce_dims(x):
        if x.ndim >= 4:
            return tuple(range(2, x.ndim))
        if x.ndim >= 2:
            return tuple(range(1, x.ndim))
        return tuple(range(x.ndim))

    def _quantize_dequantize(self, x):
        num_bins = (2 ** self.bits) - 1
        reduce_dims = self._per_head_reduce_dims(x)
        x_min = x.amin(dim=reduce_dims, keepdim=True)
        x_max = x.amax(dim=reduce_dims, keepdim=True)
        scale = (x_max - x_min) / num_bins
        safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        quantized = torch.round((x - x_min) / safe_scale)
        restored = (quantized * safe_scale) + x_min
        restored = torch.where(scale == 0, x, restored)
        residual = x - restored
        return restored, residual

    def _reconstruct_key(self, k):
        if self.bits >= 16:
            return k, None, k

        rot_mat = self.rot_mat.to(k.device, k.dtype)
        rot_k = torch.matmul(k, rot_mat)
        restored_k, residual = self._quantize_dequantize(rot_k)
        residual_sign = torch.sign(residual)
        reduce_dims = self._per_head_reduce_dims(residual)
        residual_scale = residual.abs().mean(dim=reduce_dims, keepdim=True)
        compressed_k = restored_k + (residual_sign * residual_scale)
        unrotated_k = torch.matmul(compressed_k, rot_mat.T)

        raw_error = (rot_k - restored_k).norm().item()
        corrected_error = (rot_k - compressed_k).norm().item()
        final_error = (k.float() - unrotated_k.float()).norm().item()
        return unrotated_k, {
            "bits": self.bits,
            "raw_error": round(raw_error, 4),
            "corrected_error": round(corrected_error, 4),
            "error": round(final_error, 4),
        }, compressed_k

    def update(self, k, v, layer_idx, cache_kwargs=None):
        if self.store_keys:
            self.stored_keys[layer_idx] = k.detach().cpu().float()
        if self.store_vectors:
            self.raw_keys.append(k.detach().cpu().float())

        reconstructed_k, error, compressed_k = self._reconstruct_key(k)

        if self.store_keys:
            self.stored_compressed_keys[layer_idx] = compressed_k.detach().cpu().float()
        if self.store_vectors:
            self.compressed_keys.append(compressed_k.detach().cpu().float())
        if error is not None:
            self.reconstruction_errors.append({"layer": layer_idx, **error})

        return super().update(reconstructed_k, v, layer_idx, cache_kwargs)
