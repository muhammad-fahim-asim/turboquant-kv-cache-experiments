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
        self.raw_keys = []
        self.compressed_keys = []

    def _quantize_dequantize(self, x):
        num_bins = (2 ** self.bits) - 1
        x_min = x.min()
        x_max = x.max()
        scale = (x_max - x_min) / num_bins
        if scale == 0:
            return x, torch.zeros_like(x)
        quantized = torch.round((x - x_min) / scale)
        restored = (quantized * scale) + x_min
        residual = x - restored
        return restored, residual

    def _reconstruct_key(self, k):
        if self.bits >= 16:
            return k, None

        rot_mat = self.rot_mat.to(k.device, k.dtype)
        rot_k = torch.matmul(k, rot_mat)
        restored_k, residual = self._quantize_dequantize(rot_k)
        residual_sign = torch.sign(residual)
        residual_scale = residual.abs().mean()
        corrected_k = restored_k + (residual_sign * residual_scale)
        unrotated_k = torch.matmul(corrected_k, rot_mat.T)

        raw_error = (rot_k - restored_k).norm().item()
        corrected_error = (rot_k - corrected_k).norm().item()
        final_error = (k.float() - unrotated_k.float()).norm().item()
        return unrotated_k, {
            "bits": self.bits,
            "raw_error": round(raw_error, 4),
            "corrected_error": round(corrected_error, 4),
            "error": round(final_error, 4),
        }

    def update(self, k, v, layer_idx, cache_kwargs=None):
        if self.store_keys:
            self.stored_keys[layer_idx] = k.detach().cpu().float()
        if self.store_vectors:
            self.raw_keys.append(k.detach().cpu().float())

        reconstructed_k, error = self._reconstruct_key(k)

        if self.store_vectors:
            self.compressed_keys.append(reconstructed_k.detach().cpu().float())
        if error is not None:
            self.reconstruction_errors.append({"layer": layer_idx, **error})

        return super().update(reconstructed_k, v, layer_idx, cache_kwargs)
