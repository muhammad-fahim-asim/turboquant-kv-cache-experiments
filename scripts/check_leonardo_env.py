import os

try:
    import torch
except Exception as exc:
    print("TORCH_IMPORT_ERROR")
    print(repr(exc))
    raise SystemExit(1)

print(f"torch_version={torch.__version__}")
print(f"torch_cuda_build={torch.version.cuda}")
print(f"cuda_available={torch.cuda.is_available()}")
print(f"scratch={os.environ.get('SCRATCH')}")

if torch.cuda.is_available():
    print(f"cuda_device_count={torch.cuda.device_count()}")
    print(f"cuda_device_0={torch.cuda.get_device_name(0)}")
