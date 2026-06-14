import os
from dataclasses import dataclass


@dataclass
class ExperimentConfig:
    model_id: str
    model_tag: str
    output_dir: str
    max_new_tokens: int = 60
    head_dim: int = 128


def default_model_path():
    return os.path.join(
        os.environ.get("SCRATCH", os.path.expanduser("~")),
        "models",
        "qwen3-8b",
    )


def get_experiment_config():
    model_id = os.environ.get("MODEL_ID") or default_model_path()
    model_tag = os.environ.get("MODEL_TAG") or os.path.basename(os.path.normpath(model_id))
    output_dir = os.environ.get("OUTPUT_DIR", ".")
    max_new_tokens = int(os.environ.get("MAX_NEW_TOKENS", "60"))
    head_dim = int(os.environ.get("HEAD_DIM", "128"))
    os.makedirs(output_dir, exist_ok=True)
    return ExperimentConfig(
        model_id=model_id,
        model_tag=model_tag,
        output_dir=output_dir,
        max_new_tokens=max_new_tokens,
        head_dim=head_dim,
    )
