import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download


DEFAULT_MODELS = {
    "tinyllama_1_1b": ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "tinyllama-1.1b-chat-v1.0"),
    "qwen3_8b": ("Qwen/Qwen3-8B", "qwen3-8b"),
    "llama3_8b_instruct": ("meta-llama/Meta-Llama-3-8B-Instruct", "llama3-8b-instruct"),
    "mistral_7b_instruct": ("mistralai/Mistral-7B-Instruct-v0.3", "mistral-7b-instruct-v0.3"),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Download a Hugging Face model for the TurboQuant experiments.")
    parser.add_argument("--preset", choices=sorted(DEFAULT_MODELS), help="Known model preset.")
    parser.add_argument("--repo-id", help="Hugging Face repository id, e.g. Qwen/Qwen3-8B.")
    parser.add_argument("--local-dir", help="Target directory. Defaults to $SCRATCH/models/<preset-name>.")
    parser.add_argument("--revision", default=None, help="Optional Hugging Face revision.")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="HF token, or set HF_TOKEN.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.preset:
        preset_repo, preset_dir = DEFAULT_MODELS[args.preset]
    else:
        preset_repo, preset_dir = None, None

    repo_id = args.repo_id or preset_repo
    if not repo_id:
        raise SystemExit("Provide --preset or --repo-id.")

    scratch = Path(os.environ.get("SCRATCH", Path.home()))
    local_dir = Path(args.local_dir or scratch / "models" / preset_dir)
    local_dir.mkdir(parents=True, exist_ok=True)

    print(f"repo_id={repo_id}")
    print(f"local_dir={local_dir}")
    if "meta-llama" in repo_id.lower() and not args.token:
        print("WARNING: Llama models are gated. Set HF_TOKEN or run `huggingface-cli login` if download fails.")

    snapshot_download(
        repo_id=repo_id,
        revision=args.revision,
        local_dir=str(local_dir),
        token=args.token,
        resume_download=True,
    )
    print(f"Done. Run with MODEL_ID={local_dir}")


if __name__ == "__main__":
    main()
