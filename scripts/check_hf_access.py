import argparse
import os

from huggingface_hub import model_info


def parse_args():
    parser = argparse.ArgumentParser(description="Check Hugging Face gated-model access.")
    parser.add_argument("repo_id", help="Hugging Face repository id.")
    return parser.parse_args()


def main():
    args = parse_args()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set.")

    info = model_info(args.repo_id, token=token)
    print(f"ACCESS_OK repo_id={info.id}")


if __name__ == "__main__":
    main()
