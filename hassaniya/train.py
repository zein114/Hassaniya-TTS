"""Tokenize verified audio and launch a single-CUDA-GPU OmniVoice LoRA run."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .models import BASE_MODEL, omnivoice_checkpoint


def run(module, *args, env):
    subprocess.run([sys.executable, "-m", module, *map(str, args)], env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    parser.add_argument("--run", type=Path, default=Path("runs/hassaniya"))
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-tokens", type=int, default=2048)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--tokenizer")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_tokens < 1600:
        parser.error("Use positive steps and at least 1600 batch tokens")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    import torch

    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required")
    env = os.environ.copy()
    run_dir = args.run.resolve()
    if not args.resume and run_dir.exists() and any(run_dir.iterdir()):
        parser.error("Use a fresh run directory or supply --resume")
    if args.resume and not args.resume.is_dir():
        parser.error("Resume checkpoint directory does not exist")
    model = omnivoice_checkpoint(args.model)
    tokenizer = Path(model) / "audio_tokenizer"
    tokenizer_path = args.tokenizer or (str(tokenizer) if tokenizer.is_dir() else "bosonai/higgs-audio-v2-tokenizer")
    run_dir.mkdir(parents=True, exist_ok=True)
    data_config = {}
    for split in ("train", "dev"):
        directory = run_dir / "tokens" / split
        manifest = directory / "data.lst"
        if not args.resume or not manifest.is_file():
            run(
                "omnivoice.scripts.extract_audio_tokens",
                "--input_jsonl", (args.data / f"{split}.jsonl").resolve(),
                "--tar_output_pattern", directory / "audios/shard-%06d.tar",
                "--jsonl_output_pattern", directory / "texts/shard-%06d.jsonl",
                "--tokenizer_path", tokenizer_path,
                "--nj_per_gpu", 1, "--loader_workers", 2,
                "--shuffle", "False", "--min_num_shards", 8,
                env=env,
            )
        if not manifest.read_text().strip():
            raise ValueError(f"No tokenized clips in {manifest}")
        data_config[split] = [{"manifest_path": [str(manifest)]}]

    interval = min(100, args.steps)
    train_config = {
        "init_from_checkpoint": model,
        "resume_from_checkpoint": str(args.resume.resolve()) if args.resume else None,
        "use_lora": True, "lora_r": 8, "lora_alpha": 16,
        "lora_modules_to_save": [],
        "learning_rate": 0.0001, "steps": args.steps, "seed": 42,
        "mixed_precision": "bf16" if torch.cuda.is_bf16_supported() else "fp16",
        "attn_implementation": "sdpa", "batch_tokens": args.batch_tokens,
        "max_sample_tokens": 1600, "max_batch_size": 4, "num_workers": 2,
        "gradient_accumulation_steps": 2, "language_ratio": 0,
        "use_pinyin_ratio": 0, "instruct_ratio": 0, "only_instruct_ratio": 0,
        "eval_steps": interval, "save_steps": interval, "logging_steps": 10,
        "keep_last_n_checkpoints": 4,
    }
    for name, config in (("data", data_config), ("train", train_config)):
        (run_dir / f"{name}.json").write_text(json.dumps(config, indent=2) + "\n")
    run("omnivoice.cli.train", "--train_config", run_dir / "train.json",
        "--data_config", run_dir / "data.json", "--output_dir", run_dir / "checkpoints", env=env)


if __name__ == "__main__":
    main()
