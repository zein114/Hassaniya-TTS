"""Verify the pinned release and build speaker-disjoint OmniVoice manifests."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

from .text import normalize, prompt_key

REPOSITORY = "MauriAI-lab/hassaniya-read-speech-v1"
REVISION = "4f2b76a43db5b71a047cf22512f0d234af02c83a"


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def prepare(source, output, exclusions):
    import numpy as np
    import soundfile as sf

    checksums = {}
    for line in (source / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        path = (source / name.removeprefix("*")).resolve()
        if not path.is_relative_to(source.resolve()):
            raise ValueError(f"Unsafe checksum path: {name}")
        checksums[path] = digest
    metadata = (source / "audio/metadata.jsonl").resolve()
    if hashlib.sha256(metadata.read_bytes()).hexdigest() != checksums[metadata]:
        raise ValueError("Metadata checksum mismatch")
    rows = sorted(read_jsonl(metadata), key=lambda row: row["id"])
    blocked = {prompt_key(text) for text in exclusions.splitlines() if prompt_key(text)}
    seen_ids, seen_audio = set(), set()
    splits = defaultdict(list)
    rejects = []
    for row in rows:
        identity = row["id"]
        audio = (metadata.parent / row["file_name"]).resolve()
        if not audio.is_relative_to(metadata.parent) or identity in seen_ids:
            raise ValueError(f"Unsafe path or duplicate ID: {identity}")
        seen_ids.add(identity)
        digest = hashlib.sha256(audio.read_bytes()).hexdigest()
        if digest != checksums[audio]:
            raise ValueError(f"Audio checksum mismatch: {audio}")
        text = normalize(row["text"])
        key = prompt_key(text)
        samples, rate = sf.read(audio, dtype="float32", always_2d=True)
        duration = len(samples) / rate
        reason = None
        if rate != 16000 or samples.shape[1] != 1:
            reason = "unexpected_audio_format"
        elif not math.isclose(duration, float(row["duration_seconds"]), abs_tol=0.08):
            reason = "duration_mismatch"
        elif not 2 <= duration <= 30:
            reason = "outside_duration_range"
        elif not key or key in blocked:
            reason = "empty_or_excluded_text"
        elif digest in seen_audio:
            reason = "duplicate_audio"
        elif not np.isfinite(samples).all() or np.max(np.abs(samples)) < 0.01:
            reason = "silent_or_invalid_audio"
        elif np.mean(np.abs(samples) >= 0.999) > 0.01:
            reason = "clipping"
        if reason:
            rejects.append({"id": identity, "reason": reason})
            continue
        seen_audio.add(digest)
        speaker = row["speaker_id"]
        split = {"speaker_01": "dev", "speaker_05": "test"}.get(speaker, "train")
        splits[split].append({
            "id": identity, "audio_path": str(audio), "text": text,
            "language_id": "None", "speaker_id": speaker, "duration": duration,
        })

    held_out = set()
    for split in ("test", "dev", "train"):
        keep = []
        for row in splits[split]:
            if prompt_key(row["text"]) in held_out:
                rejects.append({"id": row["id"], "reason": "cross_split_prompt_duplicate"})
            else:
                keep.append(row)
        held_out.update(prompt_key(row["text"]) for row in keep)
        splits[split] = keep
    if any(not split for split in splits.values()):
        raise ValueError("An evaluation or training split is empty")
    output.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split, entries in splits.items():
        write_jsonl(output / f"{split}.jsonl", entries)
        summary[split] = {
            "clips": len(entries), "seconds": round(sum(row["duration"] for row in entries), 2),
            "speakers": dict(Counter(row["speaker_id"] for row in entries)),
        }
    summary["rejected"] = dict(Counter(row["reason"] for row in rejects))
    summary["source_revision"] = REVISION
    write_jsonl(output / "rejected.jsonl", rejects)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/prepared"))
    parser.add_argument("--exclude-text", type=Path)
    args = parser.parse_args()
    if args.source is None:
        from huggingface_hub import snapshot_download

        args.source = Path(snapshot_download(
            repo_id=REPOSITORY, repo_type="dataset", revision=REVISION,
            local_dir="data/source",
        ))
    exclusions = args.exclude_text.read_text(encoding="utf-8") if args.exclude_text else ""
    prepare(args.source, args.output, exclusions)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(str(error))
