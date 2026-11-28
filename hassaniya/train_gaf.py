"""Adapt the Arabic MMS text encoder to Hassaniya گ using paired speech."""

import argparse
import json
import random
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import VitsModel, VitsTokenizer

from .data import read_jsonl
from .models import MMS_MODEL, MMS_REVISION
from .text import normalize

GAF = "گ"


def align(scores):
    """Maximum-likelihood left-to-right alignment with each token visited."""
    frames, tokens = scores.shape
    if frames < tokens:
        raise ValueError("More character tokens than acoustic frames")
    previous = np.full(tokens, -np.inf, dtype=np.float32)
    previous[0] = scores[0, 0]
    advance = np.zeros_like(scores, dtype=bool)
    for frame in range(1, frames):
        moved = np.r_[-np.inf, previous[:-1]]
        advance[frame] = moved > previous
        previous = scores[frame] + np.maximum(previous, moved)
    path = np.empty(frames, dtype=np.int64)
    token = tokens - 1
    for frame in range(frames - 1, -1, -1):
        path[frame] = token
        token -= int(advance[frame, token])
    return path


def text_stats(model, ids):
    output = model.text_encoder(ids, torch.ones_like(ids).unsqueeze(-1).float())
    return output.prior_means[0], output.prior_log_variances[0].clamp(-6, 6)


@torch.no_grad()
def example(model, tokenizer, row, gaf_id, device):
    waveform, rate = sf.read(row["audio_path"], dtype="float32")
    if waveform.ndim != 1 or rate != 16000:
        raise ValueError(f"Expected mono 16 kHz in {row['id']}")
    audio = torch.from_numpy(waveform).to(device)
    audio = torch.nn.functional.pad(audio[None, None], (384, 384), mode="reflect")[0, 0]
    spec = torch.stft(audio, 1024, hop_length=256, window=torch.hann_window(1024, device=device),
                      center=False, return_complex=True).abs().unsqueeze(0)
    mask = torch.ones(1, 1, spec.shape[-1], device=device)
    _, posterior_mean, _ = model.posterior_encoder(spec, mask)
    acoustic = model.flow(posterior_mean, mask)[0].T.contiguous()
    ids = tokenizer(normalize(row["text"]), return_tensors="pt").input_ids.to(device)
    means, log_std = text_stats(model, ids)
    precision = (-2 * log_std).exp()
    # Diagonal Gaussian log likelihood without allocating a frame x token x channel tensor.
    scores = (acoustic @ (means * precision).T - 0.5 * acoustic.square() @ precision.T
              - (log_std + 0.5 * means.square() * precision).sum(-1))
    path = torch.as_tensor(align(scores.cpu().numpy()), device=device)
    selected = ids[0, path] == gaf_id
    if not selected.any():
        raise ValueError(f"Missing aligned gaf in {row['id']}")
    return ids, path[selected], acoustic[selected]


def loss_for(model, item):
    ids, path, target = item
    means, log_std = text_stats(model, ids)
    logs = log_std[path]
    return (logs + 0.5 * ((target - means[path]) * (-logs).exp()).square()).mean()


def validation(model, items):
    with torch.no_grad():
        return float(np.mean([loss_for(model, item).item() for item in items]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=MMS_MODEL)
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output", type=Path, default=Path("runs/mms-hassaniya-gaf"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("Epochs and threads must be positive")
    if args.output.exists():
        parser.error("Choose a new checkpoint directory")
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    rng = random.Random(42)
    revision = {"revision": MMS_REVISION} if args.base == MMS_MODEL else {}
    base = VitsTokenizer.from_pretrained(args.base, **revision)
    model = VitsModel.from_pretrained(args.base, **revision).to(args.device).eval()
    model.requires_grad_(False)
    vocab = dict(base.encoder)
    gaf_id = len(vocab)
    if GAF in vocab or gaf_id != model.config.vocab_size:
        raise ValueError("Expected the standard MMS Arabic vocabulary")
    vocab[GAF] = gaf_id
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "vocab.json"
        path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
        tokenizer = VitsTokenizer(str(path), language="ara", phonemize=False,
                                  pad_token=base.pad_token, unk_token=base.unk_token)
    if gaf_id not in tokenizer(GAF).input_ids or tokenizer("بلاد").input_ids != base("بلاد").input_ids:
        raise ValueError("Vocabulary extension changed existing IDs")
    previous = model.text_encoder.embed_tokens
    expanded = torch.nn.Embedding(gaf_id + 1, previous.embedding_dim,
                                  padding_idx=previous.padding_idx, device=args.device)
    with torch.no_grad():
        expanded.weight[:gaf_id].copy_(previous.weight)
        expanded.weight[gaf_id].copy_(previous.weight[vocab["ك"]])
    model.text_encoder.embed_tokens = expanded
    model.config.vocab_size = gaf_id + 1

    by_split, identities = {}, {}
    for split in ("train", "dev"):
        rows = [row for row in read_jsonl(args.data / f"{split}.jsonl") if GAF in row["text"]]
        if not rows:
            raise ValueError(f"No training examples for gaf in {split}")
        items = []
        for index, row in enumerate(rows, 1):
            items.append(example(model, tokenizer, row, gaf_id, args.device))
            if index % 20 == 0:
                print(f"Aligned {split} {index}/{len(rows)}", flush=True)
        by_split[split] = items
        identities[split] = [row["id"] for row in rows]

    initial = validation(model, by_split["dev"])
    best_loss, best_epoch = initial, 0
    best = expanded.weight[gaf_id].detach().clone()
    optimizer = torch.optim.Adam([expanded.weight], lr=0.002)
    history = []
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(by_split["train"])
        train_losses = []
        for item in by_split["train"]:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(model, item)
            loss.backward()
            expanded.weight.grad[:gaf_id].zero_()
            torch.nn.utils.clip_grad_norm_([expanded.weight], 1.0)
            optimizer.step()
            train_losses.append(loss.item())
        dev_loss = validation(model, by_split["dev"])
        history.append({"epoch": epoch, "train_nll": float(np.mean(train_losses)), "dev_nll": dev_loss})
        print(json.dumps(history[-1]), flush=True)
        if dev_loss < best_loss:
            best_loss, best_epoch = dev_loss, epoch
            best = expanded.weight[gaf_id].detach().clone()
    with torch.no_grad():
        expanded.weight[gaf_id].copy_(best)
    if not torch.equal(previous.weight, expanded.weight[:gaf_id]):
        raise RuntimeError("Existing embedding rows changed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as staging:
        checkpoint = Path(staging) / "checkpoint"
        model.save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        restored = VitsTokenizer.from_pretrained(checkpoint)
        if restored("لوگيَه").input_ids != tokenizer("لوگيَه").input_ids:
            raise RuntimeError("Saved tokenizer failed round-trip")
        report = {"base": args.base, "base_revision": MMS_REVISION, "seed": 42,
                  "trainable_gaf_parameters": previous.embedding_dim,
                  "device": args.device, "initial_dev_nll": initial, "best_epoch": best_epoch,
                  "best_dev_nll": best_loss, "history": history, "ids": identities}
        (checkpoint / "adaptation.json").write_text(json.dumps(report, indent=2) + "\n")
        checkpoint.rename(args.output)
    print(f"Saved {args.output} from epoch {best_epoch}", flush=True)


if __name__ == "__main__":
    main()
