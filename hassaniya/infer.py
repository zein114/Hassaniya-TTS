"""Synthesize a transcript as ordered WAV chunks and a combined WAV."""

import argparse
import json
from pathlib import Path
import time
import unicodedata
import wave

from .models import BASE_MODEL, MMS_MODEL, MMS_REVISION, omnivoice_checkpoint
from .text import chunks, pronunciation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--backend", choices=("omnivoice", "mms"), default="omnivoice")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"))
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--language", default=None)
    parser.add_argument("--consistent-voice", action="store_true",
                        help="Condition later chunks on the first synthesized phrase")
    parser.add_argument("--lexicon", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--minimum-seconds", type=float, default=0)
    args = parser.parse_args()

    import numpy as np
    import soundfile as sf
    import torch

    lexicon = json.loads(args.lexicon.read_text(encoding="utf-8")) if args.lexicon else {}
    text = args.text.read_text(encoding="utf-8")
    prompts = [pronunciation(chunk, lexicon) for chunk in chunks(text)]
    if not prompts or args.steps < 1 or args.minimum_seconds < 0:
        parser.error("Text and positive steps are required")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dtype = getattr(torch, args.dtype or ("float32" if args.device == "cpu" else "float16"))
    vocabulary = None
    voice_prompt = None
    if args.backend == "mms":
        if args.adapter or args.language or args.consistent_voice:
            parser.error("MMS Arabic does not use OmniVoice adapters, language prompts, or voice conditioning")
        from transformers import VitsModel, VitsTokenizer

        args.model = args.model or MMS_MODEL
        revision = {"revision": MMS_REVISION} if args.model == MMS_MODEL else {}
        tokenizer = VitsTokenizer.from_pretrained(args.model, **revision)
        vocabulary = tokenizer.get_vocab()
        model = VitsModel.from_pretrained(args.model, dtype=dtype, **revision).to(args.device)
        rate = model.config.sampling_rate

        def synthesize(prompt):
            inputs = tokenizer(prompt, return_tensors="pt").to(args.device)
            return model(**inputs).waveform[0].float().cpu().numpy()
    else:
        from omnivoice import OmniVoice

        args.model = args.model or BASE_MODEL
        model = OmniVoice.from_pretrained(
            omnivoice_checkpoint(args.model), device_map=args.device, dtype=dtype,
        )
        if args.adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(args.adapter)).merge_and_unload()
        rate = model.sampling_rate

        def synthesize(prompt):
            return model.generate(
                text=prompt, language=args.language, num_step=args.steps,
                voice_clone_prompt=voice_prompt,
            )[0]
    model.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    parts = args.output.with_name(args.output.stem + "_chunks")
    if parts.exists() and any(parts.glob("[0-9][0-9][0-9].wav")):
        parser.error(f"Use a new output path to avoid stale per-chunk WAVs in {parts}")
    parts.mkdir(exist_ok=True)
    records = []
    temp = args.output.with_suffix(".tmp")
    with wave.open(str(temp), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        for index, prompt in enumerate(prompts, 1):
            start = time.monotonic()
            with torch.inference_mode():
                audio = np.asarray(synthesize(prompt)).reshape(-1)
            if not audio.size or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 0.001:
                raise ValueError(f"Invalid or silent output at chunk {index}")
            if index == 1 and len(prompts) > 1 and args.consistent_voice:
                with torch.inference_mode():
                    voice_prompt = model.create_voice_clone_prompt(
                        (torch.from_numpy(audio), rate), ref_text=prompt,
                    )
            if index > 1:
                out.writeframes(bytes(round(rate * 0.22) * 2))
            pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
            out.writeframes(pcm.tobytes())
            records.append({
                "index": index, "text": prompt, "seconds": len(audio) / rate,
                "generation_seconds": round(time.monotonic() - start, 3),
                "peak": float(np.max(np.abs(audio))), "rms": float(np.sqrt(np.mean(audio ** 2))),
            })
            if vocabulary is not None:
                records[-1]["letters_or_numbers_omitted_by_tokenizer"] = sorted({
                    char for char in prompt
                    if unicodedata.category(char)[0] in "LN" and char.lower() not in vocabulary
                })
            sf.write(parts / f"{index:03d}.wav", pcm, rate)
            print(json.dumps(records[-1], ensure_ascii=False), flush=True)

    temp.replace(args.output)
    speech_seconds = sum(record["seconds"] for record in records)
    report = {
        "backend": args.backend, "dtype": str(dtype), "consistent_voice": args.consistent_voice,
        "model": args.model, "adapter": str(args.adapter) if args.adapter else None,
        "rate": rate, "steps": args.steps if args.backend == "omnivoice" else None, "seed": args.seed, "language": args.language,
        "generated_audio_seconds_excluding_join_pauses": speech_seconds, "chunks": records,
    }
    references = "".join(
        json.dumps({"id": f"{index:03d}", "text": chunk}, ensure_ascii=False) + "\n"
        for index, chunk in enumerate(chunks(text), 1)
    )
    args.output.with_suffix(".references.jsonl").write_text(references, encoding="utf-8")
    args.output.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if speech_seconds < args.minimum_seconds:
        raise SystemExit(f"Generated {speech_seconds:.2f} seconds, below {args.minimum_seconds:.2f}")


if __name__ == "__main__":
    main()
