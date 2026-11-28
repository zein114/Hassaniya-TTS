"""Draft timestamped Arabic transcripts with Whisper on CPU."""

import argparse
import json
import math
from pathlib import Path


def load_audio(path):
    import soundfile as sf
    from scipy.signal import resample_poly

    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    if rate == 16000:
        return mono
    gcd = math.gcd(rate, 16000)
    return resample_poly(mono, 16000 // gcd, rate // gcd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="small")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    from faster_whisper import WhisperModel

    model = WhisperModel(args.model, device="cpu", compute_type="int8", cpu_threads=args.threads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.audio.is_dir():
        wavs = sorted(args.audio.glob("[0-9][0-9][0-9].wav"))
        if not wavs:
            parser.error("No numbered synthesis chunks in the audio directory")
        with args.output.open("w", encoding="utf-8") as stream:
            for audio in wavs:
                segments, _ = model.transcribe(
                    load_audio(audio), language="ar", beam_size=5, condition_on_previous_text=False,
                )
                row = {"id": audio.stem, "text": " ".join(segment.text.strip() for segment in segments)}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        return

    segments, _ = model.transcribe(
        load_audio(args.audio), language="ar", beam_size=5,
        condition_on_previous_text=False, word_timestamps=True,
    )
    texts = []
    with args.output.with_suffix(".jsonl").open("w", encoding="utf-8") as stream:
        for segment in segments:
            text = segment.text.strip()
            row = {"id": f"{segment.id:03d}", "start": segment.start, "end": segment.end,
                   "text": text, "average_log_probability": segment.avg_logprob}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            texts.append(text)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    if not texts:
        raise SystemExit("No speech transcript was produced")
    args.output.write_text("\n".join(texts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
