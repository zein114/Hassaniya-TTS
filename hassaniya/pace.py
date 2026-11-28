"""Slow each generated phrase with pitch-preserving FFmpeg tempo adjustment."""
import argparse
import subprocess
import wave
from pathlib import Path

import imageio_ffmpeg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chunks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tempo", type=float, default=0.8)
    parser.add_argument("--pause", type=float, default=0.45)
    args = parser.parse_args()
    files = sorted(args.chunks.glob("[0-9][0-9][0-9].wav"))
    if not files or not 0.5 <= args.tempo <= 1 or args.pause < 0:
        parser.error("Expected numbered WAVs, tempo 0.5–1, and a nonnegative pause")
    with wave.open(str(args.output), "wb") as out:
        out.setparams((1, 2, 24000, 0, "NONE", ""))
        for i, path in enumerate(files):
            pcm = subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error",
                "-i", str(path), "-af", f"atempo={args.tempo}", "-ar", "24000",
                "-ac", "1", "-f", "s16le", "pipe:1"])
            if i:
                out.writeframes(bytes(2 * round(24000 * args.pause)))
            out.writeframes(pcm)


if __name__ == "__main__":
    main()
