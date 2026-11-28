"""Extract archival audio into an evaluation directory."""

import argparse
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--duration", type=float)
    args = parser.parse_args()
    if args.start < 0 or (args.duration is not None and args.duration <= 0):
        parser.error("Use a nonnegative start and a positive duration")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [ffmpeg, "-hide_banner", "-nostdin", "-n", "-i", str(args.source),
               "-ss", str(args.start), "-map", "0:a:0", "-ac", "1", "-ar", "16000",
               "-c:a", "pcm_s16le"]
    if args.duration is not None:
        command.extend(("-t", str(args.duration)))
    subprocess.run([*command, str(args.output)], check=True)


if __name__ == "__main__":
    main()
