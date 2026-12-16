"""Run one audio file through several models and compare the results.

    uv run python scripts/compare_backends.py sample.wav [--models precise,cohere2-nano] [--language en]

WER and word counts are relative to the first model listed, not to ground truth.
"""
import argparse
import os
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import transcriber  # noqa: E402


def words_of(txt):
    body = "\n".join(l for l in txt.splitlines() if not l.startswith("["))
    return re.sub(r"[^\w\s']", " ", body.lower()).split()


def wer(reference, hypothesis):
    row = list(range(len(hypothesis) + 1))
    for i, r in enumerate(reference, 1):
        previous, row[0] = row[0], i
        for j, h in enumerate(hypothesis, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (r != h))
    return row[-1] / max(len(reference), 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("--models", default=",".join(transcriber.MODELS))
    parser.add_argument("--language")
    parser.add_argument("--mode", default="verbatim", choices=transcriber.TRANSCRIPT_MODES)
    parser.add_argument("--out", help="directory for the transcripts")
    args = parser.parse_args()

    reference = None
    for key in args.models.split(","):
        with tempfile.TemporaryDirectory() as tmp:
            wav = os.path.join(tmp, "audio.wav")
            transcriber.convert_to_wav(args.audio, wav)  # run_transcription deletes it
            job = {}
            t0 = time.time()
            transcriber.run_transcription(
                job, wav, Path(args.audio).name, key, language=args.language, mode=args.mode
            )
            wall = time.time() - t0
        if job.get("status") != "done":
            print(f"{key}: {job.get('status')}: {job.get('error')}", flush=True)
            continue
        txt = job["txt"]
        words = words_of(txt)
        reference = reference or words
        speakers = re.findall(r"^\[(.+)\]$", txt, re.M)
        print(f"{key}: {wall:.1f}s wall, {job['stats']['transcription_s']:.1f}s ASR, "
              f"language={job.get('language')}, words={len(words)}, "
              f"WER vs first={wer(reference, words):.1%}, turns={len(speakers)}, "
              f"speakers={sorted(set(speakers))}", flush=True)
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            Path(args.out, f"{key}.txt").write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
