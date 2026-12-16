# audio-transcription

Two scripts for transcribing audio files using [Whisper](https://github.com/openai/whisper).

## Scripts

**`transcribe-only.py`** — Simple transcription using OpenAI Whisper (`large` model). No speaker labels.

```bash
uv run transcribe-only.py audio.m4a
```

**`transcribe.py`** — Full pipeline using [WhisperX](https://github.com/m-bain/whisperX): transcription + timestamp alignment + speaker diarization. Requires a Hugging Face token for diarization.

```bash
uv run transcribe.py audio.m4a
```

Both scripts write output to a `.txt` file alongside the input audio.

## Setup

```bash
uv sync
```

For `transcribe.py`, create a `.env` file with your [Hugging Face token](https://huggingface.co/settings/tokens):

```
HF_TOKEN=your_token_here
```

You must also accept the user conditions for the pyannote diarization models on Hugging Face.

## Web app models

`app.py` (see INSTALL.md) offers four models. All get speaker labels from pyannote.

| Choice | Model | Word timestamps | Languages |
|---|---|---|---|
| Precise (default) | WhisperX `large-v3` | WhisperX alignment | Whisper's |
| Fast | WhisperX `base` | WhisperX alignment | Whisper's |
| Cohere 2 | [`cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2B) | WhisperX alignment | 14 |
| Cohere 2 Nano | [`cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (450M) | the model's own | 14 |

Cohere languages: ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh. The
language is detected with Whisper `base` unless chosen. Cohere models also offer
a verbatim or clean (no filler words) transcript. Both run locally; audio does
not leave the machine. Model license: Apache-2.0.

The 2B model does not use its own timestamps: with transformers 5.27.1 they were
off by several seconds on audio longer than one 35 s chunk.

Before loading a model, a job waits until one GPU has enough free memory
(Precise 6.5 GB, Fast 3 GB, Cohere 2 Nano 3.5 GB, Cohere 2 7 GB; `vram_gb` in
`transcriber.py`) and uses the freest card. The web page shows the wait and the
Stop button cancels it.
Waiting, running and failed jobs are listed under "In progress", so you can
return to them after reloading the page. Peaks measured on an 8.6-minute file were 5.8, 2.4, 3.0 and 6.5 GB; a job that
still runs out of memory waits and retries. A waiting job is lost if the service
restarts.

To compare models on a file:

```bash
uv run python scripts/compare_backends.py audio.m4a --models precise,cohere2,cohere2-nano
```
