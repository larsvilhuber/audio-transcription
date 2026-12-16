import gc
import os
import io
import subprocess
import threading
import time
import torch
import whisperx
from docx import Document
from dotenv import load_dotenv

import storage

load_dotenv()

# Number GPUs the way nvidia-smi does, so the free-memory check and CUDA agree.
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

# Global model cache — one entry per model name, loaded on first use
_models: dict = {}
_model_lock = threading.Lock()

_device = "cuda" if torch.cuda.is_available() else "cpu"
_compute_type = "float16" if _device == "cuda" else "int8"
_gpu_index = 0  # chosen per job by _wait_for_gpu

GPU_POLL_SECONDS = 15
OOM_RETRIES = 5

COHERE_LANGUAGES = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]

# Keys are what the UI sends and what meta.json stores. "align" says where word
# timestamps come from: "native" (the model) or "whisperx" (forced alignment).
# Transcribe 2 (2B) uses whisperx because its native timestamps were off by
# seconds on multi-chunk audio with transformers 5.27.1.
MODELS = {
    "precise": {"group": "WhisperX", "label": "Precise", "hint": "large-v3, slower",
                "vram_gb": 6.0,
                "backend": "whisperx", "id": "large-v3"},
    "fast": {"group": "WhisperX", "label": "Fast", "hint": "base, quicker",
             "vram_gb": 3.5,
             "backend": "whisperx", "id": "base"},
    "cohere2": {"group": "Cohere", "label": "Cohere 2", "hint": "2B, 14 languages",
                "vram_gb": 6.5,
                "backend": "cohere", "id": "CohereLabs/cohere-transcribe-2.0",
                "align": "whisperx", "window_s": 30, "batch": 8,
                "languages": COHERE_LANGUAGES},
    "cohere2-nano": {"group": "Cohere", "label": "Cohere 2 Nano", "hint": "450M, quicker",
                     "vram_gb": 3.5,
                     "backend": "cohere", "id": "CohereLabs/cohere-transcribe-2.0-nano",
                     "align": "native", "window_s": 300, "batch": 1,
                     "languages": COHERE_LANGUAGES},
}
DEFAULT_MODEL = "precise"
TRANSCRIPT_MODES = ["verbatim", "clean"]

_SENTENCE_END = (".", "?", "!", "\u3002", "\uff1f", "\uff01", "\u061f")

# Valid whisper language codes — used to validate detect_language() output,
# which can return a malformed token on some whisperx versions.
_WHISPER_LANGUAGES = {
    'af', 'am', 'ar', 'as', 'az', 'ba', 'be', 'bg', 'bn', 'bo', 'br', 'bs',
    'ca', 'cs', 'cy', 'da', 'de', 'el', 'en', 'es', 'et', 'eu', 'fa', 'fi',
    'fo', 'fr', 'gl', 'gu', 'ha', 'haw', 'he', 'hi', 'hr', 'ht', 'hu', 'hy',
    'id', 'is', 'it', 'ja', 'jw', 'ka', 'kk', 'km', 'kn', 'ko', 'la', 'lb',
    'ln', 'lo', 'lt', 'lv', 'mg', 'mi', 'mk', 'ml', 'mn', 'mr', 'ms', 'mt',
    'my', 'ne', 'nl', 'nn', 'no', 'oc', 'pa', 'pl', 'ps', 'pt', 'ro', 'ru',
    'sa', 'sd', 'si', 'sk', 'sl', 'sn', 'so', 'sq', 'sr', 'su', 'sv', 'sw',
    'ta', 'te', 'tg', 'th', 'tk', 'tl', 'tr', 'tt', 'uk', 'ur', 'uz', 'vi',
    'yi', 'yo', 'zh', 'yue',
}


def _get_model(model_name: str):
    with _model_lock:
        if model_name not in _models:
            _models[model_name] = whisperx.load_model(
                model_name, _device, device_index=_gpu_index, compute_type=_compute_type
            )
    return _models[model_name]


def _cohere_path(repo_id):
    """Local snapshot of a Cohere model, downloading only if something is missing.
    Loading from a path avoids Hub API calls, which can be rate limited."""
    from huggingface_hub import snapshot_download

    kwargs = {"allow_patterns": ["*.json", "*.jinja", "*.safetensors"],
              "ignore_patterns": ["fp8*", "tests/*"]}
    try:
        path = snapshot_download(repo_id, local_files_only=True, **kwargs)
        if all(os.path.exists(os.path.join(path, f))
               for f in ("model.safetensors", "chat_template.jinja", "tokenizer.json")):
            return path
    except FileNotFoundError:
        pass
    return snapshot_download(repo_id, **kwargs)


def _get_cohere_model(repo_id):
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    with _model_lock:
        if repo_id not in _models:
            path = _cohere_path(repo_id)
            dtype = torch.bfloat16 if _device == "cuda" else torch.float32
            processor = AutoProcessor.from_pretrained(path)
            model = AutoModelForSpeechSeq2Seq.from_pretrained(path, dtype=dtype).to(_device)
            _models[repo_id] = (processor, model)
    return _models[repo_id]


def _unload_models():
    with _model_lock:
        _models.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _gpu_free_gb():
    """{CUDA index: free GB} from nvidia-smi, which allocates no GPU memory.
    Returns {} if it can't be read."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=30,
        ).stdout
        free = {int(i): int(mib) / 1024 for i, mib in
                (line.split(",") for line in out.strip().splitlines())}
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        ids = [int(v) for v in visible.split(",") if v.strip().isdigit()]
        free = {n: free[i] for n, i in enumerate(ids) if i in free}
    return free


def _wait_for_gpu(job, need_gb, cancelled):
    """Block until a GPU has need_gb free and select it. False if cancelled."""
    global _gpu_index
    if _device != "cuda":
        return True
    while not cancelled():
        free = _gpu_free_gb()
        if not free:
            return True  # can't check; try anyway
        index = max(free, key=free.get)
        if free[index] >= need_gb:
            _gpu_index = index
            torch.cuda.set_device(index)
            return True
        job["progress"] = (
            f"Waiting for GPU memory: {free[index]:.1f} GB free, {need_gb:.1f} GB needed. "
            "The job starts automatically; you can leave it and find the result "
            "under Recent transcriptions."
        )
        time.sleep(GPU_POLL_SECONDS)
    return False


def _is_out_of_memory(exc):
    return "out of memory" in str(exc).lower()


def convert_to_wav(input_path, output_path):
    """Convert audio file to 16 kHz mono WAV using ffmpeg."""
    result = subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", input_path,
            "-ar", "16000",
            "-ac", "1",
            output_path,
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr}")


def segments_to_text(segments):
    """Convert diarized segments to speaker-labeled plain text."""
    lines = []
    current_speaker = None
    for segment in segments:
        speaker = segment.get("speaker", "UNKNOWN")
        text = segment["text"].strip()
        if speaker != current_speaker:
            if current_speaker is not None:
                lines.append("")
            lines.append(f"[{speaker}]")
            current_speaker = speaker
        lines.append(text)
    return "\n".join(lines)


def segments_to_docx(segments, filename):
    """Convert diarized segments to DOCX bytes with bold speaker headings."""
    doc = Document()
    doc.add_heading(filename, level=1)
    current_speaker = None
    current_para = None
    for segment in segments:
        speaker = segment.get("speaker", "UNKNOWN")
        text = segment["text"].strip()
        if speaker != current_speaker:
            para = doc.add_paragraph()
            run = para.add_run(f"[{speaker}]")
            run.bold = True
            current_speaker = speaker
            current_para = doc.add_paragraph(text)
        else:
            current_para.add_run(" " + text)
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.read()


def _detect_language(model, audio):
    try:
        detected = model.detect_language(audio)
        if detected in _WHISPER_LANGUAGES:
            return detected
    except Exception:
        pass
    return None


def _align(segments, language, audio):
    """WhisperX forced alignment; returns a flat list of words."""
    align_model, metadata = whisperx.load_align_model(
        language_code=language, device=_device
    )
    result = whisperx.align(
        segments, align_model, metadata, audio, _device,
        return_char_alignments=False,
    )
    words = []
    for segment in result["segments"]:
        seg_words = segment.get("words") or []
        if not seg_words and segment["text"].strip():
            # Alignment failed for this segment: keep its text with segment times.
            seg_words = [{"word": segment["text"].strip(),
                          "start": segment["start"], "end": segment["end"]}]
        words.extend(seg_words)
    return words


def _fill_times(words):
    """Give words the aligner could not time the end of the previous word."""
    previous_end = next((w["start"] for w in words if "start" in w), 0.0)
    for w in words:
        w.setdefault("start", previous_end)
        w.setdefault("end", w["start"])
        previous_end = w["end"]
    return words


def _asr_whisperx(job, spec, audio, language, mode, cancelled):
    job["progress"] = "Loading model..."
    model = _get_model(spec["id"])
    if cancelled():
        return None

    if not language:
        job["progress"] = "Detecting language..."
        language = _detect_language(model, audio)
    if language:
        job["language"] = language

    job["progress"] = "Transcribing audio..."
    t0 = time.time()
    transcribe_kwargs = {"batch_size": 4}
    if language:
        transcribe_kwargs["language"] = language
    result = model.transcribe(audio, **transcribe_kwargs)
    seconds = time.time() - t0

    language = result["language"]
    job["language"] = language
    if cancelled():
        return None

    job["progress"] = "Aligning timestamps..."
    return _align(result["segments"], language, audio), language, seconds


def _windows(audio, window_s, sr=16000):
    """Split into (start, end) sample ranges of about window_s, cutting in the
    quietest 0.3 s near each nominal boundary so cuts land in pauses, not
    between the words of a sentence."""
    search_s = min(window_s * 0.2, 10.0)
    size, search, frame = int(window_s * sr), int(search_s * sr), int(0.02 * sr)
    out, start = [], 0
    while len(audio) - start > size + search:
        lo = start + size - search
        region = audio[lo:start + size + search]
        frames = region[: len(region) // frame * frame].reshape(-1, frame)
        energy = (frames ** 2).mean(axis=1)
        width = 15  # frames, 0.3 s
        smoothed = [energy[i:i + width].mean() for i in range(len(energy) - width + 1)]
        best = min(range(len(smoothed)), key=smoothed.__getitem__)
        cut = lo + (best + width // 2) * frame
        out.append((start, cut))
        start = cut
    out.append((start, len(audio)))
    return out


def _cohere_generate(processor, model, chunks, language, mode, native):
    """One generate call. Returns (texts per audio chunk, words per chunk or None)."""
    inputs = processor.apply_transcription_request(
        chunks, language=language, transcript_mode=mode
    ).to(model.device, dtype=model.dtype)
    index = inputs.get("audio_chunk_index")
    with torch.inference_mode():
        out = model.generate(**inputs, return_alignment_logits=native)
    sequences = out.sequences if native else out
    if not native:
        return processor.decode(sequences, skip_special_tokens=True,
                                audio_chunk_index=index), None
    # Native timing: decode one text per model row and let the processor join them.
    rows = processor.decode(sequences, skip_special_tokens=True)
    timed = processor.align_word_timestamps(
        rows, out.alignment_logits, inputs["attention_mask"], language,
        audio_chunk_index=index,
    )
    texts, words = [], []
    for result in timed:
        entries = [{"word": c["text"].strip(), "start": float(c["timestamp"][0]),
                    "end": float(c["timestamp"][1])} for c in result["chunks"]]
        for missing in sorted(result["unaligned_words"], key=lambda u: u["index"]):
            entries.insert(missing["index"], {"word": missing["text"].strip()})
        texts.append(result["text"])
        words.append(entries)
    return texts, words


def _asr_cohere(job, spec, audio, language, mode, cancelled):
    if not language:
        job["progress"] = "Detecting language..."
        language = _detect_language(_get_model("base"), audio)
        _unload_models()
        if language not in spec["languages"]:
            language = None
    elif language not in spec["languages"]:
        raise ValueError(
            f"{spec['label']} does not support language '{language}'. Use Precise or Fast."
        )
    native = spec["align"] == "native"
    if not language and not native:
        raise ValueError(
            f"Could not detect a language {spec['label']} supports. "
            "Choose the language, or use Precise."
        )
    if language:
        job["language"] = language
    if cancelled():
        return None

    job["progress"] = "Loading model..."
    processor, model = _get_cohere_model(spec["id"])
    windows = _windows(audio, spec["window_s"])
    words, segments = [], []
    t0 = time.time()
    for i in range(0, len(windows), spec["batch"]):
        if cancelled():
            return None
        job["progress"] = f"Transcribing audio... {round(100 * i / len(windows))}%"
        group = windows[i:i + spec["batch"]]
        texts, timed = _cohere_generate(
            processor, model, [audio[a:b] for a, b in group], language, mode, native
        )
        for n, (a, b) in enumerate(group):
            offset, end = a / 16000.0, b / 16000.0
            if native:
                for w in _fill_times(timed[n]):
                    w["start"] = min(w["start"] + offset, end)
                    w["end"] = min(max(w["end"] + offset, w["start"]), end)
                    words.append(w)
            elif texts[n].strip():
                segments.append({"start": offset, "end": end, "text": texts[n].strip()})
    seconds = time.time() - t0

    if not native:
        _unload_models()
        if cancelled():
            return None
        job["progress"] = "Aligning timestamps..."
        words = _align(segments, language, audio)
    return words, language, seconds


# Periods that don't end a sentence.
_ABBREVIATIONS = {"mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "jr.", "sr.", "vs.", "e.g.", "i.e."}


def _ends_sentence(word):
    return word.endswith(_SENTENCE_END) and word.lower() not in _ABBREVIATIONS


def _regroup_by_speaker(words, language):
    """Turn speaker-labelled words into one segment per sentence or speaker turn."""
    joiner = "" if language in ("ja", "zh") else " "
    segments, current, speaker = [], [], None

    def flush():
        if current:
            segments.append({
                "start": current[0]["start"], "end": current[-1]["end"],
                "speaker": speaker or "UNKNOWN", "text": joiner.join(current_text),
            })

    current_text = []
    for w in words:
        text = w["word"].strip()
        if not text:
            continue
        word_speaker = w.get("speaker") or speaker
        if current and (word_speaker != speaker
                        or _ends_sentence(current_text[-1])):
            flush()
            current, current_text = [], []
        speaker = word_speaker
        current.append(w)
        current_text.append(text)
    flush()
    return segments


def _transcribe_and_diarize(job, spec, audio, language, mode, hf_token, cancelled):
    """All the GPU work. Returns (words, language, asr_s, diarization_s), or
    None if cancelled."""
    backend = _asr_cohere if spec["backend"] == "cohere" else _asr_whisperx
    asr = backend(job, spec, audio, language, mode, cancelled)
    # Free ASR and alignment VRAM before diarization.
    _unload_models()
    if asr is None or cancelled():
        return None
    words, language, transcription_s = asr
    words = _fill_times(words)

    job["progress"] = "Diarizing speakers..."
    diarize_model = whisperx.diarize.DiarizationPipeline(
        token=hf_token, device=_device
    )
    t0 = time.time()
    diarize_segments = diarize_model(audio)
    diarization_s = time.time() - t0
    if words:
        whisperx.assign_word_speakers(
            diarize_segments,
            {"segments": [{"start": words[0]["start"], "end": words[-1]["end"],
                           "words": words}]},
            fill_nearest=True,
        )
    if cancelled():
        return None
    return words, language, transcription_s, diarization_s


def run_transcription(job, wav_path, filename, model_key: str = DEFAULT_MODEL, language: str | None = None, job_id: str | None = None, mode: str = "verbatim"):
    """Run transcription + diarization and update job dict in-place.

    When job_id is given, transcript files and the final meta.json are written
    to disk before the job is marked done, so downloads and the recent list
    survive a refresh or the GPU-idle restart."""
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        job["status"] = "error"
        job["error"] = "HF_TOKEN not set"
        if job_id is not None:
            storage.finalize_meta(job_id, "error", error="HF_TOKEN not set")
        return

    def cancelled():
        return job.get("cancelled", False)

    try:
        spec = MODELS.get(model_key, MODELS[DEFAULT_MODEL])
        audio = whisperx.load_audio(wav_path)
        audio_duration_s = len(audio) / 16000.0

        for attempt in range(OOM_RETRIES + 1):
            if not _wait_for_gpu(job, spec["vram_gb"], cancelled):
                job["status"] = "cancelled"
                return
            try:
                processed = _transcribe_and_diarize(
                    job, spec, audio, language, mode, hf_token, cancelled
                )
                break
            except Exception as exc:
                if not _is_out_of_memory(exc) or attempt == OOM_RETRIES:
                    raise
            # Outside the except block, so the traceback no longer pins tensors.
            _unload_models()
            job["progress"] = "Ran out of GPU memory; waiting to retry..."
            time.sleep(GPU_POLL_SECONDS)

        if processed is None:
            job["status"] = "cancelled"
            return
        words, language, transcription_s, diarization_s = processed

        job["progress"] = "Generating output files..."
        segments = _regroup_by_speaker(words, language)
        txt = segments_to_text(segments)
        docx = segments_to_docx(segments, filename)
        stats = {
            "audio_duration_s": audio_duration_s,
            "transcription_s": transcription_s,
            "diarization_s": diarization_s,
        }
        # Persist to disk BEFORE marking done, so a download can never race
        # ahead of the files being written.
        if job_id is not None:
            storage.write_outputs(job_id, txt, docx)
            storage.finalize_meta(job_id, "done", language=language, stats=stats)
        job["txt"] = txt
        job["docx"] = docx
        job["stats"] = stats
        job["status"] = "done"
        job["progress"] = "Complete"

    except Exception as exc:
        job["status"] = "error"
        job["error"] = str(exc)
        if job_id is not None:
            try:
                storage.finalize_meta(job_id, "error", error=str(exc))
            except Exception:
                pass
    finally:
        # Unload all models and free VRAM
        _unload_models()
        # Clean up temp WAV
        try:
            os.remove(wav_path)
        except OSError:
            pass


def transcription_proc(job, wav_path, filename, model_key, language, job_id, mode="verbatim"):
    """Subprocess entry point — must live in transcriber.py so that spawn
    imports only this module, not app.py (which would recreate the Manager
    and idle-monitor thread inside the worker process)."""
    run_transcription(job, wav_path, filename, model_key, language=language, job_id=job_id, mode=mode)
