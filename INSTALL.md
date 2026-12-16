# Installation Guide

## Prerequisites

- [`uv`](https://docs.astral.sh/uv/) installed (e.g. `pipx install uv`) — it manages its own Python 3.12 install, independent of the system Python
- `ffmpeg` installed and on PATH
- CUDA-capable GPU recommended (falls back to CPU)
- nginx installed
- A Hugging Face token with access to the pyannote diarization models

---

## 1. Clone the repo

```bash
sudo mkdir -p /home/transcription
git clone <repo-url> /home/transcription/app
```

## 2. Create the environment file

The `.env` lives **outside** the app directory so it is never overwritten by a `git pull`:

```bash
cat > /home/transcription/.env << 'EOF'
HF_TOKEN=hf_your_token_here
APP_BASE_PATH=/audio/
EOF
chmod 600 /home/transcription/.env
```

## 3. Set up the Python virtual environment

`uv` reads `pyproject.toml` / `.python-version` and downloads a matching
Python 3.12 itself, so this works even if the system Python has moved on to
a newer version:

```bash
cd /home/transcription/app
uv sync
```

This creates `.venv` and `uv.lock`. The systemd service below still points
straight at `.venv/bin/python`, so no further wiring is needed.

Optionally pre-download the Cohere models (about 5.3 GB, as the service user),
so the first job does not wait for them:

```bash
for m in cohere-transcribe-2.0 cohere-transcribe-2.0-nano; do
  uv run hf download CohereLabs/$m --include '*.json' '*.jinja' '*.safetensors' --exclude 'fp8*' 'tests/*'
done
```

GPU memory per job, including alignment and diarization: up to about 6.5 GB (see README).

## 4. Test the Flask app directly

```bash
cd /home/transcription/app
APP_BASE_PATH=/audio/ uv run app.py
# Should start on http://0.0.0.0:5000
```

Press Ctrl-C when satisfied.

## 5. Configure nginx

This app uses a **location snippet** that is included inside the default nginx
server block. This requires a one-time modification to the default server, plus
installing the snippet file.

### 5a. Prepare the snippet directory

```bash
sudo mkdir -p /etc/nginx/location-snippets
```

### 5b. One-time patch of the default nginx server

Add the following line inside the `server { ... }` block in
`/etc/nginx/sites-available/default`, right after the `server_name _;` line:

```nginx
include /etc/nginx/location-snippets/*.location;
```

### 5c. Install and enable the location snippet

```bash
sudo cp audio-transcription.location \
        /etc/nginx/sites-available/audio-transcription.location
sudo ln -s /etc/nginx/sites-available/audio-transcription.location \
           /etc/nginx/location-snippets/audio-transcription.location
sudo nginx -t
sudo systemctl reload nginx
```

To **disable** the audio site without removing anything:

```bash
sudo rm /etc/nginx/location-snippets/audio-transcription.location
sudo systemctl reload nginx
```

To **re-enable**:

```bash
sudo ln -s /etc/nginx/sites-available/audio-transcription.location \
           /etc/nginx/location-snippets/audio-transcription.location
sudo systemctl reload nginx
```

## 6. Install and start the systemd service

```bash
sudo cp audio-transcription.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable audio-transcription
sudo systemctl start audio-transcription
```

---

## Verification

```bash
# Service running
sudo systemctl status audio-transcription

# Port listening
ss -tlnp | grep 5000

# Nginx config valid
sudo nginx -t

# Direct Flask check
curl -s http://127.0.0.1:5000/        # returns HTML

# Through nginx
curl -s http://cv-ai/audio/            # returns HTML

# Upload test (model: precise, fast, cohere2 or cohere2-nano;
# optional transcript_mode: verbatim or clean, used by the Cohere models)
curl -s -X POST http://cv-ai/audio/upload \
     -F "audio=@test.mp3" \
     -F "model=precise"
# returns: {"job_id": "..."}

# Poll status (returns language once detected)
curl -s http://cv-ai/audio/status/<job_id>

# Waiting, running and failed jobs
curl -s http://cv-ai/audio/active

# Cancel a running job (409 if it has already finished)
curl -s -X POST http://cv-ai/audio/cancel/<job_id>

# Download results (after status == "done")
curl -o result.txt  http://cv-ai/audio/download/<job_id>/txt
curl -o result.docx http://cv-ai/audio/download/<job_id>/docx

# Logs
sudo journalctl -u audio-transcription -f
```

---

## Updating

Upgrading from 1.x to 2.0.0 changes Python dependencies (transformers 5), so
`uv sync` is required before restarting.

```bash
cd /home/transcription/app
git pull
uv sync
sudo systemctl restart audio-transcription
```
