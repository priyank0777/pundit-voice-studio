# Pundit Voice Studio — Hugging Face API Guide

This guide explains how contributors and bots (e.g., Telegram/Discord bots) can call the live **Pundit Voice Studio** Hugging Face Space to generate debate audio.

- **Live Space**: https://proudsoda-pundit-voice-studio.hf.space
- **Space Repo**: https://huggingface.co/spaces/ProudSoda/pundit-voice-studio
- **Available Speakers**: `Kate`, `Thierry`, `Roy`, `Zlatan`

---

## Step 1: Set Up Your Hugging Face Token

ZeroGPU enforces strict anonymous IP quotas. Passing a Hugging Face token gives you your account's ZeroGPU quota.

1. Create a **Read** access token at: https://huggingface.co/settings/tokens
2. Export it in your environment (or add it to your bot's `.env` / secrets):
   - **PowerShell**:
     ```powershell
     $env:HF_TOKEN = "<YOUR_HF_TOKEN>"
     ```
   - **Bash / Linux / macOS**:
     ```bash
     export HF_TOKEN="<YOUR_HF_TOKEN>"
     ```

> **Security Note:** Never commit a real `hf_...` token into GitHub or public docs—GitHub/Hugging Face secret scanners will automatically revoke leaked tokens. Share tokens privately (e.g., via `.env` or secret manager).

---

## Step 2: Endpoints Overview

| Endpoint | Purpose | Inputs | Outputs |
| --- | --- | --- | --- |
| `/synthesize_script` | **Recommended for bots.** Synthesizes a pre-written JSON script directly (skips Gemini). | `script_json` (`str`) | `(mp3_filepath, markdown_preview)` |
| `/run_debate` | Generates a script with Gemini from a topic, then synthesizes MP3. | `topic` (`str`), `num_turns` (`4–22`), `model` (`"gemini-2.5-flash"` \| `"gemini-3.5-flash-lite"`) | `(mp3_filepath, markdown_preview)` |
| `/run_quick_line` | Synthesizes a single line for quick voice testing (skips Gemini). | `text` (`str`), `speaker` (`"Thierry"` \| `"Roy"` \| `"Kate"` \| `"Zlatan"`) | `wav_filepath` |

---

## Step 3: Script JSON Format (`/synthesize_script`)

Send a JSON string containing a list of turn objects (or `{"turns": [...]}`):

```json
[
  {
    "speaker": "Kate",
    "text": "Welcome back to the studio. Tonight we are talking about Manchester United.",
    "pause_after_ms": 400,
    "interrupt": false
  },
  {
    "speaker": "Roy",
    "text": "It is just sad to watch now, Kate. Zero pride in that dressing room.",
    "pause_after_ms": 380,
    "interrupt": false
  },
  {
    "speaker": "Thierry",
    "text": "Wait, wait... Roy, look at their spacing without the ball.",
    "pause_after_ms": 350,
    "interrupt": true
  }
]
```

- `speaker` *(required)*: Must match one of `Kate`, `Thierry`, `Roy`, `Zlatan`.
- `text` *(required)*: 1–2 spoken sentences. Avoid em-dashes (`—`) and spell out years (e.g., `"twenty twenty-six"`).
- `pause_after_ms` *(optional, default `350`)*: Silence after turn in milliseconds (`250–600`).
- `interrupt` *(optional, default `false`)*: Overlaps the start of this turn (`~350ms`) over the previous speaker.

---

## Step 4: Calling from Python (`gradio_client`) — Recommended for Bots

Install the client:
```bash
pip install gradio_client
```

### Synthesize a Pre-Written Script (`/synthesize_script`)
```python
import json
import os
from gradio_client import Client

turns = [
    {"speaker": "Kate", "text": "Welcome back to the studio.", "pause_after_ms": 400, "interrupt": False},
    {"speaker": "Zlatan", "text": "Lions do not compare themselves to humans.", "pause_after_ms": 420, "interrupt": False},
]

client = Client(
    "https://proudsoda-pundit-voice-studio.hf.space",
    token=os.getenv("HF_TOKEN"),
)

mp3_path, transcript_preview = client.predict(
    script_json=json.dumps(turns),
    api_name="/synthesize_script",
)

print("Downloaded MP3:", mp3_path)
```

*(For a Telegram bot, run `client.predict(...)` in an async background task/thread so the webhook doesn't time out, then send `mp3_path` using `bot.send_audio(...)`.)*

---

## Step 5: Calling via `curl` (HTTP REST / SSE)

Gradio uses a 2-step queue: `POST` to submit and get an `event_id`, then `GET` to stream the result.

### Windows PowerShell (`curl.exe`)
```powershell
$tok = $env:HF_TOKEN
$scriptStr = Get-Content -Raw -Encoding UTF8 "output\kate_henry_keane_zlatan_manutd_roast_script.json"
$payload = @{ data = @($scriptStr) } | ConvertTo-Json -Compress

# 1. Submit job
$resp = $payload | curl.exe -s -X POST "https://proudsoda-pundit-voice-studio.hf.space/gradio_api/call/synthesize_script" `
  -H "Content-Type: application/json" `
  -H "Authorization: Bearer $tok" `
  --data-binary "@-" | ConvertFrom-Json

# 2. Stream result (returns JSON with MP3 download URL)
curl.exe -N "https://proudsoda-pundit-voice-studio.hf.space/gradio_api/call/synthesize_script/$($resp.event_id)" `
  -H "Authorization: Bearer $tok"
```

### Bash (Linux / macOS / Git Bash)
```bash
# 1. Submit job (inline 1-turn example)
PAYLOAD='{"data": ["[{\"speaker\": \"Kate\", \"text\": \"Welcome back to the studio.\", \"pause_after_ms\": 400, \"interrupt\": false}]"]}'
EVENT_ID=$(curl -s -X POST "https://proudsoda-pundit-voice-studio.hf.space/gradio_api/call/synthesize_script" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $HF_TOKEN" \
  -d "$PAYLOAD" | awk -F'"' '{print $4}')

# 2. Stream result
curl -N "https://proudsoda-pundit-voice-studio.hf.space/gradio_api/call/synthesize_script/$EVENT_ID" \
  -H "Authorization: Bearer $HF_TOKEN"
```

### Download the Returned MP3
Step 2 outputs an `event: complete` line containing `"url": "https://proudsoda-pundit-voice-studio.hf.space/gradio_api/file=..."`. Download it with:
```bash
curl -L -H "Authorization: Bearer $HF_TOKEN" "<RETURNED_MP3_URL>" -o debate.mp3
```

---

## Troubleshooting
- **`Invalid JSON: Expecting property name enclosed in double quotes`**: In PowerShell, always use `Get-Content -Raw` (not `Get-Content` without `-Raw`) and pipe `$payload | curl.exe ... --data-binary "@-"` instead of `-d '...'`.
- **`event: error` with `{"error": null}`**: Usually ZeroGPU anonymous quota exhaustion (make sure `Authorization: Bearer $HF_TOKEN` is set) or a transient Gemini `503` on `/run_debate`.
- **Unknown speaker error**: Check that every `speaker` value exactly matches `Kate`, `Thierry`, `Roy`, or `Zlatan`.
