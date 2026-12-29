# DeepSeek Voice Input

Segmented voice input for Kettu powered by DeepSeek's Speech-to-Text API (`https://api.deepseek.com/v1/tools/asr`) with your own dedicated DeepSeek API key.

## Features

- **Insert into the input box by default (never auto-sends)**:
  - Click the **microphone button** in the composer to start recording directly (no side panel opens).
  - The status bar below the composer shows live recording style (blue connecting → red recording with timer, segment counter & progress bar → green ready/inserted).
  - Click the **microphone button** again to stop — all transcribed segments are inserted straight into the input box at your cursor for you to review and send.
- **Segmented DeepSeek ASR transcription**:
  - **Pause auto-split (VAD)**: Automatically cuts and uploads segments to DeepSeek while you keep speaking.
  - **Manual split**: Click **Split segment** below the composer anytime while recording.
  - **Max-duration auto-split**: Splits before DeepSeek's 120-second / 8 MiB per-request limit (configurable 5–110 s, default 30 s).
- **Persistent live transcript side panel (toggleable)**: Automatically opens beside the conversation while recording (configurable via **Auto-open live transcript side panel**) to show the live waveform, full multi-line recognized text without truncation or hovering, and per-segment status.
- **Optional DeepSeek prompt optimization**: Toggle **Optimize prompt with DeepSeek** in plugin settings to automatically clean filler words, fix broken segmented punctuation, and polish your prompt via `deepseek-chat` using the exact same DeepSeek API key (falls back to raw text on error).
- **Optional auto-send modes**: Switch output mode in plugin settings if you prefer sending each segment or the merged transcript straight to the session.
- **Dedicated API key**: Stored securely in the system keychain as a separate `secret` setting.

## Setup

1. Install this plugin in Kettu and enter your dedicated **DeepSeek API Key** on its **Settings** page.
2. Ensure a local audio recorder (`ffmpeg`, `sox`/`rec`, or `arecord`) is installed — **if missing, the plugin offers a one-click "Ask agent to install recorder" button** (and opens a prefilled new Kettu session automatically when you try to record) so your Kettu agent can install it for you with one Enter key:
   - **macOS**: `brew install ffmpeg` *(or `brew install sox`)* — uses built-in `python3` and requests Microphone access for **Kettu** automatically.
   - **Linux**: `arecord`, `sox`, or `ffmpeg` (with `python3`).
   - **Windows**: `ffmpeg` or `sox` (uses built-in PowerShell).

## Data Sent & Permissions

- **What is sent**: Only while you actively record, 16 kHz 16-bit mono PCM WAV audio segments are uploaded over HTTPS (`multipart/form-data`) exclusively to `https://api.deepseek.com/v1/tools/asr`. No audio is saved to disk.
- **`network:api.deepseek.com`**: Uploads recorded WAV segments to DeepSeek's ASR endpoint.
- **`process.run`**: Runs `ffmpeg`, `sox`/`rec`, or `arecord` directly to stream microphone PCM audio.
- **`sessions.summary`**: Identifies the active session.
- **`sessions.control`**: Used only when you switch output mode to auto-send directly to the session (`sessions.send`).

## Known Limitations & Roadmap

- **No mid-recording streaming insert into the composer**: Kettu Plugin API v1 only writes to the active composer when a `composer.action` click returns `{ insert }` / `{ replace }` (there is no background `composer.append` API yet). As a workaround, live recognized segments appear in the persistent **Live Voice Transcript** side panel and status bar, then insert into the input box when you click the mic button to stop.
- **Requires local audio CLI (`ffmpeg` / `sox` / `arecord`)**: Because Kettu's plugin sandbox has no built-in microphone capture API yet, recording uses `process.run`. Native microphone API support in Kettu would allow zero-dependency setup and removing the high-risk `process.run` permission.
- **Desktop host microphone only**: On mobile clients connected to a desktop host, the plugin script runs on the computer and captures the computer's microphone rather than the phone's microphone.
- **Simple RMS pause detection (VAD)**: Pause splitting uses a configurable RMS energy threshold, which can occasionally split mid-sentence in noisy environments. Enabling **Optimize prompt with DeepSeek** cleans up filler words and segmented punctuation; adaptive noise-floor VAD is a great next improvement.
- **Non-streaming ASR endpoint**: DeepSeek's `/v1/tools/asr` endpoint accepts complete audio segments (max 120 s / 8 MiB) rather than a live WebSocket stream.

## License

MIT
