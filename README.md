# Power BA

Power BA is a Linux-first command line meeting assistant for developers and business analysts.

It can:
- capture system audio (`monitor`) and optionally microphone (`mic`)
- transcribe with local STT (`vosk` or `whisper.cpp`)
- generate follow-up questions every N seconds with OpenAI or Anthropic
- pause/resume in runtime
- ignore all remote audio for a period, or ignore selected speaker labels
- run in modern TUI (`textual`) or legacy menu mode

Audio source handling:
- automatically detects available monitor and microphone sources
- auto-selects a default source when one is available
- shows an interactive numbered list when multiple sources are available

## Flow

Default UI (`python3 -m power_ba.cli`) starts TUI.

Main options:
1. Start transcription + AI questions
2. Settings
3. Exit

Settings include:
- OpenAI API key / Anthropic API key
- provider/model switch
- AI response language (`pl` / `en`)
- STT backend switch (`vosk` / `whisper_cpp`)
- whisper.cpp model path and binary path
- mic listening on/off
- auto interval on/off (can disable periodic generation completely)
- auto answer on/off: answer the other side's questions as soon as they finish asking (also `start --auto-answer`)
- question interval (default 30s, used when auto interval is on)
- default AI context window (`20m`, `2h`, `1200`, or `all`)
- main prompt (role prompt)
- context file: a long `.md`/`.txt` (e.g. interview prep notes) added to every AI request; also `start --context-file path`
- mic and monitor source
- mic and monitor source picker from detected list (in TUI Settings)
- default output directory
- save audio files on/off
- save transcript and AI logs on/off
- diarization on/off + pyannote token/model

Runtime controls during session:
- `h` show commands help with descriptions
- `p` pause/resume
- `m` mic listening on/off
- `i 30` ignore all remote audio for 30 seconds
- `x SPEAKER_00` ignore/unignore specific speaker label
- `k` list known and ignored speakers
- `g` force immediate AI question generation (without waiting for interval)
- `a <text>` send a custom AI request (refine or ask a new follow-up)
- `aa` toggle auto-answer: when the other side finishes a question, AI answers it right away
- `lang <pl|en>` change AI response language in current session
- `style <text>` set persistent AI style for whole session
- `style clear` clear persistent AI style
- `ctx <20m|2h|1200|all>` change how much conversation context AI uses
- `s` save context snapshot (when output directory is configured)
- `q` stop session

In TUI session view, commands with descriptions are always visible above the log,
and there is a command input bar at the bottom.

Controls help is printed at session start and reminded periodically during the session.

## Requirements (Linux)

- Python 3.10+
- `pactl` and `parec` (PulseAudio/PipeWire compatibility)
- local model for selected STT backend

Optional for diarization:
- `pyannote.audio` dependencies + Hugging Face token

Quick environment checks:
```bash
pactl list short sources
which parec
which whisper-cli
```

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you do not activate `.venv`, run commands with explicit interpreter:
```bash
.venv/bin/python -m power_ba.cli
```

## Global Install (Linux)

Use installer script (recommended):
```bash
./install.sh
source ~/.bashrc
```

Then run from anywhere:
```bash
power-bi
```

Alternative with pipx:
```bash
pipx install .
power-bi
```

To remove user installation:
```bash
./uninstall.sh
```

Install whisper.cpp + model on Arch (recommended helper):
```bash
./install-whisper-arch.sh
```

This script first tries AUR install (`whisper.cpp` + model). If AUR fails
(for example mirror errors like `openblas ... 404`), it automatically falls
back to building `whisper.cpp` from source and downloads the model.

Useful variants:
```bash
./install-whisper-arch.sh --source-only
./install-whisper-arch.sh --model small
```

Optional diarization dependencies:
```bash
pip install -r requirements-diarization.txt
```

## Run

Default (TUI):
```bash
python3 -m power_ba.cli
```

Global command (after installer):
```bash
power-bi
```

If you get `ModuleNotFoundError` (for example missing `typer`), use:
```bash
source .venv/bin/activate
python3 -m power_ba.cli
```
or:
```bash
.venv/bin/python -m power_ba.cli
```

Explicit TUI:
```bash
python3 -m power_ba.cli tui
```

Legacy menu:
```bash
python3 -m power_ba.cli menu
```

Direct start with 30s question interval:
```bash
python3 -m power_ba.cli start --question-interval 30
```

Disable periodic generation and use only manual `g` trigger:
```bash
python3 -m power_ba.cli start --no-auto-interval
```

Start with English AI and save only transcript logs:
```bash
python3 -m power_ba.cli start \
	--ai-language en \
	--output ~/meeting-logs \
	--no-save-audio \
	--save-transcript
```

Dry-run (no real audio capture):
```bash
python3 -m power_ba.cli start --dry-run --question-interval 5 --max-runtime 15 --no-controls
```

List available audio sources:
```bash
python3 -m power_ba.cli list-sources
```

When you start session and monitor/mic is not configured:
- app auto-detects sources
- if many are available, it asks you to choose from a numbered list

Start with whisper.cpp backend:
```bash
python3 -m power_ba.cli start \
	--stt-backend whisper_cpp \
	--whisper-model-path /path/to/ggml-model.bin \
	--whisper-binary whisper-cli
```

If installed with `install-whisper-arch.sh`, model is usually here:
```bash
~/.local/share/power-ba/whisper.cpp/models/ggml-small.bin
```

## Notes

- Audio files are written only when `--output <dir>` is set.
- Without API keys, session still runs and AI output is disabled gracefully.
- Diarization falls back to noop mode when pyannote/token is unavailable.
- If `stt_backend=vosk` but `vosk_model_path` is empty, app automatically falls back to `whisper_cpp` when `whisper_cpp_model_path` is configured.
- With `whisper_cpp`, the app starts `whisper-server` (next to `whisper-cli` or on PATH) for the session, so the model stays loaded (~0.1 s per chunk instead of ~0.5 s). Without it, `whisper-cli` is used per chunk.
- whisper.cpp audio is cut at the first pause (0.6 s of silence); `whisper_cpp_chunk_seconds` is only the maximum chunk length during continuous speech, and silence is not transcribed.

## Smoke Test

```bash
python3 smoke_test.py
```

This runs a short simulated session to validate runtime flow.

## Legal / Privacy

Use recording/transcription only with participant consent and in compliance with local law.
