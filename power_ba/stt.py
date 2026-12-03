from __future__ import annotations

import atexit
import io
import json
import shutil
import socket
import subprocess
import tempfile
import time
import uuid
import wave
from array import array
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener


# shortcut: fixed int16 RMS level (about -44 dBFS) for "someone is speaking"; make it adaptive if quiet voices get dropped.
SPEECH_RMS = 200
END_OF_SPEECH_SECONDS = 0.6
PRE_ROLL_SECONDS = 0.3


SERVER_START_TIMEOUT_SECONDS = 30
# Direct connection: an HTTP(S)_PROXY from the environment must not intercept localhost requests.
_LOCAL_HTTP = build_opener(ProxyHandler({}))


def _wav_bytes(pcm16: bytes, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm16)
    return buffer.getvalue()


def _free_local_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _rms(pcm16: bytes) -> float:
    samples = array("h", pcm16[: len(pcm16) // 2 * 2])
    if not samples:
        return 0.0
    return (sum(sample * sample for sample in samples) / len(samples)) ** 0.5


class SttEngineError(RuntimeError):
    pass


@dataclass
class TranscriptEvent:
    timestamp: float
    source: str
    text: str
    is_final: bool = True
    speaker: str | None = None


class BaseSttEngine:
    def accept_audio(self, source: str, audio_chunk: bytes, timestamp: float) -> list[TranscriptEvent]:
        return []

    def flush(self) -> list[TranscriptEvent]:
        return []

    def close(self) -> None:
        pass


class VoskSttEngine(BaseSttEngine):
    def __init__(self, model_path: str, sample_rate: int = 16000, emit_partials: bool = False) -> None:
        if not model_path:
            raise SttEngineError(
                "VOSK backend selected but `vosk_model_path` is empty. "
                "Set model path in settings first."
            )

        try:
            import vosk
        except ImportError as exc:
            raise SttEngineError("`vosk` package not installed.") from exc

        self._vosk = vosk
        self._model = vosk.Model(model_path)
        self._sample_rate = sample_rate
        self._emit_partials = emit_partials
        self._recognizers: dict[str, object] = {}

    def accept_audio(self, source: str, audio_chunk: bytes, timestamp: float) -> list[TranscriptEvent]:
        recognizer = self._get_recognizer(source)
        if recognizer.AcceptWaveform(audio_chunk):
            payload = json.loads(recognizer.Result())
            text = payload.get("text", "").strip()
            if text:
                return [TranscriptEvent(timestamp=timestamp, source=source, text=text, is_final=True)]
            return []

        if not self._emit_partials:
            return []

        payload = json.loads(recognizer.PartialResult())
        text = payload.get("partial", "").strip()
        if not text:
            return []
        return [TranscriptEvent(timestamp=timestamp, source=source, text=text, is_final=False)]

    def flush(self) -> list[TranscriptEvent]:
        events: list[TranscriptEvent] = []
        for source, recognizer in self._recognizers.items():
            payload = json.loads(recognizer.FinalResult())
            text = payload.get("text", "").strip()
            if text:
                events.append(TranscriptEvent(timestamp=0.0, source=source, text=text, is_final=True))
        return events

    def _get_recognizer(self, source: str):
        recognizer = self._recognizers.get(source)
        if recognizer is None:
            recognizer = self._vosk.KaldiRecognizer(self._model, self._sample_rate)
            self._recognizers[source] = recognizer
        return recognizer


class WhisperCppSttEngine(BaseSttEngine):
    def __init__(
        self,
        model_path: str,
        binary_path: str = "whisper-cli",
        sample_rate: int = 16000,
        chunk_seconds: int = 5,
        language: str = "pl",
        threads: int = 0,
    ) -> None:
        resolved_model = model_path.strip()
        if not resolved_model:
            raise SttEngineError(
                "`whisper_cpp` backend selected but `whisper_cpp_model_path` is empty."
            )

        if not Path(resolved_model).exists():
            raise SttEngineError(
                "whisper.cpp model path does not exist. Set a valid GGUF model path in settings."
            )

        self._model_path = resolved_model
        self._binary_path = binary_path.strip() or "whisper-cli"
        self._sample_rate = sample_rate
        self._chunk_seconds = max(2, chunk_seconds)
        self._chunk_bytes = self._sample_rate * 2 * self._chunk_seconds
        self._language = language.strip() or "pl"
        self._threads = max(0, threads)

        bytes_per_second = self._sample_rate * 2
        self._end_of_speech_bytes = int(bytes_per_second * END_OF_SPEECH_SECONDS)
        self._pre_roll_bytes = int(bytes_per_second * PRE_ROLL_SECONDS)

        self._source_buffers: dict[str, deque[tuple[float, bytes]]] = {}
        self._source_total_bytes: dict[str, int] = {}
        self._heard_speech: set[str] = set()
        self._silent_bytes: dict[str, int] = {}

        self._server: subprocess.Popen[bytes] | None = None
        self._server_url = ""
        self._start_server()

    def _start_server(self) -> None:
        """Keeps the model loaded in whisper-server (~0.1 s per chunk instead of ~0.5 s); whisper-cli stays the fallback."""
        cli = Path(self._binary_path)
        sibling = cli.with_name("whisper-server") if cli.parent != Path(".") else None
        server_binary = str(sibling) if sibling and sibling.exists() else shutil.which("whisper-server")
        if server_binary is None:
            return

        port = _free_local_port()
        command = [server_binary, "-m", self._model_path, "-l", self._language, "--host", "127.0.0.1", "--port", str(port)]
        if self._threads > 0:
            command.extend(["-t", str(self._threads)])
        try:
            self._server = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            return
        atexit.register(self.close)

        url = f"http://127.0.0.1:{port}"
        deadline = time.time() + SERVER_START_TIMEOUT_SECONDS
        while time.time() < deadline and self._server.poll() is None:
            try:
                with _LOCAL_HTTP.open(url + "/health", timeout=1):
                    pass
            except OSError:
                time.sleep(0.2)
                continue
            self._server_url = url
            # The first request compiles GPU kernels (~5 s): pay it now, not on the first real question.
            self._transcribe_with_server(bytes(self._sample_rate * 2))
            return
        self.close()

    def close(self) -> None:
        server, self._server, self._server_url = self._server, None, ""
        if server is None or server.poll() is not None:
            return
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()

    def _transcribe_with_server(self, pcm_data: bytes) -> str:
        boundary = uuid.uuid4().hex
        body = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="chunk.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode() + _wav_bytes(pcm_data, self._sample_rate) + (
            f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="response_format"\r\n\r\ntext\r\n'
            f"--{boundary}--\r\n"
        ).encode()
        request = Request(
            self._server_url + "/inference",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        with _LOCAL_HTTP.open(request, timeout=30) as response:
            return response.read().decode("utf-8", errors="ignore")

    def accept_audio(self, source: str, audio_chunk: bytes, timestamp: float) -> list[TranscriptEvent]:
        """Transcribes as soon as the speaker pauses (chunk_seconds is only the upper limit) and skips silence."""
        queue = self._source_buffers.setdefault(source, deque())
        queue.append((timestamp, audio_chunk))
        self._source_total_bytes[source] = self._source_total_bytes.get(source, 0) + len(audio_chunk)

        if _rms(audio_chunk) >= SPEECH_RMS:
            self._heard_speech.add(source)
            self._silent_bytes[source] = 0
        else:
            self._silent_bytes[source] = self._silent_bytes.get(source, 0) + len(audio_chunk)

        total = self._source_total_bytes[source]
        if source not in self._heard_speech:
            # Keep a short pre-roll so the first syllable is not cut off.
            while len(queue) > 1 and total - len(queue[0][1]) >= self._pre_roll_bytes:
                total -= len(queue.popleft()[1])
            self._source_total_bytes[source] = total
            return []

        if self._silent_bytes[source] < self._end_of_speech_bytes and total < self._chunk_bytes:
            return []

        chunk_data, chunk_ts = self._pop_bytes(source, total)
        self._heard_speech.discard(source)
        self._silent_bytes[source] = 0
        text = self._transcribe_chunk(chunk_data)
        if not text:
            return []
        return [TranscriptEvent(timestamp=chunk_ts, source=source, text=text, is_final=True)]

    def flush(self) -> list[TranscriptEvent]:
        events: list[TranscriptEvent] = []
        for source in list(self._source_buffers.keys()):
            remaining = self._source_total_bytes.get(source, 0)
            if remaining <= 0 or source not in self._heard_speech:
                continue
            chunk_data, chunk_ts = self._pop_bytes(source, remaining)
            text = self._transcribe_chunk(chunk_data)
            if text:
                events.append(
                    TranscriptEvent(
                        timestamp=chunk_ts,
                        source=source,
                        text=text,
                        is_final=True,
                    )
                )
        return events

    def _pop_bytes(self, source: str, target_bytes: int) -> tuple[bytes, float]:
        queue = self._source_buffers.setdefault(source, deque())
        if target_bytes <= 0 or not queue:
            return b"", 0.0

        out = bytearray()
        chunk_ts = queue[0][0]

        while queue and len(out) < target_bytes:
            ts, piece = queue[0]
            need = target_bytes - len(out)

            if len(piece) <= need:
                out.extend(piece)
                queue.popleft()
                chunk_ts = ts
            else:
                out.extend(piece[:need])
                queue[0] = (ts, piece[need:])
                chunk_ts = ts

        consumed = len(out)
        self._source_total_bytes[source] = max(0, self._source_total_bytes.get(source, 0) - consumed)
        return bytes(out), chunk_ts

    def _transcribe_chunk(self, pcm_data: bytes) -> str:
        if not pcm_data:
            return ""

        if self._server_url:
            try:
                return self._normalize_transcript(self._transcribe_with_server(pcm_data))
            except OSError:
                self.close()

        with tempfile.TemporaryDirectory(prefix="power-ba-whisper-") as temp_dir:
            temp_path = Path(temp_dir)
            wav_path = temp_path / "chunk.wav"
            out_base = temp_path / "transcript"
            wav_path.write_bytes(_wav_bytes(pcm_data, self._sample_rate))

            command = [
                self._binary_path,
                "-m",
                self._model_path,
                "-f",
                str(wav_path),
                "-of",
                str(out_base),
                "-otxt",
                "-np",
            ]

            if self._language:
                command.extend(["-l", self._language])
            if self._threads > 0:
                command.extend(["-t", str(self._threads)])

            try:
                result = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    check=True,
                )
            except FileNotFoundError as exc:
                raise SttEngineError(
                    f"whisper.cpp binary `{self._binary_path}` was not found in PATH."
                ) from exc
            except subprocess.CalledProcessError as exc:
                stderr = (exc.stderr or "").strip()
                message = stderr or "whisper.cpp command failed"
                raise SttEngineError(message) from exc

            txt_path = out_base.with_suffix(".txt")
            if txt_path.exists():
                raw = txt_path.read_text(encoding="utf-8", errors="ignore")
            else:
                raw = result.stdout

        return self._normalize_transcript(raw)

    @staticmethod
    def _normalize_transcript(raw: str) -> str:
        lines: list[str] = []
        for line in raw.splitlines():
            cleaned = line.strip()
            if not cleaned:
                continue

            if cleaned.startswith("[") and "]" in cleaned:
                cleaned = cleaned.split("]", 1)[1].strip()

            if cleaned:
                lines.append(cleaned)

        return " ".join(lines).strip()


def build_stt_engine(
    backend: str,
    vosk_model_path: str,
    sample_rate: int = 16000,
    whisper_cpp_model_path: str = "",
    whisper_cpp_binary: str = "whisper-cli",
    whisper_cpp_chunk_seconds: int = 5,
    whisper_cpp_language: str = "pl",
) -> BaseSttEngine:
    if backend == "vosk":
        return VoskSttEngine(model_path=vosk_model_path, sample_rate=sample_rate)
    if backend == "whisper_cpp":
        return WhisperCppSttEngine(
            model_path=whisper_cpp_model_path,
            binary_path=whisper_cpp_binary,
            sample_rate=sample_rate,
            chunk_seconds=whisper_cpp_chunk_seconds,
            language=whisper_cpp_language,
        )
    raise SttEngineError(f"Unsupported STT backend: {backend}")
