from array import array

from power_ba.config import AppConfig
from power_ba.runtime import NO_QUESTION_MARKER, RemoteTurn, _stream_ai_block, run_session
from power_ba.stt import WhisperCppSttEngine


class _ChunkRecorder(WhisperCppSttEngine):
    def __init__(self) -> None:
        super().__init__(model_path=__file__, chunk_seconds=5)
        self.chunk_seconds: list[float] = []

    def _start_server(self) -> None:
        pass

    def _transcribe_chunk(self, pcm_data: bytes) -> str:
        self.chunk_seconds.append(round(len(pcm_data) / 32000, 1))
        return "text"


def check_whisper_cuts_at_pause() -> None:
    engine = _ChunkRecorder()
    silence = bytes(3200)
    speech = array("h", [3000, -3000] * 800).tobytes()
    for chunk in [silence] * 50 + [speech] * 15 + [silence] * 6 + [speech] * 60:
        engine.accept_audio("remote", chunk, 0.0)
    # 0.3 s pre-roll + 1.5 s speech + 0.6 s pause, then continuous speech capped at 5 s; silence alone is skipped.
    assert engine.chunk_seconds == [2.4, 5.0], engine.chunk_seconds


class _FakeStreamingLlm:
    def __init__(self, deltas: list[str]) -> None:
        self.deltas = deltas

    def generate_questions(self, prompt_payload, ai_language="pl", style_instruction="", on_text=None) -> str:
        for delta in self.deltas:
            on_text(delta)
        return "".join(self.deltas)


def check_streamed_sentences() -> None:
    shown: list[str] = []
    deltas = ["Use select_", "related. It joins", " once. Step 1. done"]
    _stream_ai_block(_FakeStreamingLlm(deltas), "p", "en", "", "AI X", shown.append)
    assert shown == ["\n[AI X]\nUse select_related.", "It joins once.", "Step 1. done"], shown

    shown.clear()
    _stream_ai_block(_FakeStreamingLlm(["NO_QUES", "TION."]), "p", "en", "", "AI X", shown.append)
    assert shown == [], f"{NO_QUESTION_MARKER} must stay hidden: {shown}"


def check_remote_turn() -> None:
    turn = RemoteTurn(pause_seconds=1.0)
    turn.add("can you explain", 10.0)
    turn.add("what N+1 is", 10.5)
    assert turn.pop_finished(11.0) is None
    assert turn.pop_finished(11.6) == "can you explain what N+1 is"
    turn.add("What is Celery?", 20.0)
    assert turn.pop_finished(20.0) == "What is Celery?"


def main() -> None:
    check_remote_turn()
    check_whisper_cuts_at_pause()
    check_streamed_sentences()
    cfg = AppConfig(
        provider="openai",
        model="gpt-5.4-nano",
        openai_api_key="",
        anthropic_api_key="",
        mic_listening_enabled=True,
        question_interval_seconds=5,
        context_window_seconds=60,
        main_prompt="Jestes business analitykiem. Przygotuj trafne pytania.",
        stt_backend="vosk",
        vosk_model_path="",
        mic_source="",
        monitor_source="",
    )

    run_session(
        config=cfg,
        question_interval_override=5,
        output_dir=None,
        dry_run=True,
        max_runtime=12,
        interactive_controls=False,
    )


if __name__ == "__main__":
    main()
