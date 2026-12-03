from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

TextCallback = Callable[[str], None]


class LlmClient:
    def generate_questions(
        self,
        prompt_payload: str,
        ai_language: str = "pl",
        style_instruction: str = "",
        on_text: TextCallback | None = None,
    ) -> str:
        raise NotImplementedError


@dataclass
class DisabledLlmClient(LlmClient):
    reason: str

    def generate_questions(
        self,
        prompt_payload: str,
        ai_language: str = "pl",
        style_instruction: str = "",
        on_text: TextCallback | None = None,
    ) -> str:
        return f"[AI disabled] {self.reason}"


def _normalize_ai_language(value: str) -> str:
    normalized = value.strip().lower()
    if normalized in {"en", "english", "angielski"}:
        return "en"
    return "pl"


def _build_system_instruction(ai_language: str, style_instruction: str) -> str:
    language = _normalize_ai_language(ai_language)
    style = style_instruction.strip()

    if language == "en":
        base = (
            "Prepare concrete follow-up questions or direct practical answers "
            "based on the provided context. Try to do it in the shortest and most understandable way. Respond in English."
        )
        if style:
            return f"{base}\nSession style instruction: {style}"
        return base

    base = (
        "Przygotuj konkretne pytania doprecyzowujace lub bezposrednie praktyczne "
        "odpowiedzi na podstawie podanego kontekstu. Postaraj się to zrobić w jak najkrótszy i najbardziej zrozumiały sposób. Odpowiedz po polsku."
    )
    if style:
        return f"{base}\nInstrukcja stylu sesji: {style}"
    return base


class OpenAiClient(LlmClient):
    def __init__(self, api_key: str, model: str) -> None:
        if not api_key.strip():
            raise ValueError("OpenAI API key is empty.")

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ValueError("`openai` package is not installed.") from exc

        self._client = OpenAI(api_key=api_key)
        self._model = model

    def generate_questions(
        self,
        prompt_payload: str,
        ai_language: str = "pl",
        style_instruction: str = "",
        on_text: TextCallback | None = None,
    ) -> str:
        parts: list[str] = []
        try:
            stream = self._client.responses.create(
                model=self._model,
                input=[
                    {
                        "role": "system",
                        "content": _build_system_instruction(ai_language, style_instruction),
                    },
                    {"role": "user", "content": prompt_payload},
                ],
                stream=True,
            )
            for event in stream:
                if event.type == "response.output_text.delta":
                    parts.append(event.delta)
                    if on_text is not None:
                        on_text(event.delta)
        except Exception as exc:  # pragma: no cover
            return f"[AI error] OpenAI request failed: {exc}"

        return "".join(parts).strip() or "[AI] Brak odpowiedzi modelu."


class AnthropicClient(LlmClient):
    def __init__(self, api_key: str, model: str) -> None:
        if not api_key.strip():
            raise ValueError("Anthropic API key is empty.")

        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise ValueError("`anthropic` package is not installed.") from exc

        self._client = Anthropic(api_key=api_key)
        self._model = model

    def generate_questions(
        self,
        prompt_payload: str,
        ai_language: str = "pl",
        style_instruction: str = "",
        on_text: TextCallback | None = None,
    ) -> str:
        parts: list[str] = []
        try:
            with self._client.messages.stream(
                model=self._model,
                max_tokens=400,
                system=_build_system_instruction(ai_language, style_instruction),
                messages=[{"role": "user", "content": prompt_payload}],
            ) as stream:
                for delta in stream.text_stream:
                    parts.append(delta)
                    if on_text is not None:
                        on_text(delta)
        except Exception as exc:  # pragma: no cover
            return f"[AI error] Anthropic request failed: {exc}"

        return "".join(parts).strip() or "[AI] Brak odpowiedzi modelu."


def build_llm_client(
    provider: str,
    model: str,
    openai_api_key: str,
    anthropic_api_key: str,
) -> LlmClient:
    try:
        if provider == "anthropic":
            return AnthropicClient(api_key=anthropic_api_key, model=model)
        return OpenAiClient(api_key=openai_api_key, model=model)
    except ValueError as exc:
        return DisabledLlmClient(reason=str(exc))
