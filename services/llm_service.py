"""LLM provider factory and invocation helpers."""

from __future__ import annotations

import logging
from typing import Any, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from config.settings import Settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMService:
    """Creates chat models for configured providers and runs safe invocations."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def get_chat_model(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
    ) -> BaseChatModel:
        """Create a chat model for the selected provider.

        Args:
            provider: Provider override.
            model: Model name override.
            temperature: Temperature override.

        Returns:
            A LangChain chat model instance.

        Raises:
            ValueError: If provider config is invalid.
            RuntimeError: If provider package/import fails.
        """
        selected = (provider or self.settings.llm_provider).lower()
        self.settings.validate_provider_config(selected)
        temp = self.settings.temperature if temperature is None else temperature

        if selected == "groq":
            try:
                from langchain_groq import ChatGroq
            except Exception as exc:  # pragma: no cover - import guard
                raise RuntimeError(
                    "langchain-groq is required for Groq provider. Install dependencies from requirements.txt."
                ) from exc
            return ChatGroq(
                api_key=self.settings.groq_api_key,
                model=model or self.settings.groq_model,
                temperature=temp,
                timeout=self.settings.request_timeout,
                max_retries=2,
            )

        if selected == "openai":
            try:
                from langchain_openai import ChatOpenAI
            except Exception as exc:  # pragma: no cover
                raise RuntimeError(
                    "langchain-openai is required for OpenAI provider. Install dependencies from requirements.txt."
                ) from exc
            return ChatOpenAI(
                api_key=self.settings.openai_api_key,
                model=model or self.settings.openai_model,
                base_url=self.settings.openai_base_url,
                temperature=temp,
                timeout=self.settings.request_timeout,
                max_retries=2,
            )

        if selected == "ollama":
            # Prefer langchain-ollama if present, fall back to community.
            try:
                from langchain_ollama import ChatOllama  # type: ignore

                return ChatOllama(
                    model=model or self.settings.ollama_model,
                    base_url=self.settings.ollama_base_url,
                    temperature=temp,
                )
            except Exception:
                try:
                    from langchain_community.chat_models import ChatOllama  # type: ignore

                    return ChatOllama(
                        model=model or self.settings.ollama_model,
                        base_url=self.settings.ollama_base_url,
                        temperature=temp,
                    )
                except Exception as exc:  # pragma: no cover
                    raise RuntimeError(
                        "Ollama support requires langchain-ollama or langchain-community and a running Ollama server."
                    ) from exc

        raise ValueError(f"Unsupported provider: {selected}")

    def invoke_text(
        self,
        messages: list[BaseMessage],
        *,
        provider: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
    ) -> str:
        """Invoke the model and return plain text content."""
        llm = self.get_chat_model(provider=provider, model=model, temperature=temperature)
        response = llm.invoke(messages)
        content = response.content
        if isinstance(content, str):
            return content.strip()
        # LangChain can return list-based content parts
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
            return "\n".join(parts).strip()
        return str(content).strip()

    def invoke_structured(
        self,
        messages: list[BaseMessage],
        schema: type[T],
        *,
        provider: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
    ) -> T:
        """Invoke model and parse into a Pydantic schema.

        Falls back to JSON parsing when native structured output is unavailable.
        """
        llm = self.get_chat_model(provider=provider, model=model, temperature=temperature)
        # Try native structured output first.
        try:
            structured_llm = llm.with_structured_output(schema)
            result = structured_llm.invoke(messages)
            if isinstance(result, schema):
                return result
            if isinstance(result, dict):
                return schema.model_validate(result)
            # Some providers return BaseModel-like objects
            return schema.model_validate(result.model_dump())  # type: ignore[attr-defined]
        except Exception as exc:
            logger.warning("Structured output failed, falling back to JSON parsing: %s", exc)

        # Fallback: ask for JSON and parse.
        from langchain_core.messages import SystemMessage
        from utils.helpers import safe_json_loads

        schema_json = schema.model_json_schema()
        augmented = [
            SystemMessage(
                content=(
                    "Return ONLY valid JSON matching this schema. No markdown, no commentary.\n"
                    f"JSON Schema: {schema_json}"
                )
            ),
            *messages,
        ]
        raw = self.invoke_text(augmented, provider=provider, model=model, temperature=temperature)
        parsed = safe_json_loads(raw)
        if parsed is None:
            raise ValueError(f"Model did not return valid JSON for {schema.__name__}.")
        return schema.model_validate(parsed)


def get_llm_service(settings: Settings) -> LLMService:
    """Convenience factory."""
    return LLMService(settings)
