"""Multi-provider LLM client with st.secrets + env-var fallback.

Priority for key detection: st.secrets -> environment variables.
Provider auto-selection order: Anthropic > OpenAI > Gemini > Groq.
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod


def _secret(key: str) -> str | None:
    """Read from st.secrets if Streamlit is running, else fall back to env."""
    try:
        import streamlit as st
        val = st.secrets.get(key)
        if val:
            return str(val)
    except Exception:
        pass
    return os.environ.get(key)


class LLMClient(ABC):
    @abstractmethod
    def complete(self, messages: list[dict], system: str = "") -> str: ...


class AnthropicClient(LLMClient):
    def __init__(self, model: str = "claude-sonnet-4-6"):
        import anthropic
        self.client = anthropic.Anthropic(api_key=_secret("ANTHROPIC_API_KEY"))
        self.model = model

    def complete(self, messages: list[dict], system: str = "") -> str:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system,
            messages=messages,
        )
        return resp.content[0].text


class OpenAIClient(LLMClient):
    def __init__(self, model: str = "gpt-4o-mini"):
        import openai
        self.client = openai.OpenAI(api_key=_secret("OPENAI_API_KEY"))
        self.model = model

    def complete(self, messages: list[dict], system: str = "") -> str:
        if system:
            messages = [{"role": "system", "content": system}] + messages
        resp = self.client.chat.completions.create(model=self.model, messages=messages)
        return resp.choices[0].message.content or ""


class GeminiClient(LLMClient):
    def __init__(self, model: str = "gemini-2.0-flash"):
        import google.generativeai as genai
        genai.configure(api_key=_secret("GEMINI_API_KEY"))
        self.model = genai.GenerativeModel(model)

    def complete(self, messages: list[dict], system: str = "") -> str:
        parts = []
        if system:
            parts.append(system + "\n\n")
        for m in messages:
            parts.append(m.get("content", ""))
        resp = self.model.generate_content(" ".join(parts))
        return resp.text


class GroqClient(LLMClient):
    def __init__(self, model: str = "llama-3.1-8b-instant"):
        from groq import Groq
        self.client = Groq(api_key=_secret("GROQ_API_KEY"))
        self.model = model

    def complete(self, messages: list[dict], system: str = "") -> str:
        if system:
            messages = [{"role": "system", "content": system}] + messages
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
        )
        return resp.choices[0].message.content or ""


def default_client() -> LLMClient:
    """Return LLM client based on LLM_PROVIDER or detect first available secret."""
    provider = _secret("LLM_PROVIDER")
    if provider:
        provider = provider.strip().lower()
        if provider == "anthropic" and _secret("ANTHROPIC_API_KEY"):
            return AnthropicClient()
        if provider == "openai" and _secret("OPENAI_API_KEY"):
            return OpenAIClient()
        if provider == "gemini" and _secret("GEMINI_API_KEY"):
            return GeminiClient()
        if provider == "groq" and _secret("GROQ_API_KEY"):
            return GroqClient()

    if _secret("ANTHROPIC_API_KEY"):
        return AnthropicClient()
    if _secret("OPENAI_API_KEY"):
        return OpenAIClient()
    if _secret("GEMINI_API_KEY"):
        return GeminiClient()
    if _secret("GROQ_API_KEY"):
        return GroqClient()
    raise RuntimeError(
        "No LLM API key found. Set ANTHROPIC_API_KEY, OPENAI_API_KEY, "
        "GEMINI_API_KEY, or GROQ_API_KEY in .env or Streamlit secrets."
    )
