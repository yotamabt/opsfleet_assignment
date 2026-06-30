"""
LLM provider factory.

Switch between Gemini and Ollama via the LLM_PROVIDER env var.
All nodes import `get_llm()` from here - never instantiate models directly.
"""

import os

from langchain_core.language_models import BaseChatModel


def get_llm() -> BaseChatModel:
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
            temperature=0,
        )

    if provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        model = os.getenv("OLLAMA_MODEL", "llama3.2")
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            # Older langchain installs ship Ollama in langchain_community
            from langchain_community.chat_models import ChatOllama  # type: ignore[no-redef]
        return ChatOllama(model=model, base_url=base_url, temperature=0)

    raise ValueError(
        f"Unknown LLM_PROVIDER='{provider}'. Supported: 'gemini', 'ollama'."
    )
