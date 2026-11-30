"""
Centralized Ollama LLM configuration.

Provides a shared model factory for all engines in the
governed software generation pipeline.

Supports:
    - Environment-based model selection
    - Explicit model selection
    - Configurable temperature
    - Cached model instances
    - Legacy function compatibility
    - Explicit failure propagation
"""

import os

from functools import lru_cache

from agent.diagnostics import log_exception
from langchain_ollama import OllamaLLM


# ============================================================
# 1. DEFAULT MODEL CONFIGURATION
# ============================================================

DEFAULT_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen3:14b",
)

DEFAULT_TEMPERATURE = 0.3

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434",
)


# ============================================================
# 2. CACHED MODEL INITIALIZATION
# ============================================================

@lru_cache(maxsize=4)
def _create_model(
    model_name: str,
    temperature: float,
    base_url: str,
):
    """
    Create and cache an Ollama model instance.

    Initialization failures are propagated to the
    calling engine for diagnostic recording.
    """

    try:

        return OllamaLLM(
            model=model_name,
            temperature=temperature,
            base_url=base_url,
        )

    except Exception:

        log_exception(__name__)

        raise


# ============================================================
# 3. CENTRALIZED LLM FACTORY
# ============================================================

def get_llama_model(
    model_name: str = None,
    temperature: float = DEFAULT_TEMPERATURE,
):
    """
    Return a configured Ollama LLM instance.

    Model selection priority:
        1. Explicitly supplied model name
        2. OLLAMA_MODEL environment variable
        3. Default configured model

    No mock responses are generated.
    """

    model = (
        model_name
        or os.getenv("OLLAMA_MODEL")
        or DEFAULT_MODEL
    )

    if not isinstance(model, str) or not model.strip():

        raise ValueError(
            "Ollama model name must be a nonempty string."
        )

    model = model.strip()

    base_url = os.getenv(
        "OLLAMA_BASE_URL",
        OLLAMA_BASE_URL,
    )

    return _create_model(
        model_name=model,
        temperature=temperature,
        base_url=base_url,
    )


# ============================================================
# 4. LEGACY COMPATIBILITY
# ============================================================

def get_llama_model_unchecked(
    model_name: str = None,
):
    """
    Legacy wrapper retained for compatibility with
    existing pipeline engines.
    """

    return get_llama_model(
        model_name=model_name,
    )


# ============================================================
# 5. MODEL CACHE MANAGEMENT
# ============================================================

def clear_model_cache():
    """
    Clear cached Ollama model instances.
    """

    _create_model.cache_clear()