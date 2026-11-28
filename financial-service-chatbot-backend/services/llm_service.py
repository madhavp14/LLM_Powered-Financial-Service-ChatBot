"""
LLM Service for the Financial Services Chatbot.

This module handles all Large Language Model (LLM) API interactions.
It implements a dual-provider strategy:

    PRIMARY  :  HuggingFace Inference API  (FREE — no cost, no expiry)
    FALLBACK :  OpenAI API                 (PAID — used if HF fails or is unavailable)

WHY TWO PROVIDERS?
    - HuggingFace is free forever but has rate limits (~30 req/min).
    - OpenAI is paid but provides the highest quality responses.
    - If HF is down or rate-limited, the system automatically falls back to OpenAI.
    - This gives you experience with BOTH APIs for your portfolio/resume.

MODELS USED:
    - HuggingFace : mistralai/Mistral-7B-Instruct-v0.3  (open-source, great for finance)
    - OpenAI      : gpt-4o-mini                          (cost-effective, high quality)
"""

import os
import time
import logging
from dotenv import load_dotenv

# Load environment variables from config/.env
load_dotenv("config/.env")

# Set up logging for debugging and monitoring
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# System prompt that instructs the LLM how to behave
# This is sent with every request to set the AI's personality and format
# ──────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are FinSathi AI, a helpful financial assistant. "
    "If the user greets you or asks how you can help, respond with a very brief (1-2 sentences) friendly greeting. "
    "DO NOT use bullet points for greetings. DO NOT include a 'Source:' for greetings. "
    "Only provide a detailed explanation if the user asks about a specific financial term or concept. "
    "For financial questions: "
    "1. Provide a clear explanation in 5-8 bullet points. "
    "2. Focus on what it is and why it matters. "
    "3. Use '•' for bullet points. "
    "4. Always end with 'Source: [valid Investopedia URL]' on a separate line."
)


# ──────────────────────────────────────────────────────────────────────
# Groq Client Setup (PRIMARY — Free, OpenAI-compatible)
# ──────────────────────────────────────────────────────────────────────

groq_client = None
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
_groq_api_key = os.getenv("GROQ_API_KEY") or os.getenv("Groq")

if _groq_api_key:
    try:
        from openai import OpenAI
        groq_client = OpenAI(
            api_key=_groq_api_key,
            base_url="https://api.groq.com/openai/v1",
            timeout=15.0,
        )
        logger.info("✅ Groq client initialized successfully (primary)")
    except ImportError:
        logger.warning("⚠️ openai not installed. Run: pip install openai")
    except Exception as e:
        logger.warning(f"⚠️ Groq client init failed: {e}")
else:
    logger.info("ℹ️ GROQ_API_KEY / Groq not found in environment. Groq provider disabled.")


# ──────────────────────────────────────────────────────────────────────
# Google Gemini Client Setup (FALLBACK 1 — Free, OpenAI-compatible)
# ──────────────────────────────────────────────────────────────────────

gemini_client = None
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
_gemini_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("Gemini")

if _gemini_api_key:
    try:
        from openai import OpenAI
        gemini_client = OpenAI(
            api_key=_gemini_api_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            timeout=15.0,
        )
        logger.info("✅ Gemini client initialized successfully (fallback ready)")
    except ImportError:
        logger.warning("⚠️ openai not installed. Run: pip install openai")
    except Exception as e:
        logger.warning(f"⚠️ Gemini client init failed: {e}")
else:
    logger.info("ℹ️ GEMINI_API_KEY / Gemini not found in environment. Gemini provider disabled.")


# ──────────────────────────────────────────────────────────────────────
# HuggingFace Client Setup (FALLBACK 2 — Optional)
# Uses the huggingface_hub library with OpenAI-compatible chat interface
# ──────────────────────────────────────────────────────────────────────

hf_client = None               # Will be initialized below if token exists
HF_MODEL = os.getenv("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct")
HF_PROVIDER = os.getenv("HF_PROVIDER", "auto")
HF_FALLBACK_MODELS = [
    "meta-llama/Llama-3.1-8B-Instruct",
    "Qwen/Qwen2.5-72B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "HuggingFaceTB/SmolLM3-3B",
]

if os.getenv("HF_API_TOKEN"):
    try:
        from huggingface_hub import InferenceClient
        hf_client = InferenceClient(
            api_key=os.getenv("HF_API_TOKEN"),
            provider=HF_PROVIDER,
        )
        logger.info("✅ HuggingFace client initialized successfully")
    except ImportError:
        logger.warning("⚠️ huggingface_hub not installed. Run: pip install huggingface_hub")
    except Exception as e:
        logger.warning(f"⚠️ HuggingFace client init failed: {e}")
else:
    logger.warning("⚠️ HF_API_TOKEN not found in environment. HuggingFace provider disabled.")


# ──────────────────────────────────────────────────────────────────────
# OpenAI Client Setup (FALLBACK — Paid)
# Only initialized if OPENAI_API_KEY is present in environment
# ──────────────────────────────────────────────────────────────────────

openai_client = None            # Will be initialized below if key exists
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

if os.getenv("OPENAI_API_KEY"):
    try:
        from openai import OpenAI
        openai_client = OpenAI()
        logger.info("✅ OpenAI client initialized successfully (fallback ready)")
    except ImportError:
        logger.warning("⚠️ openai not installed. Run: pip install openai")
    except Exception as e:
        logger.warning(f"⚠️ OpenAI client init failed: {e}")
else:
    logger.info("ℹ️ OPENAI_API_KEY not found. OpenAI fallback disabled (this is fine).")


# ──────────────────────────────────────────────────────────────────────
# Public API — called by the chat route
# ──────────────────────────────────────────────────────────────────────

def get_llm_response(user_message: str) -> str:
    """
    Get an AI-generated response for a financial question.

    Strategy:
        1. Try Groq first (free, fast)
        2. If Groq fails, try Google Gemini (free)
        3. If Gemini fails, try HuggingFace
        4. If HuggingFace fails, try OpenAI (paid fallback)
        5. If all fail, raise RuntimeError

    Args:
        user_message: The question the user asked.

    Returns:
        The AI-generated response string.

    Raises:
        RuntimeError: If all configured providers fail (caught by the route handler).
    """
    providers = []
    if groq_client:
        providers.append(("Groq", lambda: _call_openai_compatible(groq_client, GROQ_MODEL, user_message)))
    if gemini_client:
        providers.append(("Gemini", lambda: _call_openai_compatible(gemini_client, GEMINI_MODEL, user_message)))
    if hf_client:
        providers.append(("HuggingFace", lambda: _call_huggingface(user_message)))
    if openai_client:
        providers.append(("OpenAI", lambda: _call_openai_compatible(openai_client, OPENAI_MODEL, user_message)))

    for name, call_fn in providers:
        try:
            response = call_fn()
            logger.info(f"✅ Response generated via {name}")
            return response
        except Exception as e:
            logger.warning(f"⚠️ {name} failed: {e}. Trying next provider...")

    # ── All providers failed ──────────────────────────────────────────
    raise RuntimeError(
        "All configured LLM providers are unavailable. "
        "Please check your API keys in config/.env or Render environment variables."
    )


# ──────────────────────────────────────────────────────────────────────
# Private helpers — one for each LLM provider
# ──────────────────────────────────────────────────────────────────────

def _call_huggingface(user_message: str, max_retries: int = 2) -> str:
    """
    Call the HuggingFace Inference API with retry and model fallback logic.

    The free tier has rate limits, so we retry with exponential backoff
    if we get a rate limit error (HTTP 429). If a model is not supported
    by the enabled Inference Providers, we try fallback models.

    Args:
        user_message: The user's question.
        max_retries : Number of retry attempts for rate limit errors.

    Returns:
        The model's response text.
    """
    models_to_try = list(dict.fromkeys([HF_MODEL, *HF_FALLBACK_MODELS]))
    last_error = None

    for model_name in models_to_try:
        for attempt in range(max_retries + 1):
            try:
                # Use the OpenAI-compatible chat.completions interface
                completion = hf_client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_message},
                    ],
                    max_tokens=500,       # Keep responses concise
                    temperature=0.3,      # Low temp = more focused, factual answers
                )
                return completion.choices[0].message.content.strip()

            except Exception as e:
                last_error = e
                error_str = str(e).lower()

                # If rate-limited, wait and retry (exponential backoff)
                if "429" in error_str or "rate limit" in error_str or "rate_limit" in error_str:
                    wait_time = 2 ** attempt      # 1s, 2s, 4s
                    logger.warning(f"⏳ HF rate limited ({model_name}). Retrying in {wait_time}s (attempt {attempt + 1}/{max_retries + 1})")
                    time.sleep(wait_time)
                elif "model_not_supported" in error_str or "not supported" in error_str:
                    logger.warning(f"⚠️ HF model '{model_name}' not supported by enabled providers. Trying next model...")
                    break
                else:
                    # For other errors (e.g., auth failure), don't retry
                    raise

    # All models / retries exhausted
    raise last_error


def _call_openai_compatible(client, model: str, user_message: str) -> str:
    """
    Call an OpenAI-compatible Chat Completions API (Groq, Gemini, OpenAI).

    Args:
        client      : Initialized OpenAI client instance.
        model       : Model identifier string.
        user_message: The user's question.

    Returns:
        The model's response text.
    """
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.3,
    )
    return completion.choices[0].message.content.strip()


# ──────────────────────────────────────────────────────────────────────
# Utility — check which providers are currently available
# ──────────────────────────────────────────────────────────────────────

def get_provider_status() -> dict:
    """
    Check which LLM providers are configured and ready.

    Returns:
        A dictionary with the status of each provider.
        Useful for health checks and debugging.
    """
    return {
        "groq": {
            "configured": groq_client is not None,
            "model": GROQ_MODEL,
            "role": "primary (free)",
        },
        "gemini": {
            "configured": gemini_client is not None,
            "model": GEMINI_MODEL,
            "role": "fallback 1 (free)",
        },
        "huggingface": {
            "configured": hf_client is not None,
            "model": HF_MODEL,
            "role": "fallback 2 (optional)",
        },
        "openai": {
            "configured": openai_client is not None,
            "model": OPENAI_MODEL,
            "role": "fallback 3 (paid)",
        },
    }
