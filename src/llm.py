"""
Provider abstraction — call Groq or Gemini with the same interface.

Set the PROVIDER env var to choose:
    PROVIDER=groq      → uses Groq LPU (free tier: no credit card, 30 RPM / 1000 RPD)
    PROVIDER=gemini    → uses Google AI Studio (free tier: no credit card, Flash models)
    PROVIDER=anthropic → original behaviour (requires paid key)

For each provider the module also sets sensible free-tier model defaults
that can be overridden via env vars:

    Groq:
        GENERATOR_MODEL=openai/gpt-oss-120b
        EVALUATOR_MODEL=openai/gpt-oss-20b

    Gemini:
        GENERATOR_MODEL=gemini-2.5-flash
        EVALUATOR_MODEL=gemini-2.5-flash-lite

    Anthropic:
        GENERATOR_MODEL=claude-sonnet-4-6
        EVALUATOR_MODEL=claude-haiku-4-5-20251001
"""

import os
import sys
from typing import Optional, Any
from pydantic import BaseModel

_PROVIDER = os.environ.get("PROVIDER", "groq").lower()

_DEFAULTS = {
    "groq": {
        "generator": "openai/gpt-oss-120b",
        "evaluator": "openai/gpt-oss-20b",
    },
    "gemini": {
        "generator": "gemini-2.5-flash",
        "evaluator": "gemini-2.5-flash-lite",
    },
    "anthropic": {
        "generator": "claude-sonnet-4-6",
        "evaluator": "claude-haiku-4-5-20251001",
    },
}

_ENV_KEY_MAP = {
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


def validate_provider_config() -> None:
    if _PROVIDER not in _DEFAULTS:
        valid = ", ".join(_DEFAULTS.keys())
        print(f"\n  ERROR: Unknown PROVIDER='{_PROVIDER}'. Valid options are: {valid}\n", file=sys.stderr)
        sys.exit(1)

    env_key = _ENV_KEY_MAP.get(_PROVIDER)
    if env_key and not os.environ.get(env_key):
        print(f"\n  ERROR: {env_key} is not set.\n  You chose PROVIDER={_PROVIDER}.\n  Set {env_key} in your .env file.\n", file=sys.stderr)
        sys.exit(1)


def get_default_models() -> tuple[str, str]:
    provider_defaults = _DEFAULTS.get(_PROVIDER, _DEFAULTS["groq"])
    generator = os.environ.get("GENERATOR_MODEL", provider_defaults["generator"])
    evaluator = os.environ.get("EVALUATOR_MODEL", provider_defaults["evaluator"])
    return generator, evaluator


def chat(model: str, system: str, user: str, max_tokens: int = 1500, response_schema: Optional[type[BaseModel]] = None) -> str:
    """
    Send a single system+user turn and return the assistant's text.
    If response_schema is provided, enables native JSON structured output where supported.
    """
    if "__DEMO_EVAL_ERROR__" in user:
        return "{ \"this_is\": \"completely malformed JSON that will fail parsing\" ["
    if _PROVIDER == "groq":
        return _chat_groq(model, system, user, max_tokens, response_schema)
    elif _PROVIDER == "gemini":
        return _chat_gemini(model, system, user, max_tokens, response_schema)
    else:
        return _chat_anthropic(model, system, user, max_tokens, response_schema)


def _chat_groq(model: str, system: str, user: str, max_tokens: int, response_schema: Optional[type[BaseModel]]) -> str:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("\n  ERROR: GROQ_API_KEY is not set.\n", file=sys.stderr)
        sys.exit(1)

    from groq import Groq
    client = Groq(api_key=api_key)
    
    kwargs: dict[str, Any] = {}
    if response_schema:
        import json
        schema_str = json.dumps(response_schema.model_json_schema())
        # Ensure system prompt explicitly asks for JSON and provides the schema
        system += f"\n\nYou MUST return valid JSON exactly matching this schema:\n{schema_str}"

    try:
        response = client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            **kwargs
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        raise RuntimeError(f"Groq API error: {exc}") from exc


def _chat_gemini(model: str, system: str, user: str, max_tokens: int, response_schema: Optional[type[BaseModel]]) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("\n  ERROR: GEMINI_API_KEY is not set.\n", file=sys.stderr)
        sys.exit(1)

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    
    config_kwargs: dict[str, Any] = {
        "system_instruction": system,
        "max_output_tokens": max_tokens,
        "temperature": 0.7,
    }
    
    if response_schema:
        config_kwargs["response_mime_type"] = "application/json"
        config_kwargs["response_schema"] = response_schema

    try:
        response = client.models.generate_content(
            model=model,
            contents=user,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        return response.text.strip()
    except Exception as exc:
        raise RuntimeError(f"Gemini API error: {exc}") from exc


def _chat_anthropic(model: str, system: str, user: str, max_tokens: int, response_schema: Optional[type[BaseModel]]) -> str:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("\n  ERROR: ANTHROPIC_API_KEY is not set.\n", file=sys.stderr)
        sys.exit(1)

    from anthropic import Anthropic
    
    if response_schema:
        import json
        schema_str = json.dumps(response_schema.model_json_schema())
        # Fallback for anthropic without complex tool definitions: just enforce JSON via prompt
        system += f"\n\nYou MUST return valid JSON exactly matching this schema:\n{schema_str}"
            
    try:
        client = Anthropic(api_key=api_key)
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return response.content[0].text.strip()
    except Exception as exc:
        raise RuntimeError(f"Anthropic API error: {exc}") from exc
