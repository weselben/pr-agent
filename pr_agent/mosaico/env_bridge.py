"""Maps MOSAICO's env-var contract onto PR-Agent's GoModel gateway settings."""
import os

from pr_agent.config_loader import get_settings
from pr_agent.log import get_logger

ENV_API_BASE = "API_BASE"
ENV_API_KEY = "API_KEY"
ENV_MODEL_NAME = "MODEL_NAME"
ENV_MODEL_MAX_TOKENS = "MODEL_MAX_TOKENS"
ENV_LANGFUSE_HOST = "LANGFUSE_HOST"
# Token budget for a MOSAICO model not in pr-agent's built-in MAX_TOKENS table.
DEFAULT_CUSTOM_MODEL_MAX_TOKENS = 32000
ENV_LANGFUSE_PUBLIC_KEY = "LANGFUSE_PUBLIC_KEY"
ENV_LANGFUSE_SECRET_KEY = "LANGFUSE_SECRET_KEY"


def langfuse_env_present() -> bool:
    return bool(
        os.getenv(ENV_LANGFUSE_HOST) and os.getenv(ENV_LANGFUSE_PUBLIC_KEY) and os.getenv(ENV_LANGFUSE_SECRET_KEY))


def apply_mosaico_env() -> None:
    """Idempotent. Call once at MOSAICO-server startup, BEFORE GoModelAIHandler() is
    constructed. Does nothing when MOSAICO env is absent."""
    settings = get_settings()
    api_base = os.getenv(ENV_API_BASE)
    api_key = os.getenv(ENV_API_KEY)
    model_name = os.getenv(ENV_MODEL_NAME)

    if api_base:
        settings.set("GOMODEL.API_BASE", api_base)
    if api_key:
        settings.set("GOMODEL.API_KEY", api_key)
    if model_name:
        model = model_name if "/" in model_name else f"openai/{model_name}"
        settings.set("CONFIG.MODEL", model)
        settings.set("CONFIG.FALLBACK_MODELS", [])
        # MOSAICO models are not in pr-agent's built-in MAX_TOKENS table; declare a budget
        # so reviews don't fail because the model's input-token limit is unresolved. Overridable via env.
        max_tokens_env = os.getenv(ENV_MODEL_MAX_TOKENS)
        try:
            custom_max_tokens = int(max_tokens_env) if max_tokens_env else DEFAULT_CUSTOM_MODEL_MAX_TOKENS
        except ValueError:
            custom_max_tokens = DEFAULT_CUSTOM_MODEL_MAX_TOKENS
        if custom_max_tokens <= 0:
            get_logger().warning(
                f"MOSAICO: MODEL_MAX_TOKENS={custom_max_tokens!r} is non-positive; "
                f"falling back to DEFAULT_CUSTOM_MODEL_MAX_TOKENS={DEFAULT_CUSTOM_MODEL_MAX_TOKENS}."
            )
            custom_max_tokens = DEFAULT_CUSTOM_MODEL_MAX_TOKENS
        settings.set("CONFIG.CUSTOM_MODEL_MAX_TOKENS", custom_max_tokens)

    if langfuse_env_present():
        get_logger().info(
            "MOSAICO: Langfuse traces cover agent execution; GoModel records model requests at the gateway."
        )
    else:
        get_logger().info("MOSAICO: Langfuse env not fully set; Langfuse trace export disabled.")
