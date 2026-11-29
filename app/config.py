"""Application settings, loaded from the environment / .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # LLM. Groq speaks the OpenAI wire format, so switching providers is a
    # base-url change rather than a rewrite.
    llm_api_key: str = ""
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "openai/gpt-oss-120b"

    # Every /api/v1 request must send this in X-API-Key. Left empty, the API
    # refuses every request rather than running open.
    api_key: str = ""

    # Telephony -- which provider is active, plus credentials for both, since
    # switching is meant to be a config change, not a code change.
    telephony_provider: str = "twilio"  # "twilio" | "plivo"
    public_base_url: str = ""
    validate_webhook_signature: bool = True

    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_from_number: str = ""

    plivo_auth_id: str = ""
    plivo_auth_token: str = ""
    plivo_from_number: str = ""

    # Conversation
    max_turns: int = 24
    tts_voice: str = "Polly.Joanna"
    tts_language: str = "en-US"
    stt_language: str = "en-IN"

    database_url: str = "sqlite:///./screenings.db"

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_api_key)



@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
