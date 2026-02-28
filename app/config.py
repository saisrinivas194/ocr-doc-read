from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    api_key_header: str = "X-API-Key"
    api_key: str = "dr_dev_12345"
    confidence_threshold: float = 0.90
    use_consensus: bool = True  # Run 2 OCR passes (PSM 3 + 6) and merge; set USE_CONSENSUS=false to disable
    use_ai: bool = False  # Set USE_AI=true to enable AI schema extraction

    # AI extraction settings (optional)
    # AI_PROVIDER: none | openai | ollama
    ai_provider: str = "none"
    ai_base_url: str = ""  # OpenAI: https://api.openai.com/v1 | Ollama: http://localhost:11434
    ai_model: str = ""  # OpenAI example: gpt-4o-mini | Ollama example: llama3.1
    ai_api_key: str = ""  # Only needed for OpenAI-compatible providers

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
