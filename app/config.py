from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    api_key_header: str = "X-API-Key"
    api_key: str = "dr_dev_12345"
    confidence_threshold: float = 0.90
    use_consensus: bool = True  # Run 2 OCR passes (PSM 3 + 6) and merge; set USE_CONSENSUS=false to disable

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
