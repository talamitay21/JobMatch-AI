"""Runtime configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # LLM / embedding endpoint (any OpenAI-compatible provider)
    llm_provider: str = "ollama"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"
    chat_model: str = "llama3.1:8b"
    embed_model: str = "nomic-embed-text"
    embed_dim: int = 768

    # PostgreSQL + pgvector
    database_url: str = "postgresql://jobmatch:jobmatch_local_dev@localhost:5432/jobmatch"

    # Ingestion
    data_dir: Path = ROOT / "data"
    ledger_path: Path = ROOT / "data" / "Job_Ledger.csv"
    resume_path: Path = ROOT / "data" / "resume.pdf"
    fixture_resume_path: Path = ROOT / "tests" / "fixtures" / "sample_resume.pdf"
    fixture_ledger_path: Path = ROOT / "tests" / "fixtures" / "Job_Ledger.sample.csv"
    descriptions_dir: Path = ROOT / "data" / "descriptions"
    exports_dir: Path = ROOT / "exports"
    fetch_min_delay_seconds: float = 2.0
    fetch_timeout_seconds: float = 15.0

    llm_timeout_seconds: float = 600.0
    llm_max_output_tokens: int = 2500

    chunk_chars: int = 800
    chunk_overlap: int = 120


@lru_cache
def get_settings() -> Settings:
    return Settings()
