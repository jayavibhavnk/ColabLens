from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    google_credentials_path: str = field(
        default_factory=lambda: os.getenv("GOOGLE_CREDENTIALS_PATH", "credentials.json")
    )

    data_dir: Path = field(
        default_factory=lambda: Path(os.getenv("COLAB_LENS_DATA_DIR", "./data"))
    )

    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    chat_model: str = "gpt-4o-mini"
    chat_model_strong: str = "gpt-4o"

    chroma_collection_cells: str = "notebook_cells"
    chroma_collection_notebooks: str = "notebook_summaries"

    max_cell_tokens: int = 2048
    annotation_batch_size: int = 10

    @property
    def notebooks_dir(self) -> Path:
        return self.data_dir / "notebooks"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "colablens.db"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    def ensure_dirs(self):
        for d in [self.notebooks_dir, self.index_dir, self.chroma_dir]:
            d.mkdir(parents=True, exist_ok=True)


cfg = Config()
