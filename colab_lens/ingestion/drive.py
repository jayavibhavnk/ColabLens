"""
Google Drive connector: authenticate, list, and download Colab notebooks.

Colab notebooks are stored on Drive as files with MIME type
'application/vnd.google.colaboratory'. We download them as .ipynb JSON.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build

from ..config import cfg

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
COLAB_MIME = "application/vnd.google.colaboratory"
IPYNB_MIME = "application/x-ipynb+json"


class DriveConnector:
    def __init__(self, credentials_path: Optional[str] = None):
        self.credentials_path = credentials_path or cfg.google_credentials_path
        self.token_path = str(cfg.data_dir / "token.json")
        self.service = None

    def authenticate(self) -> bool:
        """Run OAuth2 flow and store token."""
        creds = None

        if os.path.exists(self.token_path):
            creds = Credentials.from_authorized_user_file(self.token_path, SCOPES)

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                if not os.path.exists(self.credentials_path):
                    raise FileNotFoundError(
                        f"Google OAuth credentials not found at {self.credentials_path}. "
                        "Download from Google Cloud Console → APIs & Services → Credentials → "
                        "Create OAuth client ID (Desktop) → Download JSON → save as credentials.json"
                    )
                flow = InstalledAppFlow.from_client_secrets_file(
                    self.credentials_path, SCOPES
                )
                creds = flow.run_local_server(port=0)

            Path(self.token_path).write_text(creds.to_json())

        self.service = build("drive", "v3", credentials=creds)
        return True

    def list_colab_notebooks(self, max_results: int = 500) -> list[dict]:
        """List all Colab notebooks in the user's Drive."""
        if not self.service:
            self.authenticate()

        all_files = []
        page_token = None

        while True:
            resp = (
                self.service.files()
                .list(
                    q=f"mimeType='{COLAB_MIME}' and trashed=false",
                    spaces="drive",
                    fields="nextPageToken, files(id, name, modifiedTime, createdTime, size, parents)",
                    pageSize=min(max_results - len(all_files), 100),
                    pageToken=page_token,
                    orderBy="modifiedTime desc",
                )
                .execute()
            )

            files = resp.get("files", [])
            all_files.extend(files)

            page_token = resp.get("nextPageToken")
            if not page_token or len(all_files) >= max_results:
                break

        return all_files

    def download_notebook(self, file_id: str, save_dir: Optional[Path] = None) -> Path:
        """Download a single Colab notebook as .ipynb."""
        if not self.service:
            self.authenticate()

        save_dir = save_dir or cfg.notebooks_dir
        save_dir.mkdir(parents=True, exist_ok=True)

        meta = (
            self.service.files()
            .get(fileId=file_id, fields="name")
            .execute()
        )
        name = meta.get("name", file_id)
        if not name.endswith(".ipynb"):
            name += ".ipynb"

        content = (
            self.service.files()
            .export(fileId=file_id, mimeType=IPYNB_MIME)
            .execute()
        )

        save_path = save_dir / name
        if isinstance(content, bytes):
            save_path.write_bytes(content)
        else:
            save_path.write_text(json.dumps(content, indent=2))

        return save_path

    def download_all(
        self, max_notebooks: int = 500, save_dir: Optional[Path] = None
    ) -> list[Path]:
        """Download all Colab notebooks from Drive."""
        files = self.list_colab_notebooks(max_results=max_notebooks)
        downloaded = []
        for f in files:
            try:
                path = self.download_notebook(f["id"], save_dir)
                downloaded.append(path)
            except Exception as e:
                print(f"  [!] Failed to download {f.get('name', f['id'])}: {e}")
        return downloaded

    def download_from_url(self, url: str, save_dir: Optional[Path] = None) -> Path:
        """Download a notebook from a Colab URL."""
        file_id = self._extract_file_id(url)
        return self.download_notebook(file_id, save_dir)

    @staticmethod
    def _extract_file_id(url: str) -> str:
        """Extract the file ID from various Colab/Drive URL formats."""
        import re
        patterns = [
            r"/d/([a-zA-Z0-9_-]+)",
            r"id=([a-zA-Z0-9_-]+)",
            r"fileId=([a-zA-Z0-9_-]+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)
        return url.strip()
