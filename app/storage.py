"""Where run outputs (pdf, tex, report) live: a local folder in dev, S3 in prod (Phase 8).

Callers only use the Storage interface, so the same code works with both backends.
"""

from pathlib import Path
from typing import Protocol

from app.config import Settings


class Storage(Protocol):
    def put(self, key: str, data: bytes) -> str: ...

    def get(self, key: str) -> bytes | None: ...


class LocalStorage:
    def __init__(self, base_dir: str | Path) -> None:
        self.base = Path(base_dir).resolve()

    def _path(self, key: str) -> Path:
        path = (self.base / key).resolve()
        if not path.is_relative_to(self.base):
            raise ValueError(f"storage key escapes the base dir: {key}")
        return path

    def put(self, key: str, data: bytes) -> str:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return key

    def get(self, key: str) -> bytes | None:
        path = self._path(key)
        return path.read_bytes() if path.is_file() else None


def make_storage(settings: Settings) -> Storage:
    if settings.storage_backend == "s3":
        raise NotImplementedError("S3 storage arrives with the AWS deployment (Phase 8)")
    return LocalStorage(settings.artifacts_dir)
