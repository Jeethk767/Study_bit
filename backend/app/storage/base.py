"""File storage interface. Local disk today; an S3-compatible implementation can replace it
without touching the services, because they only use these methods and opaque keys."""

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol


class FileTooLargeError(Exception):
    pass


@dataclass
class StagedFile:
    """An upload written to temporary storage, measured and hashed, not yet committed."""

    path: Path
    size: int
    sha256: str
    head: bytes  # first bytes, for file-type sniffing


class FileStorage(Protocol):
    def stage(self, stream: BinaryIO, max_bytes: int) -> StagedFile:
        """Copy the stream to a temporary location, hashing it. Raise FileTooLargeError past max_bytes."""

    def commit(self, staged: StagedFile, key: str) -> None:
        """Move a staged file to its permanent key."""

    def discard(self, staged: StagedFile) -> None:
        """Remove a staged file if it still exists."""

    def local_path(self, key: str) -> Path:
        """A filesystem path for reading the stored file (the worker opens it with PDF tools)."""

    def delete(self, key: str) -> None:
        """Delete a stored file; a missing file is not an error."""

    def exists(self, key: str) -> bool: ...

    def check_writable(self) -> None:
        """Raise if the storage can't be written to (used by the readiness probe)."""
