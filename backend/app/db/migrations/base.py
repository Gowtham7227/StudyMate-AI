from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import inspect
from typing import Awaitable, Callable, Optional

from sqlalchemy import String
from sqlalchemy.ext.asyncio import AsyncConnection
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.db.base import Base, UTCDateTime


class MigrationError(RuntimeError):
    """Base error raised for database migration safety or execution failures."""
    pass


class MigrationIntegrityError(MigrationError):
    """Raised when revision history, ordering, or checksum verification fails."""
    pass


class SchemaDriftError(MigrationError):
    """Raised when an existing database schema differs unexpectedly from ORM models."""
    pass


class SchemaMigration(Base):
    """Portable migration tracking table recording applied database schema revisions."""

    __tablename__ = "schema_migrations"

    revision_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    description: Mapped[str] = mapped_column(String(255), nullable=False)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    applied_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )


@dataclass(frozen=True)
class MigrationRevision:
    """Declarative, non-destructive SQLAlchemy database schema revision."""

    revision_id: str
    down_revision: Optional[str]
    description: str
    upgrade: Callable[[AsyncConnection], Awaitable[None]]

    @property
    def checksum(self) -> str:
        try:
            src = inspect.getsource(self.upgrade)
        except OSError:
            src = f"{self.revision_id}:{self.down_revision}:{self.description}"
        canonical = f"{self.revision_id}|{self.down_revision}|{self.description}|{src}"
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
