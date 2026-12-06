import uuid
from datetime import datetime, timezone
from sqlalchemy import Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.db.base import Base, UTCDateTime

class RateLimitRecord(Base):
    __tablename__ = "rate_limit_records"

    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    reset_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
