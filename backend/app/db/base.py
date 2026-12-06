from sqlalchemy import DateTime
from sqlalchemy.orm import DeclarativeBase

# Dialect-portable timezone-aware timestamp type (TIMESTAMPTZ on PostgreSQL, DATETIME on SQLite)
UTCDateTime = DateTime(timezone=True)


class Base(DeclarativeBase):
    pass
