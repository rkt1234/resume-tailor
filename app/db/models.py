"""SQLAlchemy ORM models. Tables are added phase by phase (see the PRD "Database tables")."""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass
