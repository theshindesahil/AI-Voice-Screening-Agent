"""Database engine and session helpers."""

from collections.abc import Iterator

from sqlalchemy import inspect, text
from sqlalchemy.exc import DBAPIError
from sqlmodel import Session, SQLModel, create_engine

from app.config import settings

# check_same_thread=False because FastAPI serves sync endpoints from a
# threadpool; SQLite otherwise refuses connections made on another thread.
_connect_args = (
    {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
)

engine = create_engine(settings.database_url, connect_args=_connect_args)


def init_db() -> None:
    # Importing for the side effect of registering tables on SQLModel.metadata.
    from app import models  # noqa: F401

    SQLModel.metadata.create_all(engine)

    # create_all adds missing tables but never missing columns, so a database
    # from the first release needs this one added by hand.
    if not _has_claim_column():
        try:
            with engine.begin() as connection:
                connection.execute(
                    text("ALTER TABLE screening ADD COLUMN scoring_started_at TIMESTAMP")
                )
        except DBAPIError:
            # Another worker starting at the same moment may have added it first.
            if not _has_claim_column():
                raise


def _has_claim_column() -> bool:
    columns = inspect(engine).get_columns("screening")
    return any(column["name"] == "scoring_started_at" for column in columns)

def get_session() -> Iterator[Session]:
    with Session(engine) as session:
        yield session
