import argparse

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from app.db.session import create_database_engine


def migrate_rag_snapshots(engine: Engine) -> bool:
    with engine.begin() as connection:
        columns = inspect(connection).get_columns("ticket_rag_runs")
        if any(column["name"] == "result_snapshot" for column in columns):
            return False
        connection.execute(
            text("ALTER TABLE ticket_rag_runs ADD COLUMN result_snapshot JSON")
        )
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add nullable RAG result snapshots without modifying historical runs."
    )
    parser.add_argument("--database-url", required=True)
    args = parser.parse_args()
    engine = create_database_engine(args.database_url)
    try:
        changed = migrate_rag_snapshots(engine)
        print("RAG snapshot column added." if changed else "RAG snapshot column already exists.")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
