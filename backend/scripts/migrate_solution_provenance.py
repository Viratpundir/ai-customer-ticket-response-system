import argparse

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from app.db.session import create_database_engine


def migrate_solution_provenance(engine: Engine) -> bool:
    with engine.begin() as connection:
        columns = inspect(connection).get_columns("tickets")
        if any(column["name"] == "solution_provenance" for column in columns):
            return False
        connection.execute(text("ALTER TABLE tickets ADD COLUMN solution_provenance JSON"))
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add nullable suggestion provenance; never backfill historical tickets."
    )
    parser.add_argument("--database-url", required=True)
    args = parser.parse_args()
    engine = create_database_engine(args.database_url)
    try:
        changed = migrate_solution_provenance(engine)
        print("Suggestion provenance column added." if changed else "Suggestion provenance column already exists.")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
