import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sqlite3

from sqlalchemy import select

from app.core.config import Settings
from app.db.session import create_database_engine, create_session_factory
from app.models.knowledge_document import KnowledgeDocument
from app.services.embedding_provider import LocalSentenceTransformerProvider
from app.services.knowledge_documents import managed_document_path
from app.services.rag_demo import validate_demo_runtime


def prepare_demo(destination: Path, source_settings: Settings) -> Settings:
    destination = destination.expanduser().resolve()
    repository = Path(__file__).resolve().parents[2]
    if destination.is_relative_to(repository) or repository.is_relative_to(destination):
        raise ValueError("Demo storage must be a new directory outside the project.")
    from sqlalchemy.engine import make_url

    url = make_url(source_settings.database_url)
    if url.get_backend_name() != "sqlite" or url.database in (None, ":memory:"):
        raise ValueError("Demo preparation requires an existing SQLite source.")
    source = Path(url.database).resolve(strict=True)
    before = sha256(source.read_bytes()).hexdigest()
    destination.mkdir(parents=True, exist_ok=False)
    database = destination / "tickets.db"
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as original:
        original.execute("PRAGMA query_only=ON")
        if "solution_provenance" not in {row[1] for row in original.execute("PRAGMA table_info(tickets)")}:
            raise ValueError("Source needs its separately approved provenance migration; this script never migrates it.")
        with closing(sqlite3.connect(database)) as copied:
            original.backup(copied)
    shutil.copytree(source_settings.faiss_index_dir, destination / "faiss")
    knowledge = destination / "knowledge"
    knowledge.mkdir()
    payload = source_settings.model_dump()
    payload.update(
        database_url="sqlite:///" + database.as_posix(),
        knowledge_storage_dir=knowledge,
        faiss_index_dir=destination / "faiss",
        embedding_model_path=source_settings.embedding_model_path.resolve(),
        solution_model_path=source_settings.solution_model_path.resolve(),
        rag_demo_mode_enabled=True,
        rag_demo_profile="synthetic-ten-v1",
        rag_retrieval_max_top_k=5,
    )
    settings = Settings.model_validate(payload)
    engine = create_database_engine(settings.database_url)
    try:
        with create_session_factory(engine)() as session:
            for document in session.scalars(select(KnowledgeDocument)).all():
                stored = managed_document_path(source_settings.knowledge_storage_dir, document.storage_path)
                target = knowledge / stored.name
                shutil.copyfile(stored, target)
                document.storage_path = str(target)
            session.commit()
            provider = LocalSentenceTransformerProvider(
                model_name=settings.embedding_model_name,
                model_revision=settings.embedding_model_revision,
                model_path=settings.embedding_model_path,
                expected_dimension=384,
            )
            validate_demo_runtime(session, settings, provider)
    finally:
        engine.dispose()
    if sha256(source.read_bytes()).hexdigest() != before:
        raise RuntimeError("Source changed during preparation; do not launch this copy.")
    with (destination / "demo-settings.json").open("x", encoding="utf-8") as output:
        output.write(settings.model_dump_json(indent=2))
    with (destination / "preparation.json").open("x", encoding="utf-8") as output:
        json.dump({"source_sha256": before, "source_unchanged": True}, output)
    return settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare isolated copies for the explicit synthetic RAG demo; never migrate or modify the source.")
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    settings = prepare_demo(args.directory, Settings(rag_demo_mode_enabled=False, rag_demo_profile=None))
    print("Prepared isolated demo. In a separate PowerShell terminal, from backend:")
    for name in (
        "database_url", "knowledge_storage_dir", "faiss_index_dir",
        "embedding_model_path", "solution_model_path", "rag_demo_mode_enabled", "rag_demo_profile",
        "rag_retrieval_max_top_k",
    ):
        value = getattr(settings, name)
        rendered = str(value).lower() if isinstance(value, bool) else str(value)
        print(f"$env:{name.upper()}='{rendered.replace(chr(39), chr(39) * 2)}'")
    print("python -m uvicorn app.main:app --host 127.0.0.1 --port 8017")


if __name__ == "__main__":
    main()
