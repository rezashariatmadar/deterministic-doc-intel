"""Quick utility script to check corpus indexing progress in the database."""

import asyncio

from sqlalchemy import text

from app.db.session import async_session_maker


async def check_progress() -> None:
    async with async_session_maker() as session:
        sql = (
            "SELECT filename, status, total_pages, total_chunks, processing_stage "
            "FROM documents ORDER BY created_at ASC"
        )
        docs = await session.execute(text(sql))
        doc_rows = docs.fetchall()

        chunk_count = await session.execute(text("SELECT count(*) FROM document_chunks"))
        parent_count = await session.execute(text("SELECT count(*) FROM parent_chunks"))

        completed = [d for d in doc_rows if d.status == "COMPLETED"]
        processing = [d for d in doc_rows if d.status != "COMPLETED"]

        print("\n" + "=" * 60)
        print("DATABASE INDEXING PROGRESS")
        print("=" * 60)
        print(f"Total Documents in DB: {len(doc_rows)}")
        print(f"  - Completed: {len(completed)}")
        print(f"  - In Progress / Pending: {len(processing)}")
        print(f"Total Indexed Chunks (pgvector + BM25): {chunk_count.scalar()}")
        print(f"Total Parent Context Chunks:            {parent_count.scalar()}")
        print("-" * 60)

        if completed:
            print("Completed Documents:")
            for d in completed:
                print(f"  [COMPLETED] {d.filename} ({d.total_pages}p, {d.total_chunks}c)")

        if processing:
            print("\nCurrently Processing / Queued:")
            for d in processing:
                print(f"  [{d.status} - {d.processing_stage}] {d.filename} ({d.total_pages} pages)")
        print("=" * 60 + "\n")


if __name__ == "__main__":
    asyncio.run(check_progress())
