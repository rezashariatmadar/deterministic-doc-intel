-- Automatically enable necessary extensions on database initialization.
-- Lexical search uses built-in PostgreSQL tsvector + GIN indexes on document_chunks.search_vector.
-- ParadeDB (pg_search BM25) is an optional upgrade not required by the default pgvector/pgvector:pg16 image.
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pg_trgm";
CREATE EXTENSION IF NOT EXISTS "vector";

