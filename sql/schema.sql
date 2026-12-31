-- =============================================================================
-- facegrep SQLite Schema (v0.1)
--
-- Recommended connection PRAGMAs executed on every open:
--   PRAGMA journal_mode = WAL;          -- allow concurrent reads, fewer fsyncs on batch writes
--   PRAGMA synchronous = NORMAL;        -- WAL mode: crash-safe enough with high throughput
--   PRAGMA foreign_keys = ON;           -- cascade deletes (removing a file clears its faces)
--   PRAGMA busy_timeout = 5000;         -- tolerate short lock contention
-- =============================================================================

-- 1. Index metadata: pins profile, embedding dim and model hashes so indexes
--    built with different models can never be silently mixed.
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY NOT NULL,
    value TEXT NOT NULL
);
-- Keys written by the application:
--   'schema_version'   -> '1'
--   'profile_name'     -> e.g. 'sface' or 'buffalo_l'
--   'embedding_dim'    -> e.g. '128' or '512'
--   'det_model_sha256' -> SHA-256 hex of the detector ONNX file
--   'rec_model_sha256' -> SHA-256 hex of the recognizer ONNX file

-- 2. File scan state: incremental indexing and resumable runs.
CREATE TABLE IF NOT EXISTS files (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    path        TEXT    NOT NULL UNIQUE,             -- normalized file path
    size        INTEGER NOT NULL,                    -- file size in bytes
    mtime       INTEGER NOT NULL,                    -- modification time (Unix seconds)
    status      TEXT    NOT NULL                     -- 'pending' | 'done' | 'error'
                        CHECK (status IN ('pending', 'done', 'error')),
    error_msg   TEXT,                                -- failure reason when status='error'
    updated_at  INTEGER NOT NULL                     -- last write time (Unix seconds)
);

CREATE INDEX IF NOT EXISTS idx_files_status ON files (status);

-- 3. Face embeddings: L2-normalized f32 little-endian vectors, bbox, optional thumbnail.
CREATE TABLE IF NOT EXISTS faces (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id     INTEGER NOT NULL
                        REFERENCES files (id) ON DELETE CASCADE,
    face_index  INTEGER NOT NULL,                    -- 0-based face ordinal within the image
    bbox_x      REAL    NOT NULL,                    -- bbox in the EXIF-corrected image, top-left X
    bbox_y      REAL    NOT NULL,                    -- top-left Y
    bbox_w      REAL    NOT NULL,                    -- bbox width
    bbox_h      REAL    NOT NULL,                    -- bbox height
    det_score   REAL    NOT NULL,                    -- detection confidence [0.0, 1.0]
    embedding   BLOB    NOT NULL,                    -- L2-normalized f32 little-endian (dim * 4 bytes)
    thumb       BLOB                                 -- optional 112x112 aligned JPEG bytes
);

CREATE INDEX IF NOT EXISTS idx_faces_file_id ON faces (file_id);
