use std::collections::HashMap;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};

pub const SCHEMA_SQL: &str = include_str!("../sql/schema.sql");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileStatus {
    Pending,
    Done,
    Error,
}

impl FileStatus {
    #[allow(dead_code)]
    fn as_str(self) -> &'static str {
        match self {
            FileStatus::Pending => "pending",
            FileStatus::Done => "done",
            FileStatus::Error => "error",
        }
    }

    #[allow(dead_code)]
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "pending" => Ok(FileStatus::Pending),
            "done" => Ok(FileStatus::Done),
            "error" => Ok(FileStatus::Error),
            other => bail!("unknown file status: {other}"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct IndexMeta {
    pub schema_version: u32,
    pub profile_name: String,
    pub embedding_dim: usize,
    pub det_model_sha256: String,
    pub rec_model_sha256: String,
}

#[derive(Debug, Clone)]
pub struct FileRecord {
    pub id: i64,
    pub path: String,
    pub size: u64,
    pub mtime: i64,
    pub status: FileStatus,
    pub error_msg: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BBox {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

#[derive(Debug, Clone)]
pub struct NewFace {
    pub face_index: usize,
    pub bbox: BBox,
    pub det_score: f32,
    /// L2-normalized embedding vector.
    pub embedding: Vec<f32>,
    /// Optional 112x112 JPEG thumbnail bytes.
    pub thumb: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchHit {
    pub face_id: i64,
    pub file_path: String,
    pub face_index: usize,
    pub bbox: BBox,
    pub similarity: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct IndexStats {
    pub profile_name: String,
    pub embedding_dim: usize,
    pub total_files: usize,
    pub done_files: usize,
    pub error_files: usize,
    pub total_faces: usize,
}

/// Abstract vector retrieval interface.
/// v0.1 ships `BruteForceIndex`; future versions can plug in `usearch` HNSW without touching SQLite schema.
pub trait VectorIndex: Send + Sync {
    fn dim(&self) -> usize;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Search top-K face IDs whose cosine similarity >= `threshold`.
    /// Expects `query` to be L2-normalized.
    fn search(&self, query: &[f32], top_k: usize, threshold: f32) -> Vec<(i64, f32)>;
}

/// Contiguous in-memory brute-force dot-product index accelerated with Rayon.
pub struct BruteForceIndex {
    dim: usize,
    face_ids: Vec<i64>,
    /// Flattened L2-normalized f32 vectors of length `face_ids.len() * dim`.
    vectors: Vec<f32>,
}

impl BruteForceIndex {
    pub fn new(dim: usize, face_ids: Vec<i64>, vectors: Vec<f32>) -> Result<Self> {
        if dim == 0 {
            bail!("embedding dimension must be greater than 0");
        }
        let expected_len = face_ids
            .len()
            .checked_mul(dim)
            .context("embedding vector buffer size overflow")?;
        if vectors.len() != expected_len {
            bail!(
                "vectors length mismatch: got {}, expected {} ({} faces * {} dim)",
                vectors.len(),
                expected_len,
                face_ids.len(),
                dim
            );
        }
        Ok(Self {
            dim,
            face_ids,
            vectors,
        })
    }
}

impl VectorIndex for BruteForceIndex {
    fn dim(&self) -> usize {
        self.dim
    }
    fn len(&self) -> usize {
        self.face_ids.len()
    }
    fn search(&self, query: &[f32], top_k: usize, threshold: f32) -> Vec<(i64, f32)> {
        if query.len() != self.dim || top_k == 0 || self.face_ids.is_empty() {
            return Vec::new();
        }
        let dim = self.dim;
        let mut matches: Vec<(i64, f32)> = self
            .face_ids
            .par_iter()
            .zip(self.vectors.par_chunks_exact(dim))
            .filter_map(|(&face_id, vec)| {
                let mut dot = 0.0f32;
                for i in 0..dim {
                    dot += query[i] * vec[i];
                }
                if dot >= threshold {
                    Some((face_id, dot))
                } else {
                    None
                }
            })
            .collect();

        matches.sort_by(|a, b| b.1.total_cmp(&a.1));
        matches.truncate(top_k);
        matches
    }
}

fn current_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn serialize_embedding(embedding: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(embedding.len() * 4);
    for &val in embedding {
        bytes.extend_from_slice(&val.to_le_bytes());
    }
    bytes
}

fn deserialize_embedding_into(blob: &[u8], expected_dim: usize, out: &mut Vec<f32>) -> Result<()> {
    let expected_bytes = expected_dim
        .checked_mul(4)
        .context("expected embedding byte size overflow")?;
    if blob.len() != expected_bytes {
        bail!(
            "embedding blob length mismatch: got {} bytes, expected {} bytes (dim={})",
            blob.len(),
            expected_bytes,
            expected_dim
        );
    }
    for chunk in blob.chunks_exact(4) {
        let arr: [u8; 4] = chunk.try_into().expect("chunk size is exactly 4");
        out.push(f32::from_le_bytes(arr));
    }
    Ok(())
}

/// SQLite-backed Source of Truth for files, faces, and index metadata.
pub struct SqliteStore {
    conn: Connection,
}

impl SqliteStore {
    /// Open or create the SQLite database, apply WAL PRAGMAs, and initialize schema.
    pub fn open(path: &Path) -> Result<Self> {
        let conn = Connection::open(path)
            .with_context(|| format!("failed to open SQLite database: {}", path.display()))?;

        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;",
        )
        .context("failed to apply SQLite PRAGMAs")?;

        conn.execute_batch(SCHEMA_SQL)
            .context("failed to initialize SQLite schema")?;
        Ok(Self { conn })
    }

    pub fn read_meta(&self) -> Result<Option<IndexMeta>> {
        let mut stmt = self
            .conn
            .prepare("SELECT key, value FROM meta")
            .context("failed to prepare meta query")?;
        let rows = stmt
            .query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })
            .context("failed to query meta table")?;
        let mut map = HashMap::new();
        for row in rows {
            let (k, v) = row.context("failed to read meta row")?;
            map.insert(k, v);
        }
        let Some(profile_name) = map.remove("profile_name") else {
            return Ok(None);
        };
        let schema_version = map
            .remove("schema_version")
            .ok_or_else(|| anyhow::anyhow!("missing 'schema_version' in meta table"))?
            .parse::<u32>()
            .context("invalid 'schema_version' in meta table")?;
        let embedding_dim = map
            .remove("embedding_dim")
            .ok_or_else(|| anyhow::anyhow!("missing 'embedding_dim' in meta table"))?
            .parse::<usize>()
            .context("invalid 'embedding_dim' in meta table")?;
        let det_model_sha256 = map.remove("det_model_sha256").unwrap_or_default();
        let rec_model_sha256 = map.remove("rec_model_sha256").unwrap_or_default();
        Ok(Some(IndexMeta {
            schema_version,
            profile_name,
            embedding_dim,
            det_model_sha256,
            rec_model_sha256,
        }))
    }

    pub fn write_meta(&mut self, meta: &IndexMeta) -> Result<()> {
        let tx = self
            .conn
            .transaction()
            .context("failed to begin transaction for write_meta")?;

        {
            let mut stmt = tx
                .prepare(
                    "INSERT INTO meta (key, value) VALUES (?1, ?2)
                     ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                )
                .context("failed to prepare meta upsert")?;
            let entries = [
                ("schema_version", meta.schema_version.to_string()),
                ("profile_name", meta.profile_name.clone()),
                ("embedding_dim", meta.embedding_dim.to_string()),
                ("det_model_sha256", meta.det_model_sha256.clone()),
                ("rec_model_sha256", meta.rec_model_sha256.clone()),
            ];
            for (key, value) in entries {
                stmt.execute(params![key, value])
                    .with_context(|| format!("failed to upsert meta key '{key}'"))?;
            }
        }

        tx.commit()
            .context("failed to commit meta transaction")?;
        Ok(())
    }

    /// Check whether a file with identical `(path, size, mtime)` is already indexed with status='done'.
    pub fn is_file_up_to_date(&self, path: &str, size: u64, mtime: i64) -> Result<bool> {
        let size_i64 = i64::try_from(size).context("file size exceeds i64 range")?;
        let exists: Option<i64> = self
            .conn
            .query_row(
                "SELECT 1 FROM files
                 WHERE path = ?1 AND size = ?2 AND mtime = ?3 AND status = 'done'
                 LIMIT 1",
                params![path, size_i64, mtime],
                |row| row.get(0),
            )
            .optional()
            .with_context(|| format!("failed to check up-to-date status for '{path}'"))?;
        Ok(exists.is_some())
    }

    /// Insert or replace a file record and its extracted faces inside a single transaction.
    pub fn upsert_file_faces(
        &mut self,
        path: &str,
        size: u64,
        mtime: i64,
        faces: &[NewFace],
    ) -> Result<()> {
        let size_i64 = i64::try_from(size).context("file size exceeds i64 range")?;
        let now = current_unix_secs();
        let tx = self
            .conn
            .transaction()
            .context("failed to begin transaction for upsert_file_faces")?;

        tx.execute(
            "INSERT INTO files (path, size, mtime, status, error_msg, updated_at)
             VALUES (?1, ?2, ?3, 'done', NULL, ?4)
             ON CONFLICT(path) DO UPDATE SET
                 size = excluded.size,
                 mtime = excluded.mtime,
                 status = 'done',
                 error_msg = NULL,
                 updated_at = excluded.updated_at",
            params![path, size_i64, mtime, now],
        )
        .with_context(|| format!("failed to upsert file record for '{path}'"))?;
        let file_id: i64 = tx
            .query_row(
                "SELECT id FROM files WHERE path = ?1",
                params![path],
                |row| row.get(0),
            )
            .with_context(|| format!("failed to retrieve file id for '{path}'"))?;

        tx.execute("DELETE FROM faces WHERE file_id = ?1", params![file_id])
            .with_context(|| format!("failed to clear existing faces for '{path}'"))?;
        if !faces.is_empty() {
            let mut stmt = tx
                .prepare(
                    "INSERT INTO faces (
                         file_id, face_index, bbox_x, bbox_y, bbox_w, bbox_h, det_score, embedding, thumb
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                )
                .context("failed to prepare face insert statement")?;
            for face in faces {
                let face_index_i64 =
                    i64::try_from(face.face_index).context("face_index exceeds i64 range")?;
                let blob = serialize_embedding(&face.embedding);
                stmt.execute(params![
                    file_id,
                    face_index_i64,
                    face.bbox.x as f64,
                    face.bbox.y as f64,
                    face.bbox.w as f64,
                    face.bbox.h as f64,
                    face.det_score as f64,
                    blob,
                    face.thumb.as_deref(),
                ])
                .with_context(|| {
                    format!("failed to insert face #{} for '{path}'", face.face_index)
                })?;
            }
        }

        tx.commit()
            .with_context(|| format!("failed to commit upsert_file_faces for '{path}'"))?;
        Ok(())
    }

    /// Mark a file as status='error' with diagnostic message.
    pub fn mark_file_error(
        &mut self,
        path: &str,
        size: u64,
        mtime: i64,
        error_msg: &str,
    ) -> Result<()> {
        let size_i64 = i64::try_from(size).context("file size exceeds i64 range")?;
        let now = current_unix_secs();
        let tx = self
            .conn
            .transaction()
            .context("failed to begin transaction for mark_file_error")?;

        tx.execute(
            "INSERT INTO files (path, size, mtime, status, error_msg, updated_at)
             VALUES (?1, ?2, ?3, 'error', ?4, ?5)
             ON CONFLICT(path) DO UPDATE SET
                 size = excluded.size,
                 mtime = excluded.mtime,
                 status = 'error',
                 error_msg = excluded.error_msg,
                 updated_at = excluded.updated_at",
            params![path, size_i64, mtime, error_msg, now],
        )
        .with_context(|| format!("failed to mark file error for '{path}'"))?;

        tx.commit()
            .with_context(|| format!("failed to commit mark_file_error for '{path}'"))?;
        Ok(())
    }

    /// Remove file records (and cascaded faces) whose paths no longer exist on disk.
    pub fn prune_missing_files(&mut self) -> Result<usize> {
        let missing_ids: Vec<i64> = {
            let mut stmt = self
                .conn
                .prepare("SELECT id, path FROM files")
                .context("failed to prepare files query for pruning")?;
            let rows = stmt
                .query_map([], |row| {
                    Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
                })
                .context("failed to query files for pruning")?;
            let mut missing = Vec::new();
            for row in rows {
                let (id, path) = row.context("failed to read file row during prune")?;
                if !Path::new(&path).exists() {
                    missing.push(id);
                }
            }
            missing
        };
        if missing_ids.is_empty() {
            return Ok(0);
        }
        let tx = self
            .conn
            .transaction()
            .context("failed to begin transaction for prune_missing_files")?;
        let mut deleted = 0usize;
        {
            let mut stmt = tx
                .prepare("DELETE FROM files WHERE id = ?1")
                .context("failed to prepare delete statement for pruning")?;
            for id in missing_ids {
                deleted += stmt
                    .execute(params![id])
                    .with_context(|| format!("failed to delete missing file id {id}"))?;
            }
        }

        tx.commit()
            .context("failed to commit prune_missing_files transaction")?;
        Ok(deleted)
    }

    /// Load all normalized embeddings into a `BruteForceIndex`.
    pub fn load_brute_force_index(&self, expected_dim: usize) -> Result<BruteForceIndex> {
        if expected_dim == 0 {
            bail!("expected_dim must be greater than 0");
        }
        let mut stmt = self
            .conn
            .prepare("SELECT id, embedding FROM faces ORDER BY id")
            .context("failed to prepare faces query for loading index")?;
        let rows = stmt
            .query_map([], |row| {
                Ok((row.get::<_, i64>(0)?, row.get::<_, Vec<u8>>(1)?))
            })
            .context("failed to query faces table")?;
        let mut face_ids = Vec::new();
        let mut vectors = Vec::new();
        for row in rows {
            let (id, blob) = row.context("failed to read face row")?;
            deserialize_embedding_into(&blob, expected_dim, &mut vectors)
                .with_context(|| format!("invalid embedding BLOB for face id {id}"))?;
            face_ids.push(id);
        }

        BruteForceIndex::new(expected_dim, face_ids, vectors)
    }

    /// Resolve raw `(face_id, similarity)` pairs into full `SearchHit` metadata.
    pub fn resolve_hits(&self, matches: &[(i64, f32)]) -> Result<Vec<SearchHit>> {
        if matches.is_empty() {
            return Ok(Vec::new());
        }
        let mut stmt = self
            .conn
            .prepare(
                "SELECT f.path, fc.face_index, fc.bbox_x, fc.bbox_y, fc.bbox_w, fc.bbox_h
                 FROM faces fc
                 INNER JOIN files f ON fc.file_id = f.id
                 WHERE fc.id = ?1",
            )
            .context("failed to prepare resolve_hits query")?;
        let mut hits = Vec::with_capacity(matches.len());
        for &(face_id, similarity) in matches {
            let hit_opt = stmt
                .query_row(params![face_id], |row| {
                    let file_path: String = row.get(0)?;
                    let face_index_i64: i64 = row.get(1)?;
                    let bbox_x: f64 = row.get(2)?;
                    let bbox_y: f64 = row.get(3)?;
                    let bbox_w: f64 = row.get(4)?;
                    let bbox_h: f64 = row.get(5)?;
                    Ok((file_path, face_index_i64, bbox_x, bbox_y, bbox_w, bbox_h))
                })
                .optional()
                .with_context(|| format!("failed to resolve hit for face id {face_id}"))?;
            if let Some((file_path, face_index_i64, bbox_x, bbox_y, bbox_w, bbox_h)) = hit_opt {
                hits.push(SearchHit {
                    face_id,
                    file_path,
                    face_index: usize::try_from(face_index_i64).unwrap_or(0),
                    bbox: BBox {
                        x: bbox_x as f32,
                        y: bbox_y as f32,
                        w: bbox_w as f32,
                        h: bbox_h as f32,
                    },
                    similarity,
                });
            }
        }
        Ok(hits)
    }

    /// Read optional stored JPEG thumbnail bytes for a face ID.
    pub fn read_thumb(&self, face_id: i64) -> Result<Option<Vec<u8>>> {
        let thumb = self
            .conn
            .query_row(
                "SELECT thumb FROM faces WHERE id = ?1",
                params![face_id],
                |row| row.get::<_, Option<Vec<u8>>>(0),
            )
            .optional()
            .with_context(|| format!("failed to read thumbnail for face id {face_id}"))?
            .flatten();
        Ok(thumb)
    }

    pub fn stats(&self) -> Result<IndexStats> {
        let (total_files, done_files, error_files): (i64, i64, i64) = self
            .conn
            .query_row(
                "SELECT
                     COUNT(*),
                     COALESCE(SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END), 0),
                     COALESCE(SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END), 0)
                 FROM files",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .context("failed to query file statistics")?;
        let total_faces: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM faces", [], |row| row.get(0))
            .context("failed to query face count")?;
        let (profile_name, embedding_dim) = match self.read_meta()? {
            Some(meta) => (meta.profile_name, meta.embedding_dim),
            None => (String::new(), 0),
        };
        Ok(IndexStats {
            profile_name,
            embedding_dim,
            total_files: usize::try_from(total_files).unwrap_or(0),
            done_files: usize::try_from(done_files).unwrap_or(0),
            error_files: usize::try_from(error_files).unwrap_or(0),
            total_faces: usize::try_from(total_faces).unwrap_or(0),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let path = std::env::temp_dir().join(format!("facegrep_store_{prefix}_{pid}_{id}"));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn normalize(v: Vec<f32>) -> Vec<f32> {
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.into_iter().map(|x| x / norm).collect()
    }

    #[test]
    fn open_enables_wal_and_meta_round_trips() {
        let dir = TempDir::new("meta");
        let db_path = dir.join("faces.db");
        let mut store = SqliteStore::open(&db_path).expect("open db");
        let mode: String = store
            .conn
            .query_row("PRAGMA journal_mode", [], |row| row.get(0))
            .expect("query journal_mode");
        assert_eq!(mode.to_ascii_lowercase(), "wal");
        assert!(store.read_meta().expect("read empty meta").is_none());
        let meta = IndexMeta {
            schema_version: 1,
            profile_name: "sface".to_string(),
            embedding_dim: 128,
            det_model_sha256: "det_hash_abc".to_string(),
            rec_model_sha256: "rec_hash_xyz".to_string(),
        };
        store.write_meta(&meta).expect("write meta");
        let loaded = store
            .read_meta()
            .expect("read meta")
            .expect("meta should exist");
        assert_eq!(loaded.schema_version, 1);
        assert_eq!(loaded.profile_name, "sface");
        assert_eq!(loaded.embedding_dim, 128);
        assert_eq!(loaded.det_model_sha256, "det_hash_abc");
        assert_eq!(loaded.rec_model_sha256, "rec_hash_xyz");
    }

    #[test]
    fn upsert_file_faces_stats_and_incremental_check() {
        let dir = TempDir::new("upsert");
        let db_path = dir.join("faces.db");
        let mut store = SqliteStore::open(&db_path).expect("open db");
        let emb1 = normalize(vec![1.0, 0.0, 0.0, 0.0]);
        let emb2 = normalize(vec![0.0, 1.0, 0.0, 0.0]);
        let faces = vec![
            NewFace {
                face_index: 0,
                bbox: BBox {
                    x: 10.0,
                    y: 20.0,
                    w: 30.0,
                    h: 40.0,
                },
                det_score: 0.95,
                embedding: emb1,
                thumb: Some(vec![0xFF, 0xD8, 0xFF]),
            },
            NewFace {
                face_index: 1,
                bbox: BBox {
                    x: 50.0,
                    y: 60.0,
                    w: 35.0,
                    h: 45.0,
                },
                det_score: 0.88,
                embedding: emb2,
                thumb: None,
            },
        ];

        store
            .upsert_file_faces("/tmp/photo.jpg", 12345, 1_700_000_000, &faces)
            .expect("upsert file faces");
        let stats = store.stats().expect("stats");
        assert_eq!(stats.total_files, 1);
        assert_eq!(stats.done_files, 1);
        assert_eq!(stats.error_files, 0);
        assert_eq!(stats.total_faces, 2);
        assert!(store
            .is_file_up_to_date("/tmp/photo.jpg", 12345, 1_700_000_000)
            .expect("up to date same"));
        assert!(!store
            .is_file_up_to_date("/tmp/photo.jpg", 12345, 1_700_000_001)
            .expect("up to date changed mtime"));
    }

    #[test]
    fn brute_force_search_and_resolve_hits() {
        let dir = TempDir::new("search");
        let db_path = dir.join("faces.db");
        let mut store = SqliteStore::open(&db_path).expect("open db");
        let q = normalize(vec![0.2, 0.4, 0.6, 0.8]);
        let other = normalize(vec![-0.8, 0.6, 0.0, 0.0]);
        let faces = vec![
            NewFace {
                face_index: 0,
                bbox: BBox {
                    x: 1.0,
                    y: 2.0,
                    w: 3.0,
                    h: 4.0,
                },
                det_score: 0.99,
                embedding: other,
                thumb: None,
            },
            NewFace {
                face_index: 1,
                bbox: BBox {
                    x: 5.0,
                    y: 6.0,
                    w: 7.0,
                    h: 8.0,
                },
                det_score: 0.97,
                embedding: q.clone(),
                thumb: None,
            },
        ];

        store
            .upsert_file_faces("/photos/group.jpg", 4096, 1_700_000_100, &faces)
            .expect("upsert");
        let index = store.load_brute_force_index(4).expect("load index");
        assert_eq!(index.len(), 2);
        assert_eq!(index.dim(), 4);
        let matches = index.search(&q, 5, 0.9);
        assert_eq!(matches.len(), 1);
        assert!(matches[0].1 > 0.999);
        let hits = store.resolve_hits(&matches).expect("resolve hits");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].file_path, "/photos/group.jpg");
        assert_eq!(hits[0].face_index, 1);
        assert!(hits[0].similarity > 0.999);
    }

    #[test]
    fn mark_file_error_sets_error_status() {
        let dir = TempDir::new("error");
        let db_path = dir.join("faces.db");
        let mut store = SqliteStore::open(&db_path).expect("open db");

        store
            .mark_file_error("/photos/corrupt.jpg", 100, 1_700_000_200, "decode failed")
            .expect("mark error");
        let stats = store.stats().expect("stats");
        assert_eq!(stats.total_files, 1);
        assert_eq!(stats.done_files, 0);
        assert_eq!(stats.error_files, 1);
        let status: String = store
            .conn
            .query_row(
                "SELECT status FROM files WHERE path = '/photos/corrupt.jpg'",
                [],
                |row| row.get(0),
            )
            .expect("query status");
        assert_eq!(status, "error");
    }

    #[test]
    fn prune_missing_files_removes_deleted_file_and_cascades() {
        let dir = TempDir::new("prune");
        let db_path = dir.join("faces.db");
        let img_path = dir.join("ephemeral.jpg");
        fs::write(&img_path, b"fake").expect("write dummy image");
        let img_str = img_path.to_string_lossy().to_string();
        let mut store = SqliteStore::open(&db_path).expect("open db");
        let faces = vec![NewFace {
            face_index: 0,
            bbox: BBox {
                x: 0.0,
                y: 0.0,
                w: 10.0,
                h: 10.0,
            },
            det_score: 0.9,
            embedding: normalize(vec![1.0, 0.0, 0.0, 0.0]),
            thumb: None,
        }];
        store
            .upsert_file_faces(&img_str, 4, 1_700_000_300, &faces)
            .expect("upsert");
        assert_eq!(
            store.prune_missing_files().expect("prune while exists"),
            0
        );

        fs::remove_file(&img_path).expect("delete dummy image");
        assert_eq!(
            store.prune_missing_files().expect("prune after delete"),
            1
        );
        let stats = store.stats().expect("stats after prune");
        assert_eq!(stats.total_files, 0);
        assert_eq!(stats.total_faces, 0);
    }
}
