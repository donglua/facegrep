mod align;
mod cli;
mod pipeline;
mod profile;
mod store;

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use anyhow::{anyhow, bail, Context, Result};
use clap::Parser;
use directories::ProjectDirs;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::{self, FilterType};
use image::{Rgb, RgbImage};
use sha2::{Digest, Sha256};
use walkdir::WalkDir;

use crate::cli::{Cli, Commands, IndexArgs, InfoArgs, ModelsCommand, ModelsFetchArgs, SearchArgs};
use crate::pipeline::FacePipeline;
use crate::profile::Profile;
use crate::store::{IndexMeta, NewFace, SearchHit, SqliteStore, VectorIndex};

const SCHEMA_VERSION: u32 = 1;
const IMAGE_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"];

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Index(args) => run_index(args),
        Commands::Search(args) => run_search(args),
        Commands::Info(args) => run_info(args),
        Commands::Models(models) => match models.command {
            ModelsCommand::Fetch(args) => run_models_fetch(args),
        },
    }
}

fn resolve_models_dir(override_dir: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(dir) = override_dir {
        return Ok(dir);
    }
    let dirs = ProjectDirs::from("io", "donglua", "facegrep")
        .ok_or_else(|| anyhow!("failed to determine OS cache directory; pass --models-dir"))?;
    Ok(dirs.cache_dir().join("models"))
}

fn sha256_file(path: &Path) -> Result<(u64, String)> {
    let mut file = File::open(path)
        .with_context(|| format!("failed to open file for SHA-256: {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total_bytes = 0u64;

    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total_bytes += n as u64;
    }

    Ok((total_bytes, hex::encode(hasher.finalize())))
}

fn ensure_models_present_and_hash(profile: &Profile, models_dir: &Path) -> Result<(String, String)> {
    let det_path = profile.detector_model_path(models_dir);
    let rec_path = profile.recognizer_model_path(models_dir);

    for (role, path, url) in [
        ("detector", &det_path, &profile.detector.download_url),
        ("recognizer", &rec_path, &profile.recognizer.download_url),
    ] {
        if !path.is_file() {
            if url.is_some() {
                bail!(
                    "missing {} model for profile '{}': {}\nRun `facegrep models fetch --profile {}` first, or pass --models-dir.",
                    role,
                    profile.name,
                    path.display(),
                    profile.name
                );
            } else {
                bail!(
                    "missing {} model for profile '{}': {}\n{}\nPlace the required ONNX files in {} or pass --models-dir.",
                    role,
                    profile.name,
                    path.display(),
                    profile.license_note,
                    models_dir.display()
                );
            }
        }
    }

    let (_, det_sha) = sha256_file(&det_path)?;
    let (_, rec_sha) = sha256_file(&rec_path)?;
    Ok((det_sha, rec_sha))
}

fn is_supported_image(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| IMAGE_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

fn encode_jpeg_thumb(img: &RgbImage) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    let mut encoder = JpegEncoder::new_with_quality(&mut buf, 85);
    encoder.encode_image(img)?;
    Ok(buf)
}

fn run_index(args: IndexArgs) -> Result<()> {
    if !args.dir.is_dir() {
        bail!(
            "input directory does not exist or is not a directory: {}",
            args.dir.display()
        );
    }

    let profile = Profile::load(&args.profile)?;
    let models_dir = resolve_models_dir(args.models_dir)?;
    let (det_sha, rec_sha) = ensure_models_present_and_hash(&profile, &models_dir)?;

    let mut store = SqliteStore::open(&args.db)?;

    match store.read_meta()? {
        Some(existing) => {
            if existing.profile_name != profile.name
                || existing.embedding_dim != profile.recognizer.embedding_dim
            {
                bail!(
                    "index '{}' was built with profile '{}' (dim={}), cannot update with '{}' (dim={})",
                    args.db.display(),
                    existing.profile_name,
                    existing.embedding_dim,
                    profile.name,
                    profile.recognizer.embedding_dim
                );
            }
            if existing.det_model_sha256 != det_sha || existing.rec_model_sha256 != rec_sha {
                bail!(
                    "model weight checksum mismatch against existing index '{}'; rebuild the index or use matching model files",
                    args.db.display()
                );
            }
        }
        None => {
            let meta = IndexMeta {
                schema_version: SCHEMA_VERSION,
                profile_name: profile.name.clone(),
                embedding_dim: profile.recognizer.embedding_dim,
                det_model_sha256: det_sha,
                rec_model_sha256: rec_sha,
            };
            store.write_meta(&meta)?;
        }
    }

    if args.prune {
        let pruned = store.prune_missing_files()?;
        eprintln!("pruned {pruned} missing file record(s)");
    }

    let mut pipeline = FacePipeline::load(profile, &models_dir)?;

    let mut scanned = 0usize;
    let mut indexed = 0usize;
    let mut skipped = 0usize;
    let mut errors = 0usize;
    let mut total_faces = 0usize;

    for entry in WalkDir::new(&args.dir).follow_links(false) {
        let entry = match entry {
            Ok(e) => e,
            Err(err) => {
                eprintln!("warning: failed to traverse directory entry: {err}");
                continue;
            }
        };

        if !entry.file_type().is_file() || !is_supported_image(entry.path()) {
            continue;
        }

        scanned += 1;
        let canonical_path =
            fs::canonicalize(entry.path()).unwrap_or_else(|_| entry.path().to_path_buf());
        let path_str = canonical_path.to_string_lossy().to_string();

        let metadata = match fs::metadata(&canonical_path) {
            Ok(m) => m,
            Err(err) => {
                eprintln!("warning: failed to stat '{}': {err}", canonical_path.display());
                errors += 1;
                continue;
            }
        };

        let size = metadata.len();
        let mtime = metadata
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);

        if store.is_file_up_to_date(&path_str, size, mtime)? {
            skipped += 1;
            continue;
        }

        match pipeline.process_image(&canonical_path) {
            Ok(extracted_faces) => {
                let mut new_faces = Vec::with_capacity(extracted_faces.len());
                for (face_index, face) in extracted_faces.into_iter().enumerate() {
                    let thumb = if args.store_thumbs {
                        Some(encode_jpeg_thumb(&face.aligned_crop)?)
                    } else {
                        None
                    };
                    new_faces.push(NewFace {
                        face_index,
                        bbox: face.bbox,
                        det_score: face.score,
                        embedding: face.embedding,
                        thumb,
                    });
                }

                total_faces += new_faces.len();
                store.upsert_file_faces(&path_str, size, mtime, &new_faces)?;
                indexed += 1;
            }
            Err(err) => {
                let msg = format!("{err:#}");
                eprintln!("warning: failed to process '{}': {msg}", canonical_path.display());
                store.mark_file_error(&path_str, size, mtime, &msg)?;
                errors += 1;
            }
        }
    }

    println!(
        "done: scanned={scanned}, indexed={indexed}, skipped={skipped}, errors={errors}, faces_added={total_faces}"
    );
    Ok(())
}

fn run_search(args: SearchArgs) -> Result<()> {
    if !args.image.is_file() {
        bail!("query image not found: {}", args.image.display());
    }

    let store = SqliteStore::open(&args.db)?;
    let meta = store.read_meta()?.ok_or_else(|| {
        anyhow!(
            "index '{}' is empty or uninitialized; run `facegrep index` first",
            args.db.display()
        )
    })?;

    let profile_spec = args.profile.as_deref().unwrap_or(&meta.profile_name);
    let profile = Profile::load(profile_spec)?;

    if profile.name != meta.profile_name || profile.recognizer.embedding_dim != meta.embedding_dim {
        bail!(
            "profile mismatch: index '{}' uses '{}' (dim={}), but requested '{}' (dim={})",
            args.db.display(),
            meta.profile_name,
            meta.embedding_dim,
            profile.name,
            profile.recognizer.embedding_dim
        );
    }

    let models_dir = resolve_models_dir(args.models_dir)?;
    let (det_sha, rec_sha) = ensure_models_present_and_hash(&profile, &models_dir)?;
    if det_sha != meta.det_model_sha256 || rec_sha != meta.rec_model_sha256 {
        bail!(
            "model weight checksum mismatch against index '{}'; please use the same ONNX weights used during indexing",
            args.db.display()
        );
    }

    let threshold = args
        .threshold
        .unwrap_or(profile.recognizer.default_match_threshold);
    let embedding_dim = profile.recognizer.embedding_dim;

    let mut pipeline = FacePipeline::load(profile, &models_dir)?;
    let query_faces = pipeline.process_image(&args.image)?;
    if query_faces.is_empty() {
        bail!("no face detected in query image: {}", args.image.display());
    }

    let selected_idx = match args.face_index {
        Some(idx) => {
            if idx >= query_faces.len() {
                bail!(
                    "--face-index {} out of range (detected {} face(s) in '{}')",
                    idx,
                    query_faces.len(),
                    args.image.display()
                );
            }
            idx
        }
        None => {
            let (best_idx, _) = query_faces
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    let area_a = a.bbox.w * a.bbox.h;
                    let area_b = b.bbox.w * b.bbox.h;
                    area_a.total_cmp(&area_b)
                })
                .expect("query_faces is non-empty");

            if query_faces.len() > 1 {
                eprintln!(
                    "note: detected {} faces in query image; using largest face #{} (pass --face-index to override)",
                    query_faces.len(),
                    best_idx
                );
            }
            best_idx
        }
    };

    let query_face = &query_faces[selected_idx];
    let index = store.load_brute_force_index(embedding_dim)?;
    let raw_matches = index.search(&query_face.embedding, args.top, threshold);
    let hits = store.resolve_hits(&raw_matches)?;

    if let Some(out_path) = &args.out {
        render_comparison_grid(&query_face.aligned_crop, &hits, &store, out_path)?;
        eprintln!("saved comparison grid to {}", out_path.display());
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&hits)?);
    } else if hits.is_empty() {
        println!("no matches found (threshold >= {:.3})", threshold);
    } else {
        println!("{:<4} {:<8} {:<6} {}", "RANK", "SCORE", "FACE#", "FILE");
        for (i, hit) in hits.iter().enumerate() {
            println!(
                "{:<4} {:<8.4} {:<6} {}",
                i + 1,
                hit.similarity,
                hit.face_index,
                hit.file_path
            );
        }
    }

    Ok(())
}

fn load_hit_tile(hit: &SearchHit, store: &SqliteStore, tile_size: u32) -> Result<RgbImage> {
    if let Some(thumb_bytes) = store.read_thumb(hit.face_id)? {
        let img = image::load_from_memory(&thumb_bytes)?.to_rgb8();
        if img.width() == tile_size && img.height() == tile_size {
            return Ok(img);
        }
        return Ok(imageops::resize(
            &img,
            tile_size,
            tile_size,
            FilterType::Triangle,
        ));
    }

    let full = FacePipeline::decode_and_orient(Path::new(&hit.file_path))?;
    let x = hit.bbox.x.max(0.0).floor() as u32;
    let y = hit.bbox.y.max(0.0).floor() as u32;
    let w = (hit.bbox.w.ceil() as u32)
        .max(1)
        .min(full.width().saturating_sub(x).max(1));
    let h = (hit.bbox.h.ceil() as u32)
        .max(1)
        .min(full.height().saturating_sub(y).max(1));
    let cropped = imageops::crop_imm(&full, x, y, w, h).to_image();
    Ok(imageops::resize(
        &cropped,
        tile_size,
        tile_size,
        FilterType::Triangle,
    ))
}

fn render_comparison_grid(
    query_crop: &RgbImage,
    hits: &[SearchHit],
    store: &SqliteStore,
    out_path: &Path,
) -> Result<()> {
    let tile = 112u32;
    let pad = 8u32;
    let total_tiles = 1 + hits.len() as u32;
    let cols = total_tiles.min(6);
    let rows = total_tiles.div_ceil(cols);

    let canvas_w = cols * tile + (cols + 1) * pad;
    let canvas_h = rows * tile + (rows + 1) * pad;
    let mut canvas = RgbImage::from_pixel(canvas_w, canvas_h, Rgb([24, 24, 24]));

    let query_tile = if query_crop.width() == tile && query_crop.height() == tile {
        query_crop.clone()
    } else {
        imageops::resize(query_crop, tile, tile, FilterType::Triangle)
    };
    imageops::overlay(&mut canvas, &query_tile, pad as i64, pad as i64);

    for (idx, hit) in hits.iter().enumerate() {
        let slot = (idx + 1) as u32;
        let col = slot % cols;
        let row = slot / cols;
        let x = pad + col * (tile + pad);
        let y = pad + row * (tile + pad);

        match load_hit_tile(hit, store, tile) {
            Ok(tile_img) => imageops::overlay(&mut canvas, &tile_img, x as i64, y as i64),
            Err(err) => {
                eprintln!(
                    "warning: failed to render thumbnail for '{}': {err}",
                    hit.file_path
                );
            }
        }
    }

    canvas
        .save(out_path)
        .with_context(|| format!("failed to save comparison grid to {}", out_path.display()))?;
    Ok(())
}

fn run_info(args: InfoArgs) -> Result<()> {
    if !args.db.is_file() {
        bail!("index database not found: {}", args.db.display());
    }

    let store = SqliteStore::open(&args.db)?;
    let stats = store.stats()?;
    let meta = store.read_meta()?;

    println!("Database:      {}", args.db.display());
    println!("Profile:       {}", stats.profile_name);
    println!("Embedding dim: {}", stats.embedding_dim);
    println!(
        "Files:         {} total ({} done, {} error)",
        stats.total_files, stats.done_files, stats.error_files
    );
    println!("Faces:         {}", stats.total_faces);
    if let Some(m) = meta {
        println!("Schema:        v{}", m.schema_version);
        println!("Det SHA-256:   {}", m.det_model_sha256);
        println!("Rec SHA-256:   {}", m.rec_model_sha256);
    }
    Ok(())
}

fn download_model_file(url: &str, dest: &Path, force: bool) -> Result<()> {
    if dest.is_file() && !force {
        let (bytes, sha) = sha256_file(dest)?;
        println!(
            "exists   {} ({:.2} MiB)  sha256={}",
            dest.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default(),
            bytes as f64 / (1024.0 * 1024.0),
            sha
        );
        return Ok(());
    }

    eprintln!("fetching {} -> {}", url, dest.display());
    let response = ureq::get(url)
        .call()
        .map_err(|err| anyhow!("HTTP request failed for {}: {}", url, err))?;

    let tmp_path = dest.with_extension("onnx.part");
    let mut reader = response.into_reader();
    let mut out_file = File::create(&tmp_path)
        .with_context(|| format!("failed to create temp file: {}", tmp_path.display()))?;

    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total_bytes = 0u64;

    loop {
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("network read error while downloading {}", url))?;
        if n == 0 {
            break;
        }
        out_file.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
        total_bytes += n as u64;
    }

    out_file.flush()?;
    drop(out_file);
    fs::rename(&tmp_path, dest).with_context(|| {
        format!(
            "failed to move downloaded model from {} to {}",
            tmp_path.display(),
            dest.display()
        )
    })?;

    let sha = hex::encode(hasher.finalize());
    println!(
        "fetched  {} ({:.2} MiB)  sha256={}",
        dest.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default(),
        total_bytes as f64 / (1024.0 * 1024.0),
        sha
    );
    Ok(())
}

fn run_models_fetch(args: ModelsFetchArgs) -> Result<()> {
    let profile = Profile::load(&args.profile)?;
    let models_dir = resolve_models_dir(args.models_dir)?;

    let det_url = profile.detector.download_url.as_deref();
    let rec_url = profile.recognizer.download_url.as_deref();

    if det_url.is_none() || rec_url.is_none() {
        bail!(
            "profile '{}' does not provide automatic download URLs.\n{}\nExpected model files in {}:\n  - {}\n  - {}",
            profile.name,
            profile.license_note,
            models_dir.display(),
            profile.detector.model_filename,
            profile.recognizer.model_filename
        );
    }

    fs::create_dir_all(&models_dir)
        .with_context(|| format!("failed to create models directory: {}", models_dir.display()))?;

    let det_dest = profile.detector_model_path(&models_dir);
    let rec_dest = profile.recognizer_model_path(&models_dir);

    println!("Models dir: {}", models_dir.display());
    download_model_file(det_url.expect("checked above"), &det_dest, args.force)?;
    download_model_file(rec_url.expect("checked above"), &rec_dest, args.force)?;

    io::stdout().flush()?;
    Ok(())
}
