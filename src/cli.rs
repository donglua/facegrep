use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

/// Single-binary, CPU-only CLI tool for indexing and searching faces in local images.
#[derive(Debug, Parser)]
#[command(name = "facegrep", version, about, propagate_version = true)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Scan a directory of images and build or incrementally update a face index.
    Index(IndexArgs),
    /// Search the face index for faces matching the query image.
    Search(SearchArgs),
    /// Display index metadata, model profile info, and face/file statistics.
    Info(InfoArgs),
    /// Manage ONNX model weights (fetch open-licensed default models).
    Models(ModelsArgs),
}

#[derive(Debug, Args)]
pub struct IndexArgs {
    /// Root directory containing images to scan recursively.
    pub dir: PathBuf,

    /// Path to the SQLite index database file.
    #[arg(long, default_value = "faces.db")]
    pub db: PathBuf,

    /// Built-in profile name ("sface", "buffalo_l") or path to a custom .toml file.
    #[arg(long, default_value = "sface")]
    pub profile: String,

    /// Remove records from the index whose source files no longer exist on disk.
    #[arg(long, default_value_t = false)]
    pub prune: bool,

    /// Store 112x112 aligned JPEG face thumbnails inside SQLite for fast grid rendering.
    #[arg(long, default_value_t = false)]
    pub store_thumbs: bool,

    /// Override directory where ONNX model files are located.
    #[arg(long)]
    pub models_dir: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct SearchArgs {
    /// Path to the query image containing the target face.
    pub image: PathBuf,

    /// Path to the SQLite index database file.
    #[arg(long, default_value = "faces.db")]
    pub db: PathBuf,

    /// Built-in profile name or path to a custom .toml file (must match the index).
    #[arg(long)]
    pub profile: Option<String>,

    /// Maximum number of matches to return.
    #[arg(long, default_value_t = 10)]
    pub top: usize,

    /// Minimum cosine similarity threshold (overrides profile default if specified).
    #[arg(long)]
    pub threshold: Option<f32>,

    /// 0-based index of the face to use when the query image contains multiple faces.
    /// Defaults to the largest detected face when omitted.
    #[arg(long)]
    pub face_index: Option<usize>,

    /// Optional output path to save a side-by-side numbered comparison grid image.
    #[arg(long)]
    pub out: Option<PathBuf>,

    /// Print search results as machine-readable JSON to stdout.
    #[arg(long, default_value_t = false)]
    pub json: bool,

    /// Override directory where ONNX model files are located.
    #[arg(long)]
    pub models_dir: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct InfoArgs {
    /// Path to the SQLite index database file.
    #[arg(long, default_value = "faces.db")]
    pub db: PathBuf,
}

#[derive(Debug, Args)]
pub struct ModelsArgs {
    #[command(subcommand)]
    pub command: ModelsCommand,
}

#[derive(Debug, Subcommand)]
pub enum ModelsCommand {
    /// Download open-licensed ONNX models declared in a profile.
    Fetch(ModelsFetchArgs),
}

#[derive(Debug, Args)]
pub struct ModelsFetchArgs {
    /// Profile name or path to custom .toml whose models should be downloaded.
    #[arg(long, default_value = "sface")]
    pub profile: String,

    /// Destination directory for downloaded ONNX models (defaults to OS cache dir).
    #[arg(long)]
    pub models_dir: Option<PathBuf>,

    /// Re-download model files even if they already exist locally.
    #[arg(long, default_value_t = false)]
    pub force: bool,
}
