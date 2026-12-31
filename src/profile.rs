use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

pub const BUILTIN_SFACE_TOML: &str = include_str!("../profiles/sface.toml");
pub const BUILTIN_BUFFALO_L_TOML: &str = include_str!("../profiles/buffalo_l.toml");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ColorOrder {
    Rgb,
    Bgr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DetectorKind {
    Yunet,
    Scrfd,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectorConfig {
    pub kind: DetectorKind,
    pub model_filename: String,
    pub download_url: Option<String>,
    pub input_size: [u32; 2],
    pub color_order: ColorOrder,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub score_threshold: f32,
    pub nms_threshold: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlignConfig {
    pub output_size: [u32; 2],
    pub template: [[f32; 2]; 5],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecognizerConfig {
    pub model_filename: String,
    pub download_url: Option<String>,
    pub input_size: [u32; 2],
    pub color_order: ColorOrder,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub embedding_dim: usize,
    pub default_match_threshold: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Profile {
    pub name: String,
    pub description: String,
    pub license_note: String,
    pub detector: DetectorConfig,
    pub align: AlignConfig,
    pub recognizer: RecognizerConfig,
}

impl Profile {
    /// Load a built-in profile by name ("sface", "buffalo_l") or from a custom TOML file path.
    pub fn load(name_or_path: &str) -> Result<Self> {
        let raw = match name_or_path {
            "sface" => BUILTIN_SFACE_TOML.to_string(),
            "buffalo_l" => BUILTIN_BUFFALO_L_TOML.to_string(),
            path => std::fs::read_to_string(path)
                .with_context(|| format!("failed to read custom profile file: {path}"))?,
        };
        let profile: Profile = toml::from_str(&raw)
            .with_context(|| format!("failed to parse profile TOML: {name_or_path}"))?;
        profile.validate()?;
        Ok(profile)
    }

    pub fn validate(&self) -> Result<()> {
        if self.recognizer.embedding_dim == 0 {
            bail!("profile '{}' has invalid embedding_dim = 0", self.name);
        }
        if self.align.output_size[0] == 0 || self.align.output_size[1] == 0 {
            bail!("profile '{}' has invalid align output_size", self.name);
        }
        Ok(())
    }

    pub fn detector_model_path(&self, models_dir: &Path) -> PathBuf {
        models_dir.join(&self.detector.model_filename)
    }

    pub fn recognizer_model_path(&self, models_dir: &Path) -> PathBuf {
        models_dir.join(&self.recognizer.model_filename)
    }
}
