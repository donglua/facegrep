use std::path::Path;

use anyhow::Result;
use image::RgbImage;
use ort::session::Session;

use crate::align::Landmarks5;
use crate::profile::Profile;
use crate::store::BBox;

#[derive(Debug, Clone)]
pub struct DetectedFace {
    pub bbox: BBox,
    pub score: f32,
    pub landmarks: Landmarks5,
}

#[derive(Debug, Clone)]
pub struct ExtractedFace {
    pub bbox: BBox,
    pub score: f32,
    pub landmarks: Landmarks5,
    /// L2-normalized embedding vector of length `profile.recognizer.embedding_dim`.
    pub embedding: Vec<f32>,
    /// Aligned 112x112 RGB face crop (used for optional thumbnail storage or grid rendering).
    pub aligned_crop: RgbImage,
}

/// End-to-end CPU inference pipeline:
/// image decode -> EXIF orientation fix -> face detection -> 5-point alignment -> embedding extraction.
pub struct FacePipeline {
    profile: Profile,
    det_session: Session,
    rec_session: Session,
}

impl FacePipeline {
    /// Load detector and recognizer ONNX sessions from `models_dir` using `profile`.
    pub fn load(profile: Profile, models_dir: &Path) -> Result<Self> {
        let _ = (profile, models_dir);
        todo!("initialize ort CPU sessions for detector and recognizer")
    }

    pub fn profile(&self) -> &Profile {
        &self.profile
    }

    /// Decode an image file and apply EXIF Orientation rotation/flip so faces are upright.
    pub fn decode_and_orient(path: &Path) -> Result<RgbImage> {
        let _ = path;
        todo!("decode image with image crate and apply kamadak-exif orientation")
    }

    /// Run face detection (YuNet or SCRFD according to profile) on an upright RGB image.
    pub fn detect(&mut self, image: &RgbImage) -> Result<Vec<DetectedFace>> {
        let _ = image;
        todo!("resize with fast_image_resize, run detector ONNX session, decode boxes/landmarks + NMS")
    }

    /// Run face recognition model on an aligned RGB crop (e.g. 112x112) and return L2-normalized embedding.
    pub fn extract_embedding(&mut self, aligned_crop: &RgbImage) -> Result<Vec<f32>> {
        let _ = aligned_crop;
        todo!("preprocess according to profile color_order/mean/std, run recognizer ONNX, L2-normalize")
    }

    /// Run the full pipeline on a single image path.
    pub fn process_image(&mut self, path: &Path) -> Result<Vec<ExtractedFace>> {
        let img = Self::decode_and_orient(path)?;
        let detections = self.detect(&img)?;
        let mut results = Vec::with_capacity(detections.len());

        for det in detections {
            let aligned_crop = crate::align::align_face(
                &img,
                &det.landmarks,
                &self.profile.align.template,
                self.profile.align.output_size,
            )?;
            let embedding = self.extract_embedding(&aligned_crop)?;
            results.push(ExtractedFace {
                bbox: det.bbox,
                score: det.score,
                landmarks: det.landmarks,
                embedding,
                aligned_crop,
            });
        }

        Ok(results)
    }
}
