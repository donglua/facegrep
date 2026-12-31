use std::fs;
use std::io::Cursor;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use exif::{In, Reader as ExifReader, Tag};
use fast_image_resize::images::{Image as FirImage, ImageRef as FirImageRef};
use fast_image_resize::{PixelType, Resizer};
use image::{imageops, RgbImage};
use ort::session::Session;
use ort::value::Tensor;

use crate::align::Landmarks5;
use crate::profile::{ColorOrder, DetectorKind, Profile};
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
        let det_path = profile.detector_model_path(models_dir);
        let rec_path = profile.recognizer_model_path(models_dir);

        ensure_model_file(
            &det_path,
            "detector",
            &profile.name,
            profile.detector.download_url.is_some(),
        )?;
        ensure_model_file(
            &rec_path,
            "recognizer",
            &profile.name,
            profile.recognizer.download_url.is_some(),
        )?;
        let environment = ort::init()
            .build()
            .context("failed to initialize ONNX Runtime environment")?;
        let det_session = Session::builder(&environment)
            .context("failed to create ONNX Runtime session builder for detector")?
            .commit_from_file(&det_path)
            .with_context(|| {
                format!("failed to load detector ONNX model: {}", det_path.display())
            })?;
        let rec_session = Session::builder(&environment)
            .context("failed to create ONNX Runtime session builder for recognizer")?
            .commit_from_file(&rec_path)
            .with_context(|| {
                format!(
                    "failed to load recognizer ONNX model: {}",
                    rec_path.display()
                )
            })?;
        Ok(Self {
            profile,
            det_session,
            rec_session,
        })
    }

    pub fn profile(&self) -> &Profile {
        &self.profile
    }

    /// Decode an image file and apply EXIF Orientation rotation/flip so faces are upright.
    pub fn decode_and_orient(path: &Path) -> Result<RgbImage> {
        let bytes = fs::read(path)
            .with_context(|| format!("failed to read image file: {}", path.display()))?;
        let img = image::load_from_memory(&bytes)
            .with_context(|| format!("failed to decode image: {}", path.display()))?
            .to_rgb8();
        let orientation = parse_exif_orientation(&bytes);
        Ok(apply_orientation(img, orientation))
    }

    /// Run face detection (YuNet or SCRFD according to profile) on an upright RGB image.
    pub fn detect(&mut self, image: &RgbImage) -> Result<Vec<DetectedFace>> {
        let orig_w = image.width();
        let orig_h = image.height();
        if orig_w == 0 || orig_h == 0 {
            bail!("cannot run detection on empty image ({orig_w}x{orig_h})");
        }
        let [in_w, in_h] = self.profile.detector.input_size;
        let resized = if orig_w == in_w && orig_h == in_h {
            image.clone()
        } else {
            resize_rgb_image(image, in_w, in_h)?
        };
        let input_data = rgb_to_nchw_f32(
            &resized,
            self.profile.detector.color_order,
            self.profile.detector.mean,
            self.profile.detector.std,
        );
        let input_tensor =
            Tensor::from_array(([1usize, 3, in_h as usize, in_w as usize], input_data))
                .context("failed to build detector input tensor")?;
        let outputs = self
            .det_session
            .run(ort::inputs![input_tensor])
            .context("detector ONNX inference failed")?;
        let score_threshold = self.profile.detector.score_threshold;
        let raw_detections = match self.profile.detector.kind {
            DetectorKind::Yunet => decode_yunet(&outputs, in_w, in_h, score_threshold)?,
            DetectorKind::Scrfd => decode_scrfd(&outputs, in_w, in_h, score_threshold)?,
        };
        let scale_x = orig_w as f32 / in_w as f32;
        let scale_y = orig_h as f32 / in_h as f32;
        let max_x = orig_w as f32;
        let max_y = orig_h as f32;
        let mut scaled = Vec::with_capacity(raw_detections.len());
        for det in raw_detections {
            let x1 = (det.bbox.x * scale_x).clamp(0.0, max_x);
            let y1 = (det.bbox.y * scale_y).clamp(0.0, max_y);
            let x2 = ((det.bbox.x + det.bbox.w) * scale_x).clamp(0.0, max_x);
            let y2 = ((det.bbox.y + det.bbox.h) * scale_y).clamp(0.0, max_y);
            let w = (x2 - x1).max(0.0);
            let h = (y2 - y1).max(0.0);
            if w <= 0.0 || h <= 0.0 {
                continue;
            }
            let mut landmarks = [[0.0f32; 2]; 5];
            for (dst_pt, src_pt) in landmarks.iter_mut().zip(det.landmarks.iter()) {
                dst_pt[0] = (src_pt[0] * scale_x).clamp(0.0, max_x);
                dst_pt[1] = (src_pt[1] * scale_y).clamp(0.0, max_y);
            }

            scaled.push(DetectedFace {
                bbox: BBox { x: x1, y: y1, w, h },
                score: det.score,
                landmarks,
            });
        }
        Ok(nms(scaled, self.profile.detector.nms_threshold))
    }

    /// Run face recognition model on an aligned RGB crop (e.g. 112x112) and return L2-normalized embedding.
    pub fn extract_embedding(&mut self, aligned_crop: &RgbImage) -> Result<Vec<f32>> {
        let [in_w, in_h] = self.profile.recognizer.input_size;
        let prepared = if aligned_crop.width() == in_w && aligned_crop.height() == in_h {
            aligned_crop.clone()
        } else {
            resize_rgb_image(aligned_crop, in_w, in_h)?
        };
        let input_data = rgb_to_nchw_f32(
            &prepared,
            self.profile.recognizer.color_order,
            self.profile.recognizer.mean,
            self.profile.recognizer.std,
        );
        let input_tensor =
            Tensor::from_array(([1usize, 3, in_h as usize, in_w as usize], input_data))
                .context("failed to build recognizer input tensor")?;
        let outputs = self
            .rec_session
            .run(ort::inputs![input_tensor])
            .context("recognizer ONNX inference failed")?;
        if outputs.len() == 0 {
            bail!("recognizer model returned no outputs");
        }
        let (_shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .context("failed to extract f32 embedding tensor from recognizer output 0")?;
        let mut embedding = data.to_vec();
        let expected_dim = self.profile.recognizer.embedding_dim;
        if embedding.len() != expected_dim {
            bail!(
                "recognizer embedding length mismatch: got {}, expected {}",
                embedding.len(),
                expected_dim
            );
        }
        let norm_sq: f32 = embedding.iter().map(|&v| v * v).sum();
        let norm = norm_sq.sqrt();
        if !norm.is_finite() || norm <= 0.0 {
            bail!("recognizer produced degenerate embedding (L2 norm = {norm})");
        }
        for v in &mut embedding {
            *v /= norm;
        }
        Ok(embedding)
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

fn ensure_model_file(
    path: &Path,
    role: &str,
    profile_name: &str,
    downloadable: bool,
) -> Result<()> {
    if path.is_file() {
        return Ok(());
    }
    if downloadable {
        bail!(
            "missing {} model file: {} (run `facegrep models fetch --profile {}` to download)",
            role,
            path.display(),
            profile_name
        );
    }
    bail!(
        "missing {} model file: {} (place the required ONNX model in your models directory or pass --models-dir)",
        role,
        path.display()
    );
}

fn parse_exif_orientation(bytes: &[u8]) -> u32 {
    let mut cursor = Cursor::new(bytes);
    let Ok(exif_data) = ExifReader::new().read_from_container(&mut cursor) else {
        return 1;
    };
    exif_data
        .get_field(Tag::Orientation, In::PRIMARY)
        .and_then(|field| field.value.get_uint(0))
        .unwrap_or(1)
}

fn apply_orientation(img: RgbImage, orientation: u32) -> RgbImage {
    match orientation {
        1 => img,
        2 => imageops::flip_horizontal(&img),
        3 => imageops::rotate180(&img),
        4 => imageops::flip_vertical(&img),
        5 => imageops::flip_horizontal(&imageops::rotate90(&img)),
        6 => imageops::rotate90(&img),
        7 => imageops::flip_horizontal(&imageops::rotate270(&img)),
        8 => imageops::rotate270(&img),
        _ => img,
    }
}

fn resize_rgb_image(src: &RgbImage, dst_w: u32, dst_h: u32) -> Result<RgbImage> {
    if dst_w == 0 || dst_h == 0 {
        bail!("invalid target resize dimensions: {dst_w}x{dst_h}");
    }
    let src_view = FirImageRef::new(src.width(), src.height(), src.as_raw(), PixelType::U8x3)
        .context("failed to wrap source RGB image for fast_image_resize")?;
    let mut dst_img = FirImage::new(dst_w, dst_h, PixelType::U8x3);
    let mut resizer = Resizer::new();
    resizer
        .resize(&src_view, &mut dst_img, None)
        .context("fast_image_resize failed")?;

    RgbImage::from_raw(dst_w, dst_h, dst_img.into_vec())
        .ok_or_else(|| anyhow!("failed to construct resized RgbImage ({dst_w}x{dst_h})"))
}

fn rgb_to_nchw_f32(
    img: &RgbImage,
    color_order: ColorOrder,
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<f32> {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let plane_len = w * h;
    let mut out = vec![0.0f32; 3 * plane_len];
    let (c0_idx, c1_idx, c2_idx) = match color_order {
        ColorOrder::Rgb => (0usize, 1usize, 2usize),
        ColorOrder::Bgr => (2usize, 1usize, 0usize),
    };
    let raw = img.as_raw();
    for i in 0..plane_len {
        let base = i * 3;
        let v0 = raw[base + c0_idx] as f32;
        let v1 = raw[base + c1_idx] as f32;
        let v2 = raw[base + c2_idx] as f32;

        out[i] = (v0 - mean[0]) / std[0];
        out[plane_len + i] = (v1 - mean[1]) / std[1];
        out[2 * plane_len + i] = (v2 - mean[2]) / std[2];
    }

    out
}

struct Tensor2D<'a> {
    rows: usize,
    cols: usize,
    data: &'a [f32],
}

fn extract_2d_output<'a>(
    outputs: &'a ort::session::SessionOutputs<'_>,
    index: usize,
) -> Result<Tensor2D<'a>> {
    let (shape, data) = outputs[index]
        .try_extract_tensor::<f32>()
        .with_context(|| format!("failed to extract f32 tensor at output index {index}"))?;
    let dims: Vec<usize> = shape
        .iter()
        .map(|&d| usize::try_from(d).context("negative dimension in ONNX output tensor"))
        .collect::<Result<Vec<_>>>()?;
    let (rows, cols) = match dims.as_slice() {
        [r, c] => (*r, *c),
        [1, r, c] => (*r, *c),
        [r] => (*r, 1),
        other => bail!("unexpected detector output tensor shape at index {index}: {other:?}"),
    };
    if data.len() != rows * cols {
        bail!(
            "detector output {index} data length mismatch: len={} vs {}x{}",
            data.len(),
            rows,
            cols
        );
    }
    Ok(Tensor2D { rows, cols, data })
}

fn decode_yunet(
    outputs: &ort::session::SessionOutputs<'_>,
    in_w: u32,
    in_h: u32,
    score_threshold: f32,
) -> Result<Vec<DetectedFace>> {
    if outputs.len() != 12 {
        bail!("YuNet detector expected 12 output tensors, got {}", outputs.len());
    }
    if in_w != in_h {
        bail!("YuNet decoder requires square input_size, got {in_w}x{in_h}");
    }
    let mut tensors = Vec::with_capacity(12);
    for i in 0..12 {
        tensors.push(extract_2d_output(outputs, i)?);
    }
    // Support both per-stride grouping [cls, obj, bbox, kps] x 3 and
    // per-head grouping [cls x 3, obj x 3, bbox x 3, kps x 3] (OpenCV Zoo ONNX layout).
    let is_per_stride = (0..3).all(|k| {
        let base = k * 4;
        tensors[base].cols == 1
            && tensors[base + 1].cols == 1
            && tensors[base + 2].cols == 4
            && tensors[base + 3].cols == 10
            && tensors[base].rows == tensors[base + 1].rows
            && tensors[base].rows == tensors[base + 2].rows
            && tensors[base].rows == tensors[base + 3].rows
    });
    let is_per_head = (0..3).all(|k| {
        tensors[k].cols == 1
            && tensors[k + 3].cols == 1
            && tensors[k + 6].cols == 4
            && tensors[k + 9].cols == 10
            && tensors[k].rows == tensors[k + 3].rows
            && tensors[k].rows == tensors[k + 6].rows
            && tensors[k].rows == tensors[k + 9].rows
    });
    let groups: [(usize, usize, usize, usize); 3] = if is_per_stride {
        [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11)]
    } else if is_per_head {
        [(0, 3, 6, 9), (1, 4, 7, 10), (2, 5, 8, 11)]
    } else {
        bail!("unrecognized YuNet output tensor layout");
    };
    let mut detections = Vec::new();
    for (cls_i, obj_i, bbox_i, kps_i) in groups {
        let cls = &tensors[cls_i];
        let obj = &tensors[obj_i];
        let bbox = &tensors[bbox_i];
        let kps = &tensors[kps_i];
        let rows = cls.rows;
        let grid = (rows as f64).sqrt().round() as usize;
        if grid == 0 || grid * grid != rows {
            bail!("YuNet output row count {rows} is not a valid square grid");
        }
        let stride = in_w as f32 / grid as f32;
        for idx in 0..rows {
            let c_score = cls.data[idx].clamp(0.0, 1.0);
            let o_score = obj.data[idx].clamp(0.0, 1.0);
            let score = (c_score * o_score).sqrt();
            if score < score_threshold {
                continue;
            }
            let row = (idx / grid) as f32;
            let col = (idx % grid) as f32;
            let b = &bbox.data[idx * 4..idx * 4 + 4];
            let cx = (col + b[0]) * stride;
            let cy = (row + b[1]) * stride;
            let w = b[2].exp() * stride;
            let h = b[3].exp() * stride;
            let x = cx - w * 0.5;
            let y = cy - h * 0.5;
            let kp = &kps.data[idx * 10..idx * 10 + 10];
            let mut landmarks = [[0.0f32; 2]; 5];
            for k in 0..5 {
                landmarks[k] = [(col + kp[k * 2]) * stride, (row + kp[k * 2 + 1]) * stride];
            }

            detections.push(DetectedFace {
                bbox: BBox { x, y, w, h },
                score,
                landmarks,
            });
        }
    }
    Ok(detections)
}

fn decode_scrfd(
    outputs: &ort::session::SessionOutputs<'_>,
    in_w: u32,
    in_h: u32,
    score_threshold: f32,
) -> Result<Vec<DetectedFace>> {
    if outputs.len() != 9 {
        bail!("SCRFD detector expected 9 output tensors, got {}", outputs.len());
    }
    if in_w != in_h {
        bail!("SCRFD decoder requires square input_size, got {in_w}x{in_h}");
    }
    let mut tensors = Vec::with_capacity(9);
    for i in 0..9 {
        tensors.push(extract_2d_output(outputs, i)?);
    }
    // Support both per-stride grouping [scores, bboxes, kps] x 3 and
    // per-head grouping [scores x 3, bboxes x 3, kps x 3] (InsightFace det_10g layout).
    let is_per_stride = (0..3).all(|k| {
        let base = k * 3;
        tensors[base].cols == 1
            && tensors[base + 1].cols == 4
            && tensors[base + 2].cols == 10
            && tensors[base].rows == tensors[base + 1].rows
            && tensors[base].rows == tensors[base + 2].rows
    });
    let is_per_head = (0..3).all(|k| {
        tensors[k].cols == 1
            && tensors[k + 3].cols == 4
            && tensors[k + 6].cols == 10
            && tensors[k].rows == tensors[k + 3].rows
            && tensors[k].rows == tensors[k + 6].rows
    });
    let groups: [(usize, usize, usize); 3] = if is_per_stride {
        [(0, 1, 2), (3, 4, 5), (6, 7, 8)]
    } else if is_per_head {
        [(0, 3, 6), (1, 4, 7), (2, 5, 8)]
    } else {
        bail!("unrecognized SCRFD output tensor layout");
    };
    const ANCHORS_PER_CELL: usize = 2;
    let mut detections = Vec::new();
    for (score_i, bbox_i, kps_i) in groups {
        let scores = &tensors[score_i];
        let bboxes = &tensors[bbox_i];
        let kps = &tensors[kps_i];
        let rows = scores.rows;
        if rows % ANCHORS_PER_CELL != 0 {
            bail!("SCRFD output row count {rows} is not divisible by {ANCHORS_PER_CELL}");
        }
        let cells = rows / ANCHORS_PER_CELL;
        let grid = (cells as f64).sqrt().round() as usize;
        if grid == 0 || grid * grid != cells {
            bail!("SCRFD output cell count {cells} is not a valid square grid");
        }
        let stride = in_w as f32 / grid as f32;
        for idx in 0..rows {
            let score = scores.data[idx];
            if score < score_threshold {
                continue;
            }
            let cell_idx = idx / ANCHORS_PER_CELL;
            let row = (cell_idx / grid) as f32;
            let col = (cell_idx % grid) as f32;
            let cx = col * stride;
            let cy = row * stride;
            let b = &bboxes.data[idx * 4..idx * 4 + 4];
            let x1 = cx - b[0] * stride;
            let y1 = cy - b[1] * stride;
            let x2 = cx + b[2] * stride;
            let y2 = cy + b[3] * stride;
            let w = (x2 - x1).max(0.0);
            let h = (y2 - y1).max(0.0);
            let kp = &kps.data[idx * 10..idx * 10 + 10];
            let mut landmarks = [[0.0f32; 2]; 5];
            for k in 0..5 {
                landmarks[k] = [cx + kp[k * 2] * stride, cy + kp[k * 2 + 1] * stride];
            }

            detections.push(DetectedFace {
                bbox: BBox { x: x1, y: y1, w, h },
                score,
                landmarks,
            });
        }
    }
    Ok(detections)
}

fn bbox_iou(a: &BBox, b: &BBox) -> f32 {
    let x1 = a.x.max(b.x);
    let y1 = a.y.max(b.y);
    let x2 = (a.x + a.w).min(b.x + b.w);
    let y2 = (a.y + a.h).min(b.y + b.h);
    let inter_w = (x2 - x1).max(0.0);
    let inter_h = (y2 - y1).max(0.0);
    let inter_area = inter_w * inter_h;
    if inter_area <= 0.0 {
        return 0.0;
    }
    let area_a = (a.w * a.h).max(0.0);
    let area_b = (b.w * b.h).max(0.0);
    let union_area = area_a + area_b - inter_area;
    if union_area <= 0.0 {
        0.0
    } else {
        inter_area / union_area
    }
}

fn nms(mut faces: Vec<DetectedFace>, iou_threshold: f32) -> Vec<DetectedFace> {
    faces.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<DetectedFace> = Vec::with_capacity(faces.len());
    for candidate in faces {
        let suppressed = kept
            .iter()
            .any(|existing| bbox_iou(&existing.bbox, &candidate.bbox) > iou_threshold);
        if !suppressed {
            kept.push(candidate);
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    fn make_asymmetric_2x3() -> RgbImage {
        // 2x3 image with 6 distinct RGB pixels:
        // (0,0)=[10,0,0]  (1,0)=[20,0,0]
        // (0,1)=[30,0,0]  (1,1)=[40,0,0]
        // (0,2)=[50,0,0]  (1,2)=[60,0,0]
        let mut img = RgbImage::new(2, 3);
        img.put_pixel(0, 0, Rgb([10, 1, 2]));
        img.put_pixel(1, 0, Rgb([20, 3, 4]));
        img.put_pixel(0, 1, Rgb([30, 5, 6]));
        img.put_pixel(1, 1, Rgb([40, 7, 8]));
        img.put_pixel(0, 2, Rgb([50, 9, 10]));
        img.put_pixel(1, 2, Rgb([60, 11, 12]));
        img
    }

    #[test]
    fn apply_orientation_handles_standard_rotations() {
        let src = make_asymmetric_2x3();
        // Orientation 1: identity
        let r1 = apply_orientation(src.clone(), 1);
        assert_eq!(r1.dimensions(), (2, 3));
        assert_eq!(r1, src);
        // Orientation 3: rotate 180 (same dimensions, opposite corners swapped)
        let r3 = apply_orientation(src.clone(), 3);
        assert_eq!(r3.dimensions(), (2, 3));
        assert_eq!(*r3.get_pixel(0, 0), *src.get_pixel(1, 2));
        assert_eq!(*r3.get_pixel(1, 2), *src.get_pixel(0, 0));
        assert_eq!(*r3.get_pixel(1, 0), *src.get_pixel(0, 2));
        assert_eq!(*r3.get_pixel(0, 2), *src.get_pixel(1, 0));
        // Orientation 6: rotate 90° clockwise (2x3 -> 3x2)
        // (x, y) -> (H - 1 - y, x)
        let r6 = apply_orientation(src.clone(), 6);
        assert_eq!(r6.dimensions(), (3, 2));
        assert_eq!(*r6.get_pixel(2, 0), *src.get_pixel(0, 0));
        assert_eq!(*r6.get_pixel(0, 0), *src.get_pixel(0, 2));
        assert_eq!(*r6.get_pixel(2, 1), *src.get_pixel(1, 0));
        assert_eq!(*r6.get_pixel(0, 1), *src.get_pixel(1, 2));
        // Orientation 8: rotate 270° clockwise (2x3 -> 3x2)
        // (x, y) -> (y, W - 1 - x)
        let r8 = apply_orientation(src.clone(), 8);
        assert_eq!(r8.dimensions(), (3, 2));
        assert_eq!(*r8.get_pixel(0, 1), *src.get_pixel(0, 0));
        assert_eq!(*r8.get_pixel(0, 0), *src.get_pixel(1, 0));
        assert_eq!(*r8.get_pixel(2, 1), *src.get_pixel(0, 2));
        assert_eq!(*r8.get_pixel(2, 0), *src.get_pixel(1, 2));
    }

    #[test]
    fn nms_suppresses_overlapping_lower_score_box() {
        let dummy_lm = [[0.0f32; 2]; 5];
        let high = DetectedFace {
            bbox: BBox {
                x: 10.0,
                y: 10.0,
                w: 40.0,
                h: 40.0,
            },
            score: 0.95,
            landmarks: dummy_lm,
        };
        let overlapping_low = DetectedFace {
            bbox: BBox {
                x: 12.0,
                y: 12.0,
                w: 40.0,
                h: 40.0,
            },
            score: 0.70,
            landmarks: dummy_lm,
        };
        let separate = DetectedFace {
            bbox: BBox {
                x: 200.0,
                y: 200.0,
                w: 40.0,
                h: 40.0,
            },
            score: 0.85,
            landmarks: dummy_lm,
        };
        assert!(bbox_iou(&high.bbox, &overlapping_low.bbox) > 0.5);
        assert_eq!(bbox_iou(&high.bbox, &separate.bbox), 0.0);
        let kept = nms(vec![overlapping_low, separate.clone(), high.clone()], 0.5);
        assert_eq!(kept.len(), 2);
        assert!((kept[0].score - 0.95).abs() < 1e-6);
        assert!((kept[1].score - 0.85).abs() < 1e-6);
        assert_eq!(kept[0].bbox.x, high.bbox.x);
        assert_eq!(kept[1].bbox.x, separate.bbox.x);
    }
}
