use anyhow::{bail, Result};
use image::{Rgb, RgbImage};

/// 2D point in pixel coordinates (x, y).
pub type Point2D = [f32; 2];

/// Five facial landmarks in canonical order:
/// [left_eye, right_eye, nose_tip, left_mouth_corner, right_mouth_corner].
pub type Landmarks5 = [Point2D; 5];

/// 2x3 affine matrix representing a 2D similarity transform:
/// | s*cos(theta)  -s*sin(theta)  tx |
/// | s*sin(theta)   s*cos(theta)  ty |
#[derive(Debug, Clone, Copy)]
pub struct SimilarityMatrix {
    pub m: [[f32; 3]; 2],
}

impl SimilarityMatrix {
    /// Compute the inverse 2x3 affine matrix for destination-to-source backward mapping.
    pub fn invert(&self) -> Result<Self> {
        let a = self.m[0][0];
        let b = self.m[0][1];
        let tx = self.m[0][2];
        let c = self.m[1][0];
        let d = self.m[1][1];
        let ty = self.m[1][2];
        let det = a * d - b * c;
        if !det.is_finite() || det.abs() < 1e-8 {
            bail!("similarity matrix is singular or near-singular (det = {det})");
        }
        let inv_det = 1.0 / det;
        let ia = d * inv_det;
        let ib = -b * inv_det;
        let ic = -c * inv_det;
        let id = a * inv_det;
        let itx = -(ia * tx + ib * ty);
        let ity = -(ic * tx + id * ty);
        if !ia.is_finite()
            || !ib.is_finite()
            || !ic.is_finite()
            || !id.is_finite()
            || !itx.is_finite()
            || !ity.is_finite()
        {
            bail!("inverted similarity matrix contains non-finite values");
        }
        Ok(Self {
            m: [[ia, ib, itx], [ic, id, ity]],
        })
    }
}

/// Estimate the 2D similarity transform (Umeyama algorithm, 4 DoF: scale, rotation, tx, ty)
/// mapping `src` landmarks onto `dst` template landmarks.
pub fn estimate_similarity_transform(src: &Landmarks5, dst: &Landmarks5) -> Result<SimilarityMatrix> {
    let n = src.len() as f32;
    let mut src_cx = 0.0f32;
    let mut src_cy = 0.0f32;
    let mut dst_cx = 0.0f32;
    let mut dst_cy = 0.0f32;
    for i in 0..5 {
        if !src[i][0].is_finite()
            || !src[i][1].is_finite()
            || !dst[i][0].is_finite()
            || !dst[i][1].is_finite()
        {
            bail!("landmarks contain non-finite coordinates");
        }
        src_cx += src[i][0];
        src_cy += src[i][1];
        dst_cx += dst[i][0];
        dst_cy += dst[i][1];
    }

    src_cx /= n;
    src_cy /= n;
    dst_cx /= n;
    dst_cy /= n;

    let mut a_sum = 0.0f32;
    let mut b_sum = 0.0f32;
    let mut src_var = 0.0f32;
    for i in 0..5 {
        let dx_s = src[i][0] - src_cx;
        let dy_s = src[i][1] - src_cy;
        let dx_d = dst[i][0] - dst_cx;
        let dy_d = dst[i][1] - dst_cy;

        a_sum += dx_s * dx_d + dy_s * dy_d;
        b_sum += dx_s * dy_d - dy_s * dx_d;
        src_var += dx_s * dx_s + dy_s * dy_s;
    }
    if !src_var.is_finite() || src_var < 1e-8 {
        bail!("source landmarks are degenerate (variance = {src_var})");
    }
    let theta = b_sum.atan2(a_sum);
    let scale = (a_sum * a_sum + b_sum * b_sum).sqrt() / src_var;
    if !scale.is_finite() || scale <= 0.0 {
        bail!("estimated scale is invalid (scale = {scale})");
    }
    let cos_t = theta.cos();
    let sin_t = theta.sin();
    let s_cos = scale * cos_t;
    let s_sin = scale * sin_t;
    let tx = dst_cx - (s_cos * src_cx - s_sin * src_cy);
    let ty = dst_cy - (s_sin * src_cx + s_cos * src_cy);
    if !tx.is_finite() || !ty.is_finite() {
        bail!("estimated translation is non-finite");
    }
    Ok(SimilarityMatrix {
        m: [[s_cos, -s_sin, tx], [s_sin, s_cos, ty]],
    })
}

/// Warp an RGB image into `(out_width, out_height)` using backward bilinear interpolation
/// with zero-padding for out-of-bounds pixels.
pub fn warp_affine_bilinear(
    src: &RgbImage,
    matrix: &SimilarityMatrix,
    out_width: u32,
    out_height: u32,
) -> Result<RgbImage> {
    if out_width == 0 || out_height == 0 {
        bail!("output dimensions must be non-zero ({out_width}x{out_height})");
    }
    let src_w = src.width() as i32;
    let src_h = src.height() as i32;
    if src_w == 0 || src_h == 0 {
        bail!("source image dimensions must be non-zero ({src_w}x{src_h})");
    }
    let inv = matrix.invert()?;
    let mut dst = RgbImage::new(out_width, out_height);
    let m00 = inv.m[0][0];
    let m01 = inv.m[0][1];
    let m02 = inv.m[0][2];
    let m10 = inv.m[1][0];
    let m11 = inv.m[1][1];
    let m12 = inv.m[1][2];
    for y in 0..out_height {
        let yf = y as f32;
        for x in 0..out_width {
            let xf = x as f32;
            let sx = m00 * xf + m01 * yf + m02;
            let sy = m10 * xf + m11 * yf + m12;
            let x0 = sx.floor() as i32;
            let y0 = sy.floor() as i32;
            let dx = sx - x0 as f32;
            let dy = sy - y0 as f32;
            let w00 = (1.0 - dx) * (1.0 - dy);
            let w10 = dx * (1.0 - dy);
            let w01 = (1.0 - dx) * dy;
            let w11 = dx * dy;
            let sample = |px: i32, py: i32| -> [f32; 3] {
                if px >= 0 && px < src_w && py >= 0 && py < src_h {
                    let p = src.get_pixel(px as u32, py as u32);
                    [p[0] as f32, p[1] as f32, p[2] as f32]
                } else {
                    [0.0, 0.0, 0.0]
                }
            };
            let p00 = sample(x0, y0);
            let p10 = sample(x0 + 1, y0);
            let p01 = sample(x0, y0 + 1);
            let p11 = sample(x0 + 1, y0 + 1);
            let r = (w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0])
                .round()
                .clamp(0.0, 255.0) as u8;
            let g = (w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1])
                .round()
                .clamp(0.0, 255.0) as u8;
            let b = (w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2])
                .round()
                .clamp(0.0, 255.0) as u8;

            dst.put_pixel(x, y, Rgb([r, g, b]));
        }
    }
    Ok(dst)
}

/// High-level helper: estimate similarity transform and warp the detected face
/// into the canonical aligned crop (e.g. 112x112).
pub fn align_face(
    src: &RgbImage,
    landmarks: &Landmarks5,
    template: &Landmarks5,
    output_size: [u32; 2],
) -> Result<RgbImage> {
    let matrix = estimate_similarity_transform(landmarks, template)?;
    warp_affine_bilinear(src, &matrix, output_size[0], output_size[1])
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEMPLATE: Landmarks5 = [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ];

    fn apply_matrix(m: &SimilarityMatrix, p: Point2D) -> Point2D {
        [
            m.m[0][0] * p[0] + m.m[0][1] * p[1] + m.m[0][2],
            m.m[1][0] * p[0] + m.m[1][1] * p[1] + m.m[1][2],
        ]
    }

    #[test]
    fn template_to_itself_is_identity() {
        let m = estimate_similarity_transform(&TEMPLATE, &TEMPLATE).unwrap();
        let expected = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        for r in 0..2 {
            for c in 0..3 {
                assert!(
                    (m.m[r][c] - expected[r][c]).abs() < 1e-4,
                    "m[{r}][{c}] = {}, expected {}",
                    m.m[r][c],
                    expected[r][c]
                );
            }
        }
    }

    #[test]
    fn recovers_known_synthetic_transform() {
        let scale = 1.7f32;
        let angle = 23.0f32.to_radians();
        let tx = 11.0f32;
        let ty = -7.0f32;
        let gt = SimilarityMatrix {
            m: [
                [scale * angle.cos(), -scale * angle.sin(), tx],
                [scale * angle.sin(), scale * angle.cos(), ty],
            ],
        };
        let mut dst = [[0.0f32; 2]; 5];
        for i in 0..5 {
            dst[i] = apply_matrix(&gt, TEMPLATE[i]);
        }
        let est = estimate_similarity_transform(&TEMPLATE, &dst).unwrap();
        for r in 0..2 {
            for c in 0..3 {
                assert!(
                    (est.m[r][c] - gt.m[r][c]).abs() < 1e-3,
                    "est[{r}][{c}] = {}, expected {}",
                    est.m[r][c],
                    gt.m[r][c]
                );
            }
        }
    }

    #[test]
    fn warp_with_identity_reproduces_source_image() {
        let mut src = RgbImage::new(8, 6);
        for y in 0..6 {
            for x in 0..8 {
                let r = ((x * 31 + y * 17) % 256) as u8;
                let g = ((x * 13 + y * 43) % 256) as u8;
                let b = ((x * 7 + y * 59) % 256) as u8;
                src.put_pixel(x, y, Rgb([r, g, b]));
            }
        }
        let id = SimilarityMatrix {
            m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        };
        let out = warp_affine_bilinear(&src, &id, src.width(), src.height()).unwrap();
        assert_eq!(out, src);
    }

    #[test]
    fn invert_composed_with_original_maps_points_back() {
        let scale = 1.7f32;
        let angle = 23.0f32.to_radians();
        let m = SimilarityMatrix {
            m: [
                [scale * angle.cos(), -scale * angle.sin(), 11.0],
                [scale * angle.sin(), scale * angle.cos(), -7.0],
            ],
        };
        let inv = m.invert().unwrap();
        for p in &TEMPLATE {
            let mapped = apply_matrix(&m, *p);
            let recovered = apply_matrix(&inv, mapped);
            assert!(
                (recovered[0] - p[0]).abs() < 1e-3 && (recovered[1] - p[1]).abs() < 1e-3,
                "original={p:?}, recovered={recovered:?}"
            );
        }
    }
}
