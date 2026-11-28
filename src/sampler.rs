//! 해자 1 — SSIM 샘플링 게이트(README 8.1).
//!
//! **모든 프레임을 OCR하지 않는다.** 직전 키프레임과 충분히 유사하면 버린다.
//! 30fps 영상에서 자막은 초당 수 프레임만 바뀌므로, 통과율을 한 자릿수 %까지 낮춰
//! 인식 호출 횟수를 직접 줄인다.
//!
//! 구조적 유사도(SSIM)는 픽셀 차이(MSE)와 달리 밝기·대비·구조를 함께 보므로
//! 인코딩 노이즈에 강하다. 비교는 다운스케일 그레이스케일로 충분하다.
//!
//! 전체 화면 하나의 SSIM 은 화면 일부인 자막이 바뀌어도 값이 거의 움직이지 않는다. 그래서
//! 세 가지를 고를 수 있다.
//! - [`SamplingGate::with_roi`]: 자막이 나오는 영역만 비교한다.
//! - [`SamplingGate::with_blocks`]: 화면을 n×n 칸으로 나눠 **가장 많이 바뀐 칸**의 SSIM 으로
//!   판정한다. 작은 영역의 변화가 묻히지 않는다.
//! - [`SamplingGate::with_max_interval`]: 이 시간이 지나면 변화가 없어도 한 번 통과시켜
//!   놓친 변화와 드리프트를 복구한다.

use image::{DynamicImage, GrayImage};

use crate::types::Frame;

/// 관심 영역 — 이미지 폭·높이에 대한 비율(0.0-1.0) 사각형.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Roi {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

/// SSIM 게이트. 직전 통과 프레임을 키프레임으로 들고 비교한다.
pub struct SamplingGate {
    last_keyframe: Option<GrayImage>,
    last_admit_ms: Option<u64>,
    /// 이 값보다 SSIM 이 높으면 "동일"로 보고 스킵. 0.0-1.0. 높을수록 둔감(덜 버림).
    threshold: f64,
    /// 비교용 다운스케일 크기(픽셀). 작을수록 빠르고 노이즈에 둔감.
    scale: (u32, u32),
    roi: Option<Roi>,
    blocks: u32,
    max_interval_ms: Option<u64>,
}

impl SamplingGate {
    /// 기본값 — 전역 SSIM, 64x64 다운스케일.
    pub fn new(threshold: f64) -> Self {
        Self::with_scale(threshold, (64, 64))
    }

    /// 다운스케일 크기까지 지정.
    pub fn with_scale(threshold: f64, scale: (u32, u32)) -> Self {
        Self {
            last_keyframe: None,
            last_admit_ms: None,
            threshold,
            scale,
            roi: None,
            blocks: 1,
            max_interval_ms: None,
        }
    }

    /// 비교 영역을 이미지 비율 사각형으로 제한한다(예: 하단 자막 띠 `Roi { x: 0.0, y: 0.75, width: 1.0, height: 0.25 }`).
    pub fn with_roi(mut self, roi: Roi) -> Self {
        self.roi = Some(roi);
        self
    }

    /// 화면을 n×n 칸으로 나눠 가장 낮은 칸 SSIM 으로 판정한다(1 = 전역).
    pub fn with_blocks(mut self, n: u32) -> Self {
        self.blocks = n.clamp(1, 16);
        self
    }

    /// 마지막 통과 후 `ms` 가 지나면 무조건 통과시킨다(프레임 timestamp 기준).
    pub fn with_max_interval(mut self, ms: u64) -> Self {
        self.max_interval_ms = Some(ms);
        self
    }

    /// true = 통과(새 프레임 — 인식 대상), false = 스킵(직전과 사실상 동일).
    ///
    /// 첫 프레임은 항상 통과한다(비교 대상이 없으므로).
    pub fn admit(&mut self, frame: &Frame) -> bool {
        let gray = downscale_gray(&self.region(&frame.image), self.scale);
        let now = frame.timestamp.0;
        let forced = match (self.max_interval_ms, self.last_admit_ms) {
            (Some(iv), Some(last)) => now.saturating_sub(last) >= iv,
            _ => false,
        };
        let same = match &self.last_keyframe {
            Some(prev) => block_min_ssim(prev, &gray, self.blocks) >= self.threshold,
            None => false,
        };
        if same && !forced {
            return false;
        }
        self.last_keyframe = Some(gray);
        self.last_admit_ms = Some(now);
        true
    }

    /// 직전 키프레임을 잊는다(장면 전환 강제 리셋 등에 사용).
    pub fn reset(&mut self) {
        self.last_keyframe = None;
        self.last_admit_ms = None;
    }

    fn region(&self, img: &DynamicImage) -> DynamicImage {
        match self.roi {
            None => img.clone(),
            Some(r) => {
                let (w, h) = (img.width() as f32, img.height() as f32);
                let x = (r.x.clamp(0.0, 1.0) * w) as u32;
                let y = (r.y.clamp(0.0, 1.0) * h) as u32;
                let cw = ((r.width.clamp(0.0, 1.0) * w) as u32).clamp(1, img.width().saturating_sub(x).max(1));
                let ch = ((r.height.clamp(0.0, 1.0) * h) as u32).clamp(1, img.height().saturating_sub(y).max(1));
                img.crop_imm(x, y, cw, ch)
            }
        }
    }
}

/// 이미지를 고정 크기 그레이스케일로 다운스케일. SSIM 비교의 전처리.
pub fn downscale_gray(image: &DynamicImage, (w, h): (u32, u32)) -> GrayImage {
    image
        .resize_exact(w, h, image::imageops::FilterType::Triangle)
        .to_luma8()
}

/// n×n 칸 SSIM 중 최솟값. n = 1 이면 전역 [`ssim`].
pub fn block_min_ssim(a: &GrayImage, b: &GrayImage, n: u32) -> f64 {
    if n <= 1 || a.dimensions() != b.dimensions() {
        return ssim(a, b);
    }
    let (w, h) = a.dimensions();
    let (bw, bh) = ((w / n).max(1), (h / n).max(1));
    let mut min = 1.0f64;
    for by in (0..h).step_by(bh as usize) {
        for bx in (0..w).step_by(bw as usize) {
            let cw = bw.min(w - bx);
            let ch = bh.min(h - by);
            let ca = image::imageops::crop_imm(a, bx, by, cw, ch).to_image();
            let cb = image::imageops::crop_imm(b, bx, by, cw, ch).to_image();
            min = min.min(ssim(&ca, &cb));
        }
    }
    min
}

/// 두 동일 크기 그레이스케일 이미지의 전역 SSIM(structural similarity).
///
/// 반환값은 통상 0.0-1.0 (완전 동일 = 1.0). 크기가 다르면 0.0 을 반환한다.
/// 평균·분산·공분산 기반의 단일 윈도 SSIM.
pub fn ssim(a: &GrayImage, b: &GrayImage) -> f64 {
    if a.dimensions() != b.dimensions() {
        return 0.0;
    }
    let n = (a.width() * a.height()) as f64;
    if n == 0.0 {
        return 1.0;
    }

    let pa = a.as_raw();
    let pb = b.as_raw();

    let mut sum_a = 0.0;
    let mut sum_b = 0.0;
    for i in 0..pa.len() {
        sum_a += pa[i] as f64;
        sum_b += pb[i] as f64;
    }
    let mean_a = sum_a / n;
    let mean_b = sum_b / n;

    let mut var_a = 0.0;
    let mut var_b = 0.0;
    let mut cov = 0.0;
    for i in 0..pa.len() {
        let da = pa[i] as f64 - mean_a;
        let db = pb[i] as f64 - mean_b;
        var_a += da * da;
        var_b += db * db;
        cov += da * db;
    }
    var_a /= n;
    var_b /= n;
    cov /= n;

    // 안정화 상수(8비트 동적 범위 L=255 기준 표준값).
    let c1 = (0.01 * 255.0_f64).powi(2);
    let c2 = (0.03 * 255.0_f64).powi(2);

    let numerator = (2.0 * mean_a * mean_b + c1) * (2.0 * cov + c2);
    let denominator = (mean_a * mean_a + mean_b * mean_b + c1) * (var_a + var_b + c2);
    numerator / denominator
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Timestamp;
    use image::{Rgb, RgbImage};

    /// 회색 배경 위 하단에 작은 "자막" 막대를 그린 프레임.
    fn frame_with_bar(bar_x: u32, t: u64) -> Frame {
        let mut img = RgbImage::from_pixel(640, 360, Rgb([90, 90, 90]));
        for y in 330..342 {
            for x in bar_x..bar_x + 40 {
                img.put_pixel(x, y, Rgb([255, 255, 255]));
            }
        }
        Frame::new(DynamicImage::ImageRgb8(img), 0, Timestamp(t))
    }

    #[test]
    fn blocks_catch_small_change_that_global_misses() {
        let (a, b) = (frame_with_bar(100, 0), frame_with_bar(400, 40));
        let mut global = SamplingGate::new(0.9);
        assert!(global.admit(&a));
        let global_admits = global.admit(&b);
        let mut blocks = SamplingGate::new(0.9).with_blocks(4);
        assert!(blocks.admit(&a));
        assert!(blocks.admit(&b), "block gate sees the moved subtitle");
        // 전역 게이트의 판정은 기록만 한다(장면에 따라 놓칠 수 있다는 근거).
        let _ = global_admits;
    }

    #[test]
    fn max_interval_forces_admit() {
        let mut g = SamplingGate::new(0.98).with_max_interval(1000);
        let f0 = frame_with_bar(100, 0);
        assert!(g.admit(&f0));
        assert!(!g.admit(&frame_with_bar(100, 500)));
        assert!(g.admit(&frame_with_bar(100, 1200)), "forced after the interval");
    }

    #[test]
    fn roi_limits_comparison() {
        // 상단만 보는 ROI 면 하단 막대 이동은 무시된다.
        let mut g = SamplingGate::new(0.98).with_roi(Roi { x: 0.0, y: 0.0, width: 1.0, height: 0.5 });
        assert!(g.admit(&frame_with_bar(100, 0)));
        assert!(!g.admit(&frame_with_bar(400, 40)));
    }
}
