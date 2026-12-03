//! 고수준 OCR 세션 — 모델을 한 번 적재해 여러 이미지에 재사용한다(tract 백엔드).
//!
//! [`OcrSession`] 이 하는 일:
//! - 검출기는 입력 형상 버킷별로 적재해 캐시하고(LRU, 상한 [`OcrConfig::det_cache_size`]),
//!   인식기는 하나를 공유한다. 같은 크기의 이미지를 반복 처리하면 모델 적재가 한 번뿐이다.
//! - 빈 결과와 저신뢰 결과를 걸러 낸다([`OcrConfig::min_text_confidence`]).
//! - `auto_rotate` 면 0/90/180/270° 중 가장 잘 읽히는 방향을 고르고, **박스를 원본 좌표로
//!   되돌려** [`OcrOutput`] 에 회전 각도와 함께 담는다.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::backends::tract::{TractTextDetector, TractTextRecognizer, PADDLE_CHANNEL_ORDER};
use crate::engine::crop_regions;
use crate::error::{Result, VisionError};
use crate::preprocess::ChannelOrder;
use crate::tasks::{TextDetector, TextRecognizer};
use crate::types::{BBox, Frame, OcrOutput, Recognized};

/// [`OcrSession`] 설정. 기본값은 PP-OCRv5 계열 기준이다.
#[derive(Debug, Clone, PartialEq)]
pub struct OcrConfig {
    /// 검출 입력 긴 변의 상한(px, 32 배수로 반올림). 기본 1600.
    pub det_long: usize,
    /// 긴 변이 `det_long` 보다 작은 이미지를 키워서 검출할지. 기본 false(원본 크기로 검출).
    pub upscale: bool,
    /// 이 값보다 인식 신뢰도가 낮거나 텍스트가 빈 결과는 버린다. 기본 0.5. 0.0 이면 빈 텍스트만 버린다.
    pub min_text_confidence: f32,
    /// DB 이진화 임계값(확률맵에서 글자 영역으로 볼 하한). 기본 0.3(PP-OCRv5). PP-OCRv6 검출은 0.2 를 권장한다.
    pub bin_threshold: f32,
    /// DB 박스 점수 임계값(사각형 안 확률맵 평균). 기본 0.6(PP-OCRv5). PP-OCRv6 은 small 과 medium 0.45, tiny 0.4.
    pub box_threshold: f32,
    /// DB unclip 비율. 기본 1.5(PP-OCRv5). PP-OCRv6 은 1.4.
    pub unclip_ratio: f32,
    /// XY-Cut 분할 간격(px). 기본 8.
    pub xycut_gap: usize,
    /// 인식 입력 높이. 기본 48.
    pub rec_height: usize,
    /// 인식 입력 폭 버킷(px). 기본 320 의 1, 2, 3, 4, 6, 8, 10 배.
    pub rec_widths: Vec<usize>,
    /// 크롭 인식 스레드 수. 0 이면 CPU 수(최대 8).
    pub threads: usize,
    /// 모델 입력 채널 순서. 기본 BGR(PaddleOCR 학습 조건).
    pub channel_order: ChannelOrder,
    /// 캐시할 검출기(입력 형상) 수 상한. 기본 8.
    pub det_cache_size: usize,
}

impl Default for OcrConfig {
    fn default() -> Self {
        Self {
            det_long: 1600,
            upscale: false,
            min_text_confidence: 0.5,
            bin_threshold: 0.3,
            box_threshold: 0.6,
            unclip_ratio: 1.5,
            xycut_gap: 8,
            rec_height: 48,
            rec_widths: [1, 2, 3, 4, 6, 8, 10].iter().map(|m| m * 320).collect(),
            threads: 0,
            channel_order: PADDLE_CHANNEL_ORDER,
            det_cache_size: 8,
        }
    }
}

/// (입력 형상, 검출기) 캐시. 앞쪽이 최근 사용.
type DetectorCache = Mutex<Vec<((usize, usize), Arc<TractTextDetector>)>>;

/// 모델을 상주시키는 OCR 세션. `Send + Sync` 라 여러 스레드가 공유할 수 있다.
pub struct OcrSession {
    det_model: PathBuf,
    recognizer: TractTextRecognizer,
    config: OcrConfig,
    detectors: DetectorCache,
    det_loads: AtomicUsize,
}

impl OcrSession {
    /// 기본 설정으로 세션 생성. 인식 모델과 사전은 여기서 적재·검증된다.
    pub fn new(det_model: impl AsRef<Path>, rec_model: impl AsRef<Path>, dict: impl AsRef<Path>) -> Result<Self> {
        Self::with_config(det_model, rec_model, dict, OcrConfig::default())
    }

    /// 설정을 지정해 세션 생성.
    pub fn with_config(
        det_model: impl AsRef<Path>,
        rec_model: impl AsRef<Path>,
        dict: impl AsRef<Path>,
        config: OcrConfig,
    ) -> Result<Self> {
        let det_model = det_model.as_ref().to_path_buf();
        if !det_model.is_file() {
            return Err(VisionError::backend(format!("detection model not found: {}", det_model.display())));
        }
        let base_w = config.rec_widths.iter().copied().min().unwrap_or(320).max(8);
        let mut recognizer = TractTextRecognizer::new(rec_model, dict, (config.rec_height, base_w))?
            .with_width_buckets(config.rec_widths.clone())
            .with_channel_order(config.channel_order);
        if config.threads > 0 {
            recognizer = recognizer.with_threads(config.threads);
        }
        Ok(Self { det_model, recognizer, config, detectors: Mutex::new(Vec::new()), det_loads: AtomicUsize::new(0) })
    }

    /// 현재 설정.
    pub fn config(&self) -> &OcrConfig {
        &self.config
    }

    /// 지금까지 검출 모델을 적재한 횟수(캐시 효과 확인용).
    pub fn detector_loads(&self) -> usize {
        self.det_loads.load(Ordering::Relaxed)
    }

    /// 인식기(사전·버킷 확인용).
    pub fn recognizer(&self) -> &TractTextRecognizer {
        &self.recognizer
    }

    /// 이미지 파일 하나를 읽는다.
    pub fn recognize_path(&self, path: impl AsRef<Path>, auto_rotate: bool) -> Result<OcrOutput> {
        self.recognize(&Frame::from_path(path)?, auto_rotate)
    }

    /// 프레임 하나를 읽는다. 박스는 원본 좌표다.
    pub fn recognize(&self, frame: &Frame, auto_rotate: bool) -> Result<OcrOutput> {
        let (w, h) = (frame.image.width(), frame.image.height());
        let r0 = self.read_upright(frame)?;
        if !auto_rotate || upright_enough(&r0) {
            return Ok(OcrOutput { rotation: 0, width: w, height: h, regions: r0 });
        }
        // 0° 가 부실하면 90/180/270 까지 읽어 가장 잘 읽히는 방향을 고른다(동점이면 0° 유지).
        let mut best = (orient_score(&r0), 0u32, r0);
        for deg in [90u32, 180, 270] {
            let rotated = rotate_frame(frame, deg);
            let r = self.read_upright(&rotated)?;
            let s = orient_score(&r);
            if s > best.0 {
                best = (s, deg, r);
            }
        }
        let (_, deg, mut regions) = best;
        for r in &mut regions {
            r.bbox = unrotate_bbox(r.bbox, deg, w, h);
        }
        Ok(OcrOutput { rotation: deg, width: w, height: h, regions })
    }

    /// 회전 없이 검출 → 크롭 → 인식 → 필터.
    fn read_upright(&self, frame: &Frame) -> Result<Vec<Recognized>> {
        let det = self.detector(self.det_shape(frame.image.width(), frame.image.height()))?;
        let boxes = det.detect(frame)?;
        let crops = crop_regions(frame, &boxes);
        let min = self.config.min_text_confidence;
        Ok(self
            .recognizer
            .recognize(&crops)?
            .into_iter()
            .filter(|r| !r.text.is_empty() && r.confidence >= min)
            .collect())
    }

    /// 이미지 크기에 맞는 검출 입력 형상. 긴 변은 상한 `det_long`(32 배수), 짧은 변은
    /// 128 배수로 올려 형상 종류를 줄인다(남는 부분은 letterbox 패딩).
    fn det_shape(&self, iw: u32, ih: u32) -> (usize, usize) {
        let (iw, ih) = (iw.max(1) as f32, ih.max(1) as f32);
        let long = iw.max(ih);
        let mut s = self.config.det_long as f32 / long;
        if !self.config.upscale {
            s = s.min(1.0);
        }
        let long_px = round_up(((long * s).round() as usize).max(32), 32);
        let short_px = round_up(((iw.min(ih) * s).round() as usize).max(32), 128).min(long_px.max(128));
        if iw >= ih {
            (short_px, long_px)
        } else {
            (long_px, short_px)
        }
    }

    fn detector(&self, shape: (usize, usize)) -> Result<Arc<TractTextDetector>> {
        let mut cache = self.detectors.lock().map_err(|_| VisionError::backend("detector cache poisoned"))?;
        if let Some(pos) = cache.iter().position(|(s, _)| *s == shape) {
            let entry = cache.remove(pos);
            let det = entry.1.clone();
            cache.insert(0, entry);
            return Ok(det);
        }
        let det = Arc::new(
            TractTextDetector::new(&self.det_model, shape)?
                .with_threshold(self.config.bin_threshold)
                .with_box_threshold(self.config.box_threshold)
                .with_unclip(self.config.unclip_ratio)
                .with_xycut_gap(self.config.xycut_gap)
                .with_channel_order(self.config.channel_order),
        );
        self.det_loads.fetch_add(1, Ordering::Relaxed);
        cache.insert(0, (shape, det.clone()));
        cache.truncate(self.config.det_cache_size.max(1));
        Ok(det)
    }
}

fn round_up(n: usize, m: usize) -> usize {
    n.div_ceil(m) * m
}

/// 똑바로 선 입력으로 볼지: 고신뢰(>=0.8) 영역이 8개 이상이거나, 읽힌 영역의 70% 이상이
/// 고신뢰이고 평균 신뢰도가 0.85 이상이면 다른 방향을 시도하지 않는다.
fn upright_enough(rs: &[Recognized]) -> bool {
    let n = rs.len();
    if n == 0 {
        return false;
    }
    let hi = rs.iter().filter(|r| r.confidence >= 0.8).count();
    let mean = rs.iter().map(|r| r.confidence).sum::<f32>() / n as f32;
    hi >= 8 || (hi * 10 >= n * 7 && mean >= 0.85)
}

/// 방향 판정 점수: 고신뢰(>=0.8) 영역의 글자 수 합. 거꾸로·옆으로 읽으면 바닥으로 떨어진다.
fn orient_score(rs: &[Recognized]) -> usize {
    rs.iter().filter(|r| r.confidence >= 0.8).map(|r| r.text.chars().count()).sum()
}

/// 프레임을 시계방향으로 `deg`(90/180/270) 돌린다.
pub fn rotate_frame(frame: &Frame, deg: u32) -> Frame {
    let img = match deg {
        90 => frame.image.rotate90(),
        180 => frame.image.rotate180(),
        270 => frame.image.rotate270(),
        _ => frame.image.clone(),
    };
    Frame::new(img, frame.index, frame.timestamp)
}

/// 시계방향 `deg` 회전한 이미지 위의 박스를 원본(폭 `w`, 높이 `h`) 좌표로 되돌린다.
pub fn unrotate_bbox(b: BBox, deg: u32, w: u32, h: u32) -> BBox {
    let sat = |a: u32, c: u32| a.saturating_sub(c);
    match deg {
        // 시계 90°: 원본 (x, y) → (h - y, x). 역변환: x = y', y = h - x' - w'.
        90 => BBox::new(b.y, sat(h, b.x + b.width), b.height, b.width),
        180 => BBox::new(sat(w, b.x + b.width), sat(h, b.y + b.height), b.width, b.height),
        // 시계 270°: 원본 (x, y) → (y, w - x). 역변환: x = w - y' - h', y = x'.
        270 => BBox::new(sat(w, b.y + b.height), b.x, b.height, b.width),
        _ => b,
    }
}

/// 고수준 이미지 OCR(하위 호환 함수) — 호출마다 세션을 새로 만든다. 여러 이미지를 처리하면
/// [`OcrSession`] 을 만들어 재사용한다.
///
/// 0.3.0 부터: 박스는 방향 보정 여부와 관계없이 **원본 좌표**이고, 빈 결과와 신뢰도 0.5 미만
/// 결과는 빠진다. `det_long` 은 검출 입력 긴 변의 **상한**이다(작은 이미지는 키우지 않는다).
pub fn recognize_image_auto(
    frame: &Frame,
    det_model: impl AsRef<Path>,
    rec_model: impl AsRef<Path>,
    dict: impl AsRef<Path>,
    auto_rotate: bool,
    det_long: usize,
) -> Result<Vec<Recognized>> {
    let cfg = OcrConfig { det_long, ..OcrConfig::default() };
    Ok(OcrSession::with_config(det_model, rec_model, dict, cfg)?.recognize(frame, auto_rotate)?.regions)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, Rgb, RgbImage};

    /// 빨간 사각형의 외접 박스를 찾는다.
    fn red_box(img: &DynamicImage) -> BBox {
        let rgb = img.to_rgb8();
        let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
        for (x, y, p) in rgb.enumerate_pixels() {
            if p[0] > 200 && p[1] < 50 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
        BBox::new(x0, y0, x1 - x0 + 1, y1 - y0 + 1)
    }

    #[test]
    fn unrotate_maps_boxes_back_to_original() {
        let (w, h) = (60u32, 40u32);
        let mut img = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));
        let truth = BBox::new(7, 5, 20, 9);
        for y in truth.y..truth.y + truth.height {
            for x in truth.x..truth.x + truth.width {
                img.put_pixel(x, y, Rgb([255, 0, 0]));
            }
        }
        let frame = Frame::from_image(DynamicImage::ImageRgb8(img));
        for deg in [0u32, 90, 180, 270] {
            let rotated = rotate_frame(&frame, deg);
            let found = red_box(&rotated.image);
            assert_eq!(unrotate_bbox(found, deg, w, h), truth, "rotation {deg}");
        }
    }

    #[test]
    fn upright_rule_accepts_few_confident_regions() {
        let r = |c: f32| Recognized { text: "가나".into(), confidence: c, bbox: BBox::new(0, 0, 1, 1) };
        assert!(upright_enough(&[r(0.99), r(0.97), r(0.95)]), "3 confident regions are enough");
        assert!(!upright_enough(&[r(0.6), r(0.55), r(0.9)]), "mostly weak reads trigger a search");
        assert!(!upright_enough(&[]));
    }
}
