//! 재사용 전처리 — 이미지를 모델 입력 텐서(NCHW f32)로 변환한다.
//!
//! 모델 종류(검출·인식·분류·객체검출)와 무관하게 공유하는 순수 함수 모음이다.
//! 고정 입력 형상에 맞춰 letterbox(비율 유지 + 패딩) 또는 높이 고정 리사이즈를 수행하고,
//! 모델 계열별 정규화(ImageNet 평균/표준편차, 또는 [-1,1])를 적용한다.
//!
//! 채널 순서는 [`ChannelOrder`] 로 고른다. 기존 함수(`letterbox_chw` 등)는 RGB 를 유지하고,
//! PaddleOCR 계열처럼 OpenCV(BGR) 입력으로 학습된 모델은 `*_ordered` 함수에 `Bgr` 를 넘긴다.

use image::DynamicImage;

/// ImageNet 정규화 상수 — 검출/분류 모델 다수가 이 평균/표준편차를 기대한다.
pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// 텐서 채널 0..3 에 어떤 색 성분을 넣을지.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChannelOrder {
    /// 채널 0 = R (PyTorch·torchvision 계열 기본).
    #[default]
    Rgb,
    /// 채널 0 = B (OpenCV 로 읽어 학습한 PaddleOCR 계열).
    Bgr,
}

impl ChannelOrder {
    /// 텐서 채널 `ch` 에 들어갈 RGB 픽셀 성분 인덱스.
    #[inline]
    fn src(self, ch: usize) -> usize {
        match self {
            ChannelOrder::Rgb => ch,
            ChannelOrder::Bgr => 2 - ch,
        }
    }
}

/// letterbox 리사이즈(비율 유지, 좌상단 배치) + 채널별 정규화 → NCHW f32 평탄화.
///
/// 반환: (data[3*in_h*in_w], scale). scale 은 원본→입력공간 배율로, 검출 박스를 원본
/// 좌표로 되돌릴 때 쓴다. 패딩 영역은 0으로 둔다(좌상단 배치라 pad 오프셋은 0).
pub fn letterbox_chw(
    img: &DynamicImage,
    in_h: usize,
    in_w: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> (Vec<f32>, f32) {
    letterbox_chw_ordered(img, in_h, in_w, mean, std, ChannelOrder::Rgb)
}

/// [`letterbox_chw`] 의 채널 순서 지정판. `mean`/`std` 는 텐서 채널 순서 기준이다.
pub fn letterbox_chw_ordered(
    img: &DynamicImage,
    in_h: usize,
    in_w: usize,
    mean: [f32; 3],
    std: [f32; 3],
    order: ChannelOrder,
) -> (Vec<f32>, f32) {
    let (ow, oh) = (img.width().max(1), img.height().max(1));
    let scale = (in_w as f32 / ow as f32).min(in_h as f32 / oh as f32);
    let nw = ((ow as f32 * scale).round() as u32).clamp(1, in_w as u32);
    let nh = ((oh as f32 * scale).round() as u32).clamp(1, in_h as u32);
    let resized = img
        .resize_exact(nw, nh, image::imageops::FilterType::Triangle)
        .to_rgb8();

    let plane = in_h * in_w;
    let mut data = vec![0f32; 3 * plane];
    for y in 0..nh as usize {
        for x in 0..nw as usize {
            let p = resized.get_pixel(x as u32, y as u32);
            for ch in 0..3 {
                data[ch * plane + y * in_w + x] = (p[order.src(ch)] as f32 / 255.0 - mean[ch]) / std[ch];
            }
        }
    }
    (data, scale)
}

/// 정사각/고정 크기 강제 리사이즈(비율 무시) + 채널별 정규화 → NCHW f32.
/// 분류·방향 추정처럼 전역 구조만 보면 되는 모델(PP-LCNet 등)의 표준 입력 형태다.
/// letterbox 와 달리 패딩 없이 (in_h, in_w) 로 직접 늘린다.
pub fn resize_chw(
    img: &DynamicImage,
    in_h: usize,
    in_w: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<f32> {
    resize_chw_ordered(img, in_h, in_w, mean, std, ChannelOrder::Rgb)
}

/// [`resize_chw`] 의 채널 순서 지정판.
pub fn resize_chw_ordered(
    img: &DynamicImage,
    in_h: usize,
    in_w: usize,
    mean: [f32; 3],
    std: [f32; 3],
    order: ChannelOrder,
) -> Vec<f32> {
    let resized = img
        .resize_exact(in_w as u32, in_h as u32, image::imageops::FilterType::Triangle)
        .to_rgb8();
    let plane = in_h * in_w;
    let mut data = vec![0f32; 3 * plane];
    for y in 0..in_h {
        for x in 0..in_w {
            let p = resized.get_pixel(x as u32, y as u32);
            for ch in 0..3 {
                data[ch * plane + y * in_w + x] = (p[order.src(ch)] as f32 / 255.0 - mean[ch]) / std[ch];
            }
        }
    }
    data
}

/// 높이 고정(in_h) 비율 유지 리사이즈, 폭은 in_w 로 우측 0-pad, [-1,1] 정규화 → NCHW.
/// 텍스트 인식(CRNN/SVTR) 계열의 표준 입력 형태다.
///
/// 비율을 유지한 폭이 `in_w` 를 넘으면 **잘리지 않고 가로로 압축된다.** 압축이 크면
/// 글자가 뭉개지고 CTC 타임스텝(보통 폭/8)이 글자 수보다 모자라 인식이 무너진다.
/// 그래서 [`crate::backends::tract::TractTextRecognizer`] 는 크롭 폭에 맞는 입력 폭을 고른다.
pub fn fixed_height_chw(img: &DynamicImage, in_h: usize, in_w: usize) -> Vec<f32> {
    fixed_height_chw_ordered(img, in_h, in_w, ChannelOrder::Rgb)
}

/// [`fixed_height_chw`] 의 채널 순서 지정판.
pub fn fixed_height_chw_ordered(img: &DynamicImage, in_h: usize, in_w: usize, order: ChannelOrder) -> Vec<f32> {
    let (ow, oh) = (img.width().max(1), img.height().max(1));
    let nw = ((ow as f32 * in_h as f32 / oh as f32).round() as u32).clamp(1, in_w as u32);
    let resized = img
        .resize_exact(nw, in_h as u32, image::imageops::FilterType::Triangle)
        .to_rgb8();

    let plane = in_h * in_w;
    let mut data = vec![0f32; 3 * plane];
    for y in 0..in_h {
        for x in 0..nw as usize {
            let p = resized.get_pixel(x as u32, y as u32);
            for ch in 0..3 {
                data[ch * plane + y * in_w + x] = (p[order.src(ch)] as f32 / 255.0 - 0.5) / 0.5;
            }
        }
    }
    data
}

/// 높이 `in_h` 로 맞췄을 때 비율을 유지한 폭(px). 인식 입력 폭을 고를 때 쓴다.
pub fn aspect_width(img_w: u32, img_h: u32, in_h: usize) -> usize {
    ((img_w.max(1) as f32 * in_h as f32 / img_h.max(1) as f32).ceil() as usize).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    #[test]
    fn bgr_swaps_first_and_last_channel() {
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(2, 2, Rgb([255, 0, 0])));
        let rgb = resize_chw_ordered(&img, 2, 2, [0.0; 3], [1.0; 3], ChannelOrder::Rgb);
        let bgr = resize_chw_ordered(&img, 2, 2, [0.0; 3], [1.0; 3], ChannelOrder::Bgr);
        assert_eq!(rgb[0], 1.0); // R 채널 0
        assert_eq!(bgr[0], 0.0); // B(=0) 가 채널 0
        assert_eq!(bgr[2 * 4], 1.0); // R 이 채널 2
    }

    #[test]
    fn aspect_width_keeps_ratio() {
        assert_eq!(aspect_width(600, 30, 48), 960);
        assert_eq!(aspect_width(10, 48, 48), 10);
    }
}
