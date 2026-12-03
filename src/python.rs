//! PyO3 바인딩 — `feature = "python"` 활성 시 cdylib 으로 빌드되어
//! Python 에서 `import rust_ocr_transformer` 로 사용한다. abi3(stable ABI)라
//! Python 3.9+ 단일 휠로 호환된다(rust_markdown_transformer 와 동일 배포 패턴).
//!
//! ## 노출 범위
//!   - `OcrSession(det_model, rec_model, dict_path, ...)` — 모델을 한 번 적재해 재사용하는 세션
//!     (`feature = "tract"`). `recognize(path)` → 결과 목록 JSON, `recognize_detailed(path)` →
//!     회전 각도와 원본 크기를 포함한 JSON 객체. 추론 중에는 GIL 을 놓는다.
//!   - `recognize_image(...)` — 한 번 쓰고 버리는 이미지 OCR(호출마다 모델 적재)
//!   - `image_ssim(a, b)` — 두 이미지의 구조적 유사도(샘플링 게이트의 판정 근거)
//!   - `segments_to_srt(json)` — 시간 구간 JSON → SRT 자막 문자열
//!
//! 영상 처리(`read_video`)는 영상 디코드(Phase 2)와 함께 추가된다.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use crate::types::Segment;

fn err(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// 모델을 한 번 적재해 여러 이미지에 재사용하는 OCR 세션.
///
/// ```python
/// import json, rust_ocr_transformer as roct
/// s = roct.OcrSession("det.onnx", "rec.onnx", "dict.txt")
/// for path in ["a.png", "b.png"]:
///     for r in json.loads(s.recognize(path)):
///         print(r["confidence"], r["text"], r["bbox"])
/// detail = json.loads(s.recognize_detailed("photo.jpg", auto_rotate=True))
/// print(detail["rotation"], len(detail["regions"]))
/// ```
#[cfg(feature = "tract")]
#[pyclass(name = "OcrSession", module = "rust_ocr_transformer", frozen)]
struct PyOcrSession {
    inner: crate::OcrSession,
}

#[cfg(feature = "tract")]
#[pymethods]
impl PyOcrSession {
    /// - `det_long` (기본 1600): 검출 입력 긴 변의 상한(px).
    /// - `upscale` (기본 False): 작은 이미지를 `det_long` 까지 키워서 검출할지.
    /// - `min_confidence` (기본 0.5): 이보다 낮은 인식 결과는 버린다.
    /// - `threads` (기본 0 = CPU 수, 최대 8): 줄 인식 스레드 수.
    /// - `bin_threshold`, `box_threshold`, `unclip_ratio` (기본 0.3, 0.6, 1.5 = PP-OCRv5 검출값):
    ///   DB 후처리. PP-OCRv6 검출은 0.2, 0.45(tiny 는 0.4), 1.4 를 권장한다.
    #[new]
    #[pyo3(signature = (det_model, rec_model, dict_path, det_long = 1600, upscale = false, min_confidence = 0.5, threads = 0, bin_threshold = 0.3, box_threshold = 0.6, unclip_ratio = 1.5))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        det_model: &str,
        rec_model: &str,
        dict_path: &str,
        det_long: usize,
        upscale: bool,
        min_confidence: f32,
        threads: usize,
        bin_threshold: f32,
        box_threshold: f32,
        unclip_ratio: f32,
    ) -> PyResult<Self> {
        let cfg = crate::OcrConfig {
            det_long,
            upscale,
            min_text_confidence: min_confidence,
            threads,
            bin_threshold,
            box_threshold,
            unclip_ratio,
            ..crate::OcrConfig::default()
        };
        Ok(Self { inner: crate::OcrSession::with_config(det_model, rec_model, dict_path, cfg).map_err(err)? })
    }

    /// 이미지 OCR → `[{"text", "confidence", "bbox": {"x","y","width","height"}}]` JSON. 박스는 원본 좌표.
    #[pyo3(signature = (image_path, auto_rotate = false))]
    fn recognize(&self, py: Python<'_>, image_path: &str, auto_rotate: bool) -> PyResult<String> {
        let out = py.allow_threads(|| self.inner.recognize_path(image_path, auto_rotate)).map_err(err)?;
        serde_json::to_string(&out.regions).map_err(err)
    }

    /// 이미지 OCR → `{"rotation", "width", "height", "regions": [...]}` JSON.
    #[pyo3(signature = (image_path, auto_rotate = false))]
    fn recognize_detailed(&self, py: Python<'_>, image_path: &str, auto_rotate: bool) -> PyResult<String> {
        let out = py.allow_threads(|| self.inner.recognize_path(image_path, auto_rotate)).map_err(err)?;
        serde_json::to_string(&out).map_err(err)
    }

    /// 지금까지 검출 모델을 적재한 횟수(입력 형상이 바뀌면 늘어난다).
    #[getter]
    fn detector_loads(&self) -> usize {
        self.inner.detector_loads()
    }
}

/// 이미지 OCR — 검출 + 인식을 실행해 인식 결과(JSON 문자열)를 돌려준다. 호출마다 모델을
/// 적재하므로 여러 이미지를 처리하면 `OcrSession` 을 쓴다.
///
/// 반환: `[{"text": "...", "confidence": 0.97, "bbox": {"x":..,"y":..,"width":..,"height":..}}, ...]`
/// 박스는 원본 이미지 좌표다(`auto_rotate` 로 돌려 읽었어도).
///
/// - `auto_rotate` (기본 False): 0/90/180/270° 중 가장 잘 읽히는 방향을 자동 선택.
/// - `det_long` (기본 1600): 검출 입력 긴 변의 상한(px).
#[cfg(feature = "tract")]
#[pyfunction]
#[pyo3(signature = (image_path, det_model, rec_model, dict_path, auto_rotate = false, det_long = 1600))]
fn recognize_image(
    py: Python<'_>,
    image_path: &str,
    det_model: &str,
    rec_model: &str,
    dict_path: &str,
    auto_rotate: bool,
    det_long: usize,
) -> PyResult<String> {
    let results = py
        .allow_threads(|| -> crate::Result<_> {
            let frame = crate::Frame::from_path(image_path)?;
            crate::recognize_image_auto(&frame, det_model, rec_model, dict_path, auto_rotate, det_long)
        })
        .map_err(err)?;
    serde_json::to_string(&results).map_err(err)
}

/// 두 이미지 파일의 전역 SSIM(0.0-1.0). 1.0 에 가까울수록 동일.
/// 샘플링 게이트가 프레임을 버릴지 판정하는 데 쓰는 바로 그 지표.
#[pyfunction]
fn image_ssim(a: &str, b: &str) -> PyResult<f64> {
    let ia = image::open(a).map_err(|e| PyRuntimeError::new_err(format!("open {a}: {e}")))?;
    let ib = image::open(b).map_err(|e| PyRuntimeError::new_err(format!("open {b}: {e}")))?;
    let ga = crate::sampler::downscale_gray(&ia, (64, 64));
    let gb = crate::sampler::downscale_gray(&ib, (64, 64));
    Ok(crate::sampler::ssim(&ga, &gb))
}

/// 시간 구간 JSON 배열(`[{"start":..,"end":..,"text":"..."}]`, 시각은 밀리초) → SRT 자막.
#[pyfunction]
fn segments_to_srt(segments_json: &str) -> PyResult<String> {
    let segs: Vec<Segment> = serde_json::from_str(segments_json)
        .map_err(|e| PyRuntimeError::new_err(format!("parse segments json: {e}")))?;
    Ok(crate::emit::to_srt(&segs))
}

/// Python 모듈 정의 — 모듈명은 cdylib 이름(`rust_ocr_transformer`)과 일치해야 한다.
#[pymodule]
fn rust_ocr_transformer(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    #[cfg(feature = "tract")]
    {
        m.add_class::<PyOcrSession>()?;
        m.add_function(wrap_pyfunction!(recognize_image, m)?)?;
    }
    m.add_function(wrap_pyfunction!(image_ssim, m)?)?;
    m.add_function(wrap_pyfunction!(segments_to_srt, m)?)?;
    Ok(())
}
