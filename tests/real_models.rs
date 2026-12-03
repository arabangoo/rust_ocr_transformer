//! 실모델 회귀 테스트 — 모델 가중치는 레포에 없으므로 기본으로는 건너뛴다(`#[ignore]`).
//!
//! 실행:
//! ```text
//! ROCT_MODEL_DIR=/path/to/models cargo test --release --test real_models -- --ignored
//! ```
//! `ROCT_MODEL_DIR` 에는 `det_v5.onnx`(PP-OCRv5 검출), `rec_ko_v5.onnx`(PP-OCRv5 한국어 인식),
//! `ppocrv5_korean_dict.txt`(그 모델의 사전)가 있어야 한다(README 11장).
//! `det_v6_tiny.onnx`(PP-OCRv6 tiny 검출)가 있으면 v6 임계값 시험도 돈다. 없으면 그 시험만 건너뛴다.
//! 픽스처는 정답을 아는 합성 이미지다(`tests/fixtures`).
#![cfg(feature = "tract")]

use std::path::PathBuf;

use rust_ocr_transformer::{OcrConfig, OcrSession, TractTextRecognizer};

fn models() -> PathBuf {
    PathBuf::from(std::env::var("ROCT_MODEL_DIR").expect("set ROCT_MODEL_DIR to run real-model tests"))
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

fn session() -> OcrSession {
    let m = models();
    OcrSession::new(m.join("det_v5.onnx"), m.join("rec_ko_v5.onnx"), m.join("ppocrv5_korean_dict.txt"))
        .expect("session")
}

fn text_of(s: &OcrSession, name: &str, auto_rotate: bool) -> String {
    let out = s.recognize_path(fixture(name), auto_rotate).expect("recognize");
    out.regions.iter().map(|r| r.text.as_str()).collect::<Vec<_>>().join(" ")
}

#[test]
#[ignore]
fn keeps_spaces_between_words() {
    assert_eq!(text_of(&session(), "g01_spaced.png", false), "오늘 회의는 오후 3시에 시작합니다");
}

#[test]
#[ignore]
fn reads_long_lines_without_compression_loss() {
    let t = text_of(&session(), "g03_long.png", false);
    assert_eq!(
        t,
        "순수 러스트로 작성된 광학 문자 인식 라이브러리는 모델을 교체할 수 있도록 작업별 트레이트 뒤에 추론을 둔다"
    );
}

#[test]
#[ignore]
fn keeps_digits_exact() {
    let t = text_of(&session(), "g11_money.png", false).replace(' ', "");
    assert_eq!(t, "금액1,234,500원부가세포함2026-11-28");
}

#[test]
#[ignore]
fn auto_rotate_returns_original_coordinates() {
    let s = session();
    let out = s.recognize_path(fixture("r90_para.png"), true).expect("recognize");
    assert_eq!(out.rotation, 270, "a clockwise-90 input is read after rotating 270");
    assert!(!out.regions.is_empty());
    for r in &out.regions {
        assert!(r.bbox.x + r.bbox.width <= out.width && r.bbox.y + r.bbox.height <= out.height, "{:?}", r.bbox);
        // 원본은 세로로 긴 이미지이고 줄은 세로로 놓여 있다.
        assert!(r.bbox.height > r.bbox.width, "line box is vertical in the original frame: {:?}", r.bbox);
    }
    let joined = out.regions.iter().map(|r| r.text.as_str()).collect::<Vec<_>>().join(" ");
    assert!(joined.contains("12,345"), "{joined}");
}

#[test]
#[ignore]
fn rejects_mismatched_dictionary() {
    let m = models();
    let wrong = std::env::temp_dir().join("roct_wrong_dict.txt");
    std::fs::write(&wrong, "a\nb\nc\n").unwrap();
    let r = TractTextRecognizer::new(m.join("rec_ko_v5.onnx"), &wrong, (48, 320));
    let _ = std::fs::remove_file(&wrong);
    assert!(r.is_err(), "a dictionary that does not match the model must be rejected");
}

#[test]
#[ignore]
fn session_reuses_detector_for_same_shape() {
    let s = session();
    s.recognize_path(fixture("g01_spaced.png"), false).unwrap();
    s.recognize_path(fixture("g01_spaced.png"), false).unwrap();
    assert_eq!(s.detector_loads(), 1);
}

/// PP-OCRv6 tiny 검출을 v6 권장 DB 후처리(0.2, 0.4, 1.4)로 돌린다. `det_v6_tiny.onnx` 가 없으면 건너뛴다.
fn session_v6_tiny() -> Option<OcrSession> {
    let m = models();
    let det = m.join("det_v6_tiny.onnx");
    if !det.exists() {
        eprintln!("skip: {} not found", det.display());
        return None;
    }
    let cfg = OcrConfig { bin_threshold: 0.2, box_threshold: 0.4, unclip_ratio: 1.4, ..OcrConfig::default() };
    Some(OcrSession::with_config(det, m.join("rec_ko_v5.onnx"), m.join("ppocrv5_korean_dict.txt"), cfg).expect("session"))
}

#[test]
#[ignore]
fn v6_detector_keeps_spaces_and_digits() {
    let Some(s) = session_v6_tiny() else { return };
    assert_eq!(text_of(&s, "g01_spaced.png", false), "오늘 회의는 오후 3시에 시작합니다");
    assert_eq!(text_of(&s, "g11_money.png", false).replace(' ', ""), "금액1,234,500원부가세포함2026-11-28");
}

#[test]
#[ignore]
fn v6_detector_reads_noisy_tilted_lines() {
    // 잡음과 블러와 2.5도 기울임을 넣은 합성 화면. v5 검출 기본값(0.3, 0.6, 1.5)으로는 줄을 하나도 못 찾았다.
    let Some(s) = session_v6_tiny() else { return };
    let t = text_of(&s, "n04_noisy.png", false).replace(' ', "");
    assert!(t.contains("10.179.16.25") && t.contains("8443") && t.contains("v3.0.261121"), "{t}");
}
