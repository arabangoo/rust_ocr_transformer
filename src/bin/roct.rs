//! roct — rust_ocr_transformer CLI (`--features cli`).
//!
//! `ssim`, `srt` 는 백엔드 없이 동작하는 코어 유틸리티다. `image`, `classify` 는 tract
//! 백엔드(기본 feature)로 동작한다. `video` 는 영상 디코드가 아직 없어 정직하게 "미연결"
//! 에러를 내고 종료한다(가짜 출력 금지).

use clap::{Parser, Subcommand};

use rust_ocr_transformer::{emit, sampler, types::Segment, OcrError, Result};

#[derive(Parser)]
#[command(name = "roct", version, about = "Video-first Rust OCR pipeline")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// 두 이미지의 구조적 유사도(SSIM) 출력 — 샘플링 게이트 판정 지표.
    Ssim { a: String, b: String },
    /// 시간 구간 JSON 파일 → SRT 자막(stdout).
    Srt { path: String },
    /// 이미지 OCR — 순수 Rust(tract) 백엔드로 검출+인식.
    /// 모델/사전 파일 경로가 필요하다(레포에 미동봉, .gitignore 처리).
    /// 이미지를 여러 개 주면 모델을 한 번만 적재해 차례로 읽는다.
    Image {
        /// 입력 이미지 경로(하나 이상).
        #[arg(required = true, num_args = 1..)]
        paths: Vec<String>,
        /// 검출 모델(.onnx) 경로.
        #[arg(long)]
        det_model: String,
        /// 인식 모델(.onnx) 경로.
        #[arg(long)]
        rec_model: String,
        /// 문자 사전(.txt) 경로.
        #[arg(long)]
        dict: String,
        /// 자동 방향 보정 — 0/90/180/270° 중 OCR 신뢰도가 가장 높은 방향을 선택한다.
        /// 폰을 옆으로 들고 찍은 화면 사진처럼 회전된 입력에 사용(회전 분류기보다 견고).
        #[arg(long)]
        auto_rotate: bool,
        /// 검출 입력 긴 변의 상한 px(32 배수 반올림). 작은 이미지는 키우지 않는다(--upscale 로 켬).
        #[arg(long, default_value_t = 1600)]
        det_long: usize,
        /// 긴 변이 --det-long 보다 작은 이미지를 키워서 검출한다.
        #[arg(long)]
        upscale: bool,
        /// 이 값보다 인식 신뢰도가 낮은 결과는 버린다.
        #[arg(long, default_value_t = 0.5)]
        min_confidence: f32,
        /// DB 이진화 임계값. 기본 0.3(PP-OCRv5 검출). PP-OCRv6 검출은 0.2.
        #[arg(long, default_value_t = 0.3)]
        bin_threshold: f32,
        /// DB 박스 점수 임계값. 기본 0.6(PP-OCRv5 검출). PP-OCRv6 은 0.45, tiny 는 0.4.
        #[arg(long, default_value_t = 0.6)]
        box_threshold: f32,
        /// DB unclip 비율. 기본 1.5(PP-OCRv5 검출). PP-OCRv6 은 1.4.
        #[arg(long, default_value_t = 1.5)]
        unclip_ratio: f32,
        /// 결과를 JSON(회전 각도·원본 크기 포함)으로 출력한다. 여러 이미지면 줄마다 한 객체.
        #[arg(long)]
        json: bool,
    },
    /// 이미지 분류 — 순수 Rust(tract) 백엔드. 모델/라벨 파일 경로 필요.
    Classify {
        /// 입력 이미지 경로.
        path: String,
        /// 분류 모델(.onnx) 경로.
        #[arg(long)]
        model: String,
        /// 라벨 목록(.txt, 한 줄당 클래스 1개) 경로.
        #[arg(long)]
        labels: String,
    },
    /// 영상 OCR (인식 백엔드 + ffmpeg 필요 — Phase 2, 현재 미연결).
    Video { path: String },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Ssim { a, b } => {
            let ia = image::open(&a).map_err(|e| OcrError::decode(format!("open {a}: {e}")))?;
            let ib = image::open(&b).map_err(|e| OcrError::decode(format!("open {b}: {e}")))?;
            let ga = sampler::downscale_gray(&ia, (64, 64));
            let gb = sampler::downscale_gray(&ib, (64, 64));
            println!("{:.4}", sampler::ssim(&ga, &gb));
        }
        Cmd::Srt { path } => {
            let raw = std::fs::read_to_string(&path)?;
            let segs: Vec<Segment> = serde_json::from_str(&raw)
                .map_err(|e| OcrError::backend(format!("parse segments json: {e}")))?;
            print!("{}", emit::to_srt(&segs));
        }
        Cmd::Image {
            paths,
            det_model,
            rec_model,
            dict,
            auto_rotate,
            det_long,
            upscale,
            min_confidence,
            bin_threshold,
            box_threshold,
            unclip_ratio,
            json,
        } => {
            #[cfg(feature = "tract")]
            {
                use rust_ocr_transformer::{OcrConfig, OcrSession};

                // 세션이 모델을 한 번 적재해 모든 입력에 재사용한다(unclip·XY-Cut 읽기순서 기본,
                // auto_rotate 면 0/90/180/270° 자동 선택, 박스는 원본 좌표).
                let cfg = OcrConfig {
                    det_long,
                    upscale,
                    min_text_confidence: min_confidence,
                    bin_threshold,
                    box_threshold,
                    unclip_ratio,
                    ..OcrConfig::default()
                };
                let session = OcrSession::with_config(&det_model, &rec_model, &dict, cfg)?;
                let multi = paths.len() > 1;
                for path in &paths {
                    let out = session.recognize_path(path, auto_rotate)?;
                    if json {
                        let line = serde_json::to_string(&out)
                            .map_err(|e| OcrError::backend(format!("serialize: {e}")))?;
                        println!("{line}");
                        continue;
                    }
                    if multi {
                        println!("== {path}");
                    }
                    for r in &out.regions {
                        println!(
                            "[{:.2}] ({},{},{},{})\t{}",
                            r.confidence, r.bbox.x, r.bbox.y, r.bbox.width, r.bbox.height, r.text
                        );
                    }
                    eprintln!("{}: {} region(s), rotation {}", path, out.regions.len(), out.rotation);
                }
            }
            #[cfg(not(feature = "tract"))]
            {
                let _ = (&paths, &det_model, &rec_model, &dict, auto_rotate, det_long, upscale, min_confidence);
                let _ = (bin_threshold, box_threshold, unclip_ratio, json);
                return Err(OcrError::NotWired(
                    "image OCR needs a recognition backend — build with --features tract",
                ));
            }
        }
        Cmd::Classify { path, model, labels } => {
            #[cfg(feature = "tract")]
            {
                use rust_ocr_transformer::{Classifier, Frame, TractClassifier};

                let frame = Frame::from_path(&path)?;
                let classifier = TractClassifier::new(&model, &labels, (224, 224))?;
                let results = classifier.classify(&frame)?;
                for c in &results {
                    println!("[{:.4}] {}", c.score, c.label);
                }
                eprintln!("{} class(es)", results.len());
            }
            #[cfg(not(feature = "tract"))]
            {
                let _ = (&path, &model, &labels);
                return Err(OcrError::NotWired(
                    "classify needs a backend — build with --features tract",
                ));
            }
        }
        Cmd::Video { .. } => {
            return Err(OcrError::NotWired(
                "video OCR is Phase 2 — decode + multithread pipeline not yet implemented",
            ));
        }
    }
    Ok(())
}
