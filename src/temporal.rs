//! 해자 2 — temporal 병합(README 8.2).
//!
//! 게이트를 통과해도 인접 키프레임의 인식 결과는 거의 같은 텍스트일 수 있다
//! (한 글자 흔들림 등). 정규화 Levenshtein 편집거리로 "같은 자막의 연속"을 하나의
//! 시간 구간으로 합친다. 출력은 `(start, end, text)` 구간 리스트 — SRT/JSON/평문의
//! 공통 원천이다.
//!
//! ## 시간 규칙 (0.3.0)
//! - 구간의 `end` 는 **자막이 바뀐 것(다른 텍스트나 빈 관측)을 처음 본 시각**이다. 샘플링
//!   게이트가 건너뛴 프레임은 직전과 같다고 판정된 프레임이므로 자막은 그때까지 보였다.
//! - 빈 텍스트 관측은 "화면에 자막이 없다"는 뜻으로 받아 열린 구간을 닫는다. OCR 누락을
//!   자막 소멸로 보고 싶지 않으면 빈 결과를 밀어넣지 않는다.
//! - 직전 관측보다 이른 시각은 무시하고 [`TemporalMerger::out_of_order`] 로 센다.
//! - [`TemporalMerger::with_max_gap`] 을 주면 같은 텍스트라도 관측 간격이 그보다 길 때 새
//!   구간으로 나눈다(기본: 제한 없음 — 게이트가 정지 화면을 오래 건너뛰는 경우가 정상이라서).
//!
//! ## 대표 텍스트 선택
//! 한 구간에서 관측된 문자열 중 **가중 medoid**(신뢰도 가중 편집거리 합이 가장 작은 실제
//! 관측)를 고른다. 오인식 한 번이 더 길다는 이유로 구간 텍스트를 차지하지 못한다.

use crate::types::{Segment, Timestamp};

/// 구간 하나에서 보관할 서로 다른 관측 문자열 수의 상한.
const MAX_CANDIDATES: usize = 32;

#[derive(Debug, Clone)]
struct Open {
    start: Timestamp,
    last_seen: Timestamp,
    /// (문자열, 누적 가중치, 관측 횟수)
    candidates: Vec<(String, f64, u32)>,
}

impl Open {
    fn new(t: Timestamp, text: &str, w: f64) -> Self {
        Self { start: t, last_seen: t, candidates: vec![(text.to_string(), w, 1)] }
    }

    fn add(&mut self, text: &str, w: f64) {
        if let Some(c) = self.candidates.iter_mut().find(|c| c.0 == text) {
            c.1 += w;
            c.2 += 1;
        } else if self.candidates.len() < MAX_CANDIDATES {
            self.candidates.push((text.to_string(), w, 1));
        } else if let Some(min) = self.candidates.iter_mut().min_by(|a, b| a.1.total_cmp(&b.1)) {
            // 가장 약한 후보를 새 관측으로 교체(상한 유지).
            if w > min.1 {
                *min = (text.to_string(), w, 1);
            }
        }
    }

    /// 가중 medoid. 동점이면 가중치가 큰 후보, 그다음 먼저 관측된 후보.
    fn representative(&self) -> &str {
        let mut best: Option<(f64, f64, usize)> = None; // (비용, -가중치, 인덱스)
        for (i, (ti, wi, _)) in self.candidates.iter().enumerate() {
            let cost: f64 = self
                .candidates
                .iter()
                .map(|(tj, wj, _)| wj * (1.0 - similarity(ti, tj)))
                .sum();
            let key = (cost, -wi, i);
            if best.is_none_or(|b| key < b) {
                best = Some(key);
            }
        }
        best.map(|(_, _, i)| self.candidates[i].0.as_str()).unwrap_or("")
    }

    fn close(self, end: Timestamp) -> Segment {
        let text = self.representative().to_string();
        Segment { start: self.start, end: end.max(self.last_seen), text }
    }
}

/// 인식 결과 스트림을 시간 구간으로 병합한다.
///
/// 프레임마다 `push(timestamp, text)`(또는 신뢰도를 주는 `push_scored`)를 호출하고, 자막이
/// 바뀌는 순간 직전 구간이 확정되어 반환된다. 스트림이 끝나면 `finish()` 나 `finish_at(t)`
/// 로 마지막 구간을 회수한다.
pub struct TemporalMerger {
    open: Option<Open>,
    /// 정규화 편집거리 유사도 임계값(0.0-1.0). 이 값 이상이면 "같은 자막"으로 본다.
    sim_threshold: f64,
    max_gap: Option<u64>,
    last_t: Option<Timestamp>,
    out_of_order: u64,
}

impl TemporalMerger {
    pub fn new(sim_threshold: f64) -> Self {
        Self { open: None, sim_threshold, max_gap: None, last_t: None, out_of_order: 0 }
    }

    /// 같은 텍스트라도 관측 간격이 `ms` 를 넘으면 새 구간으로 나눈다.
    pub fn with_max_gap(mut self, ms: u64) -> Self {
        self.max_gap = Some(ms);
        self
    }

    /// 시각이 거꾸로 와서 무시한 관측 수.
    pub fn out_of_order(&self) -> u64 {
        self.out_of_order
    }

    /// 한 프레임의 인식 텍스트를 밀어넣는다(신뢰도 1.0).
    pub fn push(&mut self, t: Timestamp, text: &str) -> Option<Segment> {
        self.push_scored(t, text, 1.0)
    }

    /// 신뢰도(0.0-1.0)를 함께 밀어넣는다. 대표 텍스트 선택의 가중치로 쓴다.
    ///
    /// 직전 구간과 같은 자막이면 구간을 연장하고 `None`. 다른 자막이나 빈 텍스트면 직전 구간을
    /// `end = t` 로 확정해 `Some(Segment)` 로 돌려준다.
    pub fn push_scored(&mut self, t: Timestamp, text: &str, confidence: f32) -> Option<Segment> {
        if self.last_t.is_some_and(|last| t < last) {
            self.out_of_order += 1;
            return None;
        }
        self.last_t = Some(t);
        let text = text.trim();
        let w = (confidence as f64).clamp(1e-3, 1.0);

        if text.is_empty() {
            return self.open.take().map(|o| o.close(t));
        }
        if let Some(open) = self.open.as_mut() {
            let gap_ok = self.max_gap.is_none_or(|g| t.0.saturating_sub(open.last_seen.0) <= g);
            if gap_ok && similarity(open.representative(), text) >= self.sim_threshold {
                open.add(text, w);
                open.last_seen = t;
                return None;
            }
            let end = if gap_ok { t } else { open.last_seen };
            let finished = self.open.take().map(|o| o.close(end));
            self.open = Some(Open::new(t, text, w));
            return finished;
        }
        self.open = Some(Open::new(t, text, w));
        None
    }

    /// 스트림 종료 — 열려 있는 마지막 구간을 마지막 관측 시각으로 확정해 반환한다.
    pub fn finish(&mut self) -> Option<Segment> {
        self.open.take().map(|o| {
            let end = o.last_seen;
            o.close(end)
        })
    }

    /// 스트림 종료 시각을 알 때 — 마지막 구간을 `t`(영상 끝 시각) 까지로 확정한다.
    pub fn finish_at(&mut self, t: Timestamp) -> Option<Segment> {
        self.open.take().map(|o| o.close(t))
    }
}

/// 두 문자열의 정규화 Levenshtein 유사도(1.0 = 동일, 0.0 = 완전 상이).
/// 빈 문자열 두 개는 1.0 으로 본다.
pub fn similarity(a: &str, b: &str) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    strsim::normalized_levenshtein(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn medoid_beats_longer_misread() {
        let mut m = TemporalMerger::new(0.8);
        m.push(Timestamp(0), "가격 1000원");
        m.push(Timestamp(100), "가격 1000원");
        m.push(Timestamp(200), "가격 10000원");
        assert_eq!(m.finish().unwrap().text, "가격 1000원");
    }

    #[test]
    fn segment_ends_when_change_is_observed() {
        let mut m = TemporalMerger::new(0.8);
        m.push(Timestamp(1000), "첫 자막");
        let s = m.push(Timestamp(2000), "완전히 다른 두번째").unwrap();
        assert_eq!((s.start, s.end), (Timestamp(1000), Timestamp(2000)));
        let last = m.finish_at(Timestamp(3500)).unwrap();
        assert_eq!((last.start, last.end), (Timestamp(2000), Timestamp(3500)));
    }

    #[test]
    fn empty_observation_closes_segment() {
        let mut m = TemporalMerger::new(0.8);
        m.push(Timestamp(0), "자막");
        let s = m.push(Timestamp(700), "  ").unwrap();
        assert_eq!(s.end, Timestamp(700));
        assert!(m.finish().is_none());
    }

    #[test]
    fn out_of_order_is_ignored_and_counted() {
        let mut m = TemporalMerger::new(0.8);
        m.push(Timestamp(1000), "안녕하세요");
        assert!(m.push(Timestamp(500), "안녕하세요").is_none());
        assert_eq!(m.out_of_order(), 1);
        let s = m.finish().unwrap();
        assert!(s.end >= s.start);
    }

    #[test]
    fn max_gap_splits_repeated_text() {
        let mut m = TemporalMerger::new(0.8).with_max_gap(5_000);
        m.push(Timestamp(1_000), "안녕하세요");
        let s = m.push(Timestamp(3_601_000), "안녕하세요").expect("long gap starts a new segment");
        assert_eq!((s.start, s.end), (Timestamp(1_000), Timestamp(1_000)));
        // 제한이 없으면 한 구간.
        let mut m = TemporalMerger::new(0.8);
        m.push(Timestamp(1_000), "안녕하세요");
        assert!(m.push(Timestamp(3_601_000), "안녕하세요").is_none());
    }
}
