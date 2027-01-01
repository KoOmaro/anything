//! Where somebody speaks in a recording.
//!
//! A speech model that is given music or noise does not say "nothing": it
//! makes words up. So a recording is first gone through once, quickly, by
//! a detector that only tells speech from everything else, and the model
//! gets what the detector found, in pieces it can take at once. A song, a
//! ring tone or an hour of silence is over in that first pass.

use std::path::{Path, PathBuf};

use super::sound::{Listening, RATE};
use crate::extract::ExtractError;

/// A piece is at most this long: what a speech model takes at once is
/// thirty seconds or less.
pub const PIECE_MS: u32 = 28_000;
/// The detector says once for this many samples how likely speech is.
pub const FRAME: usize = 512;
const FRAME_MS: f64 = FRAME as f64 * 1000.0 / RATE as f64;

/// A frame this likely to be speech begins a stretch of it. The detector
/// is sure of itself where there is nothing to hear: music, noise and
/// silence stay below a tenth all the way, and speech that is easy to
/// hear is above nine tenths. What lies between is speech that is hard to
/// hear (a bad line, a room full of people), of which too little is
/// worse than too much: the model that listens leaves out what is none.
const SPEECH: f32 = 0.3;
/// Inside a stretch, a frame less likely than this is a pause.
const PAUSE: f32 = 0.15;
/// A pause this long ends a stretch.
const MIN_PAUSE_MS: f64 = 600.0;
/// A stretch as short as this is a cough or a click.
const MIN_SPEECH_MS: f64 = 250.0;
/// This much is kept on both sides of a stretch: a word begins before the
/// detector is sure of it.
const PAD_MS: f64 = 300.0;
/// Stretches no further apart than this go into one piece, if they fit.
const JOIN_MS: u32 = 2_000;

/// A stretch of a recording to listen to, in milliseconds from its start.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Piece {
    pub start_ms: u32,
    pub end_ms: u32,
}

/// What listening to a recording is going to take.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    /// How long the recording is, or how much of it was gone through.
    pub duration_ms: u64,
    /// The recording goes on after that: the rest is left out.
    pub cut_short: bool,
    /// Where somebody speaks, in the order of the recording.
    pub pieces: Vec<Piece>,
}

impl Plan {
    /// How much there is to listen to.
    pub fn speech_ms(&self) -> u64 {
        self.pieces
            .iter()
            .map(|piece| (piece.end_ms - piece.start_ms) as u64)
            .sum()
    }

    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(13 + self.pieces.len() * 8);
        out.extend_from_slice(&self.duration_ms.to_le_bytes());
        out.push(u8::from(self.cut_short));
        out.extend_from_slice(&(self.pieces.len() as u32).to_le_bytes());
        for piece in &self.pieces {
            out.extend_from_slice(&piece.start_ms.to_le_bytes());
            out.extend_from_slice(&piece.end_ms.to_le_bytes());
        }
        out
    }

    pub(crate) fn decode(body: &[u8]) -> Option<Plan> {
        let duration_ms = u64::from_le_bytes(body.get(..8)?.try_into().ok()?);
        let cut_short = *body.get(8)? != 0;
        let count = u32::from_le_bytes(body.get(9..13)?.try_into().ok()?) as usize;
        let pieces = body.get(13..13 + count.checked_mul(8)?)?;
        Some(Plan {
            duration_ms,
            cut_short,
            pieces: pieces
                .chunks_exact(8)
                .map(|piece| Piece {
                    start_ms: u32::from_le_bytes(piece[..4].try_into().unwrap()),
                    end_ms: u32::from_le_bytes(piece[4..].try_into().unwrap()),
                })
                .collect(),
        })
    }
}

/// What tells speech from everything else.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Detector {
    /// A model made for it: the file it is in.
    Model(PathBuf),
    /// Nothing but how loud it is: whatever is not silence counts as
    /// speech. For a transcriber that knows speech from music by itself.
    Loudness,
}

impl Detector {
    pub(crate) fn to_spec(&self) -> String {
        match self {
            Detector::Model(path) => format!("model\t{}", path.to_string_lossy()),
            Detector::Loudness => "loudness".to_string(),
        }
    }

    pub(crate) fn from_spec(spec: &str) -> Option<Detector> {
        match spec.split_once('\t') {
            Some(("model", path)) => Some(Detector::Model(PathBuf::from(path))),
            None if spec == "loudness" => Some(Detector::Loudness),
            _ => None,
        }
    }
}

/// Says for every [`FRAME`] samples it is given how likely they are speech.
trait Scorer {
    fn feed(&mut self, samples: &[f32], scores: &mut Vec<f32>) -> Result<(), ExtractError>;
    fn finish(&mut self, scores: &mut Vec<f32>) -> Result<(), ExtractError>;
}

/// Speech is whatever can be heard at all.
#[derive(Default)]
struct Loudness {
    /// Samples of a frame that is not full yet.
    rest: Vec<f32>,
}

impl Loudness {
    fn score(frame: &[f32]) -> f32 {
        let power = frame.iter().map(|s| s * s).sum::<f32>() / frame.len().max(1) as f32;
        // -50 dB: a quiet room is below that, a quiet voice is not.
        if power.sqrt() > 0.003 {
            1.0
        } else {
            0.0
        }
    }
}

impl Scorer for Loudness {
    fn feed(&mut self, samples: &[f32], scores: &mut Vec<f32>) -> Result<(), ExtractError> {
        self.rest.extend_from_slice(samples);
        let whole = self.rest.len() / FRAME * FRAME;
        scores.extend(self.rest[..whole].chunks_exact(FRAME).map(Loudness::score));
        self.rest.drain(..whole);
        Ok(())
    }

    fn finish(&mut self, scores: &mut Vec<f32>) -> Result<(), ExtractError> {
        if !self.rest.is_empty() {
            scores.push(Loudness::score(&self.rest));
            self.rest.clear();
        }
        Ok(())
    }
}

#[cfg(feature = "speech")]
impl Scorer for super::builtin::Voice {
    fn feed(&mut self, samples: &[f32], scores: &mut Vec<f32>) -> Result<(), ExtractError> {
        super::builtin::Voice::feed(self, samples, scores)
    }

    fn finish(&mut self, scores: &mut Vec<f32>) -> Result<(), ExtractError> {
        super::builtin::Voice::finish(self, scores)
    }
}

fn scorer(detector: &Detector) -> Result<Box<dyn Scorer>, ExtractError> {
    match detector {
        Detector::Loudness => Ok(Box::new(Loudness::default())),
        #[cfg(feature = "speech")]
        Detector::Model(path) => Ok(Box::new(super::builtin::Voice::load(path)?)),
        #[cfg(not(feature = "speech"))]
        Detector::Model(_) => Err(ExtractError::Unavailable(super::NOT_BUILT_IN.to_string())),
    }
}

/// Go through the recording at `path` once and say where somebody speaks.
/// At most the first `limit_ms` of it, if that is not 0.
pub fn survey(path: &Path, detector: &Detector, limit_ms: u64) -> Result<Plan, ExtractError> {
    let mut scorer = scorer(detector)?;
    let mut listening = Listening::of(path)?;
    let limit = match limit_ms {
        0 => u64::MAX,
        limit => limit.saturating_mul(RATE as u64) / 1000,
    };
    let mut scores = Vec::new();
    let mut samples = Vec::new();
    let mut heard = 0u64;
    let mut cut_short = false;
    loop {
        samples.clear();
        let more = listening.next(&mut samples)?;
        let room = (limit - heard).min(samples.len() as u64) as usize;
        if room < samples.len() {
            cut_short = true;
        }
        scorer.feed(&samples[..room], &mut scores)?;
        heard += room as u64;
        if !more || cut_short {
            break;
        }
    }
    scorer.finish(&mut scores)?;
    let duration_ms = heard * 1000 / RATE as u64;
    Ok(Plan {
        duration_ms,
        cut_short,
        pieces: pieces(&scores, duration_ms),
    })
}

/// The stretches of speech that the scores of a recording show, put
/// together into pieces a model takes at once.
pub(crate) fn pieces(scores: &[f32], duration_ms: u64) -> Vec<Piece> {
    let frames = |ms: f64| (ms / FRAME_MS).ceil() as usize;
    // Stretches of speech, in frames.
    let mut stretches: Vec<(usize, usize)> = Vec::new();
    let mut open: Option<usize> = None;
    // Where the pause that may end the open stretch began.
    let mut pause: Option<usize> = None;
    for (i, &score) in scores.iter().enumerate() {
        match open {
            None if score >= SPEECH => {
                open = Some(i);
                pause = None;
            }
            None => {}
            Some(start) => {
                if score >= PAUSE {
                    pause = None;
                } else {
                    let since = *pause.get_or_insert(i);
                    if i + 1 - since >= frames(MIN_PAUSE_MS) {
                        stretches.push((start, since));
                        open = None;
                        pause = None;
                    }
                }
            }
        }
    }
    if let Some(start) = open {
        stretches.push((start, pause.unwrap_or(scores.len())));
    }
    stretches.retain(|(start, end)| end - start >= frames(MIN_SPEECH_MS));

    let limit = duration_ms.min(u32::MAX as u64) as u32;
    let ms = |frame: usize| (frame as f64 * FRAME_MS) as i64;
    let mut pieces: Vec<Piece> = Vec::new();
    for (start, end) in stretches {
        let mut start_ms = (ms(start) - PAD_MS as i64).max(0) as u32;
        let end_ms = ((ms(end) + PAD_MS as i64).min(limit as i64).max(0)) as u32;
        // Not into the piece before.
        if let Some(last) = pieces.last() {
            start_ms = start_ms.max(last.end_ms);
        }
        if end_ms <= start_ms {
            continue;
        }
        // Too long to take at once: cut where it is least likely that
        // somebody is in the middle of a word.
        while end_ms - start_ms > PIECE_MS {
            let from = ((start_ms + PIECE_MS * 2 / 3) as f64 / FRAME_MS) as usize;
            let to = (((start_ms + PIECE_MS) as f64 / FRAME_MS) as usize).min(scores.len());
            let cut = (from..to)
                .min_by(|a, b| scores[*a].total_cmp(&scores[*b]))
                .map_or(start_ms + PIECE_MS, |frame| ms(frame) as u32)
                .clamp(start_ms + 1, start_ms + PIECE_MS);
            pieces.push(Piece {
                start_ms,
                end_ms: cut,
            });
            start_ms = cut;
        }
        match pieces.last_mut() {
            // Close enough to the one before, and together not too long:
            // a model does better with a sentence than with half of one.
            Some(last)
                if end_ms - last.start_ms <= PIECE_MS && start_ms - last.end_ms <= JOIN_MS =>
            {
                last.end_ms = end_ms
            }
            _ => pieces.push(Piece { start_ms, end_ms }),
        }
    }
    pieces
}

/// `ms` as a time in a recording: `3:07`, `1:02:45`.
pub fn clock(ms: u64) -> String {
    let seconds = ms / 1000;
    let (hours, minutes, seconds) = (seconds / 3600, seconds / 60 % 60, seconds % 60);
    if hours > 0 {
        format!("{hours}:{minutes:02}:{seconds:02}")
    } else {
        format!("{minutes}:{seconds:02}")
    }
}

#[cfg(test)]
mod tests {
    use super::super::sound::tests::{tone, write_wav};
    use super::*;

    /// Scores for `seconds` of speech or of something else.
    fn frames(seconds: f64, speech: bool) -> Vec<f32> {
        let count = (seconds * 1000.0 / FRAME_MS).round() as usize;
        vec![if speech { 0.9 } else { 0.05 }; count]
    }

    #[test]
    fn stretches_of_speech_become_pieces() {
        let mut scores = Vec::new();
        scores.extend(frames(2.0, false));
        scores.extend(frames(5.0, true));
        // A breath: not the end of what is being said.
        scores.extend(frames(0.3, false));
        scores.extend(frames(4.0, true));
        scores.extend(frames(10.0, false));
        // A click.
        scores.extend(frames(0.1, true));
        scores.extend(frames(10.0, false));
        scores.extend(frames(3.0, true));
        let found = pieces(&scores, 40_000);
        assert_eq!(found.len(), 2, "{found:?}");
        // A little is kept on both sides.
        assert!((1_700..=2_000).contains(&found[0].start_ms), "{found:?}");
        assert!((11_300..=11_700).contains(&found[0].end_ms), "{found:?}");
        assert!((31_000..=31_400).contains(&found[1].start_ms), "{found:?}");
        // Not past the end of the recording.
        assert!(found[1].end_ms <= 40_000, "{found:?}");
    }

    #[test]
    fn nothing_but_noise_is_no_piece_at_all() {
        assert!(pieces(&frames(300.0, false), 300_000).is_empty());
        assert!(pieces(&[], 0).is_empty());
    }

    #[test]
    fn a_long_speech_is_cut_where_it_is_quietest() {
        let mut scores = frames(25.0, true);
        // Somebody hesitates, too briefly for the stretch to end.
        scores.extend(vec![0.4; 6]);
        scores.extend(frames(50.0, true));
        let found = pieces(&scores, 76_000);
        assert!(found.len() >= 3, "{found:?}");
        for pair in found.windows(2) {
            assert_eq!(pair[0].end_ms, pair[1].start_ms, "{found:?}");
        }
        for piece in &found {
            assert!(piece.end_ms - piece.start_ms <= PIECE_MS, "{found:?}");
        }
        // The first cut is at the hesitation.
        assert!((24_900..=25_300).contains(&found[0].end_ms), "{found:?}");
    }

    #[test]
    fn sentences_close_together_are_heard_together() {
        let mut scores = Vec::new();
        for _ in 0..3 {
            scores.extend(frames(4.0, true));
            scores.extend(frames(1.0, false));
        }
        // Far from the others.
        scores.extend(frames(8.0, false));
        scores.extend(frames(4.0, true));
        let found = pieces(&scores, 30_000);
        assert_eq!(found.len(), 2, "{found:?}");
        assert!(found[0].end_ms - found[0].start_ms > 13_000, "{found:?}");
    }

    #[test]
    fn a_plan_survives_the_way_to_another_process() {
        let plan = Plan {
            duration_ms: 3_723_000,
            cut_short: true,
            pieces: vec![
                Piece {
                    start_ms: 0,
                    end_ms: 27_500,
                },
                Piece {
                    start_ms: 3_600_000,
                    end_ms: 3_612_345,
                },
            ],
        };
        assert_eq!(Plan::decode(&plan.encode()), Some(plan.clone()));
        assert_eq!(plan.speech_ms(), 39_845);
        assert_eq!(Plan::decode(&plan.encode()[..20]), None);
        let detector = Detector::Model(PathBuf::from("/models/voice detector.gguf"));
        assert_eq!(Detector::from_spec(&detector.to_spec()), Some(detector));
        assert_eq!(
            Detector::from_spec(&Detector::Loudness.to_spec()),
            Some(Detector::Loudness)
        );
        assert_eq!(Detector::from_spec("smell"), None);
    }

    #[test]
    fn what_can_be_heard_is_found_by_how_loud_it_is() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("memo.wav");
        let mut samples = vec![0.0; 44_100 * 3];
        samples.extend(tone(44_100, 220.0, 4.0));
        samples.extend(vec![0.0; 44_100 * 5]);
        samples.extend(tone(44_100, 330.0, 2.0));
        samples.extend(vec![0.0; 44_100]);
        write_wav(&path, 44_100, &samples);

        let plan = survey(&path, &Detector::Loudness, 0).unwrap();
        assert_eq!(plan.duration_ms, 15_000);
        assert!(!plan.cut_short);
        assert_eq!(plan.pieces.len(), 2, "{plan:?}");
        assert!(
            (2_600..=3_000).contains(&plan.pieces[0].start_ms),
            "{plan:?}"
        );
        assert!((7_000..=7_400).contains(&plan.pieces[0].end_ms), "{plan:?}");
        assert!(
            (11_600..=12_000).contains(&plan.pieces[1].start_ms),
            "{plan:?}"
        );

        // No further than asked.
        let plan = survey(&path, &Detector::Loudness, 10_000).unwrap();
        assert_eq!(plan.duration_ms, 10_000);
        assert!(plan.cut_short);
        assert_eq!(plan.pieces.len(), 1, "{plan:?}");

        // Silence is over in one pass.
        write_wav(&path, 8_000, &vec![0.0; 8_000 * 20]);
        let plan = survey(&path, &Detector::Loudness, 0).unwrap();
        assert_eq!(plan.duration_ms, 20_000);
        assert!(plan.pieces.is_empty());
    }

    #[test]
    fn times_read_like_a_clock() {
        assert_eq!(clock(0), "0:00");
        assert_eq!(clock(187_900), "3:07");
        assert_eq!(clock(3_765_000), "1:02:45");
    }
}
