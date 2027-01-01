//! The speech engine that is built into the program: transcribe.cpp, which
//! runs Whisper, Parakeet and other speech models from GGUF files on the
//! processor, and the Silero model that tells speech from everything else.
//!
//! A model is loaded when the first piece is to be listened to and stays
//! loaded for the next one: in the worker process, where the engine has
//! all of this done, that is until the worker is replaced.

use std::cell::RefCell;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Once;

use transcribe_cpp::{Model, RunOptions, Session, SessionOptions, Transcript, VadSession};

use super::voice::FRAME;
use crate::extract::ExtractError;

/// The Silero voice activity detector (see `assets/speech/README.md`).
static VOICE_MODEL: &[u8] = include_bytes!("../../assets/speech/silero-vad-v6.2.gguf");
const VOICE_FILE: &str = "silero-vad-v6.2.gguf";

fn quiet() {
    // The library writes what it does to standard error, which belongs
    // to whoever runs the program.
    static QUIET: Once = Once::new();
    QUIET.call_once(transcribe_cpp::disable_logging);
}

/// Can the engine run on this processor? It is built for the processors of
/// the last ten years, and stops the program on an older one.
pub fn usable() -> Result<(), String> {
    #[cfg(target_arch = "x86_64")]
    {
        let enough = std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
            && std::is_x86_feature_detected!("bmi2");
        if !enough {
            return Err(
                "the speech engine needs a processor with AVX2, which this computer does not have"
                    .to_string(),
            );
        }
    }
    Ok(())
}

/// The file with the model that tells speech from everything else, in
/// `dir`: the engine loads models from files, so the one that is part of
/// the program is written out once.
pub fn voice_model(dir: &Path) -> io::Result<PathBuf> {
    let path = dir.join(VOICE_FILE);
    let there = std::fs::metadata(&path)
        .is_ok_and(|metadata| metadata.is_file() && metadata.len() == VOICE_MODEL.len() as u64);
    if !there {
        std::fs::create_dir_all(dir)?;
        // Never half a file under the name.
        let partial = dir.join(format!("{VOICE_FILE}.{}.part", std::process::id()));
        std::fs::write(&partial, VOICE_MODEL)?;
        std::fs::rename(&partial, &path)?;
    }
    Ok(path)
}

fn unavailable(what: &str, path: &Path, why: impl std::fmt::Display) -> ExtractError {
    ExtractError::Unavailable(format!("{what} {} cannot be used: {why}", path.display()))
}

/// Tells speech from everything else, a frame at a time.
pub struct Voice {
    session: VadSession,
    /// Kept loaded for as long as the session is.
    _model: Model,
}

impl Voice {
    pub fn load(path: &Path) -> Result<Voice, ExtractError> {
        usable().map_err(ExtractError::Unavailable)?;
        quiet();
        let model = Model::load(path).map_err(|e| unavailable("the speech detector", path, e))?;
        let session = model
            .vad_session()
            .map_err(|e| unavailable("the speech detector", path, e))?;
        if let Ok(info) = model.vad_info() {
            if info.frame_samples as usize != FRAME || info.sample_rate != super::sound::RATE as i32
            {
                return Err(unavailable(
                    "the speech detector",
                    path,
                    "it is not the one this program was made for",
                ));
            }
        }
        Ok(Voice {
            session,
            _model: model,
        })
    }

    pub fn feed(&mut self, samples: &[f32], scores: &mut Vec<f32>) -> Result<(), ExtractError> {
        if samples.is_empty() {
            return Ok(());
        }
        let result = self
            .session
            .stream_feed(samples)
            .map_err(|e| ExtractError::Parse(e.to_string()))?;
        scores.extend_from_slice(&result.probs);
        Ok(())
    }

    pub fn finish(&mut self, scores: &mut Vec<f32>) -> Result<(), ExtractError> {
        let result = self
            .session
            .stream_flush()
            .map_err(|e| ExtractError::Parse(e.to_string()))?;
        scores.extend_from_slice(&result.probs);
        Ok(())
    }
}

/// A speech model that is ready to listen.
struct Loaded {
    path: PathBuf,
    /// Size and time of the file: another one under the same name is
    /// another model.
    stamp: (u64, Option<std::time::SystemTime>),
    threads: usize,
    session: Session,
    /// The languages it can be told to expect; empty: it is not told.
    languages: Vec<String>,
    _model: Model,
}

thread_local! {
    static LOADED: RefCell<Option<Loaded>> = const { RefCell::new(None) };
}

fn load(path: &Path, threads: usize) -> Result<Loaded, ExtractError> {
    usable().map_err(ExtractError::Unavailable)?;
    quiet();
    let metadata = std::fs::metadata(path).map_err(|e| unavailable("the speech model", path, e))?;
    let model = Model::load(path).map_err(|e| unavailable("the speech model", path, e))?;
    let capabilities = model
        .capabilities()
        .map_err(|e| unavailable("the speech model", path, e))?;
    let session = model
        .session_with(&SessionOptions {
            n_threads: threads.clamp(1, 64) as i32,
            ..Default::default()
        })
        .map_err(|e| unavailable("the speech model", path, e))?;
    Ok(Loaded {
        path: path.to_path_buf(),
        stamp: (metadata.len(), metadata.modified().ok()),
        threads,
        session,
        languages: capabilities.languages,
        _model: model,
    })
}

/// A line of what was heard that has no end of a sentence in it is ended
/// after this long.
const LINE_MS: i64 = 15_000;

/// What the engine heard, in lines, each with the millisecond of the
/// piece at which it begins. Models say where things are said as finely
/// as they can: for every word (Parakeet), or for every sentence or so
/// (Whisper), and some not at all. Words become sentences here; what has
/// no times is one line, from the beginning.
fn lines_of(transcript: &Transcript) -> Vec<(u32, String)> {
    let whole = || vec![(0, transcript.text.clone())];
    let mut lines: Vec<(i64, String)> = Vec::new();
    // Words are put together with blanks between them, which is right
    // where what was heard is those words with blanks between them, and
    // not for a language that is written without, or for a model whose
    // words are pieces of words.
    let spelled_out = !transcript.words.is_empty()
        && transcript.text.split_whitespace().eq(transcript
            .words
            .iter()
            .flat_map(|word| word.text.split_whitespace()));
    if spelled_out {
        let mut open = false;
        for word in &transcript.words {
            let text = word.text.trim();
            if text.is_empty() {
                continue;
            }
            match lines.last_mut() {
                Some((begun, line)) if open && word.t0_ms - *begun < LINE_MS => {
                    line.push(' ');
                    line.push_str(text);
                }
                _ => lines.push((word.t0_ms, text.to_string())),
            }
            open = !text.ends_with(['.', '?', '!', '\u{3002}', '\u{FF1F}', '\u{FF01}']);
        }
    } else {
        lines.extend(
            transcript
                .segments
                .iter()
                .map(|segment| (segment.t0_ms, segment.text.clone())),
        );
    }
    // The lines are another way of writing what was heard: where they
    // say something else, what was heard counts.
    let letters = |text: &str| -> String { text.chars().filter(|c| c.is_alphanumeric()).collect() };
    let same = letters(&transcript.text)
        == lines
            .iter()
            .map(|(_, line)| letters(line))
            .collect::<String>();
    if !same {
        return whole();
    }
    // Times that go backwards are no times.
    let mut latest = 0;
    lines
        .into_iter()
        .map(|(ms, line)| {
            latest = ms.clamp(latest, i64::from(u32::MAX));
            (latest as u32, line)
        })
        .collect()
}

/// What is said in `samples`, one piece of a recording, as the model at
/// `model` hears it: in lines, each with the millisecond of the piece at
/// which it begins.
pub fn transcribe(
    model: &Path,
    samples: &[f32],
    language: &str,
    threads: usize,
) -> Result<Vec<(u32, String)>, ExtractError> {
    if samples.is_empty() {
        return Ok(Vec::new());
    }
    LOADED.with(|loaded| {
        let mut loaded = loaded.borrow_mut();
        let stamp = std::fs::metadata(model)
            .ok()
            .map(|metadata| (metadata.len(), metadata.modified().ok()));
        let same = loaded.as_ref().is_some_and(|loaded| {
            loaded.path == model && loaded.threads == threads && Some(loaded.stamp) == stamp
        });
        if !same {
            // The one before goes first: two do not have to fit together.
            *loaded = None;
            *loaded = Some(load(model, threads)?);
        }
        let loaded = loaded.as_mut().expect("loaded above");
        let options = RunOptions {
            // A model that knows the language is told; one that does not
            // know it, or knows only one, finds its own way.
            language: loaded
                .languages
                .iter()
                .any(|known| known == language)
                .then(|| language.to_string()),
            ..Default::default()
        };
        let transcript = loaded
            .session
            .run(samples, &options)
            .map_err(|e| ExtractError::Parse(e.to_string()))?;
        Ok(lines_of(&transcript))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use transcribe_cpp::{Segment, Word};

    fn word(t0_ms: i64, text: &str) -> Word {
        Word {
            t0_ms,
            t1_ms: t0_ms + 200,
            text: text.to_string(),
            ..Default::default()
        }
    }

    fn segment(t0_ms: i64, text: &str) -> Segment {
        Segment {
            t0_ms,
            t1_ms: t0_ms + 2000,
            text: text.to_string(),
            ..Default::default()
        }
    }

    #[test]
    fn words_with_times_become_sentences_with_times() {
        // As Parakeet says it: one segment, and a time for every word.
        let text = "At another time Harold asked, What is your country, Olaf? Have you \
                    always been a thrall? The thrall's eyes flashed.";
        let mut at = 160;
        let words: Vec<Word> = text
            .split(' ')
            .map(|text| {
                at += 400;
                word(at - 400, text)
            })
            .collect();
        let transcript = Transcript {
            text: text.to_string(),
            segments: vec![segment(160, text)],
            words,
            ..Default::default()
        };
        assert_eq!(
            lines_of(&transcript),
            [
                (
                    160,
                    "At another time Harold asked, What is your country, Olaf?".to_string()
                ),
                (4_160, "Have you always been a thrall?".to_string()),
                (6_560, "The thrall's eyes flashed.".to_string()),
            ]
        );

        // Talk without an end is ended after a quarter of a minute.
        let endless: Vec<&str> = std::iter::repeat_n("and", 50).collect();
        let transcript = Transcript {
            text: endless.join(" "),
            words: endless
                .iter()
                .enumerate()
                .map(|(i, text)| word(i as i64 * 1000, text))
                .collect(),
            ..Default::default()
        };
        let lines = lines_of(&transcript);
        let begun: Vec<u32> = lines.iter().map(|(ms, _)| *ms).collect();
        assert_eq!(begun, [0, 15_000, 30_000, 45_000]);
        assert_eq!(lines[0].1.split(' ').count(), 15);
    }

    #[test]
    fn words_that_are_not_what_was_heard_are_not_put_together() {
        // Written without blanks, and said word by word.
        let transcript = Transcript {
            text: "今日は晴れです。明日は雨です。".to_string(),
            segments: vec![
                segment(0, "今日は晴れです。"),
                segment(2100, "明日は雨です。"),
            ],
            words: vec![word(0, "今日"), word(300, "は"), word(500, "晴れです。")],
            ..Default::default()
        };
        assert_eq!(
            lines_of(&transcript),
            [
                (0, "今日は晴れです。".to_string()),
                (2100, "明日は雨です。".to_string()),
            ]
        );
        // Pieces of words.
        let transcript = Transcript {
            text: "Harold asked".to_string(),
            words: vec![word(0, "Har"), word(200, "old"), word(400, "asked")],
            ..Default::default()
        };
        assert_eq!(lines_of(&transcript), [(0, "Harold asked".to_string())]);
    }

    #[test]
    fn segments_are_lines() {
        // As Whisper says it: a time for every sentence or so.
        let transcript = Transcript {
            text: " At another time, Harold asked, What is your country, Olaf?".to_string(),
            segments: vec![
                segment(0, " At another time, Harold asked,"),
                segment(1960, " What is your country, Olaf?"),
            ],
            ..Default::default()
        };
        assert_eq!(
            lines_of(&transcript),
            [
                (0, " At another time, Harold asked,".to_string()),
                (1960, " What is your country, Olaf?".to_string()),
            ]
        );

        // Times that make no sense are put in order.
        let transcript = Transcript {
            text: "one two three".to_string(),
            segments: vec![
                segment(5000, "one"),
                segment(-20, "two"),
                segment(7000, "three"),
            ],
            ..Default::default()
        };
        let begun: Vec<u32> = lines_of(&transcript).iter().map(|(ms, _)| *ms).collect();
        assert_eq!(begun, [5000, 5000, 7000]);
    }

    #[test]
    fn without_times_what_was_heard_is_one_line() {
        let transcript = Transcript {
            text: "walrus harbour".to_string(),
            ..Default::default()
        };
        assert_eq!(lines_of(&transcript), [(0, "walrus harbour".to_string())]);
        // Lines that say something else than what was heard do not count.
        let transcript = Transcript {
            text: "walrus harbour".to_string(),
            segments: vec![segment(0, "walrus"), segment(900, "harbor")],
            ..Default::default()
        };
        assert_eq!(lines_of(&transcript), [(0, "walrus harbour".to_string())]);
    }
}
