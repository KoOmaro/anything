//! Hearing recordings: what is said in a voice memo, a meeting or a
//! podcast, written down so that it can be searched like any other text.
//!
//! A recording is decoded ([`sound`]), gone through once for the stretches
//! in which somebody speaks ([`voice`]), and those are given to a speech
//! model piece by piece. What comes back is remembered by the contents of
//! the file ([`cache`]). The engine does all of this in a lane of its own
//! that waits for everything else (see `engine`); [`hear_file`] does it
//! for one file, on the spot.
//!
//! The speech engine is transcribe.cpp, built into the program where the
//! `speech` feature says so; the model it listens with is a file that the
//! person using the program supplies. A program around the engine can
//! bring a transcriber of its own instead ([`HostTranscriber`]).

#[cfg(feature = "speech")]
mod builtin;
pub mod cache;
pub mod models;
pub mod sound;
pub mod times;
pub mod voice;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::config::{Config, DataPaths};
use crate::extract::{panic_message, ExtractError};
pub use voice::{clock, Detector, Piece, Plan};

/// Said where a model is asked for and the program has no speech engine.
pub(crate) const NOT_BUILT_IN: &str = "this build of Anything has no speech engine";

/// A transcriber that the program around the engine brings along.
///
/// It is called on the engine's listening thread, one piece at a time,
/// and always in this process: there is no handing it to a worker.
pub trait HostTranscriber: Send + Sync {
    /// What is said in `samples`: mono, 16 000 to the second, at most half
    /// a minute. `language` is the one the settings name, or empty. An
    /// error is a piece that could not be made out; the next one is tried
    /// all the same.
    fn transcribe(&self, samples: &[f32], language: &str) -> Result<String, String>;
}

/// A [`HostTranscriber`] as a backend: two are the same when they are one.
#[derive(Clone)]
struct Hosted(Arc<dyn HostTranscriber>);

impl std::fmt::Debug for Hosted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Hosted")
    }
}

impl PartialEq for Hosted {
    fn eq(&self, other: &Hosted) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Hosted {}

/// What listens.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Backend {
    /// The speech engine that is part of the program, with this model.
    #[cfg_attr(not(feature = "speech"), allow(dead_code))]
    Model {
        model: PathBuf,
        /// The model that tells speech from everything else.
        voice: PathBuf,
    },
    /// What the program around the engine brought along.
    Host(Hosted),
}

/// Something that can write down what is said in a recording.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Transcriber {
    backend: Backend,
    /// For people: "whisper-base-Q8_0".
    pub name: String,
    /// Tells this one from every other (see [`Self::id`]).
    identity: String,
}

/// Why there is nothing to listen with, for people.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Missing(pub String);

impl std::fmt::Display for Missing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// The model files in `dir`, by name.
fn models_in(dir: &Path) -> Vec<PathBuf> {
    let mut models: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path
                    .extension()
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
        })
        .collect();
    models.sort();
    models
}

/// The file that the configuration means by `name`: a name without a
/// folder is a model in the models folder, so that an index that is
/// carried about (see [`crate::config::portable_folder`]) finds its model wherever
/// it is; anything else is the path of a file.
pub fn named_model(name: &str, paths: &DataPaths) -> PathBuf {
    let path = Path::new(name);
    let bare = path.components().count() == 1
        && matches!(
            path.components().next(),
            Some(std::path::Component::Normal(_))
        );
    if bare {
        paths.models_dir().join(path)
    } else {
        path.to_path_buf()
    }
}

/// Why this program cannot listen to anything on this computer, whatever
/// model it is given: it was built without the speech engine, or the
/// processor is too old for it. `None`: it can.
pub fn engine_problem() -> Option<String> {
    #[cfg(feature = "speech")]
    {
        builtin::usable().err()
    }
    #[cfg(not(feature = "speech"))]
    {
        Some(NOT_BUILT_IN.to_string())
    }
}

impl Transcriber {
    /// The speech engine of the program with the model the configuration
    /// names, or the one in the models folder.
    pub fn find(config: &Config, paths: &DataPaths) -> Result<Transcriber, Missing> {
        if !cfg!(feature = "speech") {
            // Without the engine no model is of any use: that is said
            // first.
            return Err(Missing(NOT_BUILT_IN.to_string()));
        }
        let model = if config.speech_model.is_empty() {
            let dir = paths.models_dir();
            let mut found = models_in(&dir);
            match found.len() {
                0 => {
                    return Err(Missing(format!(
                        "no speech model: none is named in the settings, and there is none in {}",
                        dir.display()
                    )))
                }
                1 => found.remove(0),
                _ => {
                    return Err(Missing(format!(
                        "there are several speech models in {}: the settings have to name one",
                        dir.display()
                    )))
                }
            }
        } else {
            named_model(&config.speech_model, paths)
        };
        Transcriber::with_model(&model, paths)
    }

    /// The speech engine of the program with the model at `model`.
    pub fn with_model(model: &Path, paths: &DataPaths) -> Result<Transcriber, Missing> {
        let metadata = std::fs::metadata(model)
            .ok()
            .filter(|metadata| metadata.is_file())
            .ok_or_else(|| Missing(format!("the speech model {} is not there", model.display())))?;
        let name = model
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_default();
        #[cfg(feature = "speech")]
        {
            builtin::usable().map_err(Missing)?;
            let voice = builtin::voice_model(&paths.speech_cache_dir()).map_err(|e| {
                Missing(format!(
                    "cannot write to {}: {e}",
                    paths.speech_cache_dir().display()
                ))
            })?;
            Ok(Transcriber {
                backend: Backend::Model {
                    model: model.to_path_buf(),
                    voice,
                },
                // Another file of the same name is another model.
                // The 2 is for what this program remembers of a piece:
                // with version 0.15 that is the times of its sentences as
                // well, which what was remembered before does not have.
                identity: format!("{}:{}:2", name.to_lowercase(), metadata.len()),
                name,
            })
        }
        #[cfg(not(feature = "speech"))]
        {
            let _ = (metadata, name, paths);
            Err(Missing(NOT_BUILT_IN.to_string()))
        }
    }

    /// A transcriber that the program around the engine brings along.
    /// `name` is for people, and tells it from others: one that hears
    /// differently has to be called differently.
    pub fn hosted(name: &str, transcriber: Arc<dyn HostTranscriber>) -> Transcriber {
        Transcriber {
            backend: Backend::Host(Hosted(transcriber)),
            name: name.to_string(),
            identity: format!("host:{}", name.to_lowercase()),
        }
    }

    /// It listens in this process only (see [`HostTranscriber`]).
    pub fn is_hosted(&self) -> bool {
        matches!(self.backend, Backend::Host(_))
    }

    /// What tells it where somebody speaks.
    pub fn detector(&self) -> Detector {
        match &self.backend {
            Backend::Model { voice, .. } => Detector::Model(voice.clone()),
            Backend::Host(_) => Detector::Loudness,
        }
    }

    /// Names a transcriber and a language: two that differ hear
    /// differently, so their results are not interchangeable.
    pub fn id(&self, language: &str) -> String {
        format!("{}/{language}", self.identity)
    }

    /// For people: who listens, for which language.
    pub fn describe(&self, language: &str) -> String {
        if language.is_empty() {
            self.name.clone()
        } else {
            format!("{} ({})", self.name, crate::ocr::language_name(language))
        }
    }

    /// One line that [`Self::from_spec`] understands, for handing the
    /// transcriber to a worker process.
    pub(crate) fn to_spec(&self) -> String {
        match &self.backend {
            Backend::Model { model, voice } => format!(
                "model\t{}\t{}\t{}\t{}",
                model.to_string_lossy(),
                voice.to_string_lossy(),
                self.name,
                self.identity
            ),
            // Nothing a worker could make a transcriber of: see
            // `from_spec`, and `Extractor::hear`, which never asks.
            Backend::Host(_) => "host".to_string(),
        }
    }

    pub(crate) fn from_spec(spec: &str) -> Option<Transcriber> {
        let mut fields = spec.split('\t');
        if fields.next()? != "model" {
            return None;
        }
        let model = PathBuf::from(fields.next()?);
        let voice = PathBuf::from(fields.next()?);
        Some(Transcriber {
            backend: Backend::Model { model, voice },
            name: fields.next()?.to_string(),
            identity: fields.next()?.to_string(),
        })
    }

    /// What is said in `samples` (mono, [`sound::RATE`] to the second, one
    /// piece), in this process: one line of text, with the times of its
    /// sentences in it where the model says them ([`times::lines`] takes
    /// it apart). A panic in the transcriber is an error.
    pub(crate) fn transcribe(
        &self,
        samples: &[f32],
        language: &str,
        threads: usize,
    ) -> Result<String, ExtractError> {
        let heard =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match &self.backend {
                #[cfg(feature = "speech")]
                Backend::Model { model, .. } => {
                    builtin::transcribe(model, samples, language, threads)
                }
                #[cfg(not(feature = "speech"))]
                Backend::Model { .. } => {
                    let _ = threads;
                    Err(ExtractError::Unavailable(NOT_BUILT_IN.to_string()))
                }
                // A transcriber of the program's own says what it heard,
                // and not when.
                Backend::Host(host) => host
                    .0
                    .transcribe(samples, language)
                    .map(|heard| vec![(0, heard)])
                    .map_err(ExtractError::Parse),
            }))
            .unwrap_or_else(|payload| Err(ExtractError::Panic(panic_message(payload))))?;
        let lines: Vec<(u32, String)> = heard
            .into_iter()
            .map(|(ms, line)| (ms, spoken(&line)))
            .filter(|(_, line)| !line.is_empty())
            .collect();
        Ok(times::join(&lines))
    }
}

/// What a model wrote, without what it says about sounds that are not
/// words ("[BLANK_AUDIO]", "(music)"), on one line.
pub(crate) fn spoken(heard: &str) -> String {
    let mut words = String::with_capacity(heard.len());
    let mut depth = 0usize;
    for c in heard.chars() {
        match c {
            '[' | '(' => depth += 1,
            ']' | ')' if depth > 0 => depth -= 1,
            _ if depth > 0 => {}
            c if c.is_whitespace() || c.is_control() => {
                if !words.is_empty() && !words.ends_with(' ') {
                    words.push(' ');
                }
            }
            c => words.push(c),
        }
    }
    words.truncate(words.trim_end().len());
    // Marks of music and nothing else are not something anybody said.
    if words.chars().all(|c| !c.is_alphanumeric()) {
        words.clear();
    }
    words
}

/// What to do to have recordings listened to, for people.
pub fn how_to_get_one(paths: &DataPaths) -> String {
    if cfg!(feature = "speech") {
        format!(
            "The window fetches one when asked to: Settings, Indexing. Or put a speech model \
             (a GGUF file for transcribe.cpp: Whisper, Parakeet and others, from \
             https://huggingface.co/handy-computer) into {}, or name one with \
             `anything-cli audio on --model <file>`.",
            paths.models_dir().display()
        )
    } else {
        "The programs that are offered for download have one; one that is built from the \
         source has it unless the `speech` feature was switched off."
            .to_string()
    }
}

/// What a recording says.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Heard {
    pub plan: Plan,
    /// What is said in each piece of the plan in which something was made
    /// out, in the order of the recording.
    pub pieces: Vec<(Piece, String)>,
    /// What went wrong on the way, if something did.
    pub problem: Option<String>,
}

impl Heard {
    /// What is said, a line for every piece.
    pub fn text(&self) -> String {
        let mut text = String::new();
        for (_, words) in &self.pieces {
            for (i, (_, line)) in times::lines(words).into_iter().enumerate() {
                if i > 0 {
                    text.push(' ');
                }
                text.push_str(line);
            }
            text.push('\n');
        }
        text
    }

    /// What is said, a line for every sentence or so, each with the
    /// millisecond of the recording at which it begins.
    pub fn lines(&self) -> Vec<(u64, &str)> {
        self.pieces
            .iter()
            .flat_map(|(piece, words)| {
                times::lines(words)
                    .into_iter()
                    .map(|(ms, line)| (u64::from(piece.start_ms) + u64::from(ms), line))
            })
            .collect()
    }
}

/// What the recording at `path` says, heard by `transcriber`. Without the
/// engine and its memory; for looking at single files.
///
/// At most `limit_ms` of the recording are listened to (0: all of it).
/// `progress` is told the piece being listened to and how many there are
/// (both counted from 1).
pub fn hear_file(
    path: &Path,
    transcriber: &Transcriber,
    language: &str,
    threads: usize,
    limit_ms: u64,
    mut progress: impl FnMut(u32, u32),
) -> Result<Heard, ExtractError> {
    let plan = voice::survey(path, &transcriber.detector(), limit_ms)?;
    let mut heard = Heard {
        plan: plan.clone(),
        ..Heard::default()
    };
    let mut failed = 0;
    for (i, piece) in plan.pieces.iter().enumerate() {
        progress(i as u32 + 1, plan.pieces.len() as u32);
        let last = i + 1 == plan.pieces.len();
        let words = sound::clip(path, piece.start_ms as u64, piece.end_ms as u64, last)
            .and_then(|samples| transcriber.transcribe(&samples, language, threads));
        match words {
            Ok(words) if words.is_empty() => {}
            Ok(words) => heard.pieces.push((*piece, words)),
            Err(e @ (ExtractError::Unavailable(_) | ExtractError::Io(_))) => {
                sound::forget();
                return Err(e);
            }
            Err(e) => {
                failed += 1;
                heard.problem = Some(format!("at {}: {e}", clock(piece.start_ms as u64)));
            }
        }
    }
    sound::forget();
    if heard.pieces.is_empty() && failed > 0 {
        // Not one piece could be made out.
        return Err(ExtractError::Parse(heard.problem.unwrap_or_default()));
    }
    Ok(heard)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_not_words_is_left_out() {
        assert_eq!(
            spoken(" Hello there.\n How are you? "),
            "Hello there. How are you?"
        );
        assert_eq!(spoken("[BLANK_AUDIO]"), "");
        assert_eq!(spoken(" (music playing) "), "");
        assert_eq!(
            spoken("[Music] So, where were we? (laughs)"),
            "So, where were we?"
        );
        assert_eq!(spoken("♪♪♪"), "");
        assert_eq!(spoken("..."), "");
        // A bracket that is never closed takes nothing with it that was
        // said before.
        assert_eq!(spoken("the total is 40) or so"), "the total is 40) or so");
    }

    #[test]
    fn a_transcriber_is_told_from_another() {
        struct Echo;
        impl HostTranscriber for Echo {
            fn transcribe(&self, samples: &[f32], language: &str) -> Result<String, String> {
                Ok(format!("{} samples in {language}", samples.len()))
            }
        }
        let echo = Transcriber::hosted("Echo", Arc::new(Echo));
        assert!(echo.is_hosted());
        assert_eq!(echo.detector(), Detector::Loudness);
        assert_eq!(echo.id("de"), "host:echo/de");
        assert_ne!(echo.id("de"), echo.id(""));
        assert_eq!(echo.describe(""), "Echo");
        assert_eq!(
            echo.transcribe(&[0.0; 3], "de", 1).unwrap(),
            "3 samples in de"
        );
        // Not for a worker.
        assert_eq!(Transcriber::from_spec(&echo.to_spec()), None);

        let model = Transcriber {
            backend: Backend::Model {
                model: PathBuf::from("/models/whisper base.gguf"),
                voice: PathBuf::from("/data/speech/voice.gguf"),
            },
            name: "whisper base".to_string(),
            identity: "whisper base:81000000".to_string(),
        };
        assert_eq!(
            Transcriber::from_spec(&model.to_spec()),
            Some(model.clone())
        );
        assert_eq!(
            model.detector(),
            Detector::Model(PathBuf::from("/data/speech/voice.gguf"))
        );
    }

    #[test]
    fn without_a_model_it_is_said_what_is_missing() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = DataPaths::in_dir(tmp.path());
        let config = Config::default();
        let missing = Transcriber::find(&config, &paths).unwrap_err();
        if !cfg!(feature = "speech") {
            assert!(missing.0.contains("no speech engine"), "{missing}");
            return;
        }
        assert!(missing.0.contains("no speech model"), "{missing}");
        let named = Config {
            speech_model: tmp.path().join("gone.gguf").to_string_lossy().into_owned(),
            ..Config::default()
        };
        let missing = Transcriber::find(&named, &paths).unwrap_err();
        assert!(missing.0.contains("is not there"), "{missing}");
        // A name without a folder is looked for in the models folder.
        let bare = Config {
            speech_model: "gone.gguf".into(),
            ..Config::default()
        };
        let missing = Transcriber::find(&bare, &paths).unwrap_err();
        let expected = paths.models_dir().join("gone.gguf");
        assert!(
            missing.0.contains(&expected.display().to_string()),
            "{missing}"
        );
        assert_eq!(named_model("gone.gguf", &paths), expected);
        assert_eq!(
            named_model("sub/gone.gguf", &paths),
            PathBuf::from("sub/gone.gguf")
        );
        assert_eq!(named_model("..", &paths), PathBuf::from(".."));
        // Two to choose from, and nobody chose.
        std::fs::create_dir_all(paths.models_dir()).unwrap();
        for name in ["a.gguf", "b.GGUF", "notes.txt"] {
            std::fs::write(paths.models_dir().join(name), b"x").unwrap();
        }
        let missing = Transcriber::find(&config, &paths).unwrap_err();
        assert!(missing.0.contains("several"), "{missing}");
    }
}
