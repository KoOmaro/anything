//! End-to-end tests of the engine's fourth lane: recordings are found,
//! listened to by a transcriber, and what is said in them becomes
//! searchable.
//!
//! Most tests use a stand-in for the speech model: recordings here are
//! tones, and the stand-in "hears" a word for the pitch of each piece and
//! notes each call, so that what the engine does can be told exactly. The
//! tests at the end use the speech engine that is built into the program,
//! where there is one: its speech detector on real recordings, which are
//! part of the tests, and a speech model if one is named by
//! `ANYTHING_TEST_SPEECH_MODEL`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use anything_core::config::{Config, DataPaths};
use anything_core::engine::{Engine, EngineOptions, FileTables, Recognition, Transcription};
use anything_core::query::SearchOptions;
use anything_core::search::SearchRequest;
use anything_core::speech::{HostTranscriber, Transcriber};
use anything_core::table::ContentState;

const WAIT: Option<Duration> = Some(Duration::from_secs(600));
const DAY: Duration = Duration::from_secs(86_400);
const RATE: u32 = 8_000;

struct Env {
    _tmp: tempfile::TempDir,
    home: PathBuf,
    docs: PathBuf,
}

fn env() -> Env {
    let tmp = tempfile::tempdir().unwrap();
    let base = tmp.path().canonicalize().unwrap();
    let home = base.join("home");
    let docs = base.join("docs");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(&docs).unwrap();
    Env {
        _tmp: tmp,
        home,
        docs,
    }
}

/// Make `path` look as if it was last written `days` days ago, which also
/// spares the test the wait for files that may still be written.
fn age(path: &Path, days: u32) {
    let file = std::fs::File::options().write(true).open(path).unwrap();
    file.set_modified(SystemTime::now() - DAY * days).unwrap();
}

/// What a recording is made of: seconds of a tone, or of silence.
#[derive(Copy, Clone)]
enum Part {
    Tone(f32, f32),
    Quiet(f32),
}

/// A WAV file in the indexed folder: mono, 16 bits, 8000 to the second.
fn record(env: &Env, name: &str, parts: &[Part], days: u32) -> PathBuf {
    let mut samples: Vec<i16> = Vec::new();
    for part in parts {
        match *part {
            Part::Tone(hz, seconds) => {
                samples.extend((0..(RATE as f32 * seconds) as usize).map(|i| {
                    let angle = std::f32::consts::TAU * hz * i as f32 / RATE as f32;
                    (angle.sin() * 12_000.0) as i16
                }))
            }
            Part::Quiet(seconds) => {
                samples.resize(samples.len() + (RATE as f32 * seconds) as usize, 0)
            }
        }
    }
    let data_len = samples.len() as u32 * 2;
    let mut bytes = Vec::with_capacity(44 + data_len as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&RATE.to_le_bytes());
    bytes.extend_from_slice(&(RATE * 2).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    let path = env.docs.join(name);
    std::fs::write(&path, bytes).unwrap();
    age(&path, days);
    path
}

/// The word the stand-in hears in a tone.
fn word_for(hz: f32) -> &'static str {
    match hz.round() as u32 {
        190..=250 => "walrus",
        300..=360 => "harbour",
        410..=470 => "lantern",
        _ => "mumble",
    }
}

/// A stand-in for a speech model.
#[derive(Default)]
struct StandIn {
    /// How long the pieces were that it was given, in milliseconds, in
    /// the order of the calls.
    calls: Mutex<Vec<u64>>,
    /// From now on it makes nothing out.
    broken: AtomicBool,
    /// The engine it works for, to look at what else is going on.
    engine: Mutex<Option<Arc<Engine>>>,
    /// The fewest notes that could be found when it was called.
    fewest_found: AtomicUsize,
}

impl StandIn {
    fn calls(&self) -> Vec<u64> {
        self.calls.lock().unwrap().clone()
    }
}

impl HostTranscriber for StandIn {
    fn transcribe(&self, samples: &[f32], language: &str) -> Result<String, String> {
        self.calls
            .lock()
            .unwrap()
            .push(samples.len() as u64 * 1000 / 16_000);
        if let Some(engine) = self.engine.lock().unwrap().clone() {
            let there = found(&engine, "content:weather").len();
            self.fewest_found.fetch_min(there, Ordering::Relaxed);
        }
        if self.broken.load(Ordering::Relaxed) {
            return Err("cannot make sense of this".into());
        }
        // The pitch of the loud part of the piece.
        let loud: Vec<f32> = samples.iter().copied().filter(|s| s.abs() > 0.01).collect();
        let crossings = samples
            .windows(2)
            .filter(|pair| pair[0] < 0.0 && pair[1] >= 0.0)
            .count();
        let hz = crossings as f32 * 16_000.0 / loud.len().max(1) as f32;
        let mut heard = word_for(hz).to_string();
        if !language.is_empty() {
            heard.push_str(&format!(" spoken{language}"));
        }
        Ok(heard)
    }
}

fn stand_in() -> (Arc<StandIn>, Transcription) {
    let stand_in = Arc::new(StandIn::default());
    let transcriber = Transcriber::hosted("Stand-in", stand_in.clone());
    (stand_in, Transcription::With(transcriber))
}

fn open(env: &Env, transcription: Transcription) -> Engine {
    Engine::open(EngineOptions {
        paths: DataPaths::in_dir(&env.home),
        read_only: false,
        worker_exe: None,
        live: false,
        check_now: false,
        recognition: Recognition::Off,
        transcription,
        file_tables: FileTables::Off,
        online_files: anything_core::engine::OnlineFiles::System,
    })
    .unwrap()
}

/// Index the folder, with recordings listened to or not.
fn index(engine: &Engine, env: &Env, speech: bool) {
    let mut config = engine.config();
    config.speech = speech;
    config.roots = vec![env.docs.to_str().unwrap().to_string()];
    engine.set_config(config).unwrap();
    assert!(engine.wait_idle(WAIT));
}

fn configure(engine: &Engine, change: impl FnOnce(&mut Config)) {
    let mut config = engine.config();
    change(&mut config);
    engine.set_config(config).unwrap();
    assert!(engine.wait_idle(WAIT));
}

/// Names of the files in which `text` is found.
fn found(engine: &Engine, text: &str) -> Vec<String> {
    let request = SearchRequest {
        text: text.into(),
        options: SearchOptions::default(),
        ..Default::default()
    };
    let results = engine.search(&request, &AtomicBool::new(false)).unwrap();
    let mut names: Vec<String> = results
        .hits
        .iter()
        .filter_map(|hit| engine.entry(hit.id))
        .map(|info| info.name)
        .collect();
    names.sort();
    names
}

fn state_of(engine: &Engine, name: &str) -> ContentState {
    let request = SearchRequest {
        text: name.into(),
        ..Default::default()
    };
    let results = engine.search(&request, &AtomicBool::new(false)).unwrap();
    results
        .hits
        .iter()
        .filter_map(|hit| engine.entry(hit.id))
        .find(|info| info.name == name)
        .unwrap_or_else(|| panic!("{name} is not in the index"))
        .content
}

use Part::{Quiet, Tone};

/// A memo in which two things are said, far apart.
fn memo(env: &Env, name: &str, days: u32) -> PathBuf {
    record(
        env,
        name,
        &[
            Quiet(1.0),
            Tone(220.0, 3.0),
            Quiet(6.0),
            Tone(330.0, 2.0),
            Quiet(1.0),
        ],
        days,
    )
}

#[test]
fn what_is_said_in_a_recording_is_found() {
    let env = env();
    memo(&env, "memo.wav", 3);
    record(&env, "greeting.wav", &[Tone(440.0, 2.0), Quiet(0.5)], 2);
    record(&env, "silence.wav", &[Quiet(20.0)], 1);
    // Sound of a kind that is not decoded: found by name, as before.
    std::fs::write(env.docs.join("old.wma"), vec![7u8; 20_000]).unwrap();
    std::fs::write(env.docs.join("notes.txt"), "the walrus is in the notes too").unwrap();

    let (stand_in, transcription) = stand_in();
    let engine = open(&env, transcription);
    index(&engine, &env, true);

    assert_eq!(found(&engine, "content:walrus"), ["memo.wav", "notes.txt"]);
    assert_eq!(found(&engine, "content:harbour"), ["memo.wav"]);
    // Both things that are said in it, one after the other.
    assert_eq!(found(&engine, "content:\"walrus harbour\""), ["memo.wav"]);
    assert_eq!(found(&engine, "content:lantern"), ["greeting.wav"]);
    assert_eq!(state_of(&engine, "memo.wav"), ContentState::Indexed);
    // Nobody says anything: nothing wrong with that, and nothing to find.
    assert_eq!(state_of(&engine, "silence.wav"), ContentState::Failed);
    assert_eq!(state_of(&engine, "old.wma"), ContentState::None);

    // Three pieces were listened to, the newest recording first, and of
    // each no more than the part in which there is something to hear.
    let calls = stand_in.calls();
    assert_eq!(calls.len(), 3, "{calls:?}");
    assert!((2_000..=2_700).contains(&calls[0]), "{calls:?}");
    assert!((3_000..=3_700).contains(&calls[1]), "{calls:?}");
    assert!((2_000..=2_700).contains(&calls[2]), "{calls:?}");

    let status = engine.status();
    assert!(status.speech.enabled);
    assert_eq!(status.speech.listener.as_deref(), Some("Stand-in"));
    assert_eq!(status.speech.problem, None);
    assert_eq!(status.speech.waiting, 0);
    assert!(!status.speech.listening);
    assert!((7..=9).contains(&status.speech.seconds_heard), "{status:?}");
    // Three files can be searched, and silence is not a failure.
    assert_eq!(status.content_indexed, 3);
    assert_eq!(status.content_failed, 0);
    assert!(status.recent_errors.is_empty(), "{status:?}");
    engine.shutdown();
}

#[test]
fn recordings_are_left_alone_unless_asked_for() {
    let env = env();
    memo(&env, "memo.wav", 3);
    let (stand_in, transcription) = stand_in();
    let engine = open(&env, transcription);
    index(&engine, &env, false);
    assert_eq!(state_of(&engine, "memo.wav"), ContentState::None);
    assert!(found(&engine, "content:walrus").is_empty());
    assert!(stand_in.calls().is_empty());
    assert!(!engine.status().speech.enabled);

    // Asked for: the recordings that are there are listened to.
    configure(&engine, |config| config.speech = true);
    assert_eq!(found(&engine, "content:walrus"), ["memo.wav"]);
    assert_eq!(stand_in.calls().len(), 2);

    // Not any more: what was heard is not found, …
    configure(&engine, |config| config.speech = false);
    assert_eq!(state_of(&engine, "memo.wav"), ContentState::None);
    assert!(found(&engine, "content:walrus").is_empty());

    // … but it is remembered, and nothing is listened to a second time.
    configure(&engine, |config| config.speech = true);
    assert_eq!(found(&engine, "content:walrus"), ["memo.wav"]);
    assert_eq!(stand_in.calls().len(), 2);

    // Contents are not indexed at all: neither are recordings.
    configure(&engine, |config| config.index_contents = false);
    assert_eq!(state_of(&engine, "memo.wav"), ContentState::None);
    assert!(!engine.status().speech.enabled);
    engine.shutdown();
}

#[test]
fn what_was_heard_is_remembered_by_what_the_recording_is() {
    let env = env();
    let memo = memo(&env, "memo.wav", 3);
    let (stand_in, transcription) = stand_in();
    let engine = open(&env, transcription.clone());
    index(&engine, &env, true);
    assert_eq!(stand_in.calls().len(), 2);

    // A copy under another name, and the recording moved elsewhere: the
    // same sound, which nobody has to listen to again.
    std::fs::create_dir_all(env.docs.join("archive")).unwrap();
    let copy = env.docs.join("archive/copy of memo.wav");
    std::fs::copy(&memo, &copy).unwrap();
    age(&copy, 1);
    engine.rescan();
    assert!(engine.wait_idle(WAIT));
    assert_eq!(
        found(&engine, "content:harbour"),
        ["copy of memo.wav", "memo.wav"]
    );
    assert_eq!(stand_in.calls().len(), 2);
    engine.shutdown();
    drop(engine);

    // The index is lost; what was heard is not.
    std::fs::remove_dir_all(DataPaths::in_dir(&env.home).content_dir()).unwrap();
    let _ = std::fs::remove_file(DataPaths::in_dir(&env.home).table_file());
    let engine = open(&env, transcription);
    engine.rescan();
    assert!(engine.wait_idle(WAIT));
    assert_eq!(
        found(&engine, "content:harbour"),
        ["copy of memo.wav", "memo.wav"]
    );
    assert_eq!(stand_in.calls().len(), 2);

    // Another language is another way of hearing. What was heard stays
    // as it is; what comes after that is listened to in the new way, the
    // same sound included.
    configure(&engine, |config| config.speech_language = "de".into());
    assert_eq!(stand_in.calls().len(), 2);
    assert_eq!(
        engine.status().speech.listener.as_deref(),
        Some("Stand-in (German)")
    );
    let third = env.docs.join("third.wav");
    std::fs::copy(&memo, &third).unwrap();
    age(&third, 1);
    engine.rescan();
    assert!(engine.wait_idle(WAIT));
    assert_eq!(stand_in.calls().len(), 4);
    assert_eq!(found(&engine, "content:spokende"), ["third.wav"]);
    assert_eq!(
        found(&engine, "content:harbour"),
        ["copy of memo.wav", "memo.wav", "third.wav"]
    );
    engine.shutdown();
}

#[test]
fn a_recording_that_changed_is_heard_again() {
    let env = env();
    record(&env, "memo.wav", &[Tone(220.0, 2.0), Quiet(1.0)], 3);
    let (stand_in, transcription) = stand_in();
    let engine = open(&env, transcription);
    index(&engine, &env, true);
    assert_eq!(found(&engine, "content:walrus"), ["memo.wav"]);

    record(&env, "memo.wav", &[Tone(440.0, 2.5), Quiet(1.0)], 1);
    engine.rescan();
    assert!(engine.wait_idle(WAIT));
    assert!(found(&engine, "content:walrus").is_empty());
    assert_eq!(found(&engine, "content:lantern"), ["memo.wav"]);
    assert_eq!(stand_in.calls().len(), 2);

    // Gone: so is what was said in it.
    std::fs::remove_file(env.docs.join("memo.wav")).unwrap();
    engine.rescan();
    assert!(engine.wait_idle(WAIT));
    assert!(found(&engine, "content:lantern").is_empty());
    engine.shutdown();
}

/// The results for `text`, and the id of the file called `name` in them.
fn hit(engine: &Engine, text: &str, name: &str) -> (anything_core::search::SearchResults, u64) {
    let request = SearchRequest {
        text: text.into(),
        ..Default::default()
    };
    let results = engine.search(&request, &AtomicBool::new(false)).unwrap();
    let id = results
        .hits
        .iter()
        .map(|hit| hit.id)
        .find(|id| engine.entry(*id).is_some_and(|info| info.name == name))
        .unwrap_or_else(|| panic!("{name} is not found by {text}"));
    (results, id)
}

#[test]
fn what_is_found_in_a_recording_is_found_with_its_time() {
    let env = env();
    memo(&env, "memo.wav", 3);
    std::fs::write(env.docs.join("notes.txt"), "the harbour at 10:15").unwrap();
    let (_stand_in, transcription) = stand_in();
    let engine = open(&env, transcription);
    index(&engine, &env, true);

    // The harbour is mentioned ten seconds in, after the walrus at one.
    let (results, id) = hit(&engine, "content:harbour", "memo.wav");
    let snippet = engine.snippet(&results.plan, id, 200).unwrap();
    assert_eq!(snippet.text, "walrus harbour");
    assert_eq!(snippet.highlights, [(7, 14)]);
    assert!(
        matches!(snippet.seconds, Some(9..=11)),
        "{:?}",
        snippet.seconds
    );
    let preview = engine.preview(&results.plan, id, 1 << 20, 100).unwrap();
    assert_eq!(preview.text, "walrus\nharbour\n");
    assert_eq!(preview.highlights, [(7, 14)]);
    assert_eq!(preview.times.len(), 2, "{:?}", preview.times);
    assert_eq!(preview.times[0].0, 0);
    assert!(preview.times[0].1 <= 1, "{:?}", preview.times);
    assert_eq!(preview.times[1].0, 7);
    assert_eq!(preview.seconds_at(7), snippet.seconds);
    assert_eq!(preview.seconds_at(3), Some(preview.times[0].1));
    // A preview that is cut short has the times of what it shows.
    let short = engine.preview(&results.plan, id, 5, 100).unwrap();
    assert_eq!(short.text, "walru");
    assert_eq!(short.times.len(), 1);

    // Found by its name, a recording has an excerpt and no time.
    let (results, id) = hit(&engine, "memo", "memo.wav");
    let snippet = engine.snippet(&results.plan, id, 200).unwrap();
    assert_eq!(snippet.text, "walrus harbour");
    assert_eq!(snippet.seconds, None);

    // What is not a recording has no times, whatever numbers are in it.
    let (results, id) = hit(&engine, "content:harbour", "notes.txt");
    let snippet = engine.snippet(&results.plan, id, 200).unwrap();
    assert_eq!(snippet.seconds, None);
    let preview = engine.preview(&results.plan, id, 1 << 20, 100).unwrap();
    assert!(preview.times.is_empty());

    // The times are no part of what is searched: not as numbers, and not
    // in the way of a search that looks at the text as it is written.
    assert_eq!(found(&engine, "content:10"), ["notes.txt"]);
    let exact = SearchRequest {
        text: "^harbour$".into(),
        options: SearchOptions {
            mode: anything_core::query::SearchMode::Contents,
            regex: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let results = engine.search(&exact, &AtomicBool::new(false)).unwrap();
    let names: Vec<String> = results
        .hits
        .iter()
        .filter_map(|hit| engine.entry(hit.id))
        .map(|info| info.name)
        .collect();
    assert_eq!(names, ["memo.wav"]);
    engine.shutdown();
}

#[test]
fn recordings_are_listened_to_again_on_request() {
    let env = env();
    memo(&env, "memo.wav", 3);
    record(&env, "silence.wav", &[Quiet(20.0)], 1);
    let (stand_in, transcription) = stand_in();
    let engine = open(&env, transcription);
    index(&engine, &env, true);
    assert_eq!(stand_in.calls().len(), 2);
    let status = engine.status();
    assert_eq!((status.speech.heard, status.speech.speechless), (1, 1));

    // Asked for with nothing changed, nothing is listened to: what this
    // transcriber heard is remembered.
    engine.hear_again();
    assert!(engine.wait_idle(WAIT));
    assert_eq!(stand_in.calls().len(), 2);
    assert_eq!(found(&engine, "content:harbour"), ["memo.wav"]);

    // Another language applies to what comes after...
    configure(&engine, |config| config.speech_language = "de".into());
    assert_eq!(stand_in.calls().len(), 2);
    assert!(found(&engine, "content:spokende").is_empty());
    // ...and, when asked for, to what was there before.
    engine.hear_again();
    assert!(engine.wait_idle(WAIT));
    assert_eq!(stand_in.calls().len(), 4);
    assert_eq!(found(&engine, "content:spokende"), ["memo.wav"]);
    assert_eq!(found(&engine, "content:harbour"), ["memo.wav"]);
    let status = engine.status();
    assert_eq!((status.speech.heard, status.speech.speechless), (1, 1));
    assert_eq!(status.speech.waiting, 0);
    assert_eq!(state_of(&engine, "silence.wav"), ContentState::Failed);

    // Where recordings are not listened to, there is nothing to do.
    configure(&engine, |config| config.speech = false);
    engine.hear_again();
    assert!(engine.wait_idle(WAIT));
    assert_eq!(stand_in.calls().len(), 4);
    assert_eq!(state_of(&engine, "memo.wav"), ContentState::None);
    engine.shutdown();
}

#[test]
fn an_index_from_before_learns_where_things_are_said() {
    let env = env();
    memo(&env, "memo.wav", 3);
    let paths = DataPaths::in_dir(&env.home);
    let marker = paths.data_dir.join("index-format");
    let (stand_in, transcription) = stand_in();
    {
        let engine = open(&env, transcription.clone());
        index(&engine, &env, true);
        assert_eq!(stand_in.calls().len(), 2);
        engine.shutdown();
    }
    assert_eq!(std::fs::read_to_string(&marker).unwrap().trim(), "3");

    // An index of today is left alone, even with nothing remembered of
    // what was heard.
    let remembered = paths.speech_cache_dir();
    let aside = env.home.join("speech aside");
    std::fs::rename(&remembered, &aside).unwrap();
    {
        let engine = open(&env, transcription.clone());
        assert!(engine.wait_idle(WAIT));
        assert_eq!(stand_in.calls().len(), 2);
        assert_eq!(found(&engine, "content:harbour"), ["memo.wav"]);
        engine.shutdown();
    }
    let _ = std::fs::remove_dir_all(&remembered);
    std::fs::rename(&aside, &remembered).unwrap();

    // One from the version before goes through its recordings once more,
    // and listens to none of them: what was heard is remembered.
    std::fs::write(&marker, "2\n").unwrap();
    {
        let engine = open(&env, transcription.clone());
        assert!(engine.wait_idle(WAIT));
        assert_eq!(stand_in.calls().len(), 2);
        let (results, id) = hit(&engine, "content:harbour", "memo.wav");
        let snippet = engine.snippet(&results.plan, id, 200).unwrap();
        assert!(snippet.seconds.is_some());
        engine.shutdown();
    }
    assert_eq!(std::fs::read_to_string(&marker).unwrap().trim(), "3");

    // That it did go through them shows where nothing is remembered.
    std::fs::write(&marker, "2\n").unwrap();
    std::fs::remove_dir_all(&remembered).unwrap();
    {
        let engine = open(&env, transcription);
        assert!(engine.wait_idle(WAIT));
        assert_eq!(stand_in.calls().len(), 4);
        assert_eq!(found(&engine, "content:harbour"), ["memo.wav"]);
        engine.shutdown();
    }
}

#[test]
fn a_long_recording_is_heard_up_to_the_limit() {
    let env = env();
    record(
        &env,
        "lecture.wav",
        &[
            Quiet(5.0),
            Tone(220.0, 4.0),
            Quiet(70.0),
            Tone(330.0, 4.0),
            Quiet(2.0),
        ],
        2,
    );
    let (stand_in, transcription) = stand_in();
    let engine = open(&env, transcription);
    configure(&engine, |config| config.speech_max_minutes = 1);
    index(&engine, &env, true);
    assert_eq!(found(&engine, "content:walrus"), ["lecture.wav"]);
    assert!(found(&engine, "content:harbour").is_empty());
    assert_eq!(stand_in.calls().len(), 1);
    let errors = engine.status().recent_errors;
    assert!(
        errors
            .iter()
            .any(|(path, why)| path.ends_with("lecture.wav") && why.contains("first 1 minutes")),
        "{errors:?}"
    );

    // The limit is raised: the rest is listened to, the beginning is not
    // listened to again.
    configure(&engine, |config| config.speech_max_minutes = 0);
    engine.rescan();
    assert!(engine.wait_idle(WAIT));
    // (What was read stays as it is until the file changes or is asked
    // for again; a new limit asks for the recordings that were cut short
    // no sooner than that.)
    age(&env.docs.join("lecture.wav"), 1);
    engine.rescan();
    assert!(engine.wait_idle(WAIT));
    assert_eq!(found(&engine, "content:harbour"), ["lecture.wav"]);
    assert_eq!(stand_in.calls().len(), 2);
    engine.shutdown();
}

#[test]
fn a_long_speech_is_heard_in_pieces() {
    let env = env();
    // Seventy seconds without a pause: more than a model takes at once.
    record(&env, "speech.wav", &[Tone(220.0, 70.0), Quiet(1.0)], 1);
    let (stand_in, transcription) = stand_in();
    let engine = open(&env, transcription);
    index(&engine, &env, true);
    let calls = stand_in.calls();
    assert!((3..=4).contains(&calls.len()), "{calls:?}");
    assert!(calls.iter().all(|ms| *ms <= 28_000), "{calls:?}");
    // Nothing is left out, and nothing is heard twice.
    let total: u64 = calls.iter().sum();
    assert!((70_000..=70_700).contains(&total), "{calls:?}");
    assert_eq!(
        found(&engine, "content:\"walrus walrus walrus\""),
        ["speech.wav"]
    );
    engine.shutdown();
}

#[test]
fn what_is_no_recording_is_not_one() {
    let env = env();
    std::fs::write(env.docs.join("broken.mp3"), vec![b'x'; 30_000]).unwrap();
    age(&env.docs.join("broken.mp3"), 2);
    memo(&env, "memo.wav", 1);
    let (stand_in, transcription) = stand_in();
    let engine = open(&env, transcription);
    index(&engine, &env, true);
    assert_eq!(state_of(&engine, "broken.mp3"), ContentState::Failed);
    assert_eq!(found(&engine, "content:walrus"), ["memo.wav"]);
    assert_eq!(stand_in.calls().len(), 2);
    let status = engine.status();
    assert!(
        status
            .recent_errors
            .iter()
            .any(|(path, _)| path.ends_with("broken.mp3")),
        "{status:?}"
    );
    // The transcriber is not at fault, and goes on listening.
    assert_eq!(status.speech.problem, None);
    assert_eq!(status.speech.listener.as_deref(), Some("Stand-in"));
    engine.shutdown();
}

#[test]
fn a_transcriber_that_does_not_work_is_not_taken_for_bad_recordings() {
    let env = env();
    for (i, name) in ["a.wav", "b.wav", "c.wav", "d.wav", "e.wav"]
        .iter()
        .enumerate()
    {
        record(&env, name, &[Tone(220.0, 2.0), Quiet(1.0)], 9 - i as u32);
    }
    let (stand_in, transcription) = stand_in();
    stand_in.broken.store(true, Ordering::Relaxed);
    let engine = open(&env, transcription);
    index(&engine, &env, true);

    // It was tried on three recordings, the newest first, and then no
    // more: the others wait for a transcriber that works.
    assert_eq!(stand_in.calls().len(), 3);
    let status = engine.status();
    assert!(!status.busy);
    assert_eq!(status.speech.listener, None);
    let problem = status.speech.problem.expect("a problem is reported");
    assert!(problem.contains("cannot make sense of this"), "{problem}");
    assert_eq!(status.speech.waiting, 3);
    assert_eq!(state_of(&engine, "a.wav"), ContentState::Pending);
    assert_eq!(state_of(&engine, "c.wav"), ContentState::Pending);

    // Put right, and said so: the recordings that waited are listened to.
    stand_in.broken.store(false, Ordering::Relaxed);
    configure(&engine, |config| config.speech_threads = 2);
    assert_eq!(
        found(&engine, "content:walrus"),
        ["a.wav", "b.wav", "c.wav"]
    );
    assert_eq!(engine.status().speech.problem, None);
    engine.shutdown();
}

#[test]
fn everything_else_comes_first() {
    let env = env();
    for i in 0..400 {
        std::fs::write(
            env.docs.join(format!("note {i}.txt")),
            format!("note number {i} about the weather"),
        )
        .unwrap();
    }
    for i in 0..3 {
        // Each a recording of its own: what is the same sound is heard
        // once.
        let parts = [
            Tone(220.0, 2.0 + i as f32),
            Quiet(5.0),
            Tone(330.0, 2.0),
            Quiet(1.0),
        ];
        record(&env, &format!("memo {i}.wav"), &parts, 1 + i);
    }
    let (stand_in, transcription) = stand_in();
    stand_in.fewest_found.store(usize::MAX, Ordering::Relaxed);
    let engine = Arc::new(open(&env, transcription));
    *stand_in.engine.lock().unwrap() = Some(engine.clone());
    index(&engine, &env, true);
    assert_eq!(stand_in.calls().len(), 6);
    // Not a piece was listened to before every note could be found.
    assert_eq!(stand_in.fewest_found.load(Ordering::Relaxed), 400);
    assert_eq!(found(&engine, "content:weather").len(), 400);
    assert_eq!(found(&engine, "content:harbour").len(), 3);
    *stand_in.engine.lock().unwrap() = None;
    engine.shutdown();
}

// ---------------------------------------------------------------------------
// The speech engine that is built into the program
// ---------------------------------------------------------------------------

#[cfg(feature = "speech")]
mod built_in {
    use super::*;
    use anything_core::speech::{self, Detector};

    fn fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/speech")
            .join(name)
    }

    /// The transcriber the program has, with a model that is made up: for
    /// what does not take a model, which is finding where somebody speaks.
    fn detector(env: &Env) -> Detector {
        let paths = DataPaths::in_dir(&env.home);
        let model = env.home.join("pretend.gguf");
        std::fs::write(&model, b"not a model").unwrap();
        Transcriber::with_model(&model, &paths)
            .expect("the speech engine can be used on this computer")
            .detector()
    }

    #[test]
    fn speech_is_found_in_every_kind_of_recording() {
        let env = env();
        let detector = detector(&env);
        assert!(matches!(detector, Detector::Model(_)));
        for name in [
            "radio.wav",
            "radio.flac",
            "radio.mp3",
            "radio.m4a",
            "radio.ogg",
            "radio.opus",
        ] {
            let plan = speech::voice::survey(&fixture(name), &detector, 0)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            // Twelve seconds, in which somebody speaks after a second
            // and a half of noise, and to the end.
            assert!(
                (11_800..=12_300).contains(&plan.duration_ms),
                "{name}: {plan:?}"
            );
            assert!(!plan.pieces.is_empty(), "{name}: {plan:?}");
            let (first, last) = (plan.pieces[0], plan.pieces[plan.pieces.len() - 1]);
            assert!((500..=2_000).contains(&first.start_ms), "{name}: {plan:?}");
            assert!(last.end_ms >= 10_000, "{name}: {plan:?}");
            assert!(plan.speech_ms() >= 8_000, "{name}: {plan:?}");
        }
    }

    #[test]
    fn a_tune_is_not_taken_for_speech() {
        let env = env();
        let detector = detector(&env);
        // A melody, loud and clear, and nobody saying anything.
        let notes = [262.0, 294.0, 330.0, 349.0, 392.0, 440.0, 494.0, 523.0];
        let parts: Vec<Part> = (0..40).map(|i| Tone(notes[i % 8], 0.5)).collect();
        let tune = record(&env, "tune.wav", &parts, 1);
        let plan = speech::voice::survey(&tune, &detector, 0).unwrap();
        assert_eq!(plan.duration_ms, 20_000);
        assert!(plan.pieces.is_empty(), "{plan:?}");
    }

    #[test]
    fn a_model_that_is_none_is_said_to_be_none() {
        let env = env();
        let paths = DataPaths::in_dir(&env.home);
        let model = env.home.join("pretend.gguf");
        std::fs::write(&model, b"not a model").unwrap();
        let transcriber = Transcriber::with_model(&model, &paths).unwrap();
        let heard = speech::hear_file(&fixture("radio.wav"), &transcriber, "", 1, 0, |_, _| ());
        match heard {
            Err(anything_core::extract::ExtractError::Unavailable(why)) => {
                assert!(why.contains("pretend.gguf"), "{why}")
            }
            other => panic!("{other:?}"),
        }

        // The engine does not take the recordings for broken, and says
        // what is wrong.
        std::fs::copy(fixture("radio.mp3"), env.docs.join("radio.mp3")).unwrap();
        age(&env.docs.join("radio.mp3"), 1);
        let engine = open(&env, Transcription::Detect);
        configure(&engine, |config| {
            config.speech_model = model.to_string_lossy().into_owned()
        });
        index(&engine, &env, true);
        let status = engine.status();
        assert_eq!(state_of(&engine, "radio.mp3"), ContentState::Pending);
        assert_eq!(status.speech.waiting, 1);
        assert_eq!(status.speech.listener, None);
        let problem = status.speech.problem.expect("a problem is reported");
        assert!(problem.contains("pretend.gguf"), "{problem}");
        engine.shutdown();
    }

    /// With a real speech model, where one is named: what is said in a
    /// recording is found. (A model is tens of megabytes at least, and
    /// not part of the tests.)
    #[test]
    fn a_real_model_hears_what_is_said() {
        let Some(model) = std::env::var_os("ANYTHING_TEST_SPEECH_MODEL") else {
            eprintln!("skipped: ANYTHING_TEST_SPEECH_MODEL names no speech model");
            return;
        };
        let env = env();
        for name in ["radio.mp3", "radio.opus"] {
            std::fs::copy(fixture(name), env.docs.join(name)).unwrap();
            age(&env.docs.join(name), 1);
        }
        let engine = open(&env, Transcription::Detect);
        configure(&engine, |config| {
            config.speech_model = model.to_string_lossy().into_owned();
            config.speech_language = "en".into();
        });
        index(&engine, &env, true);
        let status = engine.status();
        assert_eq!(status.speech.problem, None, "{status:?}");
        assert_eq!(
            found(&engine, "content:houston"),
            ["radio.mp3", "radio.opus"]
        );
        assert!(status.speech.seconds_heard >= 12, "{status:?}");

        // Found with the time at which it is said: the sentence's, which
        // a model says within the stretch of talk it was given.
        let (results, id) = hit(&engine, "content:houston", "radio.mp3");
        let snippet = engine.snippet(&results.plan, id, 200).unwrap();
        assert!(
            matches!(snippet.seconds, Some(1..=9)),
            "{:?} in {:?}",
            snippet.seconds,
            snippet.text
        );
        let preview = engine.preview(&results.plan, id, 1 << 20, 100).unwrap();
        assert!(preview.times.len() >= 2, "{:?}", preview.times);
        assert!(preview.times.windows(2).all(|pair| pair[0] <= pair[1]));
        assert!(preview.times.iter().all(|(_, seconds)| *seconds <= 12));
        assert!(
            preview
                .text
                .chars()
                .all(|c| !('\u{FDD0}'..='\u{FDEF}').contains(&c)),
            "{:?}",
            preview.text
        );
        assert_eq!(preview.text.lines().count(), preview.times.len());
        engine.shutdown();
    }
}
