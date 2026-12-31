//! What has been heard, kept on disk.
//!
//! Listening to a recording takes a tenth of its length at best; a folder
//! of them takes hours. So every piece that was listened to is written
//! down at once, under a name made from the *contents* of its file and
//! from who listened, as recognised pages are (see [`crate::ocr::cache`]).
//! A recording that is moved, renamed or copied is not listened to again,
//! an index that is rebuilt gets its recordings back in moments, and a
//! long one that was interrupted continues where it stopped.
//!
//! One text file per recording: a heading, then a `plan` line that says
//! where somebody speaks, and for each piece a `t` line with where it is
//! and what is said there, and an `e` line that seals it. A piece without
//! its seal was cut off and does not count.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use super::voice::{Piece, Plan};
use crate::ocr::cache::content_name;

const HEADING: &str = "anything-speech 1";
/// Change when recordings are cut into pieces differently, or prepared
/// differently for the model: what was heard before is then no longer what
/// would be heard now.
const RECIPE: &str = "speech recipe 1";

/// Names one file's contents as heard by one transcriber.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Key(String);

impl Key {
    /// `listener` says who listens (see [`super::Transcriber::id`]).
    pub fn for_file(path: &Path, listener: &str) -> io::Result<Key> {
        content_name(path, RECIPE, listener).map(Key)
    }
}

/// What is known of one recording.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Entry {
    /// Where somebody speaks, and how much of the recording was allowed
    /// to be gone through when that was found out (0: all of it).
    plan: Option<(u64, Plan)>,
    /// What is said in the pieces that were listened to.
    pub heard: BTreeMap<(u32, u32), String>,
}

impl Entry {
    /// Where somebody speaks in the first `limit_ms` of the recording (0:
    /// in all of it), if that is known.
    pub fn plan_for(&self, limit_ms: u64) -> Option<&Plan> {
        let (limit, plan) = self.plan.as_ref()?;
        // A plan of the whole recording is good for any limit that the
        // recording is within.
        let whole = !plan.cut_short && (limit_ms == 0 || plan.duration_ms <= limit_ms);
        (*limit == limit_ms || whole).then_some(plan)
    }

    pub fn text_of(&self, piece: Piece) -> Option<&str> {
        self.heard
            .get(&(piece.start_ms, piece.end_ms))
            .map(String::as_str)
    }
}

#[derive(Clone, Debug)]
pub struct Cache {
    dir: PathBuf,
}

impl Cache {
    pub fn new(dir: PathBuf) -> Cache {
        Cache { dir }
    }

    fn file(&self, key: &Key) -> PathBuf {
        self.dir.join(&key.0[..2]).join(format!("{}.txt", key.0))
    }

    /// What is known about the recording. Nothing is not an error.
    pub fn load(&self, key: &Key) -> Entry {
        match fs::read_to_string(self.file(key)) {
            Ok(text) => parse(&text),
            Err(_) => Entry::default(),
        }
    }

    fn append(&self, key: &Key, record: &str) -> io::Result<()> {
        let path = self.file(key);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut whole = String::new();
        if !path.exists() {
            whole.push_str(HEADING);
        }
        // On a line of its own, whatever an interrupted write left behind.
        whole.push('\n');
        whole.push_str(record);
        let mut file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)?;
        // One write: a record is either there or cut off, never interleaved.
        file.write_all(whole.as_bytes())
    }

    /// Remember where somebody speaks in the first `limit_ms` of the
    /// recording (0: in all of it).
    pub fn set_plan(&self, key: &Key, limit_ms: u64, plan: &Plan) -> io::Result<()> {
        let pieces: Vec<String> = plan
            .pieces
            .iter()
            .map(|piece| format!("{}-{}", piece.start_ms, piece.end_ms))
            .collect();
        self.append(
            key,
            &format!(
                "plan {limit_ms} {} {} {}\nsealed\n",
                plan.duration_ms,
                u8::from(plan.cut_short),
                if pieces.is_empty() {
                    "-".to_string()
                } else {
                    pieces.join(",")
                }
            ),
        )
    }

    /// Remember what is said in a piece that was just listened to.
    pub fn add_piece(&self, key: &Key, piece: Piece, text: &str) -> io::Result<()> {
        let line: String = text
            .chars()
            .map(|c| if c.is_control() { ' ' } else { c })
            .collect();
        let at = format!("{}-{}", piece.start_ms, piece.end_ms);
        self.append(key, &format!("t {at} {line}\ne {at}\n"))
    }

    /// Total size of everything kept.
    pub fn size(&self) -> u64 {
        self.files().iter().map(|(_, len, _)| len).sum()
    }

    fn files(&self) -> Vec<(PathBuf, u64, SystemTime)> {
        let mut files = Vec::new();
        let Ok(shelves) = fs::read_dir(&self.dir) else {
            return files;
        };
        for shelf in shelves.flatten() {
            let Ok(entries) = fs::read_dir(shelf.path()) else {
                continue;
            };
            for entry in entries.flatten() {
                if let Ok(metadata) = entry.metadata() {
                    if metadata.is_file() {
                        let modified = metadata.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                        files.push((entry.path(), metadata.len(), modified));
                    }
                }
            }
        }
        files
    }

    /// Forget the recordings heard longest ago until at most `max_bytes`
    /// are kept. Returns how many were forgotten.
    pub fn prune(&self, max_bytes: u64) -> usize {
        let mut files = self.files();
        let mut total: u64 = files.iter().map(|(_, len, _)| len).sum();
        if total <= max_bytes {
            return 0;
        }
        files.sort_by_key(|(_, _, modified)| *modified);
        let mut removed = 0;
        for (path, len, _) in files {
            // Leave some room, so that this does not run after every piece.
            if total <= max_bytes / 10 * 9 {
                break;
            }
            if fs::remove_file(&path).is_ok() {
                total -= len;
                removed += 1;
            }
        }
        removed
    }
}

fn parse_piece(text: &str) -> Option<Piece> {
    let (start, end) = text.split_once('-')?;
    let piece = Piece {
        start_ms: start.parse().ok()?,
        end_ms: end.parse().ok()?,
    };
    (piece.end_ms >= piece.start_ms).then_some(piece)
}

fn parse_plan(line: &str) -> Option<(u64, Plan)> {
    let mut fields = line.split(' ');
    let limit = fields.next()?.parse().ok()?;
    let duration_ms = fields.next()?.parse().ok()?;
    let cut_short = match fields.next()? {
        "0" => false,
        "1" => true,
        _ => return None,
    };
    let pieces = match fields.next()? {
        "-" => Vec::new(),
        list => list.split(',').map(parse_piece).collect::<Option<_>>()?,
    };
    Some((
        limit,
        Plan {
            duration_ms,
            cut_short,
            pieces,
        },
    ))
}

fn parse(text: &str) -> Entry {
    let mut entry = Entry::default();
    let Some(body) = text.strip_prefix(HEADING) else {
        return entry;
    };
    // What the line before said, waiting for its seal.
    let mut plan: Option<(u64, Plan)> = None;
    let mut piece: Option<(Piece, &str)> = None;
    for line in body.lines() {
        let (was_plan, was_piece) = (plan.take(), piece.take());
        if let Some(rest) = line.strip_prefix("plan ") {
            plan = parse_plan(rest);
        } else if line == "sealed" {
            // The latest one counts.
            entry.plan = was_plan.or(entry.plan);
        } else if let Some(rest) = line.strip_prefix("t ") {
            piece = rest
                .split_once(' ')
                .and_then(|(at, text)| Some((parse_piece(at)?, text)));
        } else if let Some(at) = line.strip_prefix("e ") {
            if let Some((piece, text)) = was_piece {
                if parse_piece(at) == Some(piece) {
                    entry
                        .heard
                        .insert((piece.start_ms, piece.end_ms), text.to_string());
                }
            }
        }
        // Anything else is the remains of an interrupted write.
    }
    entry
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(start_ms: u32, end_ms: u32) -> Piece {
        Piece { start_ms, end_ms }
    }

    fn plan(duration_ms: u64, cut_short: bool, pieces: &[Piece]) -> Plan {
        Plan {
            duration_ms,
            cut_short,
            pieces: pieces.to_vec(),
        }
    }

    #[test]
    fn what_was_heard_is_there_the_next_time() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::new(tmp.path().join("speech"));
        let file = tmp.path().join("memo.m4a");
        fs::write(&file, b"pretend this is sound").unwrap();
        let key = Key::for_file(&file, "whisper-base/en").unwrap();
        assert_eq!(cache.load(&key), Entry::default());

        let (first, second) = (piece(500, 12_000), piece(20_000, 31_250));
        let whole = plan(40_000, false, &[first, second]);
        cache.set_plan(&key, 0, &whole).unwrap();
        cache
            .add_piece(&key, first, "remember to call the\nplumber on Monday")
            .unwrap();
        let entry = cache.load(&key);
        assert_eq!(entry.plan_for(0), Some(&whole));
        assert_eq!(
            entry.text_of(first),
            Some("remember to call the plumber on Monday")
        );
        assert_eq!(entry.text_of(second), None);
        // A piece in which nothing could be made out is heard all the same.
        cache.add_piece(&key, second, "").unwrap();
        assert_eq!(cache.load(&key).text_of(second), Some(""));

        // A copy of the recording is the same recording; another listener
        // hears it for themselves.
        let copy = tmp.path().join("copy of memo.m4a");
        fs::copy(&file, &copy).unwrap();
        assert_eq!(Key::for_file(&copy, "whisper-base/en").unwrap(), key);
        let other = Key::for_file(&file, "whisper-small/en").unwrap();
        assert_ne!(other, key);
        assert_eq!(cache.load(&other), Entry::default());

        assert!(cache.size() > 0);
        assert_eq!(cache.prune(u64::MAX), 0);
        assert_eq!(cache.prune(0), 1);
        assert_eq!(cache.load(&key), Entry::default());
    }

    #[test]
    fn a_plan_is_good_for_the_limit_it_was_made_under() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = Cache::new(tmp.path().join("speech"));
        let file = tmp.path().join("lecture.mp3");
        fs::write(&file, b"an hour of somebody talking").unwrap();
        let key = Key::for_file(&file, "x").unwrap();

        // Cut short at ten minutes: nothing is known beyond that.
        let short = plan(600_000, true, &[piece(0, 20_000)]);
        cache.set_plan(&key, 600_000, &short).unwrap();
        let entry = cache.load(&key);
        assert_eq!(entry.plan_for(600_000), Some(&short));
        assert_eq!(entry.plan_for(0), None);
        assert_eq!(entry.plan_for(1_200_000), None);

        // All of it: good for any limit the recording is within.
        let whole = plan(
            3_600_000,
            false,
            &[piece(0, 20_000), piece(900_000, 915_000)],
        );
        cache.set_plan(&key, 0, &whole).unwrap();
        let entry = cache.load(&key);
        assert_eq!(entry.plan_for(0), Some(&whole));
        assert_eq!(entry.plan_for(7_200_000), Some(&whole));
        assert_eq!(entry.plan_for(600_000), None);

        // Nobody speaks: that is known as well.
        let silent = plan(5_000, false, &[]);
        cache.set_plan(&key, 0, &silent).unwrap();
        assert_eq!(cache.load(&key).plan_for(0), Some(&silent));
    }

    #[test]
    fn what_was_cut_off_does_not_count() {
        let first = piece(0, 9_000);
        let whole = format!(
            "{HEADING}\nplan 0 30000 0 0-9000,12000-20000\nsealed\n\nt 0-9000 hello there\ne 0-9000\n"
        );
        let entry = parse(&whole);
        assert_eq!(entry.text_of(first), Some("hello there"));
        assert!(entry.plan_for(0).is_some());

        // Cut off in the middle of a piece, and written to again later.
        let cut = format!("{whole}\nt 12000-20000 and then we\nt 12000-20000 and then we went home\ne 12000-20000\n");
        let entry = parse(&cut);
        assert_eq!(
            entry.text_of(piece(12_000, 20_000)),
            Some("and then we went home")
        );
        let cut = format!("{whole}\nt 12000-20000 and then we");
        assert_eq!(parse(&cut).text_of(piece(12_000, 20_000)), None);
        // A plan without its seal, and one that makes no sense.
        let entry = parse(&format!("{HEADING}\nplan 0 30000 0 0-9000"));
        assert_eq!(entry.plan_for(0), None);
        let entry = parse(&format!("{HEADING}\nplan 0 30000 0 9000-0\nsealed\n"));
        assert_eq!(entry.plan_for(0), None);
        // Somebody else's file.
        assert_eq!(
            parse("anything-ocr 1\nplan 0 1 0 -\nsealed\n"),
            Entry::default()
        );
    }
}
