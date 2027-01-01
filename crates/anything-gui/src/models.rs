//! Fetching a speech model when the user asks for one.
//!
//! What is said in recordings is written down by a speech model, a file
//! of some hundred megabytes that is not part of the program. The program
//! knows a few that were tried with it (see
//! [`anything_core::speech::models`]): for each, the address of one
//! particular file, its size and its SHA-256. Pressing Download in the
//! settings fetches that file, over HTTPS and the way new versions are
//! fetched ([`crate::update::fetch`]); nothing is fetched without that.
//!
//! What arrives is written next to where it belongs, under a name that
//! says it is not finished, and gets its name only when every byte of it
//! is there and the SHA-256 is the one that the program carries. A
//! download that was interrupted continues where it stopped.

use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anything_core::speech::models::Offered;
use sha2::{Digest, Sha256};

use crate::update::fetch::{FetchError, Source};

type Callback = Arc<dyn Fn() + Send + Sync>;

/// A download that is on its way.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fetching {
    pub model: &'static Offered,
    /// So many bytes of it are there.
    pub received: u64,
}

/// What the window shows about fetching models.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct View {
    pub fetching: Option<Fetching>,
    /// The model that could not be fetched, and why.
    pub failed: Option<(&'static Offered, String)>,
}

#[derive(Default)]
struct State {
    fetching: Option<Fetching>,
    failed: Option<(&'static Offered, String)>,
    /// Ends the download that is on its way.
    cancel: Arc<AtomicBool>,
    /// Models that arrived and that nobody has been told of yet.
    arrived: Vec<&'static Offered>,
}

struct Inner {
    source: Arc<dyn Source>,
    /// The folder that models are kept in.
    dir: PathBuf,
    /// Something changed that the window shows.
    changed: Callback,
    state: Mutex<State>,
}

/// The program's way of getting speech models. Cheap to clone.
#[derive(Clone)]
pub struct Models {
    inner: Arc<Inner>,
}

/// The name a download has until it is complete.
fn partial(file: &Path) -> PathBuf {
    let mut name = file.as_os_str().to_owned();
    name.push(".part");
    PathBuf::from(name)
}

impl Models {
    pub fn new(source: Arc<dyn Source>, dir: PathBuf, changed: Callback) -> Models {
        Models {
            inner: Arc::new(Inner {
                source,
                dir,
                changed,
                state: Mutex::default(),
            }),
        }
    }

    /// The folder that models are kept in.
    pub fn dir(&self) -> &Path {
        &self.inner.dir
    }

    pub fn view(&self) -> View {
        let state = self.inner.state.lock().unwrap();
        View {
            fetching: state.fetching.clone(),
            failed: state.failed.clone(),
        }
    }

    /// How much of `model` an interrupted download left behind, in bytes.
    pub fn begun(&self, model: &Offered) -> u64 {
        std::fs::metadata(partial(&self.inner.dir.join(model.file)))
            .map(|metadata| metadata.len())
            .unwrap_or(0)
    }

    /// Fetch `model`, unless a download is on its way already.
    pub fn fetch(&self, model: &'static Offered) {
        let cancel = Arc::new(AtomicBool::new(false));
        {
            let mut state = self.inner.state.lock().unwrap();
            if state.fetching.is_some() {
                return;
            }
            state.fetching = Some(Fetching { model, received: 0 });
            state.failed = None;
            state.cancel = cancel.clone();
        }
        (self.inner.changed)();
        let inner = self.inner.clone();
        let spawned = std::thread::Builder::new()
            .name("speech-model".into())
            .spawn(move || inner.fetch(model, &cancel));
        if let Err(e) = spawned {
            let mut state = self.inner.state.lock().unwrap();
            state.fetching = None;
            state.failed = Some((model, e.to_string()));
        }
    }

    /// End the download that is on its way. What has arrived is kept, and
    /// fetching the model again continues from there.
    pub fn cancel(&self) {
        self.inner
            .state
            .lock()
            .unwrap()
            .cancel
            .store(true, Ordering::Relaxed);
    }

    /// A model that has arrived since this was last asked.
    pub fn take_arrived(&self) -> Option<&'static Offered> {
        let mut state = self.inner.state.lock().unwrap();
        (!state.arrived.is_empty()).then(|| state.arrived.remove(0))
    }

    /// The failure has been read.
    pub fn dismiss_failure(&self) {
        self.inner.state.lock().unwrap().failed = None;
    }
}

impl Inner {
    fn fetch(&self, model: &'static Offered, cancel: &AtomicBool) {
        let result = self.fetch_file(model, cancel);
        {
            let mut state = self.state.lock().unwrap();
            state.fetching = None;
            match result {
                Ok(()) => {
                    log::info!("speech model {} fetched", model.file);
                    state.arrived.push(model);
                }
                // Called off.
                Err(None) => {}
                Err(Some(why)) => {
                    log::warn!("speech model {} was not fetched: {why}", model.file);
                    state.failed = Some((model, why));
                }
            }
        }
        (self.changed)();
    }

    /// Fetch the file and compare it with what the program knows of it.
    /// The error is `None` when the download was called off.
    fn fetch_file(
        &self,
        model: &'static Offered,
        cancel: &AtomicBool,
    ) -> Result<(), Option<String>> {
        let disk = |e: std::io::Error| Some(format!("the download could not be written ({e})"));
        std::fs::create_dir_all(&self.dir).map_err(disk)?;
        let file = self.dir.join(model.file);
        let part = partial(&file);
        let begun = std::fs::metadata(&part).is_ok_and(|metadata| metadata.len() > 0);
        let mut attempt = self.fetch_into(&part, model, cancel);
        if begun && matches!(attempt, Err(Some(Problem::Unusable(_)))) {
            // What an earlier download left behind is of no use: once
            // more, from the beginning.
            let _ = std::fs::remove_file(&part);
            attempt = self.fetch_into(&part, model, cancel);
        }
        match attempt {
            Ok(()) => std::fs::rename(&part, &file).map_err(disk),
            Err(None) => Err(None),
            Err(Some(Problem::Unusable(why))) => {
                let _ = std::fs::remove_file(&part);
                Err(Some(why))
            }
            // What is there stays, to go on from.
            Err(Some(Problem::Interrupted(why))) => Err(Some(why)),
        }
    }

    fn fetch_into(
        &self,
        part: &Path,
        model: &'static Offered,
        cancel: &AtomicBool,
    ) -> Result<(), Option<Problem>> {
        let disk = |e: std::io::Error| {
            Some(Problem::Interrupted(format!(
                "the download could not be written ({e})"
            )))
        };
        // What an interrupted download left behind, as far as it goes.
        let mut hasher = Sha256::new();
        let mut from = 0u64;
        if let Ok(mut begun) = File::open(part) {
            let length = begun.metadata().map(|m| m.len()).unwrap_or(0);
            if length > 0 && length < model.size {
                let mut buffer = vec![0u8; 1 << 20];
                loop {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(None);
                    }
                    match begun.read(&mut buffer) {
                        Ok(0) => break,
                        Ok(read) => {
                            hasher.update(&buffer[..read]);
                            from += read as u64;
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(_) => {
                            (hasher, from) = (Sha256::new(), 0);
                            break;
                        }
                    }
                }
            }
        }
        let resumed = from > 0;
        let mut out = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(!resumed)
            .open(part)
            .map_err(disk)?;
        if resumed {
            // After what is there, and nothing of it beyond that.
            out.set_len(from).map_err(disk)?;
            std::io::Seek::seek(&mut out, std::io::SeekFrom::End(0)).map_err(disk)?;
        }
        let received = std::cell::Cell::new(from);
        // Something of the file arrived this time: the server and this
        // program agree on what is being fetched.
        let arrived = std::cell::Cell::new(false);
        self.tell(received.get());
        let hasher = std::cell::RefCell::new(hasher);
        let out = std::cell::RefCell::new(out);
        let mut told = Instant::now();
        let fetched = self.source.resume(
            model.url,
            model.size,
            from,
            cancel,
            &mut || {
                // The server begins the file anew.
                let mut out = out.borrow_mut();
                out.set_len(0)?;
                std::io::Seek::seek(&mut *out, std::io::SeekFrom::Start(0))?;
                *hasher.borrow_mut() = Sha256::new();
                received.set(0);
                Ok(())
            },
            &mut |piece| {
                out.borrow_mut().write_all(piece)?;
                hasher.borrow_mut().update(piece);
                received.set(received.get() + piece.len() as u64);
                arrived.set(true);
                if told.elapsed() >= Duration::from_millis(100) {
                    told = Instant::now();
                    self.tell(received.get());
                }
                Ok(())
            },
        );
        match fetched {
            Ok(()) => {}
            Err(FetchError::Cancelled) => return Err(None),
            // The connection ended before the file did.
            Err(FetchError::Size) if arrived.get() && received.get() < model.size => {
                return Err(Some(Problem::Interrupted(
                    "the connection ended before the file was complete".to_string(),
                )))
            }
            // The file on the server is not of the size this program
            // knows: what was begun does not lead to it.
            Err(e @ (FetchError::Size | FetchError::Status(416))) => {
                return Err(Some(Problem::Unusable(e.to_string())))
            }
            // Anything else says nothing about what is there.
            Err(e) => return Err(Some(Problem::Interrupted(e.to_string()))),
        }
        out.borrow_mut().sync_all().map_err(disk)?;
        if hasher.into_inner().finalize().as_slice() != model.digest() {
            return Err(Some(Problem::Unusable(
                "what arrived is not the file that this program expects".to_string(),
            )));
        }
        Ok(())
    }

    fn tell(&self, received: u64) {
        if let Some(fetching) = &mut self.state.lock().unwrap().fetching {
            fetching.received = received;
        }
        (self.changed)();
    }
}

/// Why a download did not arrive.
#[derive(Debug)]
enum Problem {
    /// It stopped on the way: what is there can be continued.
    Interrupted(String),
    /// What is there is of no use.
    Unusable(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::update::fetch::testing::Shelf;
    use anything_core::speech::models::OFFERED;
    use std::sync::atomic::AtomicUsize;

    /// A model that is small enough to be made up. Its description lives
    /// as long as the tests do.
    fn model(data: &[u8]) -> &'static Offered {
        let sha256: String = Sha256::digest(data)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        Box::leak(Box::new(Offered {
            file: "made-up.gguf",
            url: "https://models.example/made-up.gguf",
            size: data.len() as u64,
            sha256: Box::leak(sha256.into_boxed_str()),
            ..OFFERED[0]
        }))
    }

    struct Fixture {
        _tmp: tempfile::TempDir,
        shelf: Arc<Shelf>,
        models: Models,
        changes: Arc<AtomicUsize>,
    }

    fn fixture() -> Fixture {
        let tmp = tempfile::tempdir().unwrap();
        let shelf = Arc::new(Shelf::default());
        let changes = Arc::new(AtomicUsize::new(0));
        let counted = changes.clone();
        let models = Models::new(
            shelf.clone(),
            tmp.path().join("models"),
            Arc::new(move || {
                counted.fetch_add(1, Ordering::Relaxed);
            }),
        );
        Fixture {
            _tmp: tmp,
            shelf,
            models,
            changes,
        }
    }

    fn wait(models: &Models) {
        let started = Instant::now();
        while models.view().fetching.is_some() {
            assert!(
                started.elapsed() < Duration::from_secs(20),
                "still fetching"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn contents() -> Vec<u8> {
        (0..100_000u32).map(|i| (i * 7 % 253) as u8).collect()
    }

    #[test]
    fn a_model_is_fetched_and_checked() {
        let f = fixture();
        let data = contents();
        let model = model(&data);
        f.shelf.put(model.url, &data);
        assert_eq!(f.models.view(), View::default());
        f.models.fetch(model);
        wait(&f.models);
        assert_eq!(f.models.view(), View::default());
        assert_eq!(f.models.take_arrived(), Some(model));
        assert_eq!(f.models.take_arrived(), None);
        let file = f.models.dir().join(model.file);
        assert_eq!(std::fs::read(&file).unwrap(), data);
        assert!(!partial(&file).exists());
        assert_eq!(f.models.begun(model), 0);
        assert!(f.changes.load(Ordering::Relaxed) >= 2);
    }

    #[test]
    fn what_is_not_the_expected_file_is_not_kept() {
        let f = fixture();
        let data = contents();
        let model = model(&data);
        // Of the right size, and not the right file.
        let mut other = data.clone();
        other[500] ^= 1;
        f.shelf.put(model.url, &other);
        f.models.fetch(model);
        wait(&f.models);
        let (failed, why) = f.models.view().failed.expect("it failed");
        assert_eq!(failed, model);
        assert!(why.contains("not the file"), "{why}");
        assert_eq!(f.models.take_arrived(), None);
        let file = f.models.dir().join(model.file);
        assert!(!file.exists());
        assert!(!partial(&file).exists());

        // Of another size: not even begun.
        f.shelf.put(model.url, &data[..data.len() - 1]);
        f.models.fetch(model);
        wait(&f.models);
        let (_, why) = f.models.view().failed.expect("it failed");
        assert!(why.contains("size"), "{why}");
        assert!(!file.exists() && !partial(&file).exists());

        // Put right, it arrives, and the failure is forgotten.
        f.shelf.put(model.url, &data);
        f.models.fetch(model);
        assert_eq!(f.models.view().failed, None);
        wait(&f.models);
        assert_eq!(f.models.take_arrived(), Some(model));
        assert_eq!(std::fs::read(&file).unwrap(), data);
    }

    #[test]
    fn a_download_that_was_called_off_goes_on_where_it_stopped() {
        let f = fixture();
        let data = contents();
        let model = model(&data);
        f.shelf.put(model.url, &data);
        // Called off after the first of four pieces.
        let models = f.models.clone();
        *f.shelf.between.lock().unwrap() = Some(Box::new(move || models.cancel()));
        f.models.fetch(model);
        wait(&f.models);
        assert_eq!(f.models.view(), View::default());
        assert_eq!(f.models.take_arrived(), None);
        let file = f.models.dir().join(model.file);
        assert!(!file.exists());
        assert_eq!(f.models.begun(model), 25_000);

        // Asked for again, the rest is fetched and the whole is checked.
        *f.shelf.between.lock().unwrap() = None;
        f.models.fetch(model);
        wait(&f.models);
        assert_eq!(f.models.take_arrived(), Some(model));
        assert_eq!(std::fs::read(&file).unwrap(), data);
        assert_eq!(*f.shelf.begun_at.lock().unwrap(), [0, 25_000]);
        assert!(!partial(&file).exists());
    }

    #[test]
    fn a_server_that_begins_anew_is_followed() {
        let f = fixture();
        let data = contents();
        let model = model(&data);
        f.shelf.put(model.url, &data);
        f.shelf.whole_only.store(true, Ordering::Relaxed);
        let file = f.models.dir().join(model.file);
        std::fs::create_dir_all(f.models.dir()).unwrap();
        std::fs::write(partial(&file), &data[..40_000]).unwrap();
        f.models.fetch(model);
        wait(&f.models);
        assert_eq!(f.models.take_arrived(), Some(model));
        assert_eq!(std::fs::read(&file).unwrap(), data);
    }

    #[test]
    fn what_was_begun_wrongly_is_begun_again() {
        let f = fixture();
        let data = contents();
        let model = model(&data);
        f.shelf.put(model.url, &data);
        let file = f.models.dir().join(model.file);
        std::fs::create_dir_all(f.models.dir()).unwrap();
        // The beginning of some other file, and a leftover that is as
        // long as the file or longer.
        for begun in [vec![9u8; 30_000], vec![9u8; 100_000], vec![9u8; 150_000]] {
            let _ = std::fs::remove_file(&file);
            std::fs::write(partial(&file), &begun).unwrap();
            f.models.fetch(model);
            wait(&f.models);
            assert_eq!(f.models.view().failed, None, "{}", begun.len());
            assert_eq!(f.models.take_arrived(), Some(model));
            assert_eq!(std::fs::read(&file).unwrap(), data);
            assert!(!partial(&file).exists());
        }
    }

    /// Over a real connection, to a server on this computer.
    #[test]
    fn a_download_that_ends_early_is_completed_the_next_time() {
        use crate::update::fetch::testing::{Answer, Server};
        use crate::update::fetch::Https;
        let server = Server::start();
        let data = contents();
        let url: &'static str = Box::leak(format!("{}/model.gguf", server.base).into_boxed_str());
        let model: &'static Offered = Box::leak(Box::new(Offered {
            url,
            ..*model(&data)
        }));
        let tmp = tempfile::tempdir().unwrap();
        let models = Models::new(
            Arc::new(Https::also_this_computer()),
            tmp.path().join("models"),
            Arc::new(|| {}),
        );
        let file = models.dir().join(model.file);

        // The server promises all of it and sends the first 30,000 bytes.
        server.put(
            "/model.gguf",
            Answer::Lie(data.len() as u64, data[..30_000].to_vec()),
        );
        models.fetch(model);
        wait(&models);
        assert!(models.view().failed.is_some());
        assert!(!file.exists());
        assert_eq!(models.begun(model), 30_000);

        // The next time the rest is asked for, and the whole is checked.
        server.put("/model.gguf", Answer::File(data.clone()));
        models.fetch(model);
        wait(&models);
        assert_eq!(models.view().failed, None);
        assert_eq!(models.take_arrived(), Some(model));
        assert_eq!(std::fs::read(&file).unwrap(), data);
        assert!(server
            .headers
            .lock()
            .unwrap()
            .iter()
            .any(|header| header == "range: bytes=30000-"));

        // A server that has no such file says so, and what is there of
        // it is not thrown away for that.
        std::fs::remove_file(&file).unwrap();
        std::fs::write(partial(&file), &data[..30_000]).unwrap();
        server.put("/model.gguf", Answer::Status(404));
        models.fetch(model);
        wait(&models);
        let (_, why) = models.view().failed.expect("it failed");
        assert!(why.contains("no such file"), "{why}");
        assert_eq!(models.begun(model), 30_000);
        assert_eq!(server.requests.lock().unwrap().len(), 3);
    }

    /// Every model on offer is where the program says, of the size it
    /// says, on a server that sends the rest of a file when asked to. Only
    /// where the environment says that there is a network to use:
    /// `ANYTHING_TEST_NETWORK=1`. The end of each file is fetched, not the
    /// file.
    #[test]
    fn the_models_on_offer_are_where_they_are_said_to_be() {
        if std::env::var_os("ANYTHING_TEST_NETWORK").is_none() {
            eprintln!("skipped: ANYTHING_TEST_NETWORK is not set");
            return;
        }
        use crate::update::fetch::Https;
        let source = Https::new();
        for model in OFFERED {
            let from = model.size - 1000;
            let never = AtomicBool::new(false);
            let mut whole = false;
            let mut received = 0u64;
            let result = source.resume(
                model.url,
                model.size,
                from,
                &never,
                &mut || {
                    whole = true;
                    Err(std::io::Error::other("the whole file is not wanted"))
                },
                &mut |piece| {
                    received += piece.len() as u64;
                    Ok(())
                },
            );
            assert!(!whole, "{}: the server sends only whole files", model.url);
            // A server that is busy or cannot be reached has said nothing
            // about the file.
            if let Err(FetchError::Network(why)) = &result {
                eprintln!("skipped {}: {why}", model.url);
                continue;
            }
            if let Err(FetchError::Status(code @ (429 | 500..=599))) = &result {
                eprintln!("skipped {}: the server answered {code}", model.url);
                continue;
            }
            assert_eq!(result, Ok(()), "{}", model.url);
            assert_eq!(received, 1000, "{}", model.url);
        }
    }

    /// The smallest model on offer, fetched for real: interrupted, taken
    /// up again, and compared with its checksum. Some 85 MB, so only where
    /// it is asked for: `ANYTHING_TEST_MODEL_DOWNLOAD=1`.
    #[test]
    fn a_model_is_fetched_from_where_models_are() {
        if std::env::var_os("ANYTHING_TEST_MODEL_DOWNLOAD").is_none() {
            eprintln!("skipped: ANYTHING_TEST_MODEL_DOWNLOAD is not set");
            return;
        }
        use crate::update::fetch::Https;
        let model = OFFERED
            .iter()
            .min_by_key(|model| model.size)
            .expect("there are models");
        let tmp = tempfile::tempdir().unwrap();
        let models = Models::new(
            Arc::new(Https::new()),
            tmp.path().join("models"),
            Arc::new(|| {}),
        );
        models.fetch(model);
        // Called off once some of it is there.
        let started = Instant::now();
        loop {
            let view = models.view();
            assert_eq!(view.failed, None);
            match view.fetching {
                Some(fetching) if fetching.received > 4 << 20 => break,
                Some(_) => {}
                None => panic!("it is over before it was called off"),
            }
            assert!(started.elapsed() < Duration::from_secs(300), "too slow");
            std::thread::sleep(Duration::from_millis(20));
        }
        models.cancel();
        while models.view().fetching.is_some() {
            std::thread::sleep(Duration::from_millis(20));
        }
        let begun = models.begun(model);
        assert!(begun > 4 << 20 && begun < model.size, "{begun}");
        assert_eq!(models.take_arrived(), None);

        models.fetch(model);
        let started = Instant::now();
        let mut least = u64::MAX;
        while let Some(fetching) = models.view().fetching {
            if fetching.received > 0 {
                least = least.min(fetching.received);
            }
            assert!(started.elapsed() < Duration::from_secs(1800), "too slow");
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(models.view().failed, None);
        assert_eq!(models.take_arrived(), Some(model));
        // It went on from what was there, and did not begin again.
        assert!(least >= begun, "{least} < {begun}");
        let file = models.dir().join(model.file);
        assert_eq!(std::fs::metadata(&file).unwrap().len(), model.size);
    }

    #[test]
    fn a_connection_that_breaks_leaves_what_arrived() {
        let f = fixture();
        let data = contents();
        let model = model(&data);
        f.shelf.put(model.url, &data);
        let file = f.models.dir().join(model.file);
        std::fs::create_dir_all(f.models.dir()).unwrap();
        std::fs::write(partial(&file), &data[..40_000]).unwrap();
        *f.shelf.broken.lock().unwrap() = Some(FetchError::Network("no route".into()));
        f.models.fetch(model);
        wait(&f.models);
        let (_, why) = f.models.view().failed.expect("it failed");
        assert!(why.contains("no route"), "{why}");
        assert_eq!(f.models.begun(model), 40_000);
        f.models.dismiss_failure();
        assert_eq!(f.models.view(), View::default());

        // Only one at a time.
        *f.shelf.broken.lock().unwrap() = None;
        let models = f.models.clone();
        let asked = Arc::new(AtomicUsize::new(0));
        let seen = asked.clone();
        *f.shelf.between.lock().unwrap() = Some(Box::new(move || {
            models.fetch(&OFFERED[1]);
            seen.fetch_add(1, Ordering::Relaxed);
        }));
        f.models.fetch(model);
        wait(&f.models);
        assert!(asked.load(Ordering::Relaxed) > 0);
        assert_eq!(f.models.take_arrived(), Some(model));
        assert_eq!(f.models.take_arrived(), None);
        assert_eq!(f.models.view().failed, None);
    }
}
