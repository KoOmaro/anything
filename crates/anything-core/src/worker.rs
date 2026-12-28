//! Out-of-process text extraction.
//!
//! Document parsers process untrusted, frequently malformed input. A parser
//! bug must never take the application down or hang indexing, so documents
//! are parsed in a *worker process*: the application's own executable started
//! with [`WORKER_ARG`]. The parent talks to it over stdin/stdout with a tiny
//! length-prefixed protocol, enforces a per-document time limit, and simply
//! starts a new worker when one crashes, runs out of memory or is killed for
//! taking too long.
//!
//! Plain-text formats are read in-process — there is nothing to isolate and
//! the round-trip would only cost time.
//!
//! The worker also does the text recognition (see [`crate::ocr`]): drawing
//! a page of an arbitrary PDF and decoding an arbitrary picture are no
//! safer than parsing one, and a page that takes forever is cut short the
//! same way. So is drawing a page for the preview (see [`crate::pageview`]).
//! A recogniser that the program around the engine brings along cannot be
//! reached from the worker: for that one, the worker makes the picture and
//! the program's own process has it read.
//!
//! A program that cannot be started a second time, as an app for Android
//! cannot, brings a small one along that does nothing but [`run`].

use std::ffi::OsString;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, Receiver, RecvTimeoutError};

use crate::extract::{extract_document, panic_message, ExtractError, ExtractOptions, Extracted};
use crate::filetypes::ContentKind;
use crate::ocr::picture::{self, Gray};
use crate::ocr::{PageText, RecognizedPage, Recognizer};
use crate::pageview::{self, PageView};

/// First command-line argument that turns the executable into a worker.
pub const WORKER_ARG: &str = "--anything-worker";

/// Marks the start of a response, so that stray output written to stdout by
/// a parser library cannot be mistaken for protocol data.
const RESPONSE_MAGIC: [u8; 4] = [0xA7, b'A', b'N', b'Y'];

/// A worker is replaced after this many documents to bound the effect of
/// memory fragmentation and leaks in parser libraries.
const RECYCLE_AFTER: usize = 400;

/// Upper bound for a request.
const MAX_REQUEST: usize = 1 << 20;

/// Operation code for recognising a page; smaller codes are the
/// [`ContentKind`] of a document to extract.
const OP_RECOGNIZE: u8 = 0x80;
/// Operation code for drawing a page.
const OP_VIEW: u8 = 0x81;
/// Operation code for a page as the picture a recogniser is given.
const OP_PICTURE: u8 = 0x82;

/// Fixed part of a request: operation, a number, length of the extra data.
const REQUEST_HEAD: usize = 1 + 8 + 4;

/// Time allowed for recognising one page. A dense page takes a few seconds;
/// a slow computer reading three languages takes a few more.
const PAGE_TIMEOUT: Duration = Duration::from_secs(180);

// ---------------------------------------------------------------------------
// Worker side
// ---------------------------------------------------------------------------

/// If the process was started as an extraction worker, serve requests until
/// the parent goes away and exit; otherwise return immediately.
///
/// Call this first thing in `main`.
pub fn run_if_worker() {
    let mut args = std::env::args_os();
    if args.nth(1).as_deref() == Some(std::ffi::OsStr::new(WORKER_ARG)) {
        run();
    }
}

/// Be an extraction worker: serve requests until the parent goes away, and
/// exit. For a program that is nothing else; one that is something else as
/// well calls [`run_if_worker`].
pub fn run() -> ! {
    lower_priority();
    limit_memory();
    // Deeply nested documents recurse deeply; give the parsers room.
    let served = std::thread::Builder::new()
        .name("extract".into())
        .stack_size(128 << 20)
        .spawn(|| {
            let stdin = io::stdin();
            let stdout = io::stdout();
            serve(
                &mut BufReader::new(stdin.lock()),
                &mut BufWriter::new(stdout.lock()),
            )
        })
        .map(|handle| handle.join());
    let code = match served {
        Ok(Ok(Ok(()))) => 0,
        _ => 1,
    };
    std::process::exit(code);
}

fn lower_priority() {
    #[cfg(unix)]
    // SAFETY: plain syscall without pointer arguments.
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS as _, 0, 10);
    }
}

fn limit_memory() {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        const LIMIT: u64 = 6 << 30;
        let limit = libc::rlimit {
            rlim_cur: LIMIT,
            rlim_max: LIMIT,
        };
        // SAFETY: `limit` is a valid rlimit structure.
        unsafe {
            libc::setrlimit(libc::RLIMIT_AS, &limit);
        }
    }
    // A phone has less to give, and no swap to speak of. What is limited is
    // the memory that can be written to: the allocator of Android sets
    // aside far more addresses than it ever uses, and those would count
    // against a limit like the one above.
    #[cfg(target_os = "android")]
    {
        const LIMIT: libc::rlim_t = 1536 << 20;
        let limit = libc::rlimit {
            rlim_cur: LIMIT,
            rlim_max: LIMIT,
        };
        // SAFETY: `limit` is a valid rlimit structure.
        unsafe {
            libc::setrlimit(libc::RLIMIT_DATA, &limit);
        }
        // Should memory run out all the same, this goes before the app.
        let _ = std::fs::write("/proc/self/oom_score_adj", "1000");
    }
}

fn read_exact_or_eof(input: &mut impl Read, buf: &mut [u8]) -> io::Result<bool> {
    let mut filled = 0;
    while filled < buf.len() {
        match input.read(&mut buf[filled..]) {
            Ok(0) if filled == 0 => return Ok(false),
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

/// Serve requests from `input` until end of file.
fn serve(input: &mut impl Read, output: &mut impl Write) -> io::Result<()> {
    loop {
        let mut len = [0u8; 4];
        if !read_exact_or_eof(input, &mut len)? {
            return Ok(());
        }
        let len = u32::from_le_bytes(len) as usize;
        if !(REQUEST_HEAD..=MAX_REQUEST).contains(&len) {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let mut request = vec![0u8; len];
        input.read_exact(&mut request)?;
        let op = request[0];
        let number = u64::from_le_bytes(request[1..9].try_into().unwrap());
        let extra_len = u32::from_le_bytes(request[9..13].try_into().unwrap()) as usize;
        if extra_len > len - REQUEST_HEAD {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let (extra, path) = request[REQUEST_HEAD..].split_at(extra_len);
        // SAFETY: the bytes were produced by `OsStr::as_encoded_bytes` in the
        // parent process, which runs the same executable.
        let path = unsafe { OsString::from_encoded_bytes_unchecked(path.to_vec()) };
        let path = Path::new(&path);

        let result = if op == OP_RECOGNIZE {
            recognize_request(path, number as u32, extra).map(|page| encode_page(&page))
        } else if op == OP_VIEW {
            view_request(path, number as u32, extra).map(|view| view.encode())
        } else if op == OP_PICTURE {
            picture_guarded(path, number as u32).map(|loaded| encode_picture(&loaded))
        } else {
            // A document kept open for its pages is in the way now.
            picture::forget_pdf();
            match ContentKind::from_u8(op) {
                Some(kind) => {
                    let options = ExtractOptions {
                        max_text_bytes: number as usize,
                    };
                    extract_document(path, kind, &options)
                        .map(|document| encode_document(&document))
                }
                None => Err(ExtractError::Parse("unknown content kind".into())),
            }
        };
        let (code, body) = match result {
            Ok(body) => (0u8, body),
            Err(e) => (e.code(), e.to_string().into_bytes()),
        };
        output.write_all(&RESPONSE_MAGIC)?;
        output.write_all(&[code])?;
        output.write_all(&(body.len() as u32).to_le_bytes())?;
        output.write_all(&body)?;
        output.flush()?;
    }
}

/// What a recognition request carries besides the page number: who reads,
/// and in which languages.
fn encode_reader(recognizer: &Recognizer, languages: &[String]) -> Vec<u8> {
    format!("{}\n{}", recognizer.to_spec(), languages.join(",")).into_bytes()
}

fn decode_reader(extra: &[u8]) -> Option<(Recognizer, Vec<String>)> {
    let text = std::str::from_utf8(extra).ok()?;
    let (spec, languages) = text.split_once('\n')?;
    let languages = languages
        .split(',')
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect();
    Some((Recognizer::from_spec(spec)?, languages))
}

fn recognize_request(path: &Path, page: u32, extra: &[u8]) -> Result<RecognizedPage, ExtractError> {
    let (recognizer, languages) =
        decode_reader(extra).ok_or_else(|| ExtractError::Parse("unknown recogniser".into()))?;
    recognize_guarded(&recognizer, path, page, &languages)
}

fn view_request(path: &Path, page: u32, extra: &[u8]) -> Result<PageView, ExtractError> {
    let side = |at: usize| -> Option<u32> {
        Some(u32::from_le_bytes(extra.get(at..at + 4)?.try_into().ok()?))
    };
    let fit = side(0)
        .zip(side(4))
        .ok_or_else(|| ExtractError::Parse("no size to draw the page at".into()))?;
    pageview::draw_guarded(path, page, fit)
}

/// A page as the picture a recogniser is given, and the number of pages the
/// file has. No picture: it is too small to hold text.
type LoadedPicture = (u32, Option<Gray>);

/// Make the picture of a page in this process; a panic in a decoder or the
/// renderer becomes an error.
fn picture_guarded(path: &Path, page: u32) -> Result<LoadedPicture, ExtractError> {
    std::panic::catch_unwind(|| picture::load(path, page)).unwrap_or_else(|payload| {
        // Whatever was open may be in no state to be used again.
        picture::forget_pdf();
        Err(ExtractError::Panic(panic_message(payload)))
    })
}

/// Recognise a page in this process; a panic in a decoder or the renderer
/// becomes an error.
fn recognize_guarded(
    recognizer: &Recognizer,
    path: &Path,
    page: u32,
    languages: &[String],
) -> Result<RecognizedPage, ExtractError> {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        recognizer.recognize_file(path, page, languages)
    }));
    result.unwrap_or_else(|payload| {
        // Whatever was open may be in no state to be used again.
        picture::forget_pdf();
        Err(ExtractError::Panic(panic_message(payload)))
    })
}

/// Have a picture read that was made elsewhere; a panic in the recogniser
/// becomes an error.
fn recognize_picture_guarded(
    recognizer: &Recognizer,
    picture: &Gray,
    languages: &[String],
) -> Result<PageText, ExtractError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        recognizer.recognize(picture, languages)
    }))
    .unwrap_or_else(|payload| Err(ExtractError::Panic(panic_message(payload))))
}

fn encode_document(document: &Extracted) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + document.scanned_pages.len() * 4 + document.text.len());
    out.extend_from_slice(&(document.scanned_pages.len() as u32).to_le_bytes());
    for page in &document.scanned_pages {
        out.extend_from_slice(&page.to_le_bytes());
    }
    out.extend_from_slice(document.text.as_bytes());
    out
}

fn lossy_string(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn decode_document(body: &[u8]) -> Option<Extracted> {
    let count = u32::from_le_bytes(body.get(..4)?.try_into().ok()?) as usize;
    let pages = body.get(4..4 + count.checked_mul(4)?)?;
    Some(Extracted {
        scanned_pages: pages
            .chunks_exact(4)
            .map(|p| u32::from_le_bytes(p.try_into().unwrap()))
            .collect(),
        text: lossy_string(&body[4 + count * 4..]),
    })
}

fn encode_page(page: &RecognizedPage) -> Vec<u8> {
    let mut words = String::new();
    page.text.encode(&mut words);
    let mut out = page.pages.to_le_bytes().to_vec();
    out.extend_from_slice(words.as_bytes());
    out
}

fn decode_page(body: &[u8]) -> Option<RecognizedPage> {
    Some(RecognizedPage {
        pages: u32::from_le_bytes(body.get(..4)?.try_into().ok()?),
        text: PageText::decode(std::str::from_utf8(&body[4..]).ok()?)?,
    })
}

fn encode_picture((pages, picture): &LoadedPicture) -> Vec<u8> {
    let (width, height, pixels) = match picture {
        Some(picture) => (picture.width, picture.height, picture.pixels.as_slice()),
        None => (0, 0, [].as_slice()),
    };
    let mut out = Vec::with_capacity(12 + pixels.len());
    for number in [*pages, width, height] {
        out.extend_from_slice(&number.to_le_bytes());
    }
    out.extend_from_slice(pixels);
    out
}

fn decode_picture(body: &[u8]) -> Option<LoadedPicture> {
    let number = |at: usize| -> Option<u32> {
        Some(u32::from_le_bytes(body.get(at..at + 4)?.try_into().ok()?))
    };
    let (pages, width, height) = (number(0)?, number(4)?, number(8)?);
    let pixels = &body[12..];
    if pixels.len() as u64 != width as u64 * height as u64 {
        return None;
    }
    let picture = (!pixels.is_empty()).then(|| Gray {
        width,
        height,
        pixels: pixels.to_vec(),
    });
    Some((pages, picture))
}

// ---------------------------------------------------------------------------
// Parent side
// ---------------------------------------------------------------------------

fn encode_request(op: u8, number: u64, extra: &[u8], path: &Path) -> Vec<u8> {
    let path_bytes = path.as_os_str().as_encoded_bytes();
    let len = REQUEST_HEAD + extra.len() + path_bytes.len();
    let mut out = Vec::with_capacity(4 + len);
    out.extend_from_slice(&(len as u32).to_le_bytes());
    out.push(op);
    out.extend_from_slice(&number.to_le_bytes());
    out.extend_from_slice(&(extra.len() as u32).to_le_bytes());
    out.extend_from_slice(extra);
    out.extend_from_slice(path_bytes);
    out
}

/// Read one response, skipping anything before the magic marker.
fn read_response(input: &mut impl Read) -> io::Result<(u8, Vec<u8>)> {
    let mut matched = 0;
    let mut byte = [0u8; 1];
    while matched < RESPONSE_MAGIC.len() {
        input.read_exact(&mut byte)?;
        if byte[0] == RESPONSE_MAGIC[matched] {
            matched += 1;
        } else if byte[0] == RESPONSE_MAGIC[0] {
            matched = 1;
        } else {
            matched = 0;
        }
    }
    let mut header = [0u8; 5];
    input.read_exact(&mut header)?;
    let len = u32::from_le_bytes(header[1..5].try_into().unwrap()) as usize;
    let mut body = vec![0u8; len];
    input.read_exact(&mut body)?;
    Ok((header[0], body))
}

struct Running {
    child: Child,
    stdin: ChildStdin,
    responses: Receiver<io::Result<(u8, Vec<u8>)>>,
    served: usize,
}

impl Running {
    fn spawn(exe: &Path) -> io::Result<Running> {
        let mut command = Command::new(exe);
        command
            .arg(WORKER_ARG)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
            command.creation_flags(CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS);
        }
        let mut child = command.spawn()?;
        let stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let (tx, responses) = bounded(1);
        std::thread::Builder::new()
            .name("worker-reader".into())
            .spawn(move || {
                let mut stdout = BufReader::new(stdout);
                loop {
                    let response = read_response(&mut stdout);
                    let failed = response.is_err();
                    if tx.send(response).is_err() || failed {
                        break;
                    }
                }
            })?;
        Ok(Running {
            child,
            stdin,
            responses,
            served: 0,
        })
    }

    fn kill(mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    /// The worker has gone without an answer: was it killed from outside?
    /// A system that is short of memory does that, or one that thinks a
    /// program in the background has had its share, and it says nothing
    /// about the document. (A parser that breaks ends another way.)
    fn was_killed(mut self) -> bool {
        // It has closed its end of the pipe, so it is as good as gone.
        let gone_by = Instant::now() + Duration::from_millis(500);
        while Instant::now() < gone_by {
            match self.child.try_wait() {
                #[cfg(unix)]
                Ok(Some(status)) => {
                    use std::os::unix::process::ExitStatusExt;
                    return status.signal() == Some(libc::SIGKILL);
                }
                #[cfg(not(unix))]
                Ok(Some(_)) => return false,
                Ok(None) => std::thread::sleep(Duration::from_millis(5)),
                Err(_) => break,
            }
        }
        self.kill();
        false
    }

    /// Let the worker finish by closing its input.
    fn retire(self) {
        let Running {
            mut child, stdin, ..
        } = self;
        drop(stdin);
        // Reap in the background; the worker exits as soon as it sees EOF.
        let _ = std::thread::Builder::new()
            .name("worker-reaper".into())
            .spawn(move || {
                let _ = child.wait();
            });
    }
}

/// Why a call has no answer.
enum Failure {
    /// The worker was killed, and not by this process.
    Killed,
    Because(ExtractError),
}

impl From<ExtractError> for Failure {
    fn from(e: ExtractError) -> Failure {
        Failure::Because(e)
    }
}

/// Handle to one worker process. Not shared between threads: each extraction
/// thread owns its own client.
pub struct WorkerClient {
    exe: PathBuf,
    running: Option<Running>,
}

impl WorkerClient {
    pub fn new(exe: PathBuf) -> WorkerClient {
        WorkerClient { exe, running: None }
    }

    pub fn extract(
        &mut self,
        path: &Path,
        kind: ContentKind,
        options: &ExtractOptions,
        timeout: Duration,
    ) -> Result<String, ExtractError> {
        self.extract_document(path, kind, options, timeout)
            .map(|document| document.text)
    }

    pub fn extract_document(
        &mut self,
        path: &Path,
        kind: ContentKind,
        options: &ExtractOptions,
        timeout: Duration,
    ) -> Result<Extracted, ExtractError> {
        let request = encode_request(kind as u8, options.max_text_bytes as u64, &[], path);
        let body = self.call(&request, timeout)?;
        decode_document(&body).ok_or(ExtractError::Crashed)
    }

    /// Recognise one page of a PDF or a picture.
    pub fn recognize(
        &mut self,
        path: &Path,
        page: u32,
        recognizer: &Recognizer,
        languages: &[String],
        timeout: Duration,
    ) -> Result<RecognizedPage, ExtractError> {
        let reader = encode_reader(recognizer, languages);
        let request = encode_request(OP_RECOGNIZE, page as u64, &reader, path);
        let body = self.call(&request, timeout)?;
        decode_page(&body).ok_or(ExtractError::Crashed)
    }

    /// Draw one page of a PDF or a picture, no wider and no higher than
    /// `fit`.
    pub fn view(
        &mut self,
        path: &Path,
        page: u32,
        fit: (u32, u32),
        timeout: Duration,
    ) -> Result<PageView, ExtractError> {
        let mut size = fit.0.to_le_bytes().to_vec();
        size.extend_from_slice(&fit.1.to_le_bytes());
        let request = encode_request(OP_VIEW, page as u64, &size, path);
        let body = self.call(&request, timeout)?;
        PageView::decode(&body).ok_or(ExtractError::Crashed)
    }

    /// Page `page` of a PDF, or a picture, as a recogniser is given it.
    pub(crate) fn picture(
        &mut self,
        path: &Path,
        page: u32,
        timeout: Duration,
    ) -> Result<LoadedPicture, ExtractError> {
        let request = encode_request(OP_PICTURE, page as u64, &[], path);
        let body = self.call(&request, timeout)?;
        decode_picture(&body).ok_or(ExtractError::Crashed)
    }

    /// Whether there is a worker to be had: the program can be started, and
    /// answers. For a program that would rather read documents itself than
    /// not at all where its worker does not run.
    pub fn answers(&mut self) -> bool {
        // Nothing is of this kind, and to be told so is an answer.
        let request = encode_request(u8::MAX, 0, &[], Path::new(""));
        matches!(
            self.call(&request, Duration::from_secs(10)),
            Err(ExtractError::Parse(_))
        )
    }

    /// Send a request and wait for the answer: its body, or the error it
    /// reports. A worker that was killed while it was at it is no fault of
    /// the document, which is given to another one, once.
    fn call(&mut self, request: &[u8], timeout: Duration) -> Result<Vec<u8>, ExtractError> {
        self.call_once(request, timeout)
            .or_else(|failure| match failure {
                Failure::Killed => self.call_once(request, timeout),
                failure => Err(failure),
            })
            .map_err(|failure| match failure {
                Failure::Killed => ExtractError::Crashed,
                Failure::Because(e) => e,
            })
    }

    fn call_once(&mut self, request: &[u8], timeout: Duration) -> Result<Vec<u8>, Failure> {
        // A worker that died while idle is detected when writing: retry once
        // with a fresh process.
        let mut attempts = 0;
        let mut running = loop {
            attempts += 1;
            let mut running = match self.running.take() {
                Some(running) => running,
                None => Running::spawn(&self.exe).map_err(ExtractError::Io)?,
            };
            match running
                .stdin
                .write_all(request)
                .and_then(|_| running.stdin.flush())
            {
                Ok(()) => break running,
                Err(_) if attempts < 2 => running.kill(),
                Err(_) => {
                    running.kill();
                    return Err(ExtractError::Crashed.into());
                }
            }
        };
        match running.responses.recv_timeout(timeout) {
            Ok(Ok((code, body))) => {
                running.served += 1;
                if running.served >= RECYCLE_AFTER {
                    running.retire();
                } else {
                    self.running = Some(running);
                }
                if code == 0 {
                    Ok(body)
                } else {
                    Err(ExtractError::from_code(code, lossy_string(&body)).into())
                }
            }
            Ok(Err(_)) | Err(RecvTimeoutError::Disconnected) => {
                if running.was_killed() {
                    Err(Failure::Killed)
                } else {
                    Err(ExtractError::Crashed.into())
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                running.kill();
                Err(ExtractError::Timeout.into())
            }
        }
    }
}

impl Drop for WorkerClient {
    fn drop(&mut self) {
        if let Some(running) = self.running.take() {
            running.retire();
        }
    }
}

/// Time allowed for extracting one document of `size` bytes.
pub fn timeout_for(size: u64) -> Duration {
    let megabytes = size >> 20;
    Duration::from_secs((30 + megabytes * 2).min(300))
}

/// Extracts text either in-process or through a worker process.
pub struct Extractor {
    worker: Option<WorkerClient>,
}

impl Extractor {
    /// `worker_exe` is the executable to run as worker (normally
    /// `std::env::current_exe()`); `None` parses everything in-process.
    pub fn new(worker_exe: Option<PathBuf>) -> Extractor {
        Extractor {
            worker: worker_exe.map(WorkerClient::new),
        }
    }

    pub fn extract(
        &mut self,
        path: &Path,
        kind: ContentKind,
        options: &ExtractOptions,
        size: u64,
    ) -> Result<String, ExtractError> {
        self.extract_document(path, kind, options, size)
            .map(|document| document.text)
    }

    /// The text of a document and the pages that need recognising.
    pub fn extract_document(
        &mut self,
        path: &Path,
        kind: ContentKind,
        options: &ExtractOptions,
        size: u64,
    ) -> Result<Extracted, ExtractError> {
        match &mut self.worker {
            Some(worker) if kind.needs_isolation() => {
                worker.extract_document(path, kind, options, timeout_for(size))
            }
            _ => extract_document(path, kind, options),
        }
    }

    /// Recognise one page of a PDF or a picture.
    pub fn recognize(
        &mut self,
        path: &Path,
        page: u32,
        recognizer: &Recognizer,
        languages: &[String],
    ) -> Result<RecognizedPage, ExtractError> {
        match &mut self.worker {
            // A recogniser that the program brought along lives in this
            // process, and reads here. The picture it is given is made
            // where nothing that goes wrong with it does any harm.
            Some(worker) if recognizer.is_hosted() => {
                let (pages, picture) = worker.picture(path, page, PAGE_TIMEOUT)?;
                let text = match picture {
                    Some(picture) => recognize_picture_guarded(recognizer, &picture, languages)?,
                    None => PageText::default(),
                };
                Ok(RecognizedPage { pages, text })
            }
            Some(worker) => worker.recognize(path, page, recognizer, languages, PAGE_TIMEOUT),
            None => recognize_guarded(recognizer, path, page, languages),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn protocol_round_trip() {
        let tmp = tempfile::tempdir().unwrap();
        let good = tmp.path().join("héllo wörld.txt");
        std::fs::write(&good, "some text").unwrap();
        let missing = tmp.path().join("missing.txt");
        let options = ExtractOptions {
            max_text_bytes: 1000,
        };

        let extract = |path: &Path, kind: ContentKind| {
            encode_request(kind as u8, options.max_text_bytes as u64, &[], path)
        };
        let mut requests = Vec::new();
        requests.extend(extract(&good, ContentKind::Text));
        requests.extend(extract(&missing, ContentKind::Text));
        requests.extend(extract(&good, ContentKind::Pdf));
        requests.extend(encode_request(OP_RECOGNIZE, 0, b"no such reader", &good));
        let mut responses = Vec::new();
        serve(&mut Cursor::new(requests), &mut responses).unwrap();

        // Stray output before a response is skipped.
        let mut stream = b"noise \xA7 more noise \xA7A".to_vec();
        stream.extend(responses);
        let mut stream = Cursor::new(stream);
        let (code, body) = read_response(&mut stream).unwrap();
        assert_eq!(code, 0);
        assert_eq!(
            decode_document(&body),
            Some(Extracted {
                text: "some text".into(),
                scanned_pages: Vec::new(),
            })
        );
        let (code, body) = read_response(&mut stream).unwrap();
        assert!(matches!(
            ExtractError::from_code(code, String::from_utf8(body).unwrap()),
            ExtractError::Io(_)
        ));
        let (code, _) = read_response(&mut stream).unwrap();
        assert_ne!(code, 0, "a text file is not a valid PDF");
        let (code, body) = read_response(&mut stream).unwrap();
        assert!(matches!(
            ExtractError::from_code(code, String::from_utf8(body).unwrap()),
            ExtractError::Parse(message) if message.contains("recogniser")
        ));
        assert!(read_response(&mut stream).is_err());
    }

    #[test]
    fn pages_are_drawn_on_request() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let document = fixtures.join("pages/turned.pdf");
        let size = |width: u32, height: u32| {
            let mut size = width.to_le_bytes().to_vec();
            size.extend_from_slice(&height.to_le_bytes());
            size
        };
        let mut requests = Vec::new();
        requests.extend(encode_request(OP_VIEW, 0, &size(300, 500), &document));
        // The document stays open for its next page.
        requests.extend(encode_request(OP_VIEW, 4, &size(300, 500), &document));
        requests.extend(encode_request(OP_VIEW, 5, &size(300, 500), &document));
        requests.extend(encode_request(OP_VIEW, 0, &[1, 2, 3], &document));
        requests.extend(encode_request(
            OP_VIEW,
            0,
            &size(300, 500),
            &fixtures.join("utf8.txt"),
        ));
        let mut responses = Vec::new();
        serve(&mut Cursor::new(requests), &mut responses).unwrap();
        let mut stream = Cursor::new(responses);

        let (code, body) = read_response(&mut stream).unwrap();
        assert_eq!(code, 0);
        let first = PageView::decode(&body).unwrap();
        assert_eq!(first.pages, 5);
        assert!(first.width <= 300 && first.height <= 500);
        assert!(first.width > 250, "{}x{}", first.width, first.height);
        assert_eq!(
            first.rgb.len(),
            first.width as usize * first.height as usize * 3
        );
        assert!(first.words.text().contains("kingfisher census"));

        let (code, body) = read_response(&mut stream).unwrap();
        assert_eq!(code, 0);
        let cropped = PageView::decode(&body).unwrap();
        assert!(cropped.words.text().contains("puffin register"));

        for _ in 0..3 {
            let (code, body) = read_response(&mut stream).unwrap();
            assert!(matches!(
                ExtractError::from_code(code, String::from_utf8(body).unwrap()),
                ExtractError::Parse(_)
            ));
        }
        assert!(read_response(&mut stream).is_err());
        picture::forget_pdf();
    }

    #[test]
    fn a_page_is_made_into_a_picture_for_a_recogniser_elsewhere() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let scan = fixtures.join("ocr/scan.pdf");
        let mut requests = encode_request(OP_PICTURE, 0, &[], &scan);
        requests.extend(encode_request(OP_PICTURE, 99, &[], &scan));
        requests.extend(encode_request(u8::MAX, 0, &[], Path::new("")));
        let mut responses = Vec::new();
        serve(&mut Cursor::new(requests), &mut responses).unwrap();
        let mut stream = Cursor::new(responses);

        let (code, body) = read_response(&mut stream).unwrap();
        assert_eq!(code, 0);
        assert_eq!(
            decode_picture(&body),
            Some(picture::load(&scan, 0).unwrap()),
            "the very picture that is read where there is no worker"
        );
        let mut cut = body.clone();
        cut.pop();
        assert_eq!(decode_picture(&cut), None);
        assert_eq!(decode_picture(&[1, 0, 0]), None);
        // A picture too small to be read is none, and no failure.
        assert_eq!(decode_picture(&encode_picture(&(3, None))), Some((3, None)));

        // No such page, and nothing that can be asked for.
        for _ in 0..2 {
            let (code, body) = read_response(&mut stream).unwrap();
            assert!(matches!(
                ExtractError::from_code(code, String::from_utf8(body).unwrap()),
                ExtractError::Parse(_)
            ));
        }
        picture::forget_pdf();
    }

    #[test]
    fn a_recogniser_that_panics_fails_and_takes_nothing_with_it() {
        struct Breaks;
        impl crate::ocr::HostRecognizer for Breaks {
            fn recognize(
                &self,
                _picture: crate::ocr::GrayPicture<'_>,
                _languages: &[String],
            ) -> Result<Vec<Vec<crate::ocr::FoundWord>>, String> {
                panic!("out of ink");
            }
        }
        let recognizer = Recognizer::hosted("Breaks", vec![], std::sync::Arc::new(Breaks));
        let picture = Gray {
            width: 100,
            height: 100,
            pixels: vec![255; 100 * 100],
        };
        let result = recognize_picture_guarded(&recognizer, &picture, &[]);
        assert!(matches!(result, Err(ExtractError::Panic(m)) if m == "out of ink"));
    }

    /// A worker that is a shell script: `first` is what it does the first
    /// time it is started, and from the second time on it answers every
    /// request with the text "read".
    #[cfg(unix)]
    fn script(dir: &Path, first: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let text = dir.join("worker.txt");
        let exe = dir.join("worker.sh");
        let marker = dir.join("started");
        // No scanned pages, and the text: 8 bytes.
        let answer = r"\247ANY\0\010\0\0\0\0\0\0\0read";
        std::fs::write(
            &text,
            format!(
                "#!/bin/sh\nif [ ! -e '{0}' ]; then : > '{0}'; head -c 4 > /dev/null; {first}; fi\n\
                 while [ \"$(head -c 4 | wc -c)\" -eq 4 ]; do printf '{answer}'; sleep 0.2; done\n",
                marker.display()
            ),
        )
        .unwrap();
        // Another process makes the program: a test that starts one at the
        // same moment hands every open file on to it for an instant, and
        // what is still open for writing cannot be run.
        let copied = Command::new("cp").arg(&text).arg(&exe).status().unwrap();
        assert!(copied.success());
        std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();
        exe
    }

    #[cfg(unix)]
    #[test]
    fn a_document_is_given_to_another_worker_when_the_system_killed_the_first() {
        let read = |first: &str| {
            let tmp = tempfile::tempdir().unwrap();
            let mut client = WorkerClient::new(script(tmp.path(), first));
            client.extract(
                Path::new("x.pdf"),
                ContentKind::Pdf,
                &ExtractOptions::default(),
                Duration::from_secs(20),
            )
        };
        assert_eq!(read("kill -KILL $$").unwrap(), "read");
        // One that broke over the document is not asked again.
        assert!(matches!(read("kill -SEGV $$"), Err(ExtractError::Crashed)));
        assert!(matches!(read("exit 1"), Err(ExtractError::Crashed)));
    }

    #[test]
    fn a_program_that_is_no_worker_does_not_answer() {
        assert!(!WorkerClient::new(PathBuf::from("/nonexistent/anything-worker")).answers());
        #[cfg(unix)]
        assert!(!WorkerClient::new(PathBuf::from("/bin/true")).answers());
    }

    #[test]
    fn malformed_requests_end_the_session() {
        let mut out = Vec::new();
        assert!(serve(&mut Cursor::new(vec![1, 0, 0, 0, 7]), &mut out).is_err());
        assert!(serve(&mut Cursor::new(vec![0xff, 0xff, 0xff, 0xff]), &mut out).is_err());
        assert!(serve(&mut Cursor::new(vec![20, 0, 0, 0, 1, 2]), &mut out).is_err());
        // More extra data announced than the request holds.
        let mut lying = encode_request(1, 0, b"", Path::new("x"));
        lying[4 + 9] = 200;
        assert!(serve(&mut Cursor::new(lying), &mut out).is_err());
        assert!(serve(&mut Cursor::new(Vec::new()), &mut out).is_ok());
        assert!(out.is_empty());
    }

    #[test]
    fn answers_survive_the_pipe() {
        let document = Extracted {
            text: "page one\u{c}page two".into(),
            scanned_pages: vec![1, 7, 4_000_000_000],
        };
        assert_eq!(decode_document(&encode_document(&document)), Some(document));
        assert_eq!(decode_document(&[1, 0, 0]), None);
        assert_eq!(decode_document(&[9, 0, 0, 0, 1, 2, 3, 4]), None);

        let page = RecognizedPage {
            pages: 12,
            text: PageText {
                lines: vec![vec![crate::ocr::Word {
                    text: "Größe".into(),
                    rect: [1, 2, 3, 4],
                }]],
            },
        };
        assert_eq!(decode_page(&encode_page(&page)), Some(page));
        assert_eq!(decode_page(&[1, 0]), None);
        assert_eq!(decode_page(b"\x01\0\0\0not words"), None);

        let reader =
            Recognizer::from_spec("tesseract\t/usr/bin/tesseract\t1\tTesseract 5\tdeu,eng")
                .unwrap();
        let languages = vec!["deu".to_string(), "eng".to_string()];
        assert_eq!(
            decode_reader(&encode_reader(&reader, &languages)),
            Some((reader.clone(), languages))
        );
        assert_eq!(
            decode_reader(&encode_reader(&reader, &[])),
            Some((reader, Vec::new()))
        );
        assert_eq!(decode_reader(b"\xff"), None);
    }

    #[test]
    fn in_process_extractor() {
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("a.txt");
        std::fs::write(&file, "plain").unwrap();
        let mut extractor = Extractor::new(None);
        let text = extractor
            .extract(&file, ContentKind::Text, &ExtractOptions::default(), 5)
            .unwrap();
        assert_eq!(text, "plain");
    }

    #[test]
    fn missing_worker_executable_is_an_error() {
        let mut client = WorkerClient::new(PathBuf::from("/nonexistent/anything-worker"));
        let result = client.extract(
            Path::new("x.pdf"),
            ContentKind::Pdf,
            &ExtractOptions::default(),
            Duration::from_secs(1),
        );
        assert!(matches!(result, Err(ExtractError::Io(_))));
    }

    #[test]
    fn timeouts_scale_with_size() {
        assert_eq!(timeout_for(0), Duration::from_secs(30));
        assert_eq!(timeout_for(10 << 20), Duration::from_secs(50));
        assert_eq!(timeout_for(10 << 30), Duration::from_secs(300));
    }
}
