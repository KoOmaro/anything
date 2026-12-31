//! A recording as sound: mono samples at 16 kHz, which is what speech
//! models and the speech detector take.
//!
//! A recording is never held in memory whole. It is decoded forwards, a
//! packet at a time; a stretch from the middle of it is reached by seeking
//! where the format can, and by decoding up to it where it cannot. What
//! was decoded last is kept, so that stretches asked for one after the
//! other, which is how a recording is listened to, cost one pass.
//!
//! Decoding is done by symphonia and, for Opus, a decoder that plugs into
//! it: all of it Rust. These parse untrusted files, so the engine has it
//! done in the worker process (see [`crate::worker`]).

use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use symphonia::core::codecs::audio::well_known::{
    CODEC_ID_MP1, CODEC_ID_MP2, CODEC_ID_MP3, CODEC_ID_VORBIS,
};
use symphonia::core::codecs::audio::{AudioDecoder, AudioDecoderOptions};
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, FormatReader, SeekMode, SeekTo, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::units::{Time, TimeBase, Timestamp};

use crate::extract::ExtractError;

/// Samples per second of everything this module hands out.
pub const RATE: u32 = 16_000;

/// Sound around a stretch that is decoded with it and cut off afterwards,
/// in seconds: the resampling filter needs something on both sides, and a
/// decoder that was just moved needs a moment to settle.
const MARGIN: f64 = 0.25;
/// Having sought, decoding begins this much before the stretch.
const RUN_UP: f64 = 1.0;
/// A stretch this far ahead is reached by decoding up to it; one that is
/// further away by seeking.
const WALK: f64 = 20.0;

fn parse(message: impl std::fmt::Display) -> ExtractError {
    ExtractError::Parse(message.to_string())
}

fn codecs() -> &'static CodecRegistry {
    static CODECS: OnceLock<CodecRegistry> = OnceLock::new();
    CODECS.get_or_init(|| {
        let mut codecs = CodecRegistry::new();
        symphonia::default::register_enabled_codecs(&mut codecs);
        // What voice messages are made of.
        codecs.register_audio_decoder_at_tier::<symphonia_opus::OpusDecoder>(
            symphonia::core::common::Tier::Fallback,
        );
        codecs
    })
}

/// An open recording.
pub struct Sound {
    path: PathBuf,
    format: Box<dyn FormatReader>,
    decoder: Box<dyn AudioDecoder>,
    track: u32,
    time_base: Option<TimeBase>,
    /// The decoder leaves out by itself what a packet says is to be left
    /// out at its beginning (what an encoder puts in front of a
    /// recording): what it gives begins that much after where the packet
    /// says it is.
    trims: bool,
    /// What a decoder that does not do so gives before the recording
    /// begins, in the units of the packets: everything is that much
    /// earlier than the packets say.
    delay: u32,
    /// Samples per second of what the decoder gives; 0 until it is known.
    rate: u32,
    /// Decoded sound that has not been given up yet, mono, at `rate`.
    held: Vec<f32>,
    /// Where `held` begins, in samples from the start of the recording.
    held_at: u64,
    /// Where the first packet of the recording says it is, in samples:
    /// not always at nought. Everything else is counted from there.
    origin: Option<i64>,
    /// The next packet says where it is: nothing was decoded yet, or the
    /// position is not known any more (a seek, a packet that was broken).
    lost: bool,
    /// Nothing was decoded since the recording was opened or moved in:
    /// `held_at` is where the sound is wanted from.
    fresh: bool,
    /// Samples to throw away: they are before the start of the recording
    /// (what an encoder puts in front) or before where a seek was to go.
    skip: u64,
    ended: bool,
    scratch: Vec<f32>,
}

impl Sound {
    pub fn open(path: &Path) -> Result<Sound, ExtractError> {
        let file = File::open(path)?;
        let stream = MediaSourceStream::new(Box::new(file), Default::default());
        let mut hint = Hint::new();
        if let Some(extension) = path.extension().and_then(|e| e.to_str()) {
            hint.with_extension(extension);
        }
        let format = symphonia::default::get_probe()
            .probe(
                &hint,
                stream,
                FormatOptions::default(),
                MetadataOptions::default(),
            )
            .map_err(|e| match e {
                Error::IoError(e) if e.kind() != io::ErrorKind::UnexpectedEof => {
                    ExtractError::Io(e)
                }
                e => parse(format!("not a recording that can be decoded ({e})")),
            })?;
        let track = format
            .default_track(TrackType::Audio)
            .ok_or_else(|| parse("no sound in it"))?;
        let params = track
            .codec_params
            .as_ref()
            .and_then(|params| params.audio())
            .ok_or_else(|| parse("no sound in it"))?;
        let decoder = codecs()
            .make_audio_decoder(params, &AudioDecoderOptions::default())
            .map_err(|e| parse(format!("sound of a kind that cannot be decoded ({e})")))?;
        Ok(Sound {
            path: path.to_path_buf(),
            track: track.id,
            time_base: track.time_base,
            trims: [CODEC_ID_MP1, CODEC_ID_MP2, CODEC_ID_MP3, CODEC_ID_VORBIS]
                .contains(&params.codec),
            delay: track.delay.unwrap_or(0),
            rate: params.sample_rate.unwrap_or(0),
            format,
            decoder,
            held: Vec::new(),
            held_at: 0,
            origin: None,
            lost: true,
            fresh: true,
            skip: 0,
            ended: false,
            scratch: Vec::new(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Samples per second of the recording itself; 0 when not a packet of
    /// it could be decoded.
    pub fn rate(&self) -> u32 {
        self.rate
    }

    /// Where the sound that is decoded next belongs, in samples.
    fn position(&self) -> u64 {
        self.held_at + self.held.len() as u64
    }

    /// Decode the next packet onto the end of what is held. `false`: the
    /// recording is over.
    fn decode_more(&mut self) -> Result<bool, ExtractError> {
        if self.ended {
            return Ok(false);
        }
        loop {
            let packet = match self.format.next_packet() {
                Ok(Some(packet)) => packet,
                // A file that was cut off ends where it ends.
                Ok(None) | Err(Error::IoError(_)) | Err(Error::ResetRequired) => {
                    self.ended = true;
                    return Ok(false);
                }
                Err(Error::DecodeError(_)) => {
                    self.lost = true;
                    continue;
                }
                Err(e) => return Err(parse(e)),
            };
            if packet.track_id != self.track {
                continue;
            }
            let buffer = match self.decoder.decode(&packet) {
                Ok(buffer) => buffer,
                // A broken packet is a gap, not the end.
                Err(Error::DecodeError(_)) => {
                    self.lost = true;
                    continue;
                }
                Err(Error::IoError(_)) | Err(Error::ResetRequired) => {
                    self.ended = true;
                    return Ok(false);
                }
                Err(e) => return Err(parse(e)),
            };
            let channels = buffer.spec().channels().count().max(1);
            let rate = buffer.spec().rate();
            if rate == 0 {
                continue;
            }
            if buffer.frames() == 0 {
                // Nothing came of this packet (the first one after a
                // seek, with some decoders): the next one says where the
                // sound is.
                continue;
            }
            if self.rate != rate {
                // Known only now, or not what the file said it was.
                self.rate = rate;
                self.lost = true;
            }
            if self.lost {
                self.lost = false;
                // The packet says where it belongs. Where it does not, the
                // sound goes on where it stopped.
                let begins = if self.trims {
                    packet.pts.checked_add(packet.trim_start)
                } else {
                    Some(Timestamp::from(packet.pts.get() - self.delay as i64))
                };
                let at = self
                    .time_base
                    .zip(begins)
                    .and_then(|(base, begins)| base.calc_time(begins))
                    .map(|time| (time.as_secs_f64() * rate as f64).round() as i64);
                if let Some(at) = at {
                    let at = at - *self.origin.get_or_insert(at.max(0));
                    let expected = (self.held_at + self.held.len() as u64) as i64;
                    if self.fresh {
                        if at < expected {
                            // What an encoder puts in front of a recording,
                            // or what is before the place a seek was to
                            // go to.
                            self.skip = (expected - at) as u64;
                        } else {
                            self.held_at = at as u64;
                        }
                    } else if at > expected {
                        // A gap: silence stands in for what is missing.
                        let gap = ((at - expected) as u64).min(rate as u64 * 30);
                        if self.held.is_empty() {
                            self.held_at += gap;
                        } else {
                            self.held.resize(self.held.len() + gap as usize, 0.0);
                        }
                    }
                } else {
                    self.origin.get_or_insert(0);
                }
                self.fresh = false;
            }
            self.scratch.resize(buffer.samples_interleaved(), 0.0);
            buffer.copy_to_slice_interleaved(&mut self.scratch);
            let frames = self.scratch.chunks_exact(channels);
            let drop = (self.skip as usize).min(frames.len());
            self.skip -= drop as u64;
            self.held.extend(
                frames
                    .skip(drop)
                    .map(|frame| frame.iter().sum::<f32>() / channels as f32),
            );
            return Ok(true);
        }
    }

    /// Give up what is held before sample `at`.
    fn release_before(&mut self, at: u64) {
        let drop = (at.saturating_sub(self.held_at) as usize).min(self.held.len());
        if drop > 0 {
            self.held.drain(..drop);
            self.held_at += drop as u64;
        }
    }

    /// The next piece of the recording at its own rate, from wherever it
    /// stands: where it belongs, in samples, and the sound, mono. `None`:
    /// the recording is over.
    pub fn next_block(&mut self) -> Result<Option<(u64, Vec<f32>)>, ExtractError> {
        while self.held.is_empty() {
            if !self.decode_more()? {
                return Ok(None);
            }
        }
        let at = self.held_at;
        self.held_at += self.held.len() as u64;
        Ok(Some((at, std::mem::take(&mut self.held))))
    }

    /// Move to `seconds` from the start, or a little before. `false`: this
    /// recording cannot be moved in.
    fn seek(&mut self, seconds: f64) -> bool {
        let seconds = seconds.max(0.0);
        let (Some(origin), true) = (self.origin, self.time_base.is_some() && self.rate > 0) else {
            return false;
        };
        let Some(time) = Time::try_from_secs_f64(seconds + origin as f64 / self.rate as f64) else {
            return false;
        };
        let to = SeekTo::Time {
            time,
            track_id: Some(self.track),
        };
        if self.format.seek(SeekMode::Accurate, to).is_err() {
            return false;
        }
        self.decoder.reset();
        self.held.clear();
        // The next packet says where it is; what it has before the place
        // that was asked for is thrown away.
        self.held_at = (seconds * self.rate as f64).round() as u64;
        self.skip = 0;
        self.lost = true;
        self.fresh = true;
        self.ended = false;
        true
    }

    /// The stretch from `start_ms` to `end_ms` of the recording, at
    /// [`RATE`]. Shorter than asked for where the recording ends first.
    pub fn clip(&mut self, start_ms: u64, end_ms: u64) -> Result<Vec<f32>, ExtractError> {
        if self.origin.is_none() {
            // Where the recording begins, and how many samples it has to
            // the second, is known once something is decoded.
            self.decode_more()?;
        }
        if self.rate == 0 {
            return Ok(Vec::new());
        }
        let rate = self.rate as u64;
        let start = start_ms as f64 / 1000.0;
        let end = (end_ms.max(start_ms)) as f64 / 1000.0;
        // The stretch that is decoded begins where a sample of the
        // recording and a sample of what is handed out fall together, so
        // that the samples handed out are the very ones that going
        // through the recording from its beginning gives.
        let common = gcd(rate, RATE as u64);
        let (step, step_out) = (rate / common, RATE as u64 / common);
        let steps = ((start - MARGIN).max(0.0) * rate as f64) as u64 / step;
        let (first, first_out) = (steps * step, steps * step_out);
        let last = ((end + MARGIN) * rate as f64).round() as u64;
        if first < self.held_at || first > self.position() + (WALK * rate as f64) as u64 {
            // Behind, or far ahead. The beginning is not gone to but begun
            // at: the first packets are not always what a seek comes to.
            let moved = start > RUN_UP && self.seek(start - RUN_UP);
            if moved {
                // To know where this got to.
                self.decode_more()?;
            }
            if !moved || self.held_at > first {
                // It cannot be moved in, or was moved too far: from the
                // beginning, then.
                *self = Sound::open(&self.path)?;
            }
        }
        while self.position() < last {
            // What is on the way to the stretch is of no use.
            self.release_before(first);
            if !self.decode_more()? {
                break;
            }
        }
        self.release_before(first);
        let take = (last.saturating_sub(self.held_at) as usize).min(self.held.len());
        let resampled = if self.held_at > first {
            // The recording has nothing there: silence.
            let mut padded = vec![0.0; (self.held_at - first) as usize];
            padded.extend_from_slice(&self.held[..take]);
            resample(&padded, rate as u32, RATE)
        } else {
            resample(&self.held[..take], rate as u32, RATE)
        };
        // The margins go; the stretch itself stays.
        let sample_at = |ms: u64| ms * RATE as u64 / 1000;
        let from = (sample_at(start_ms).saturating_sub(first_out) as usize).min(resampled.len());
        let length = (sample_at(end_ms.max(start_ms)) - sample_at(start_ms)) as usize;
        let to = (from + length).min(resampled.len());
        // The next stretch is likely to follow this one.
        self.release_before(((end - RUN_UP).max(0.0) * rate as f64) as u64);
        Ok(resampled[from..to].to_vec())
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// Changes the number of samples per second: a windowed-sinc filter for
/// every position an output sample can have between two input samples.
pub struct Resampler {
    /// `up` output samples for every `down` input samples.
    up: usize,
    down: usize,
    /// The filter reaches this many input samples to either side.
    reach: usize,
    /// `up` filters of `2 * reach` taps each.
    table: Vec<f32>,
    /// Input that output is still to be made of.
    input: Vec<f32>,
    /// Which input sample `input[0]` is.
    input_at: u64,
    /// How much input there has been.
    fed: u64,
    /// The output sample to make next.
    next: u64,
}

impl Resampler {
    pub fn new(from: u32, to: u32) -> Resampler {
        let (from, to) = (from.max(1), to.max(1));
        let divisor = gcd(from as u64, to as u64);
        let up = (to as u64 / divisor) as usize;
        let down = (from as u64 / divisor) as usize;
        let ratio = to as f64 / from as f64;
        // Below the lower of the two Nyquist frequencies.
        let cutoff = ratio.min(1.0) * 0.94;
        let reach = (12.0 / cutoff).ceil() as usize;
        let taps = 2 * reach;
        let mut table = vec![0f32; if up == down { 0 } else { up * taps }];
        let mut values = vec![0f64; taps];
        for (phase, row) in table.chunks_exact_mut(taps).enumerate() {
            let fraction = phase as f64 / up as f64;
            let mut sum = 0.0;
            for (j, value) in values.iter_mut().enumerate() {
                let t = fraction + reach as f64 - 1.0 - j as f64;
                let x = std::f64::consts::PI * t * cutoff;
                let sinc = if x.abs() < 1e-9 { 1.0 } else { x.sin() / x };
                let window = 0.5 + 0.5 * (std::f64::consts::PI * t / reach as f64).cos();
                *value = sinc * window;
                sum += *value;
            }
            for (slot, value) in row.iter_mut().zip(&values) {
                *slot = (value / sum) as f32;
            }
        }
        Resampler {
            up,
            down,
            reach,
            table,
            input: Vec::new(),
            input_at: 0,
            fed: 0,
            next: 0,
        }
    }

    /// Take more input; what can be made of it is added to `out`.
    pub fn feed(&mut self, samples: &[f32], out: &mut Vec<f32>) {
        if self.up == self.down {
            out.extend_from_slice(samples);
            return;
        }
        self.input.extend_from_slice(samples);
        self.fed += samples.len() as u64;
        self.produce(out, false);
    }

    /// There is no more input: add what is left to `out`.
    pub fn finish(&mut self, out: &mut Vec<f32>) {
        if self.up != self.down {
            self.produce(out, true);
        }
    }

    fn produce(&mut self, out: &mut Vec<f32>, last: bool) {
        let taps = 2 * self.reach;
        let total = self.fed * self.up as u64 / self.down as u64;
        loop {
            let position = self.next * self.down as u64;
            let centre = position / self.up as u64;
            let phase = (position % self.up as u64) as usize;
            if last {
                if self.next >= total {
                    break;
                }
            } else if centre + self.reach as u64 >= self.fed {
                // The filter would reach past what there is.
                break;
            }
            let row = &self.table[phase * taps..(phase + 1) * taps];
            // The first sample the filter touches.
            let first = centre as i64 - self.reach as i64 + 1 - self.input_at as i64;
            let mut sum = 0f32;
            if first >= 0 && first as usize + taps <= self.input.len() {
                let window = &self.input[first as usize..first as usize + taps];
                for (x, c) in window.iter().zip(row) {
                    sum += x * c;
                }
            } else {
                // At either end of the sound: silence beyond it.
                for (j, c) in row.iter().enumerate() {
                    let k = first + j as i64;
                    if k >= 0 && (k as usize) < self.input.len() {
                        sum += self.input[k as usize] * c;
                    }
                }
            }
            out.push(sum);
            self.next += 1;
        }
        // Input that no later output reaches back to.
        let centre = self.next * self.down as u64 / self.up as u64;
        let keep_from = (centre + 1).saturating_sub(self.reach as u64);
        let drop = (keep_from.saturating_sub(self.input_at) as usize).min(self.input.len());
        if drop > 0 {
            self.input.drain(..drop);
            self.input_at += drop as u64;
        }
    }
}

/// All of `input` at once.
pub fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return input.to_vec();
    }
    let mut resampler = Resampler::new(from, to);
    let mut out = Vec::with_capacity(input.len() * to as usize / from.max(1) as usize + 16);
    resampler.feed(input, &mut out);
    resampler.finish(&mut out);
    out
}

/// A recording as it is listened to from one end to the other, in pieces
/// at [`RATE`].
pub struct Listening {
    sound: Sound,
    resampler: Option<Resampler>,
    /// How much of the recording went into the resampler, in samples at
    /// the recording's own rate.
    fed: u64,
}

impl Listening {
    pub fn of(path: &Path) -> Result<Listening, ExtractError> {
        Ok(Listening {
            sound: Sound::open(path)?,
            resampler: None,
            fed: 0,
        })
    }

    /// The next piece is added to `out`. `false`: that was all of it.
    pub fn next(&mut self, out: &mut Vec<f32>) -> Result<bool, ExtractError> {
        match self.sound.next_block()? {
            Some((at, block)) => {
                let rate = self.sound.rate();
                let resampler = self
                    .resampler
                    .get_or_insert_with(|| Resampler::new(rate, RATE));
                if at > self.fed {
                    // A gap in the recording is as long here as it is
                    // there: times must mean the same to everybody.
                    let silence = vec![0.0; (at - self.fed) as usize];
                    resampler.feed(&silence, out);
                    self.fed = at;
                }
                resampler.feed(&block, out);
                self.fed += block.len() as u64;
                Ok(true)
            }
            None => {
                if let Some(mut resampler) = self.resampler.take() {
                    resampler.finish(out);
                }
                Ok(false)
            }
        }
    }
}

thread_local! {
    /// The recording that a stretch was last taken from: the next stretch
    /// is likely to be of the same one, a little further on.
    static OPEN: std::cell::RefCell<Option<Sound>> = const { std::cell::RefCell::new(None) };
}

/// The stretch from `start_ms` to `end_ms` of the recording at `path`, at
/// [`RATE`]. The recording stays open for the next stretch unless this is
/// the `last` one.
pub fn clip(path: &Path, start_ms: u64, end_ms: u64, last: bool) -> Result<Vec<f32>, ExtractError> {
    OPEN.with(|open| {
        let mut open = open.borrow_mut();
        let mut sound = match open.take() {
            Some(sound) if sound.path() == path => sound,
            _ => Sound::open(path)?,
        };
        let samples = sound.clip(start_ms, end_ms)?;
        if !last {
            *open = Some(sound);
        }
        Ok(samples)
    })
}

/// Close the recording that was kept open, if one was.
pub fn forget() {
    OPEN.with(|open| *open.borrow_mut() = None);
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A WAV file: mono, 16 bits.
    pub(crate) fn write_wav(path: &Path, rate: u32, samples: &[f32]) {
        let data_len = samples.len() as u32 * 2;
        let mut bytes = Vec::with_capacity(44 + data_len as usize);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&rate.to_le_bytes());
        bytes.extend_from_slice(&(rate * 2).to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len.to_le_bytes());
        for sample in samples {
            let value = (sample.clamp(-1.0, 1.0) * 32767.0) as i16;
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(path, bytes).unwrap();
    }

    /// A tone of `hz` for `seconds`.
    pub(crate) fn tone(rate: u32, hz: f32, seconds: f32) -> Vec<f32> {
        (0..(rate as f32 * seconds) as usize)
            .map(|i| 0.5 * (std::f32::consts::TAU * hz * i as f32 / rate as f32).sin())
            .collect()
    }

    fn loudness(samples: &[f32]) -> f32 {
        (samples.iter().map(|s| s * s).sum::<f32>() / samples.len().max(1) as f32).sqrt()
    }

    #[test]
    fn a_tone_keeps_its_pitch_and_strength_at_another_rate() {
        for rate in [8_000, 11_025, 22_050, 44_100, 48_000] {
            let input = tone(rate, 440.0, 1.0);
            let output = resample(&input, rate, RATE);
            assert_eq!(output.len(), RATE as usize, "from {rate}");
            // Away from the ends, where the filter has silence on one side.
            let middle = &output[2_000..14_000];
            assert!((loudness(middle) - 0.3536).abs() < 0.01, "from {rate}");
            // 440 crossings from below in a second.
            let crossings = middle
                .windows(2)
                .filter(|pair| pair[0] < 0.0 && pair[1] >= 0.0)
                .count();
            assert!((329..=331).contains(&crossings), "from {rate}: {crossings}");
        }
    }

    #[test]
    fn what_cannot_be_heard_at_the_new_rate_is_taken_out() {
        // 15 kHz is above half of 16 kHz: left in, it would come out as
        // a tone of 1 kHz that nobody played.
        let output = resample(&tone(44_100, 15_000.0, 1.0), 44_100, RATE);
        assert!(loudness(&output[2_000..14_000]) < 0.01);
    }

    #[test]
    fn in_pieces_it_is_the_same_as_at_once() {
        let input = tone(44_100, 300.0, 2.0);
        let whole = resample(&input, 44_100, RATE);
        let mut resampler = Resampler::new(44_100, RATE);
        let mut pieces = Vec::new();
        for piece in input.chunks(1_000) {
            resampler.feed(piece, &mut pieces);
        }
        resampler.finish(&mut pieces);
        assert_eq!(pieces.len(), whole.len());
        for (a, b) in pieces.iter().zip(&whole) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn a_stretch_from_the_middle_is_that_stretch() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("tones.wav");
        // Ten seconds, each with a tone of its own: 200 Hz, 300 Hz, …
        let mut samples = Vec::new();
        for second in 0..10 {
            samples.extend(tone(22_050, 200.0 + 100.0 * second as f32, 1.0));
        }
        write_wav(&path, 22_050, &samples);
        let pitch = |samples: &[f32]| {
            samples
                .windows(2)
                .filter(|pair| pair[0] < 0.0 && pair[1] >= 0.0)
                .count() as f32
                / (samples.len() as f32 / RATE as f32)
        };
        let mut sound = Sound::open(&path).unwrap();
        // Forwards, backwards, far ahead, and past the end.
        for (start, end) in [(2_000, 3_000), (3_000, 4_000), (0, 1_000), (8_000, 9_000)] {
            let stretch = sound.clip(start, end).unwrap();
            assert_eq!(stretch.len(), RATE as usize, "{start}");
            let expected = 200.0 + 100.0 * (start / 1_000) as f32;
            assert!(
                (pitch(&stretch) - expected).abs() < 3.0,
                "{start}: {} for {expected}",
                pitch(&stretch)
            );
        }
        assert_eq!(sound.clip(9_500, 12_000).unwrap().len(), RATE as usize / 2);
        assert!(sound.clip(20_000, 21_000).unwrap().is_empty());

        // One end to the other.
        let mut listening = Listening::of(&path).unwrap();
        let mut all = Vec::new();
        while listening.next(&mut all).unwrap() {}
        assert_eq!(all.len(), 10 * RATE as usize);
        assert!((pitch(&all[4 * RATE as usize..5 * RATE as usize]) - 600.0).abs() < 3.0);
    }

    /// How alike two stretches are (1 is the same), with the second one
    /// moved by the number of samples at which they are most alike.
    fn likeness(stretch: &[f32], all: &[f32], at: usize) -> (f32, i64) {
        let energy = |samples: &[f32]| samples.iter().map(|s| s * s).sum::<f32>().sqrt();
        let n = stretch.len().min(8_000);
        let mut best = (f32::MIN, 0);
        for lag in -400i64..=400 {
            let from = at as i64 + lag;
            if from < 0 || from as usize + n > all.len() {
                continue;
            }
            let other = &all[from as usize..from as usize + n];
            let dot: f32 = stretch[..n].iter().zip(other).map(|(a, b)| a * b).sum();
            let alike = dot / (energy(&stretch[..n]) * energy(other)).max(1e-9);
            if alike > best.0 {
                best = (alike, lag);
            }
        }
        best
    }

    /// Recordings of every kind that is listened to (see the README next
    /// to them), and more of them, and longer ones, where
    /// `ANYTHING_TEST_RECORDINGS` names a folder of some.
    fn recordings() -> Vec<std::path::PathBuf> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/speech");
        let mut files: Vec<_> = ["wav", "flac", "mp3", "m4a", "ogg", "opus"]
            .iter()
            .map(|kind| dir.join(format!("radio.{kind}")))
            .collect();
        if let Some(more) = std::env::var_os("ANYTHING_TEST_RECORDINGS") {
            let mut more: Vec<_> = std::fs::read_dir(more)
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .filter(|path| path.is_file())
                .collect();
            more.sort();
            files.extend(more);
        }
        files
    }

    #[test]
    fn a_stretch_is_the_same_however_it_is_come_to() {
        for path in recordings() {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            // From one end to the other, as it is gone through for where
            // somebody speaks …
            let mut listening = Listening::of(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut all = Vec::new();
            while listening.next(&mut all).unwrap() {}
            let length = all.len() as u64 * 1000 / RATE as u64;
            assert!(length >= 11_800, "{name}: {length} ms");
            // … and stretches of it, as they are listened to: one after
            // the other, back, far ahead, and from the very beginning.
            let mut sound = Sound::open(&path).unwrap();
            let stretches = [
                (2_000, 4_500),
                (4_500, 6_000),
                (length * 3 / 4, length * 3 / 4 + 2_000),
                (length / 3, length / 3 + 1_500),
                (0, 1_500),
                (length - 2_500, length - 500),
            ];
            for (start, end) in stretches {
                let stretch = sound.clip(start, end).unwrap();
                assert_eq!(
                    stretch.len() as u64,
                    (end - start) * RATE as u64 / 1000,
                    "{name} at {start}"
                );
                let at = (start * RATE as u64 / 1000) as usize;
                let (alike, lag) = likeness(&stretch, &all, at);
                assert!(
                    alike > 0.999 && lag == 0,
                    "{name} at {start}: alike {alike}, {lag} samples off"
                );
            }
        }
    }

    #[test]
    fn what_is_no_recording_is_said_to_be_none() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("notes.mp3");
        std::fs::write(&path, b"this is not sound at all, whatever it is called").unwrap();
        assert!(matches!(Sound::open(&path), Err(ExtractError::Parse(_))));
        assert!(matches!(
            Sound::open(&tmp.path().join("missing.wav")),
            Err(ExtractError::Io(_))
        ));
    }
}
