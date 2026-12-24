//! cpal capture: an input device, or on Windows/macOS an output device recorded as loopback
//! ("what is playing"). Fallback for hosts without PipeWire and the only path on other
//! operating systems.

use std::sync::Arc;
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, StreamTrait};
use cpal::{SampleFormat, SizedSample, StreamConfig};

use super::devices::{
    CaptureKind, OS_HAS_LOOPBACK, default_capture_device, default_capture_plan, find_capture, label,
};
use super::{
    AudioSource, CHANNELS, LIVE_RATE, RING_FRAMES, SourceShared, drain_ring, push_frames, to_stereo,
};
use crate::cli::AudioBackend;

/// Seconds to wait before the n-th consecutive reopen attempt after the stream failed (the first is immediate).
const RETRY_DELAYS_SECS: [u64; 6] = [0, 2, 4, 8, 16, 30];
/// A stream that ran this long without a fatal error starts the backoff over when it fails.
const SUSTAINED: Duration = Duration::from_secs(10);

/// When to reopen a capture whose stream failed: immediately, then after 2, 4, 8, 16 and (from then on) 30 seconds.
/// Reopening that fails, or a stream that fails soon after it opened, moves one step along; a stream that ran for
/// [`SUSTAINED`] before failing starts over at the immediate retry.
#[derive(Default)]
struct Backoff {
    failures: usize,
    opened_at: Option<Instant>,
}

impl Backoff {
    /// The stream (re)opened at `now`.
    fn opened(&mut self, now: Instant) {
        self.opened_at = Some(now);
    }

    /// The stream failed, or reopening it failed, at `now`; returns when to try again.
    fn failed(&mut self, now: Instant) -> Instant {
        if self
            .opened_at
            .take()
            .is_some_and(|t| now.saturating_duration_since(t) >= SUSTAINED)
        {
            self.failures = 0;
        }
        let step = self.failures.min(RETRY_DELAYS_SECS.len() - 1);
        self.failures += 1;
        now + Duration::from_secs(RETRY_DELAYS_SECS[step])
    }
}

pub struct CpalCapture {
    consumer: rtrb::Consumer<f32>,
    shared: Arc<SourceShared>,
    rate: u32,
    desc: String,
    kind: CaptureKind,
    /// The device asked for by name; `None` follows the default device of `kind`.
    wanted: Option<String>,
    backoff: Backoff,
    /// Set while the stream is down (a fatal error): when to try reopening it.
    retry_at: Option<Instant>,
    // Dropping the stream stops capture. cpal streams are !Send on some hosts, so the source
    // stays on the render thread.
    _stream: cpal::Stream,
}

/// Pick the config. Input: prefer `LIVE_RATE`, then stereo, then f32; fall back to the device
/// default. Loopback: always the output's own mix format. CoreAudio applies the requested rate
/// to the physical device, so asking a loopback for `LIVE_RATE` would reconfigure the user's
/// speakers, and the visualizer follows `sample_rate()` anyway.
fn choose_config(
    dev: &cpal::Device,
    kind: CaptureKind,
) -> Result<(StreamConfig, SampleFormat), String> {
    if kind == CaptureKind::Loopback {
        let cfg = dev
            .default_output_config()
            .map_err(|e| format!("no default output config: {e}"))?;
        return Ok((cfg.into(), cfg.sample_format()));
    }
    let default = dev
        .default_input_config()
        .map_err(|e| format!("no default input config: {e}"))?;
    let mut best: Option<(u32, cpal::SupportedStreamConfig)> = None;
    if let Ok(ranges) = dev.supported_input_configs() {
        for r in ranges {
            let Some(cfg) = r.try_with_sample_rate(LIVE_RATE) else {
                continue;
            };
            let score = (cfg.channels() == 2) as u32 * 2
                + (cfg.sample_format() == SampleFormat::F32) as u32;
            if best.as_ref().is_none_or(|(s, _)| score > *s) {
                best = Some((score, cfg));
            }
        }
    }
    let chosen = best.map(|(_, c)| c).unwrap_or(default);
    Ok((chosen.into(), chosen.sample_format()))
}

fn build<T>(
    dev: &cpal::Device,
    config: StreamConfig,
    mut producer: rtrb::Producer<f32>,
    shared: Arc<SourceShared>,
) -> Result<cpal::Stream, cpal::Error>
where
    T: SizedSample + 'static,
    f32: cpal::FromSample<T>,
{
    let channels = config.channels as usize;
    let mut scratch: Vec<f32> = Vec::with_capacity(16 * 1024);
    let mut frame = Vec::<f32>::new();
    let err_shared = shared.clone();
    dev.build_input_stream(
        config,
        move |data: &[T], _: &cpal::InputCallbackInfo| {
            scratch.clear();
            scratch.extend(data.iter().map(|s| s.to_sample::<f32>()));
            frame.clear();
            to_stereo(&scratch, channels, &mut frame);
            push_frames(&mut producer, &frame, &shared);
        },
        move |err: cpal::Error| match err.kind() {
            cpal::ErrorKind::Xrun
            | cpal::ErrorKind::RealtimeDenied
            | cpal::ErrorKind::DeviceChanged => {
                log::warn!("audio capture: {err}");
            }
            _ => {
                log::error!("audio capture error: {err}");
                err_shared.set_failure(Some(err.to_string()));
            }
        },
        None,
    )
}

impl CpalCapture {
    /// Open `wanted` (`--capture-device`: an input, or on Windows/macOS an output captured as
    /// loopback), else the default device `backend` selects, trying its fallback when the first
    /// choice cannot be opened.
    pub fn open(wanted: Option<&str>, backend: AudioBackend) -> Result<Self, String> {
        let mut capture = Self::open_first(wanted, backend)?;
        capture.wanted = wanted.map(str::to_owned);
        capture.backoff.opened(Instant::now());
        Ok(capture)
    }

    fn open_first(wanted: Option<&str>, backend: AudioBackend) -> Result<Self, String> {
        let host = cpal::default_host();
        if let Some(w) = wanted {
            let (dev, kind) = find_capture(&host, w)?;
            return Self::open_device(&dev, kind);
        }
        let plan = default_capture_plan(OS_HAS_LOOPBACK, backend);
        let first = default_capture_device(&host, plan.first)
            .and_then(|dev| Self::open_device(&dev, plan.first));
        match (first, plan.fallback) {
            (Err(e), Some(kind)) => {
                log::warn!(
                    "audio: {} capture of the default device failed ({e}); using the default {kind} device",
                    plan.first
                );
                default_capture_device(&host, kind).and_then(|dev| Self::open_device(&dev, kind))
            }
            (result, _) => result,
        }
    }

    /// Open the device again as the same kind of source. The first open may choose between the kinds; doing so again
    /// would turn a loopback whose device went away into a recording of the microphone.
    fn open_again(wanted: Option<&str>, kind: CaptureKind) -> Result<Self, String> {
        let host = cpal::default_host();
        let dev = match wanted {
            None => default_capture_device(&host, kind)?,
            Some(w) => match find_capture(&host, w)? {
                (dev, found) if found == kind => dev,
                (_, found) => return Err(format!("'{w}' is now an {found} device, not {kind}")),
            },
        };
        Self::open_device(&dev, kind)
    }

    fn open_device(dev: &cpal::Device, kind: CaptureKind) -> Result<Self, String> {
        let desc = label(dev);
        let (config, format) = choose_config(dev, kind)?;
        let (producer, consumer) = rtrb::RingBuffer::<f32>::new(RING_FRAMES * CHANNELS);
        let shared = Arc::new(SourceShared::default());
        let stream = match format {
            SampleFormat::F32 => build::<f32>(dev, config, producer, shared.clone()),
            SampleFormat::I16 => build::<i16>(dev, config, producer, shared.clone()),
            SampleFormat::U16 => build::<u16>(dev, config, producer, shared.clone()),
            SampleFormat::I32 => build::<i32>(dev, config, producer, shared.clone()),
            SampleFormat::U32 => build::<u32>(dev, config, producer, shared.clone()),
            SampleFormat::I8 => build::<i8>(dev, config, producer, shared.clone()),
            SampleFormat::U8 => build::<u8>(dev, config, producer, shared.clone()),
            SampleFormat::F64 => build::<f64>(dev, config, producer, shared.clone()),
            other => return Err(format!("unsupported capture sample format {other}")),
        }
        .map_err(|e| format!("cannot open {kind} capture stream on {desc}: {e}"))?;
        stream
            .play()
            .map_err(|e| format!("cannot start {kind} capture on {desc}: {e}"))?;
        log::info!(
            "audio: capturing {desc} ({kind}; {} ch, {} Hz, {format})",
            config.channels,
            config.sample_rate
        );
        Ok(Self {
            consumer,
            shared,
            rate: config.sample_rate,
            desc: format!("cpal {kind} '{desc}'"),
            kind,
            wanted: None,
            backoff: Backoff::default(),
            retry_at: None,
            _stream: stream,
        })
    }

    /// The stream died with a fatal error (device unplugged, backend gone): reopen it on the schedule of
    /// [`Backoff`], keeping the failure visible (the title, the monitor) until a new stream is up. The new stream
    /// has its own ring and counters. Runs on the render thread; a failed attempt costs the time the device takes to
    /// refuse.
    fn reopen(&mut self, now: Instant) {
        let retry_at = match self.retry_at {
            Some(t) => t,
            None => {
                let t = self.backoff.failed(now);
                log::warn!(
                    "audio: capture failed ({}); reopening in {} s",
                    self.shared.failure().unwrap_or_default(),
                    t.saturating_duration_since(now).as_secs()
                );
                self.retry_at = Some(t);
                t
            }
        };
        if now < retry_at {
            return;
        }
        match Self::open_again(self.wanted.as_deref(), self.kind) {
            Ok(new) => {
                log::info!("audio: capture reopened");
                self.backoff.opened(now);
                self.consumer = new.consumer;
                self.shared = new.shared;
                self.rate = new.rate;
                self.desc = new.desc;
                self._stream = new._stream;
                self.retry_at = None;
            }
            Err(e) => {
                let t = self.backoff.failed(now);
                log::warn!(
                    "audio: reopening the capture failed ({e}); next try in {} s",
                    t.saturating_duration_since(now).as_secs()
                );
                self.retry_at = Some(t);
            }
        }
    }

    pub fn kind(&self) -> CaptureKind {
        self.kind
    }
}

impl AudioSource for CpalCapture {
    fn describe(&self) -> String {
        self.desc.clone()
    }
    fn sample_rate(&self) -> u32 {
        self.rate
    }
    fn poll(&mut self, now: Instant, out: &mut Vec<f32>) {
        drain_ring(&mut self.consumer, out);
        if self.retry_at.is_some() || self.shared.failure().is_some() {
            self.reopen(now);
        }
    }
    fn shared(&self) -> &SourceShared {
        &self.shared
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retries_back_off_and_a_sustained_stream_starts_over() {
        let t0 = Instant::now();
        let mut b = Backoff::default();
        b.opened(t0);
        // the stream fails at once, every reopen fails: 0, 2, 4, 8, 16, 30, 30 s
        let mut now = t0;
        let mut waits = Vec::new();
        for _ in 0..7 {
            let at = b.failed(now);
            waits.push(at.duration_since(now).as_secs());
            now = at;
        }
        assert_eq!(waits, [0, 2, 4, 8, 16, 30, 30]);
        // reopened, but it fails again before the stream proved itself: the backoff goes on
        b.opened(now);
        now += SUSTAINED - Duration::from_secs(1);
        assert_eq!(b.failed(now).duration_since(now).as_secs(), 30);
        // reopened and healthy for a while: the next failure retries at once and the schedule restarts
        b.opened(now);
        now += SUSTAINED;
        assert_eq!(b.failed(now).duration_since(now).as_secs(), 0);
        assert_eq!(b.failed(now).duration_since(now).as_secs(), 2);
    }
}
