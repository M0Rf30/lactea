//! Fixed-step audio feed for reproducible runs (`--audio-wav F --deterministic`).
//!
//! Frame `n` is rendered at time `n / fps` and receives exactly the PCM sample frames
//! `lactea_abi::pcm_range(n, sample_rate, fps)` — the rule the oracle and the headless
//! renderer use — so a run is a pure function of (wav, fps, preset, seed).

use std::path::Path;

use super::decode::decode_file;

pub struct WavFeed {
    /// Interleaved stereo.
    pcm: Vec<f32>,
    sample_rate: u32,
    fps: u32,
    /// The last frame [`Self::feed_frame`] delivered: a frame that is polled again (the swapchain skipped it)
    /// must not push its PCM a second time.
    fed: Option<u64>,
}

impl WavFeed {
    pub fn load(path: &Path, fps: u32) -> Result<Self, String> {
        let (pcm, sample_rate) = decode_file(path)?;
        Ok(Self::from_pcm(pcm, sample_rate, fps))
    }

    pub fn from_pcm(pcm: Vec<f32>, sample_rate: u32, fps: u32) -> Self {
        Self {
            pcm,
            sample_rate,
            fps: fps.max(1),
            fed: None,
        }
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn fps(&self) -> u32 {
        self.fps
    }

    pub fn sample_frames(&self) -> u64 {
        (self.pcm.len() / 2) as u64
    }

    /// Number of video frames the whole file covers at `fps`.
    pub fn video_frames(&self) -> u64 {
        self.sample_frames() * self.fps as u64 / self.sample_rate as u64
    }

    /// Append the PCM frame `n` renders with: exactly `pcm_range(n)` sample frames, silence past the end of
    /// the file (the headless renderer's padding, so the analyzer keeps running). Appends nothing when `n`
    /// was already delivered, so each frame's PCM reaches the engine once however often the frame is retried.
    pub fn feed_frame(&mut self, n: u64, out: &mut Vec<f32>) {
        if self.fed == Some(n) {
            return;
        }
        self.fed = Some(n);
        let (a, b) = lactea_abi::pcm_range(n, self.sample_rate as u64, self.fps as u64);
        let real = self.frame_pcm(n);
        out.extend_from_slice(real);
        let missing = (b - a) as usize - real.len() / 2;
        out.resize(out.len() + missing * 2, 0.0);
    }

    /// The file's PCM (interleaved stereo) for frame `n`; empty after the end, short at the end.
    fn frame_pcm(&self, n: u64) -> &[f32] {
        let (a, b) = lactea_abi::pcm_range(n, self.sample_rate as u64, self.fps as u64);
        let total = self.sample_frames();
        let (a, b) = (a.min(total), b.min(total));
        &self.pcm[(a * 2) as usize..(b * 2) as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slices_follow_pcm_range_and_tile_the_stream() {
        // 44100 Hz @ 60 fps: 735 sample frames per video frame.
        let pcm: Vec<f32> = (0..2 * 44_100).map(|i| i as f32).collect();
        let feed = WavFeed::from_pcm(pcm.clone(), 44_100, 60);
        assert_eq!(feed.frame_pcm(0).len(), 2 * 735);
        assert_eq!(feed.frame_pcm(1)[0], (2 * 735) as f32);
        let mut all = Vec::new();
        for n in 0..feed.video_frames() {
            all.extend_from_slice(feed.frame_pcm(n));
        }
        assert_eq!(all, pcm);
        assert!(feed.frame_pcm(feed.video_frames() + 10).is_empty());
    }

    #[test]
    fn past_the_end_is_silence_of_the_pcm_range_length() {
        // 1 s @ 44100 Hz, 24 fps: frames alternate 1837 / 1838 sample frames.
        let pcm = vec![0.5f32; 2 * 44_100];
        let mut feed = WavFeed::from_pcm(pcm, 44_100, 24);
        for n in [24u64, 25, 100] {
            let (a, b) = lactea_abi::pcm_range(n, 44_100, 24);
            let mut out = Vec::new();
            feed.feed_frame(n, &mut out);
            assert_eq!(out.len(), 2 * (b - a) as usize, "frame {n}");
            assert!(out.iter().all(|&v| v == 0.0), "frame {n}");
        }
        // the frame straddling the end: real samples first, then the padding
        let n = 23;
        let (a, b) = lactea_abi::pcm_range(n, 44_100, 24);
        let mut out = Vec::new();
        feed.feed_frame(n, &mut out);
        assert_eq!(out.len(), 2 * (b - a) as usize);
        assert!(out[..2 * (44_100 - a) as usize].iter().all(|&v| v == 0.5));
        assert!(out[2 * (44_100 - a) as usize..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn a_retried_frame_is_pushed_once() {
        let pcm: Vec<f32> = (0..2 * 44_100).map(|i| i as f32).collect();
        let mut feed = WavFeed::from_pcm(pcm, 44_100, 60);
        let mut out = Vec::new();
        feed.feed_frame(0, &mut out);
        assert_eq!(out.len(), 2 * 735);
        // the frame was skipped (no swapchain image) and polled again
        out.clear();
        feed.feed_frame(0, &mut out);
        assert!(out.is_empty());
        feed.feed_frame(1, &mut out);
        assert_eq!(out[0], (2 * 735) as f32);
    }

    #[test]
    fn non_integer_ratio_is_gapless() {
        // 44100 / 24 = 1837.5 -> alternating 1837 / 1838 sample frames, never a gap.
        let pcm: Vec<f32> = (0..2 * 44_100).map(|i| i as f32).collect();
        let feed = WavFeed::from_pcm(pcm.clone(), 44_100, 24);
        let mut all = Vec::new();
        for n in 0..24 {
            all.extend_from_slice(feed.frame_pcm(n));
        }
        assert_eq!(all, pcm);
    }

    #[test]
    fn loads_repo_fixture() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/audio/synth128.wav");
        if !p.exists() {
            return;
        }
        let feed = WavFeed::load(&p, 60).unwrap();
        assert_eq!(feed.sample_rate(), 44_100);
        assert_eq!(feed.video_frames(), 20 * 60);
    }
}
