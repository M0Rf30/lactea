//! Preset list, navigation (next/previous/random), lock and auto-advance timing.

use std::collections::HashSet;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct PresetEntry {
    pub path: PathBuf,
    /// Display name: path relative to its scan root, without `.milk` (a `.milk2` keeps its extension).
    pub name: String,
}

/// Recursively collect `*.milk` and `*.prjm` (any case) below `dir`, and with `milk2` also `*.milk2` (double presets, which only
/// `--compat auto` / `milkdrop3` play), sorted by path (`lactea_host::scan_preset_files`).
pub fn scan_dir(dir: &Path, milk2: bool) -> Vec<PresetEntry> {
    let files = lactea_host::scan_preset_files(dir, true, milk2);
    files
        .into_iter()
        .map(|path| {
            let rel = path.strip_prefix(dir).unwrap_or(&path);
            PresetEntry {
                name: if is_milk2(&path) {
                    rel.to_string_lossy().into_owned()
                } else {
                    rel.with_extension("").to_string_lossy().into_owned()
                },
                path,
            }
        })
        .collect()
}

/// Append `found` to `out`, skipping files already present (same path, or the same file reached
/// through another spelling/symlink). Linear: canonical paths are only computed for the few
/// entries whose file name already occurs in `out`.
pub fn append_unique(out: &mut Vec<PresetEntry>, found: Vec<PresetEntry>) {
    let mut seen: HashSet<PathBuf> = out.iter().map(|e| e.path.clone()).collect();
    let names: HashSet<OsString> = out
        .iter()
        .filter_map(|e| e.path.file_name().map(|n| n.to_owned()))
        .collect();
    let mut canon: Option<HashSet<PathBuf>> = None;
    for e in found {
        if seen.contains(&e.path) {
            continue;
        }
        if e.path.file_name().is_some_and(|n| names.contains(n)) {
            let existing = canon.get_or_insert_with(|| {
                out.iter()
                    .filter_map(|x| x.path.canonicalize().ok())
                    .collect()
            });
            if e.path
                .canonicalize()
                .ok()
                .is_some_and(|c| existing.contains(&c))
            {
                continue;
            }
        }
        seen.insert(e.path.clone());
        out.push(e);
    }
}

/// Display name of a preset file: its file name without `.milk`; a `.milk2` keeps its extension (the engine takes
/// it as a hint that the file is a double preset).
pub fn entry_for_file(path: &Path) -> PresetEntry {
    let milk2 = is_milk2(path);
    PresetEntry {
        name: if milk2 {
            path.file_name()
        } else {
            path.file_stem()
        }
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string()),
        path: path.to_path_buf(),
    }
}

fn is_milk2(path: &Path) -> bool {
    path.extension()
        .and_then(|x| x.to_str())
        .is_some_and(|x| x.eq_ignore_ascii_case("milk2"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nav {
    Next,
    Prev,
    Random,
    /// Timer expiry: like `Next` (or random when shuffling), ignored while locked.
    Auto,
}

/// Seed of the browser's random stream (shuffle, R, MD3 display-time draws): `--seed` when given,
/// 1 in `--deterministic` runs, else the clock, so "random" differs on every launch. It is a `u32`
/// so that `--seed N` reproduces a logged value. `clock` is any value that changes per launch
/// (nanoseconds since the epoch).
pub fn browser_seed(seed: Option<u32>, deterministic: bool, clock: u128) -> u32 {
    match seed {
        Some(s) => s,
        None if deterministic => 1,
        None => (clock ^ (clock >> 32) ^ (clock >> 64)) as u32,
    }
}

/// The clock the preset timer runs on in `--deterministic` runs: `start` plus `frame / fps`, so rotation
/// depends on the frame count alone, never on how long frames took. Exact integer arithmetic: frame
/// `k * fps` lands on `k` whole seconds.
pub fn frame_clock(start: Instant, frame: u64, fps: u32) -> Instant {
    let fps = u64::from(fps.max(1));
    let nanos = (frame % fps) * 1_000_000_000 / fps;
    start + Duration::new(frame / fps, nanos as u32)
}

/// Navigation and display timing on the engine's own `Playlist` (history, shuffle) and `PresetControl`
/// (display time, lock, MD3 `TimeBetweenPresetsRand` draw), so the scope-less app and the C API follow one rule.
/// The playlist holds the entry indices as its items; its positions are indices into `entries`.
#[cfg(feature = "engine")]
pub struct PresetBrowser {
    entries: Vec<PresetEntry>,
    playlist: lactea::Playlist,
    control: lactea::PresetControl,
    /// Zero point of the control's clock.
    epoch: Instant,
    current: Option<usize>,
    /// `--duration 0`: the control would still sample a display time, so never ask for the next preset.
    never: bool,
    stalled: bool,
}

#[cfg(feature = "engine")]
impl PresetBrowser {
    /// `epoch` is the zero point of the display-time clock: every `Instant` passed to the other methods is
    /// measured from it, so a caller driving them from a synthetic clock ([`frame_clock`]) passes its origin.
    pub fn new(
        entries: Vec<PresetEntry>,
        shuffle: bool,
        duration: Duration,
        seed: u64,
        epoch: Instant,
    ) -> Self {
        let mut playlist = lactea::Playlist::new(seed);
        for i in 0..entries.len() {
            playlist.add_preset(&i.to_string(), true);
        }
        playlist.set_shuffle(shuffle);
        let mut control = lactea::PresetControl::new(seed);
        control.set_preset_duration(duration.as_secs_f64());
        // exact display time: no gaussian around it
        control.set_easter_egg(0.0);
        Self {
            entries,
            playlist,
            control,
            epoch,
            current: None,
            never: duration.is_zero(),
            stalled: false,
        }
    }

    fn secs(&self, now: Instant) -> f64 {
        now.saturating_duration_since(self.epoch).as_secs_f64()
    }

    /// Use MD3's display time for the presets started from now on: `blend + duration + (r % 1000) * rand *
    /// 0.001` with `r` from the seeded stream, one draw per `commit` (MD3 3.37, docs/md3.md §Auto hard cuts).
    /// `blend` is `BlendTimeAuto` (the soft cut length), `rand` is `TimeBetweenPresetsRand` (negative = 0).
    /// A zero `duration` still never rotates.
    pub fn set_md3_time(&mut self, blend: Duration, rand: f64) {
        self.control.set_soft_cut_duration(blend.as_secs_f64());
        self.control.set_md3_time_rand(Some(rand));
    }

    /// Back to `duration` alone for the presets started from now on (a non-MD3 preset under `--compat auto`).
    pub fn clear_md3_time(&mut self) {
        self.control.set_md3_time_rand(None);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn entry(&self, idx: usize) -> &PresetEntry {
        &self.entries[idx]
    }

    pub fn current(&self) -> Option<usize> {
        self.current
    }

    pub fn current_entry(&self) -> Option<&PresetEntry> {
        self.current.map(|i| &self.entries[i])
    }

    pub fn locked(&self) -> bool {
        self.control.preset_locked()
    }

    pub fn toggle_lock(&mut self, now: Instant) -> bool {
        let locked = !self.control.preset_locked();
        self.control.set_preset_locked(locked);
        // A lock toggle restarts the timer so unlocking never flips the preset immediately.
        self.control.start_preset(self.secs(now));
        locked
    }

    /// The display time of the current preset is up. Once per preset: the control raises the request a
    /// single time, `commit` of the next preset re-arms it.
    pub fn auto_due(&mut self, now: Instant) -> bool {
        if self.stalled || self.never || self.entries.len() <= 1 || self.control.preset_locked() {
            return false;
        }
        let t = self.secs(now);
        self.control.update(t, 0.0).is_some_and(|r| !r.hard_cut)
    }

    /// Run `step` on the playlist with shuffle forced to `shuffle`, then put the configured mode back.
    fn navigate(
        &mut self,
        shuffle: bool,
        step: fn(&mut lactea::Playlist) -> Option<u32>,
    ) -> Option<usize> {
        let configured = self.playlist.shuffle();
        self.playlist.set_shuffle(shuffle);
        let i = step(&mut self.playlist);
        self.playlist.set_shuffle(configured);
        i.map(|i| i as usize)
    }

    /// Index the navigation `nav` selects from the current position (does not commit).
    pub fn pick(&mut self, nav: Nav) -> Option<usize> {
        if self.entries.is_empty() {
            return None;
        }
        let configured = self.playlist.shuffle();
        if self.current.is_none() {
            let idx = if configured && nav != Nav::Prev {
                self.navigate(true, lactea::Playlist::next_index)
            } else {
                self.playlist.set_index(0).map(|i| i as usize)
            };
            // the position the playlist started on was never played: keep it out of the history
            self.playlist.sort(
                0,
                0,
                lactea::SortPredicate::FullPath,
                lactea::SortOrder::Ascending,
            );
            return idx;
        }
        match nav {
            Nav::Next => self.navigate(false, lactea::Playlist::next_index),
            Nav::Auto => self.navigate(configured, lactea::Playlist::next_index),
            Nav::Random => self.navigate(true, lactea::Playlist::next_index),
            Nav::Prev => self.playlist.last_index().map(|i| i as usize),
        }
    }

    /// The entry a sequential `Next` / `Auto` step reaches from the current one, as a hint for preparing it ahead of
    /// time. `None` while shuffling or before the first preset (the pick is random then); a wrong guess only wastes
    /// the preparation.
    pub fn peek_sequential(&self) -> Option<usize> {
        let cur = self.current?;
        (!self.playlist.shuffle() && self.entries.len() > 1).then(|| (cur + 1) % self.entries.len())
    }

    /// Record that `idx` is now showing (after a successful load).
    pub fn commit(&mut self, idx: usize, _nav: Nav, now: Instant) {
        self.current = Some(idx);
        self.stalled = false;
        self.control.start_preset(self.secs(now));
    }

    /// The display time the control sampled for the preset committed last: what the engine's `progress` runs over.
    pub fn loaded_duration(&self) -> f64 {
        self.control.preset_duration_sampled()
    }

    /// Index to try after a failed load of `failed` during `nav` (so a broken preset is skipped
    /// in the direction of travel). `None` once every preset has been tried.
    pub fn after_failure(&mut self, _failed: usize, nav: Nav, tried: usize) -> Option<usize> {
        if tried >= self.entries.len() {
            return None;
        }
        let configured = self.playlist.shuffle();
        match nav {
            // back through the history, not recording the failed entry: "previous" would return to it every time
            Nav::Prev => self.playlist.last_index().map(|i| i as usize),
            Nav::Random => self.navigate(true, lactea::Playlist::next_index),
            Nav::Auto => self.navigate(configured, lactea::Playlist::next_index),
            Nav::Next => self.navigate(false, lactea::Playlist::next_index),
        }
    }

    /// A whole round of loads failed: stop retrying (every retry re-reads and re-parses each entry,
    /// every frame) until the user navigates (`resume`) or a load succeeds.
    pub fn stall(&mut self) {
        self.stalled = true;
    }

    pub fn stalled(&self) -> bool {
        self.stalled
    }

    /// The user asked for another preset: loading may be attempted again.
    pub fn resume(&mut self) {
        self.stalled = false;
    }

    /// Nothing is showing and nothing has failed yet: the first preset is due.
    pub fn first_load_due(&self) -> bool {
        self.current.is_none() && !self.stalled
    }
}

/// SplitMix64, the engine-less browser's only randomness (shuffle picks, MD3 display time).
#[cfg(not(feature = "engine"))]
struct SplitMix64(u64);

#[cfg(not(feature = "engine"))]
impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `0..n` (multiply-shift; the bias is below 2^-32 for any `n` used here).
    fn below(&mut self, n: usize) -> usize {
        ((u128::from(self.next()) * n as u128) >> 64) as usize
    }
}

#[cfg(not(feature = "engine"))]
pub struct PresetBrowser {
    entries: Vec<PresetEntry>,
    current: Option<usize>,
    history: Vec<usize>,
    locked: bool,
    shuffle: bool,
    duration: Duration,
    loaded_at: Instant,
    rng: SplitMix64,
    /// MD3 display time (`BlendTimeAuto`, `TimeBetweenPresetsRand` in seconds); `None` = `duration` alone.
    md3_time: Option<(Duration, f64)>,
    /// Random part of the current preset's MD3 display time, drawn by `commit`.
    md3_extra: Duration,
    /// See [`PresetBrowser::stall`].
    stalled: bool,
}

#[cfg(not(feature = "engine"))]
impl PresetBrowser {
    /// `epoch`: the origin of the caller's clock, the start of the (not yet shown) first preset's timer.
    pub fn new(
        entries: Vec<PresetEntry>,
        shuffle: bool,
        duration: Duration,
        seed: u64,
        epoch: Instant,
    ) -> Self {
        Self {
            entries,
            current: None,
            history: Vec::new(),
            locked: false,
            shuffle,
            duration,
            loaded_at: epoch,
            rng: SplitMix64(seed),
            md3_time: None,
            md3_extra: Duration::ZERO,
            stalled: false,
        }
    }

    /// Use MD3's display time for the presets started from now on: `blend + duration + (r % 1000) * rand *
    /// 0.001` with `r` from the seeded stream, one draw per `commit` (MD3 3.37, docs/md3.md §Auto hard cuts).
    /// `blend` is `BlendTimeAuto` (the soft cut length), `rand` is `TimeBetweenPresetsRand` (negative = 0).
    /// A zero `duration` still never rotates.
    pub fn set_md3_time(&mut self, blend: Duration, rand: f64) {
        self.md3_time = Some((blend, rand.max(0.0)));
    }

    /// Back to `duration` alone for the presets started from now on (a non-MD3 preset under `--compat auto`).
    pub fn clear_md3_time(&mut self) {
        self.md3_time = None;
        self.md3_extra = Duration::ZERO;
    }

    /// Time a preset stays before the timer asks for the next one.
    fn period(&self) -> Duration {
        match self.md3_time {
            Some((blend, _)) => self
                .duration
                .saturating_add(blend)
                .saturating_add(self.md3_extra),
            None => self.duration,
        }
    }

    /// Seconds the preset committed last is shown for.
    pub fn loaded_duration(&self) -> f64 {
        self.period().as_secs_f64()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn entry(&self, idx: usize) -> &PresetEntry {
        &self.entries[idx]
    }

    pub fn current(&self) -> Option<usize> {
        self.current
    }

    pub fn current_entry(&self) -> Option<&PresetEntry> {
        self.current.map(|i| &self.entries[i])
    }

    pub fn locked(&self) -> bool {
        self.locked
    }

    pub fn toggle_lock(&mut self, now: Instant) -> bool {
        self.locked = !self.locked;
        // A lock toggle restarts the timer so unlocking never flips the preset immediately.
        self.loaded_at = now;
        self.locked
    }

    /// Seconds until the next automatic switch (None when locked / nothing to switch to).
    pub fn auto_remaining(&self, now: Instant) -> Option<Duration> {
        if self.stalled || self.locked || self.entries.len() <= 1 || self.duration.is_zero() {
            return None;
        }
        Some(
            self.period()
                .saturating_sub(now.saturating_duration_since(self.loaded_at)),
        )
    }

    pub fn auto_due(&mut self, now: Instant) -> bool {
        self.auto_remaining(now).is_some_and(|d| d.is_zero())
    }

    /// Index the navigation `nav` selects from the current position (does not commit).
    pub fn pick(&mut self, nav: Nav) -> Option<usize> {
        let n = self.entries.len();
        if n == 0 {
            return None;
        }
        let Some(cur) = self.current else {
            return Some(if self.shuffle && nav != Nav::Prev {
                self.rng.below(n)
            } else {
                0
            });
        };
        Some(match nav {
            Nav::Next | Nav::Auto if !(self.shuffle && nav == Nav::Auto) => (cur + 1) % n,
            Nav::Next | Nav::Auto | Nav::Random => self.random_other(cur),
            Nav::Prev => self.history.last().copied().unwrap_or((cur + n - 1) % n),
        })
    }

    fn random_other(&mut self, cur: usize) -> usize {
        let n = self.entries.len();
        if n == 1 {
            return 0;
        }
        let mut i = self.rng.below(n - 1);
        if i >= cur {
            i += 1;
        }
        i
    }

    /// The entry a sequential `Next` / `Auto` step reaches from the current one, as a hint for preparing it ahead of
    /// time. `None` while shuffling or before the first preset (the pick is random then); a wrong guess only wastes
    /// the preparation.
    pub fn peek_sequential(&self) -> Option<usize> {
        let cur = self.current?;
        (!self.shuffle && self.entries.len() > 1).then(|| (cur + 1) % self.entries.len())
    }

    /// Record that `idx` is now showing (after a successful load).
    pub fn commit(&mut self, idx: usize, nav: Nav, now: Instant) {
        if let Some(cur) = self.current {
            match nav {
                Nav::Prev => {
                    if self.history.last() == Some(&idx) {
                        self.history.pop();
                    }
                }
                _ if cur != idx => {
                    self.history.push(cur);
                    if self.history.len() > 256 {
                        self.history.remove(0);
                    }
                }
                _ => {}
            }
        }
        self.current = Some(idx);
        self.loaded_at = now;
        self.stalled = false;
        if let Some((_, rand)) = self.md3_time {
            let secs = self.rng.below(1000) as f64 * rand * 0.001;
            self.md3_extra = Duration::try_from_secs_f64(secs).unwrap_or(Duration::ZERO);
        }
    }

    /// Index to try after a failed load of `failed` during `nav` (so a broken preset is skipped
    /// in the direction of travel). `None` once every preset has been tried.
    pub fn after_failure(&mut self, failed: usize, nav: Nav, tried: usize) -> Option<usize> {
        let n = self.entries.len();
        if tried >= n {
            return None;
        }
        Some(match nav {
            Nav::Prev => (failed + n - 1) % n,
            Nav::Random => self.random_other(failed),
            Nav::Auto if self.shuffle => self.random_other(failed),
            _ => (failed + 1) % n,
        })
    }

    /// A whole round of loads failed: stop retrying (every retry re-reads and re-parses each entry,
    /// every frame) until the user navigates (`resume`) or a load succeeds.
    pub fn stall(&mut self) {
        self.stalled = true;
    }

    pub fn stalled(&self) -> bool {
        self.stalled
    }

    /// The user asked for another preset: loading may be attempted again.
    pub fn resume(&mut self) {
        self.stalled = false;
    }

    /// Nothing is showing and nothing has failed yet: the first preset is due.
    pub fn first_load_due(&self) -> bool {
        self.current.is_none() && !self.stalled
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entries(n: usize) -> Vec<PresetEntry> {
        (0..n)
            .map(|i| PresetEntry {
                path: PathBuf::from(format!("{i}.milk")),
                name: format!("{i}"),
            })
            .collect()
    }

    fn browser(n: usize) -> PresetBrowser {
        PresetBrowser::new(
            entries(n),
            false,
            Duration::from_secs(30),
            1,
            Instant::now(),
        )
    }

    fn go(b: &mut PresetBrowser, nav: Nav) -> usize {
        let i = b.pick(nav).unwrap();
        b.commit(i, nav, Instant::now());
        i
    }

    #[test]
    fn next_wraps_and_prev_retraces() {
        let mut b = browser(3);
        assert_eq!(go(&mut b, Nav::Next), 0);
        assert_eq!(go(&mut b, Nav::Next), 1);
        assert_eq!(go(&mut b, Nav::Next), 2);
        assert_eq!(go(&mut b, Nav::Next), 0);
        assert_eq!(go(&mut b, Nav::Prev), 2);
        assert_eq!(go(&mut b, Nav::Prev), 1);
        assert_eq!(go(&mut b, Nav::Prev), 0);
        // History exhausted: wraps backwards.
        assert_eq!(go(&mut b, Nav::Prev), 2);
    }

    #[test]
    fn random_stays_in_range_and_reaches_every_entry() {
        let mut b = browser(5);
        go(&mut b, Nav::Next);
        let seen: HashSet<usize> = (0..200).map(|_| go(&mut b, Nav::Random)).collect();
        assert_eq!(seen.len(), 5);
    }

    #[test]
    fn lock_disables_auto_advance() {
        let mut b = browser(3);
        go(&mut b, Nav::Next);
        let later = Instant::now() + Duration::from_secs(31);
        assert!(b.auto_due(later));
        assert!(b.toggle_lock(Instant::now()));
        assert!(!b.auto_due(later + Duration::from_secs(100)));
        assert!(!b.toggle_lock(Instant::now()));
        // Unlocking restarts the timer.
        assert!(!b.auto_due(Instant::now()));
    }

    #[test]
    fn single_preset_never_auto_advances() {
        let mut b = browser(1);
        go(&mut b, Nav::Next);
        assert!(!b.auto_due(Instant::now() + Duration::from_secs(3600)));
    }

    /// A `--deterministic` run rotates on frame counts: the same frame rotates whatever the wall clock did
    /// between the preset's start and now (the wall clock is only `t0`, the origin).
    #[test]
    fn frame_clock_rotation_is_exact_at_the_frame() {
        let t0 = Instant::now();
        for fps in [24u32, 60] {
            let mut b = PresetBrowser::new(entries(3), false, Duration::from_secs(30), 1, t0);
            let i = b.pick(Nav::Next).unwrap();
            b.commit(i, Nav::Next, frame_clock(t0, 0, fps));
            let last = 30 * u64::from(fps);
            assert!(!b.auto_due(frame_clock(t0, last - 1, fps)), "fps {fps}");
            assert!(b.auto_due(frame_clock(t0, last, fps)), "fps {fps}");
        }
        assert_eq!(frame_clock(t0, 90, 60), t0 + Duration::from_millis(1500));
        assert_eq!(
            frame_clock(t0, 1, 24),
            t0 + Duration::from_nanos(41_666_666)
        );
    }

    fn go_at(b: &mut PresetBrowser, t0: Instant) {
        let i = b.pick(Nav::Next).unwrap();
        b.commit(i, Nav::Next, t0);
    }

    fn md3_browser(seed: u64, duration: u64, blend: u64, rand: f64) -> PresetBrowser {
        let mut b = PresetBrowser::new(
            entries(3),
            false,
            Duration::from_secs(duration),
            seed,
            Instant::now(),
        );
        b.set_md3_time(Duration::from_secs(blend), rand);
        b
    }

    /// Whether the preset committed at `t0` is due `secs` later (consumes the request when it is).
    fn due_at(b: &mut PresetBrowser, t0: Instant, secs: f64) -> bool {
        b.auto_due(t0 + Duration::from_secs_f64(secs))
    }

    #[test]
    fn md3_time_is_blend_plus_duration_plus_a_seeded_draw() {
        let t0 = Instant::now();
        // never due before blend + duration, always due once the whole random part has passed
        let sequence = |seed: u64| -> Vec<bool> {
            let mut b = md3_browser(seed, 30, 3, 10.0);
            (0..200)
                .map(|_| {
                    go_at(&mut b, t0);
                    assert!(!due_at(&mut b, t0, 32.999));
                    let mid = due_at(&mut b, t0, 38.0);
                    assert!(mid || due_at(&mut b, t0, 43.0));
                    mid
                })
                .collect()
        };
        let first = sequence(7);
        // the draw varies, and the same seed reproduces it
        assert!(first.contains(&true) && first.contains(&false));
        assert_eq!(first, sequence(7));
        assert_ne!(first, sequence(8));
    }

    #[test]
    fn md3_time_edge_cases() {
        let t0 = Instant::now();
        // negative rand and rand 0 are exactly blend + duration
        for rand in [-5.0, 0.0] {
            let mut b = md3_browser(1, 30, 3, rand);
            go_at(&mut b, t0);
            assert!(!due_at(&mut b, t0, 32.999));
            assert!(due_at(&mut b, t0, 33.001));
        }
        // zero duration never rotates, whatever blend and rand are
        let mut b = md3_browser(1, 0, 3, 10.0);
        go_at(&mut b, t0);
        assert!(!due_at(&mut b, t0, 3600.0));
    }

    #[test]
    fn md3_time_disabled_is_the_plain_duration() {
        let t0 = Instant::now();
        let mut b = browser(3);
        for _ in 0..5 {
            go_at(&mut b, t0);
            assert!(!due_at(&mut b, t0, 29.999));
            assert!(due_at(&mut b, t0, 30.001));
        }
    }

    #[test]
    fn clearing_md3_time_returns_to_the_plain_duration() {
        let t0 = Instant::now();
        let mut b = md3_browser(7, 30, 3, 10.0);
        go_at(&mut b, t0);
        assert!(!due_at(&mut b, t0, 32.999));
        b.clear_md3_time();
        for _ in 0..5 {
            go_at(&mut b, t0);
            assert!(due_at(&mut b, t0, 30.001));
        }
        // and back on again (auto compat switching between presets)
        b.set_md3_time(Duration::from_secs(3), 0.0);
        go_at(&mut b, t0);
        assert!(!due_at(&mut b, t0, 32.999));
        assert!(due_at(&mut b, t0, 33.001));
    }

    #[test]
    fn failure_skips_in_direction_and_terminates() {
        let mut b = browser(3);
        go(&mut b, Nav::Next);
        let mut idx = b.pick(Nav::Next).unwrap();
        let mut tried = 1;
        let mut seen = vec![idx];
        while let Some(next) = b.after_failure(idx, Nav::Next, tried) {
            idx = next;
            tried += 1;
            seen.push(idx);
        }
        assert_eq!(seen, vec![1, 2, 0]);
        let mut b = browser(3);
        go(&mut b, Nav::Next);
        let failed = b.pick(Nav::Prev).unwrap();
        assert_eq!(failed, 2);
        assert_eq!(b.after_failure(failed, Nav::Prev, 1), Some(1));
    }

    /// 0 and 2 load, 1 does not: "previous" gets past it, and past it again.
    #[test]
    fn previous_does_not_return_to_a_broken_preset() {
        let mut b = browser(4);
        let step = |b: &mut PresetBrowser, nav| {
            let mut i = b.pick(nav).unwrap();
            let mut tried = 1;
            while i == 1 {
                i = b.after_failure(i, nav, tried).unwrap();
                tried += 1;
            }
            b.commit(i, nav, Instant::now());
            i
        };
        assert_eq!(step(&mut b, Nav::Next), 0);
        assert_eq!(step(&mut b, Nav::Next), 2);
        assert_eq!(step(&mut b, Nav::Prev), 0);
        assert_eq!(step(&mut b, Nav::Prev), 3);
        assert_eq!(step(&mut b, Nav::Prev), 2);
        assert_eq!(step(&mut b, Nav::Prev), 0);
        assert_eq!(step(&mut b, Nav::Prev), 3);
    }

    #[cfg(unix)]
    #[test]
    fn symlink_loops_and_aliases_are_scanned_once() {
        let d = std::env::temp_dir().join(format!("lactea-presets-loop-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("a")).unwrap();
        std::fs::write(d.join("a/x.milk"), b"").unwrap();
        std::os::unix::fs::symlink(&d, d.join("a/loop")).unwrap();
        std::os::unix::fs::symlink(d.join("a"), d.join("alias")).unwrap();
        let found = scan_dir(&d, false);
        assert_eq!(found.len(), 1, "{found:?}");
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn append_unique_dedupes_spellings_and_is_linear_for_big_lists() {
        let d = std::env::temp_dir().join(format!("lactea-presets-dup-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("one.milk"), b"").unwrap();
        std::fs::create_dir_all(d.join("sub")).unwrap();
        let mut out = vec![entry_for_file(&d.join("sub/../one.milk"))];
        let mut found = scan_dir(&d, false);
        // 20k extra entries must not make this quadratic.
        for i in 0..20_000 {
            found.push(PresetEntry {
                path: PathBuf::from(format!("/nonexistent/{i}.milk")),
                name: format!("{i}"),
            });
        }
        let t = Instant::now();
        append_unique(&mut out, found);
        assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
        assert_eq!(out.len(), 20_001, "one.milk listed twice");
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn scan_dir_is_recursive_and_case_insensitive() {
        let d = std::env::temp_dir().join(format!("lactea-presets-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("a/b")).unwrap();
        std::fs::write(d.join("x.milk"), b"").unwrap();
        std::fs::write(d.join("a/y.MILK"), b"").unwrap();
        std::fs::write(d.join("a/b/z.milk"), b"").unwrap();
        std::fs::write(d.join("a/readme.txt"), b"").unwrap();
        std::fs::write(d.join("a/w.Prjm"), b"").unwrap();
        let e = scan_dir(&d, false);
        let names: Vec<_> = e.iter().map(|e| e.name.replace('\\', "/")).collect();
        assert_eq!(names, vec!["a/b/z", "a/w", "a/y", "x"]);
        let _ = std::fs::remove_dir_all(d);
    }

    /// `.milk2` double presets are listed only on request (`--compat auto` or milkdrop3) and keep their extension in
    /// the name, so the engine can tell them from plain presets.
    #[test]
    fn scan_dir_lists_milk2_on_request() {
        let d = std::env::temp_dir().join(format!("lactea-presets-m2-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("a")).unwrap();
        std::fs::write(d.join("x.milk"), b"").unwrap();
        std::fs::write(d.join("a/y.milk2"), b"").unwrap();
        std::fs::write(d.join("a/z.MILK2"), b"").unwrap();
        let names = |milk2| -> Vec<String> {
            scan_dir(&d, milk2)
                .iter()
                .map(|e| e.name.replace('\\', "/"))
                .collect()
        };
        assert_eq!(names(false), vec!["x"]);
        assert_eq!(names(true), vec!["a/y.milk2", "a/z.MILK2", "x"]);
        assert_eq!(entry_for_file(&d.join("a/y.milk2")).name, "y.milk2");
        assert_eq!(entry_for_file(&d.join("x.milk")).name, "x");
        let _ = std::fs::remove_dir_all(d);
    }

    /// After a whole round of failed loads nothing may ask for another one on its own: that was a
    /// retry of every entry on every frame.
    #[test]
    fn stalled_browser_stops_first_loads_and_auto_switches_until_resumed() {
        let mut b = browser(3);
        assert!(b.first_load_due());
        b.stall();
        assert!(b.stalled() && !b.first_load_due());
        let much_later = Instant::now() + Duration::from_secs(3600);
        assert!(!b.auto_due(much_later));
        b.resume();
        assert!(b.first_load_due());
        // a successful load also clears it
        b.stall();
        go(&mut b, Nav::Next);
        assert!(!b.stalled() && !b.first_load_due());
    }

    /// A stalled browser with a preset on screen never auto-advances either (the user must navigate).
    #[test]
    fn stalled_browser_with_current_preset_does_not_auto_advance() {
        let mut b =
            PresetBrowser::new(entries(2), false, Duration::from_secs(1), 1, Instant::now());
        go(&mut b, Nav::Next);
        let later = Instant::now() + Duration::from_secs(60);
        assert!(b.auto_due(later));
        b.stall();
        assert!(!b.auto_due(later));
    }

    #[test]
    fn browser_seed_is_fixed_only_when_asked() {
        assert_eq!(browser_seed(Some(7), false, 123_456), 7);
        assert_eq!(browser_seed(Some(7), true, 123_456), 7);
        assert_eq!(browser_seed(None, true, 123_456), 1);
        let a = browser_seed(None, false, 1_000_000_001);
        let b = browser_seed(None, false, 1_000_000_002);
        assert_ne!(a, b);
        // equal clocks give equal seeds: the logged seed reproduces the order
        let order = |seed: u32| -> Vec<usize> {
            let mut b = PresetBrowser::new(
                entries(50),
                true,
                Duration::from_secs(30),
                u64::from(seed),
                Instant::now(),
            );
            (0..8).map(|_| go(&mut b, Nav::Random)).collect()
        };
        assert_eq!(order(a), order(a));
        assert_ne!(order(a), order(b));
    }
}
