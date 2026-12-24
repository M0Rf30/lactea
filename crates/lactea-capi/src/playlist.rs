//! `lactea_playlist_*`: the C surface of `lactea::Playlist`, one function per
//! `projectm_playlist_*` (`playlist_*.h`).
//!
//! Strings are UTF-8 (item names, paths, filter expressions); a string that is not is rejected
//! with `lactea_last_error` set, never converted lossily into the name of another file.
//!
//! A playlist handle is independent of an engine. [`lactea_playlist_connect`] ties it to one: the
//! `play_*` calls then read the preset file and load it into that engine (a soft cut of the engine's
//! `soft_cut_duration` unless `hard_cut`), and a switch request of the engine (display time up,
//! beat cut) plays the next preset itself, like projectM's playlist connector. While connected, the
//! playlist handles those requests instead of the host's `lactea_set_switch_requested_callback`
//! (`lactea_poll_switch_request` still sees them). A preset load callback
//! ([`lactea_playlist_set_preset_load_event_callback`]) takes over the loading, also without an
//! engine.
//!
//! The load callback must not call functions on the same playlist handle: it runs inside the playlist call, which
//! has the handle borrowed; such a call does nothing and sets `lactea_last_error`. It may use the engine, and may
//! destroy it (the playlist then loads nothing more). What it raises on the connected engine is reported when the
//! playlist call has finished its work, and a frame it renders requests no switch: one is under way. The
//! switched/failed callbacks and the engine's own callbacks run after the playlist call has finished its work and
//! released the handle, so they may call anything, including `lactea_render*` (whose switch request the playlist
//! answers by playing the next preset); only `lactea_playlist_destroy` is not allowed from a playlist callback.
//!
//! A switch the engine requests loads at most [`SWITCH_ATTEMPTS_PER_CALL`] presets per engine call: when that many
//! failed in a row the retry loop waits for the next call, which continues it with the failures counted so far.
//!
//! Not thread-safe, like the rest of the C API: one thread per handle.

use std::cell::{Cell, RefCell};
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;
use std::rc::Rc;

use lactea::{LoadRequest, Playlist, SortOrder, SortPredicate, Transition};
use lactea_host::PlaylistFs;

use crate::{LacteaEngine, deliver_events, guard_value, load_failed, preset_started, set_error};

/// `projectm_playlist_sort_predicate`: sort by the whole path.
pub const LACTEA_PLAYLIST_SORT_FULL_PATH: i32 = 0;
/// `projectm_playlist_sort_predicate`: sort by the file name only.
pub const LACTEA_PLAYLIST_SORT_FILENAME_ONLY: i32 = 1;
/// `projectm_playlist_sort_order`: ascending.
pub const LACTEA_PLAYLIST_SORT_ASCENDING: i32 = 0;
/// `projectm_playlist_sort_order`: descending.
pub const LACTEA_PLAYLIST_SORT_DESCENDING: i32 = 1;

/// A preset was switched to (`projectm_playlist_preset_switched_event`). Not raised when a load
/// callback handled the load.
pub type LacteaPlaylistSwitchedFn =
    Option<unsafe extern "C" fn(is_hard_cut: bool, index: u32, user_data: *mut c_void)>;

/// Switching failed after the retries (`projectm_playlist_preset_switch_failed_event`); the strings
/// are valid during the call only.
pub type LacteaPlaylistSwitchFailedFn = Option<
    unsafe extern "C" fn(
        preset_filename: *const c_char,
        message: *const c_char,
        user_data: *mut c_void,
    ),
>;

/// Loads the preset at `index` yourself (`projectm_playlist_preset_load_event`): return `true` when
/// handled (the playlist then does nothing else and raises no switched event), `false` to let it
/// load the file. It must not use the playlist (such a call does nothing and sets `lactea_last_error`); it may use
/// the engine, whose callbacks then run once the playlist call has finished its work.
pub type LacteaPlaylistLoadFn = Option<
    unsafe extern "C" fn(
        index: u32,
        filename: *const c_char,
        hard_cut: bool,
        user_data: *mut c_void,
    ) -> bool,
>;

enum PlEvent {
    Switched { hard_cut: bool, index: u32 },
    Failed { filename: String, message: String },
}

/// The host's playlist callbacks, shared with a [`drive`] that is still delivering when a callback destroys the
/// playlist (which clears them) or replaces one.
#[derive(Clone, Copy)]
struct Hooks {
    switched: LacteaPlaylistSwitchedFn,
    switched_user: *mut c_void,
    failed: LacteaPlaylistSwitchFailedFn,
    failed_user: *mut c_void,
}

impl Hooks {
    const NONE: Hooks = Hooks {
        switched: None,
        switched_user: std::ptr::null_mut(),
        failed: None,
        failed_user: std::ptr::null_mut(),
    };
}

/// The engine's back-reference to its playlist: dropped with the engine, it tells the playlist.
pub(crate) struct Link(*mut LacteaPlaylist);

impl Default for Link {
    fn default() -> Self {
        Link(std::ptr::null_mut())
    }
}

impl Link {
    pub(crate) fn is_connected(&self) -> bool {
        !self.0.is_null()
    }

    /// The playlist is inside a `play_*`: nothing that may reach its handle can run now.
    pub(crate) fn is_driving(&self) -> bool {
        // only the field, see `Drop`
        self.is_connected() && unsafe { (*self.0).driving.get() }
    }
}

impl Drop for Link {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // only the field: a `play_*` of this playlist may be running, holding the rest of the handle
            unsafe { (*self.0).engine.set(std::ptr::null_mut()) };
        }
    }
}

/// Opaque playlist handle.
pub struct LacteaPlaylist {
    pl: Playlist,
    /// The connected engine, NULL when none. A cell because a host callback inside a `play_*` may destroy the engine,
    /// which clears this through [`Link`]: the loader reads it again for every load.
    engine: Cell<*mut LacteaEngine>,
    /// A `play_*` is running and has `pl` borrowed, possibly with the host's load callback on the stack.
    driving: Cell<bool>,
    hooks: Rc<Cell<Hooks>>,
    load: LacteaPlaylistLoadFn,
    load_user: *mut c_void,
    /// Filled by the core's callbacks during a `play_*`, delivered to the host afterwards.
    events: Rc<RefCell<Vec<PlEvent>>>,
}

fn seed() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64)
}

fn cstring(s: &str) -> CString {
    CString::new(s.replace('\0', " ")).unwrap_or_default()
}

fn leak_string(s: &str) -> *mut c_char {
    cstring(s).into_raw()
}

/// A NULL-terminated `char**` of owned copies; free with `lactea_playlist_free_string_array`.
fn leak_array<S: AsRef<str>>(items: &[S]) -> *mut *mut c_char {
    let mut v: Vec<*mut c_char> = items.iter().map(|s| leak_string(s.as_ref())).collect();
    v.push(std::ptr::null_mut());
    Box::into_raw(v.into_boxed_slice()).cast()
}

/// The strings of a host `const char**` array; `None` when it is NULL with `count != 0`, an
/// element is NULL or an element is not valid UTF-8 (a lossy copy would name a file that does not exist).
unsafe fn read_array(list: *const *const c_char, count: usize) -> Option<Vec<String>> {
    if count == 0 {
        return Some(Vec::new());
    }
    if list.is_null() || !crate::fits_isize::<*const c_char>(count) {
        return None;
    }
    unsafe { std::slice::from_raw_parts(list, count) }
        .iter()
        .map(|&p| unsafe { read_str(p) })
        .collect()
}

/// An owned copy of a host string; `None` when it is NULL or not valid UTF-8.
unsafe fn read_str(p: *const c_char) -> Option<String> {
    if p.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .ok()
        .map(str::to_owned)
}

/// Whether a call may use `h`: sets the error for NULL, and for a call from inside the load callback of `h`.
fn usable(h: *mut LacteaPlaylist) -> bool {
    if h.is_null() {
        set_error("playlist is NULL");
        return false;
    }
    // only the field: a running `play_*` holds the rest of the handle
    if unsafe { (*h).driving.get() } {
        set_error("the playlist cannot be used from its own load callback");
        return false;
    }
    true
}

/// Run `f` on a [`usable`] handle; otherwise the result is `default` (also that of a panic).
fn with_pl<T: Copy>(
    h: *mut LacteaPlaylist,
    default: T,
    f: impl FnOnce(&mut LacteaPlaylist) -> T,
) -> T {
    guard_value(default, || {
        if usable(h) {
            f(unsafe { &mut *h })
        } else {
            default
        }
    })
}

fn bad_arg(what: &str) {
    set_error(format!("{what} is NULL or invalid"));
}

/// [`read_str`] / [`read_array`] returned `None`.
fn bad_str(what: &str) {
    set_error(format!("{what} is NULL or not valid UTF-8"));
}

// ---------------------------------------------------------------------------------------------
// lifecycle
// ---------------------------------------------------------------------------------------------

/// `projectm_playlist_create`: an empty playlist, connected to `engine` unless that is NULL. The
/// shuffle sequence is seeded from the clock. Free with `lactea_playlist_destroy`; the playlist and
/// the engine may be destroyed in either order.
///
/// # Safety
/// `engine` NULL or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_create(engine: *mut LacteaEngine) -> *mut LacteaPlaylist {
    guard_value(std::ptr::null_mut(), || {
        let events = Rc::new(RefCell::new(Vec::new()));
        let mut pl = Playlist::new(seed());
        let q = events.clone();
        pl.set_preset_switched_callback(Some(Box::new(move |hard_cut, index| {
            q.borrow_mut().push(PlEvent::Switched { hard_cut, index });
        })));
        let q = events.clone();
        pl.set_preset_switch_failed_callback(Some(Box::new(move |filename, message| {
            q.borrow_mut().push(PlEvent::Failed {
                filename: filename.to_owned(),
                message: message.to_owned(),
            });
        })));
        let h = Box::into_raw(Box::new(LacteaPlaylist {
            pl,
            engine: Cell::new(std::ptr::null_mut()),
            driving: Cell::new(false),
            hooks: Rc::new(Cell::new(Hooks::NONE)),
            load: None,
            load_user: std::ptr::null_mut(),
            events,
        }));
        unsafe { lactea_playlist_connect(h, engine) };
        h
    })
}

/// `projectm_playlist_destroy`. NULL is ignored. Must not be called from one of the playlist's own
/// callbacks.
///
/// # Safety
/// `playlist` NULL or a handle from `lactea_playlist_create`, not used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_destroy(playlist: *mut LacteaPlaylist) {
    if playlist.is_null() || !usable(playlist) {
        return;
    }
    guard_value((), || {
        unsafe { lactea_playlist_connect(playlist, std::ptr::null_mut()) };
        let playlist = unsafe { Box::from_raw(playlist) };
        // events still queued for it are dropped
        playlist.hooks.set(Hooks::NONE);
    });
}

/// `projectm_playlist_connect`: (re)connects the playlist to `engine`, or disconnects it with NULL.
/// See the module notes for what connecting does. An engine has at most one playlist: connecting
/// it here disconnects the one it had.
///
/// # Safety
/// `playlist` valid; `engine` NULL or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_connect(
    playlist: *mut LacteaPlaylist,
    engine: *mut LacteaEngine,
) {
    with_pl(playlist, (), |p| {
        if let Some(old) = unsafe { p.engine.get().as_mut() } {
            old.playlist_link = Link::default();
        }
        p.engine.set(std::ptr::null_mut());
        if let Some(e) = unsafe { engine.as_mut() } {
            // dropping the previous link tells the playlist that was connected to this engine
            e.playlist_link = Link(playlist);
            p.engine.set(engine);
        }
    });
}

// ---------------------------------------------------------------------------------------------
// items
// ---------------------------------------------------------------------------------------------

/// `projectm_playlist_size`.
///
/// # Safety
/// `playlist` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_size(playlist: *mut LacteaPlaylist) -> u32 {
    with_pl(playlist, 0, |p| p.pl.len())
}

/// `projectm_playlist_clear`: removes every item and the history.
///
/// # Safety
/// `playlist` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_clear(playlist: *mut LacteaPlaylist) {
    with_pl(playlist, (), |p| p.pl.clear());
}

/// `projectm_playlist_items`: copies of the items `start..start+count` (clamped) as a
/// NULL-terminated array; free it with `lactea_playlist_free_string_array`. NULL for a NULL handle.
///
/// # Safety
/// `playlist` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_items(
    playlist: *mut LacteaPlaylist,
    start: u32,
    count: u32,
) -> *mut *mut c_char {
    with_pl(playlist, std::ptr::null_mut(), |p| {
        leak_array(p.pl.items_range(start, count))
    })
}

/// `projectm_playlist_item`: a copy of the item at `index`, to free with
/// `lactea_playlist_free_string`; NULL when out of range.
///
/// # Safety
/// `playlist` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_item(
    playlist: *mut LacteaPlaylist,
    index: u32,
) -> *mut c_char {
    with_pl(playlist, std::ptr::null_mut(), |p| {
        p.pl.item(index).map_or(std::ptr::null_mut(), leak_string)
    })
}

/// `projectm_playlist_add_path`: appends the `.milk`, `.prjm` and `.milk2` files of the directory
/// `path` (also below it with `recurse_subdirs`), sorted by path. Returns how many were added;
/// the filter and `allow_duplicates` apply. Playlist entries are UTF-8: files whose path is not are
/// skipped, and a `path` that is not valid UTF-8 adds nothing (`lactea_last_error` says why).
///
/// # Safety
/// `playlist` valid; `path` NUL-terminated UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_add_path(
    playlist: *mut LacteaPlaylist,
    path: *const c_char,
    recurse_subdirs: bool,
    allow_duplicates: bool,
) -> u32 {
    unsafe {
        lactea_playlist_insert_path(
            playlist,
            path,
            lactea::INSERT_AT_END,
            recurse_subdirs,
            allow_duplicates,
        )
    }
}

/// `projectm_playlist_insert_path`: like `lactea_playlist_add_path`, starting at `index`
/// (`UINT32_MAX` appends).
///
/// # Safety
/// `playlist` valid; `path` NUL-terminated UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_insert_path(
    playlist: *mut LacteaPlaylist,
    path: *const c_char,
    index: u32,
    recurse_subdirs: bool,
    allow_duplicates: bool,
) -> u32 {
    with_pl(playlist, 0, |p| {
        let Some(path) = (unsafe { read_str(path) }) else {
            bad_str("path");
            return 0;
        };
        p.pl.insert_path(Path::new(&path), index, recurse_subdirs, allow_duplicates)
    })
}

/// `projectm_playlist_add_preset`.
///
/// # Safety
/// `playlist` valid; `filename` NUL-terminated UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_add_preset(
    playlist: *mut LacteaPlaylist,
    filename: *const c_char,
    allow_duplicates: bool,
) -> bool {
    unsafe {
        lactea_playlist_insert_preset(playlist, filename, lactea::INSERT_AT_END, allow_duplicates)
    }
}

/// `projectm_playlist_insert_preset` (`index == UINT32_MAX` appends). `false` when the filter or a
/// duplicate rejected it.
///
/// # Safety
/// `playlist` valid; `filename` NUL-terminated UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_insert_preset(
    playlist: *mut LacteaPlaylist,
    filename: *const c_char,
    index: u32,
    allow_duplicates: bool,
) -> bool {
    with_pl(playlist, false, |p| {
        let Some(name) = (unsafe { read_str(filename) }) else {
            bad_str("filename");
            return false;
        };
        p.pl.insert_preset(&name, index, allow_duplicates)
    })
}

/// `projectm_playlist_add_presets`: returns how many of the `count` names were added.
///
/// # Safety
/// `playlist` valid; `filenames` points to `count` NUL-terminated UTF-8 strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_add_presets(
    playlist: *mut LacteaPlaylist,
    filenames: *const *const c_char,
    count: u32,
    allow_duplicates: bool,
) -> u32 {
    unsafe {
        lactea_playlist_insert_presets(
            playlist,
            filenames,
            count,
            lactea::INSERT_AT_END,
            allow_duplicates,
        )
    }
}

/// `projectm_playlist_insert_presets`: the accepted names keep their order from `index` on.
///
/// # Safety
/// `playlist` valid; `filenames` points to `count` NUL-terminated UTF-8 strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_insert_presets(
    playlist: *mut LacteaPlaylist,
    filenames: *const *const c_char,
    count: u32,
    index: u32,
    allow_duplicates: bool,
) -> u32 {
    with_pl(playlist, 0, |p| {
        let Some(names) = (unsafe { read_array(filenames, count as usize) }) else {
            bad_str("filenames");
            return 0;
        };
        p.pl.insert_presets(&names, index, allow_duplicates)
    })
}

/// `projectm_playlist_remove_preset`.
///
/// # Safety
/// `playlist` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_remove_preset(
    playlist: *mut LacteaPlaylist,
    index: u32,
) -> bool {
    with_pl(playlist, false, |p| p.pl.remove_preset(index))
}

/// `projectm_playlist_remove_presets`: returns how many were removed.
///
/// # Safety
/// `playlist` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_remove_presets(
    playlist: *mut LacteaPlaylist,
    index: u32,
    count: u32,
) -> u32 {
    with_pl(playlist, 0, |p| p.pl.remove_presets(index, count))
}

/// `projectm_playlist_sort` of `count` items from `start_index`. `predicate` is
/// `LACTEA_PLAYLIST_SORT_FULL_PATH` or `..._FILENAME_ONLY`, `order` `LACTEA_PLAYLIST_SORT_ASCENDING`
/// or `..._DESCENDING`; other values are ignored (see `lactea_last_error`). Clears the history.
///
/// # Safety
/// `playlist` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_sort(
    playlist: *mut LacteaPlaylist,
    start_index: u32,
    count: u32,
    predicate: i32,
    order: i32,
) {
    with_pl(playlist, (), |p| {
        let predicate = match predicate {
            LACTEA_PLAYLIST_SORT_FULL_PATH => SortPredicate::FullPath,
            LACTEA_PLAYLIST_SORT_FILENAME_ONLY => SortPredicate::FilenameOnly,
            _ => return bad_arg("predicate"),
        };
        let order = match order {
            LACTEA_PLAYLIST_SORT_ASCENDING => SortOrder::Ascending,
            LACTEA_PLAYLIST_SORT_DESCENDING => SortOrder::Descending,
            _ => return bad_arg("order"),
        };
        p.pl.sort(start_index, count, predicate, order);
    });
}

// ---------------------------------------------------------------------------------------------
// filter
// ---------------------------------------------------------------------------------------------

/// `projectm_playlist_set_filter`: `count` expressions (`+glob` keeps, `-glob` drops). Only items
/// added afterwards are checked, see `lactea_playlist_apply_filter`.
///
/// # Safety
/// `playlist` valid; `filter_list` points to `count` NUL-terminated UTF-8 strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_set_filter(
    playlist: *mut LacteaPlaylist,
    filter_list: *const *const c_char,
    count: usize,
) {
    with_pl(playlist, (), |p| {
        match unsafe { read_array(filter_list, count) } {
            Some(list) => p.pl.set_filter(list),
            None => bad_str("filter_list"),
        }
    });
}

/// `projectm_playlist_get_filter`: the expressions as a NULL-terminated array (free with
/// `lactea_playlist_free_string_array`); their number goes to `*count` (may be NULL).
///
/// # Safety
/// `playlist` valid; `count` NULL or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_get_filter(
    playlist: *mut LacteaPlaylist,
    count: *mut usize,
) -> *mut *mut c_char {
    with_pl(playlist, std::ptr::null_mut(), |p| {
        if let Some(c) = unsafe { count.as_mut() } {
            *c = p.pl.filter().len();
        }
        leak_array(p.pl.filter())
    })
}

/// `projectm_playlist_apply_filter`: removes the items the filter rejects; returns how many.
///
/// # Safety
/// `playlist` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_apply_filter(playlist: *mut LacteaPlaylist) -> usize {
    with_pl(playlist, 0, |p| p.pl.apply_filter() as usize)
}

// ---------------------------------------------------------------------------------------------
// playback
// ---------------------------------------------------------------------------------------------

/// `projectm_playlist_set_shuffle`.
///
/// # Safety
/// `playlist` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_set_shuffle(playlist: *mut LacteaPlaylist, shuffle: bool) {
    with_pl(playlist, (), |p| p.pl.set_shuffle(shuffle));
}

/// `projectm_playlist_get_shuffle`.
///
/// # Safety
/// `playlist` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_get_shuffle(playlist: *mut LacteaPlaylist) -> bool {
    with_pl(playlist, false, |p| p.pl.shuffle())
}

/// `projectm_playlist_set_retry_count`: failed loads in a row before the switch-failed event
/// (default 500).
///
/// # Safety
/// `playlist` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_set_retry_count(
    playlist: *mut LacteaPlaylist,
    retry_count: u32,
) {
    with_pl(playlist, (), |p| p.pl.set_retry_count(retry_count));
}

/// `projectm_playlist_get_retry_count`.
///
/// # Safety
/// `playlist` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_get_retry_count(playlist: *mut LacteaPlaylist) -> u32 {
    with_pl(playlist, 0, |p| p.pl.retry_count())
}

/// `projectm_playlist_get_position` (0 for an empty playlist).
///
/// # Safety
/// `playlist` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_get_position(playlist: *mut LacteaPlaylist) -> u32 {
    with_pl(playlist, 0, |p| p.pl.position())
}

/// Marks the playlist as inside a `play_*` while it lives.
struct Driving(*const Cell<bool>);

impl Driving {
    /// # Safety
    /// `flag` valid until the result is dropped.
    unsafe fn new(flag: *const Cell<bool>) -> Self {
        unsafe { (*flag).set(true) };
        Self(flag)
    }
}

impl Drop for Driving {
    fn drop(&mut self) {
        unsafe { (*self.0).set(false) };
    }
}

type Loader<'a> = &'a mut dyn FnMut(LoadRequest<'_>) -> Result<(), String>;

/// Load attempts one engine-driven switch makes per engine call. A list full of broken presets would otherwise load
/// (and fail on) up to the retry count (500 by default) files inside one `lactea_render`; the rest of the retry loop
/// continues on the next engine call with the failure count it had, so the retry count still bounds the whole switch.
const SWITCH_ATTEMPTS_PER_CALL: u32 = 8;

/// Run one `play_*` of the core with the loader of this handle, then deliver what it raised. `limit` is the most
/// loads it may ask for ([`Playlist::set_attempt_limit`]); a retry loop it leaves parked is continued by the engine's
/// next call ([`resume_retry`]).
fn drive(
    h: *mut LacteaPlaylist,
    limit: Option<u32>,
    run: impl FnOnce(&mut Playlist, Loader<'_>) -> u32,
) -> u32 {
    guard_value(0, || {
        if !usable(h) {
            return 0;
        }
        // The only borrow of the handle: it ends before any engine callback runs. Delivering the engine's events
        // can reach this handle again (a failed-load callback that renders, and that render's switch request is
        // answered by `handle_switch_request`), so nothing may be borrowed across it. The load callback, which runs
        // inside `run`, has `pl` borrowed: `driving` keeps every other call off the handle meanwhile, and makes
        // `deliver_events` leave the engine's events for the call below.
        let (position, queued, handled, engine, hooks) = {
            let _driving = unsafe { Driving::new(&raw const (*h).driving) };
            // `pl` alone is borrowed exclusively: `engine` and `driving` are read and written from the callback
            let pl = unsafe { &mut (*h).pl };
            let (load, load_user) = unsafe { ((*h).load, (*h).load_user) };
            let engine = unsafe { &(*h).engine };
            let handled = Cell::new(false);
            let mut loader = |req: LoadRequest<'_>| -> Result<(), String> {
                if let Some(cb) = load {
                    let name = cstring(req.filename);
                    if unsafe { cb(req.index, name.as_ptr(), req.hard_cut, load_user) } {
                        handled.set(true);
                        return Ok(());
                    }
                }
                // the callback may have destroyed the engine: the pointer is read after it
                load_file(engine.get(), req.filename, req.hard_cut)
            };
            pl.set_attempt_limit(limit);
            let position = run(pl, &mut loader);
            if limit.is_some()
                && pl.has_pending_retry()
                && let Some(e) = unsafe { engine.get().as_mut() }
            {
                e.outbox.retry_playlist = true;
            }
            // taken now: a nested drive on this handle must not deliver (or mis-flag) this call's events
            let p = unsafe { &*h };
            let queued = std::mem::take(&mut *p.events.borrow_mut());
            (
                position,
                queued,
                handled.get(),
                p.engine.get(),
                p.hooks.clone(),
            )
        };
        // engine-side events (failed loads) and then the playlist's own. Any callback may destroy the playlist or
        // change its callbacks: `h` is not used from here on and the hooks are read for every event
        unsafe { deliver_events(engine) };
        for ev in queued {
            match ev {
                // the host loaded it and announces the switch itself
                PlEvent::Switched { .. } if handled => {}
                PlEvent::Switched { hard_cut, index } => {
                    let hooks = hooks.get();
                    if let Some(f) = hooks.switched {
                        unsafe { f(hard_cut, index, hooks.switched_user) };
                    }
                }
                PlEvent::Failed { filename, message } => {
                    let hooks = hooks.get();
                    if let Some(f) = hooks.failed {
                        let (n, m) = (cstring(&filename), cstring(&message));
                        unsafe { f(n.as_ptr(), m.as_ptr(), hooks.failed_user) };
                    }
                }
            }
        }
        position
    })
}

/// Read `filename` and load it into `engine` (no engine, or one being destroyed: nothing to load, counts as loaded). A
/// soft cut uses the engine's soft cut duration; a duration of 0 is a hard cut.
fn load_file(engine: *mut LacteaEngine, filename: &str, hard_cut: bool) -> Result<(), String> {
    let Some(e) = (unsafe { engine.as_mut() }) else {
        return Ok(());
    };
    // `lactea_destroy` from a callback inside this very call: the engine is only freed when the call returns, and
    // nothing is loaded into it meanwhile
    if e.outbox.destroy_pending {
        return Ok(());
    }
    let bytes = match std::fs::read(filename) {
        Ok(b) => b,
        Err(err) => {
            let msg = format!("{filename}: {err}");
            load_failed(e, filename, &msg);
            return Err(msg);
        }
    };
    let soft = if hard_cut {
        None
    } else {
        let seconds = e
            .restore_soft_cut
            .unwrap_or_else(|| e.control.soft_cut_duration());
        (seconds > 0.0).then_some(seconds)
    };
    let transition = soft.map_or(Transition::Cut, |seconds| Transition::Soft { seconds });
    match e.engine.load_preset(&bytes, filename, transition) {
        Ok(_) => {
            preset_started(e, soft);
            Ok(())
        }
        Err(err) => {
            load_failed(e, filename, &err);
            Err(err.to_string())
        }
    }
}

/// `projectm_playlist_set_position`: plays the preset at `new_position` (a failing one is dropped
/// and replaced, see `lactea_playlist_set_retry_count`) and returns the position afterwards.
///
/// # Safety
/// `playlist` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_set_position(
    playlist: *mut LacteaPlaylist,
    new_position: u32,
    hard_cut: bool,
) -> u32 {
    drive(playlist, None, |pl, load| {
        pl.set_position(new_position, hard_cut, load)
    })
}

/// `projectm_playlist_play_next` (random with shuffle); returns the new position.
///
/// # Safety
/// `playlist` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_play_next(
    playlist: *mut LacteaPlaylist,
    hard_cut: bool,
) -> u32 {
    drive(playlist, None, |pl, load| pl.play_next(hard_cut, load))
}

/// `projectm_playlist_play_previous`; returns the new position.
///
/// # Safety
/// `playlist` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_play_previous(
    playlist: *mut LacteaPlaylist,
    hard_cut: bool,
) -> u32 {
    drive(playlist, None, |pl, load| pl.play_previous(hard_cut, load))
}

/// `projectm_playlist_play_last`: the preset played before this one; returns the new position.
///
/// # Safety
/// `playlist` valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_play_last(
    playlist: *mut LacteaPlaylist,
    hard_cut: bool,
) -> u32 {
    drive(playlist, None, |pl, load| pl.play_last(hard_cut, load))
}

/// The engine raised a switch request: with a playlist connected it plays the next preset
/// (`projectm`'s connector). Returns whether a playlist took the request.
pub(crate) fn handle_switch_request(engine: *mut LacteaEngine, hard_cut: bool) -> bool {
    let Some(e) = (unsafe { engine.as_ref() }) else {
        return false;
    };
    let h = e.playlist_link.0;
    if h.is_null() {
        return false;
    }
    drive(h, Some(SWITCH_ATTEMPTS_PER_CALL), |pl, load| {
        pl.play_next(hard_cut, load)
    });
    true
}

/// Continue the retry loop a switch request left parked at its attempt limit (see [`SWITCH_ATTEMPTS_PER_CALL`]).
pub(crate) fn resume_retry(engine: *mut LacteaEngine) {
    let Some(e) = (unsafe { engine.as_ref() }) else {
        return;
    };
    let h = e.playlist_link.0;
    if h.is_null() {
        return;
    }
    drive(h, Some(SWITCH_ATTEMPTS_PER_CALL), |pl, load| {
        pl.resume(load)
    });
}

// ---------------------------------------------------------------------------------------------
// callbacks and memory
// ---------------------------------------------------------------------------------------------

/// `projectm_playlist_set_preset_switched_event_callback` (NULL removes it).
///
/// # Safety
/// `playlist` valid; the callback stays callable until replaced or the playlist is destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_set_preset_switched_event_callback(
    playlist: *mut LacteaPlaylist,
    callback: LacteaPlaylistSwitchedFn,
    user_data: *mut c_void,
) {
    with_pl(playlist, (), |p| {
        p.hooks.set(Hooks {
            switched: callback,
            switched_user: user_data,
            ..p.hooks.get()
        });
    });
}

/// `projectm_playlist_set_preset_switch_failed_event_callback` (NULL removes it).
///
/// # Safety
/// `playlist` valid; the callback stays callable until replaced or the playlist is destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_set_preset_switch_failed_event_callback(
    playlist: *mut LacteaPlaylist,
    callback: LacteaPlaylistSwitchFailedFn,
    user_data: *mut c_void,
) {
    with_pl(playlist, (), |p| {
        p.hooks.set(Hooks {
            failed: callback,
            failed_user: user_data,
            ..p.hooks.get()
        });
    });
}

/// `projectm_playlist_set_preset_load_event_callback` (NULL removes it): the host loads the presets.
///
/// # Safety
/// `playlist` valid; the callback stays callable until replaced or the playlist is destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_set_preset_load_event_callback(
    playlist: *mut LacteaPlaylist,
    callback: LacteaPlaylistLoadFn,
    user_data: *mut c_void,
) {
    with_pl(playlist, (), |p| {
        p.load = callback;
        p.load_user = user_data;
    });
}

/// `projectm_playlist_free_string`: frees a string returned by this API. NULL is ignored.
///
/// # Safety
/// `string` NULL or returned by `lactea_playlist_item`, not freed before.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_free_string(string: *mut c_char) {
    if !string.is_null() {
        drop(unsafe { CString::from_raw(string) });
    }
}

/// `projectm_playlist_free_string_array`: frees an array and its strings returned by
/// `lactea_playlist_items` or `lactea_playlist_get_filter`. NULL is ignored.
///
/// # Safety
/// `array` NULL or returned by one of those, not freed before.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lactea_playlist_free_string_array(array: *mut *mut c_char) {
    if array.is_null() {
        return;
    }
    let mut n = 0;
    while !unsafe { *array.add(n) }.is_null() {
        drop(unsafe { CString::from_raw(*array.add(n)) });
        n += 1;
    }
    drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(array, n + 1)) });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::engine;
    use crate::*;
    use std::ptr::null_mut;

    unsafe fn strings(array: *mut *mut c_char) -> Vec<String> {
        let mut out = Vec::new();
        let mut i = 0;
        while !unsafe { *array.add(i) }.is_null() {
            out.push(
                unsafe { CStr::from_ptr(*array.add(i)) }
                    .to_string_lossy()
                    .into_owned(),
            );
            i += 1;
        }
        out
    }

    unsafe fn items(h: *mut LacteaPlaylist) -> Vec<String> {
        let a = unsafe { lactea_playlist_items(h, 0, u32::MAX) };
        let v = unsafe { strings(a) };
        unsafe { lactea_playlist_free_string_array(a) };
        v
    }

    #[derive(Default)]
    struct Seen {
        switched: Vec<(bool, u32)>,
        failed: Vec<(String, String)>,
        loads: Vec<(u32, String, bool)>,
        requested: u32,
    }

    unsafe extern "C" fn on_switched(hard: bool, index: u32, user: *mut c_void) {
        unsafe { &mut *user.cast::<Seen>() }
            .switched
            .push((hard, index));
    }

    unsafe extern "C" fn on_failed(f: *const c_char, m: *const c_char, user: *mut c_void) {
        let (f, m) = unsafe { (CStr::from_ptr(f), CStr::from_ptr(m)) };
        unsafe { &mut *user.cast::<Seen>() }
            .failed
            .push((f.to_string_lossy().into(), m.to_string_lossy().into()));
    }

    unsafe extern "C" fn on_load(
        index: u32,
        f: *const c_char,
        hard: bool,
        user: *mut c_void,
    ) -> bool {
        let f = unsafe { CStr::from_ptr(f) }.to_string_lossy().into_owned();
        unsafe { &mut *user.cast::<Seen>() }
            .loads
            .push((index, f, hard));
        true
    }

    unsafe extern "C" fn on_requested(_hard: bool, user: *mut c_void) {
        unsafe { &mut *user.cast::<Seen>() }.requested += 1;
    }

    #[test]
    fn c_round_trip_without_an_engine() {
        unsafe {
            let h = lactea_playlist_create(null_mut());
            assert!(!h.is_null());
            let names = [c"/p/b.milk", c"/p/a.milk", c"/q/c.milk", c"/p/a.milk"];
            let ptrs: Vec<*const c_char> = names.iter().map(|n| n.as_ptr()).collect();
            assert_eq!(lactea_playlist_add_presets(h, ptrs.as_ptr(), 4, false), 3);
            lactea_playlist_sort(
                h,
                0,
                u32::MAX,
                LACTEA_PLAYLIST_SORT_FILENAME_ONLY,
                LACTEA_PLAYLIST_SORT_ASCENDING,
            );
            assert_eq!(items(h), ["/p/a.milk", "/p/b.milk", "/q/c.milk"]);
            lactea_playlist_sort(h, 0, u32::MAX, 7, 0);
            assert!(!lactea_last_error().is_null());
            assert_eq!(items(h).len(), 3);

            let one = lactea_playlist_item(h, 1);
            assert_eq!(CStr::from_ptr(one).to_str().unwrap(), "/p/b.milk");
            lactea_playlist_free_string(one);
            assert!(lactea_playlist_item(h, 9).is_null());
            assert!(lactea_playlist_insert_preset(
                h,
                c"/z/first.milk".as_ptr(),
                0,
                false
            ));
            assert!(lactea_playlist_remove_preset(h, 0));
            assert_eq!(lactea_playlist_remove_presets(h, 1, 9), 2);
            assert_eq!(lactea_playlist_size(h), 1);
            lactea_playlist_clear(h);
            assert_eq!(lactea_playlist_size(h), 0);

            let f = [c"-*c.milk".as_ptr()];
            lactea_playlist_set_filter(h, f.as_ptr(), 1);
            assert!(!lactea_playlist_add_preset(h, c"/q/c.milk".as_ptr(), false));
            let mut n = 0;
            let got = lactea_playlist_get_filter(h, &mut n);
            assert_eq!((n, strings(got)), (1, vec!["-*c.milk".to_string()]));
            lactea_playlist_free_string_array(got);
            lactea_playlist_set_filter(h, null_mut(), 0);
            assert!(lactea_playlist_add_preset(h, c"/q/c.milk".as_ptr(), false));
            lactea_playlist_set_filter(h, f.as_ptr(), 1);
            assert_eq!(lactea_playlist_apply_filter(h), 1);

            lactea_playlist_set_shuffle(h, true);
            assert!(lactea_playlist_get_shuffle(h));
            assert_eq!(lactea_playlist_get_retry_count(h), 500);
            lactea_playlist_set_retry_count(h, 3);
            assert_eq!(lactea_playlist_get_retry_count(h), 3);
            lactea_playlist_set_shuffle(h, false);

            // without an engine the switch only moves the position; a load callback sees the file
            // and its handling suppresses the switched event
            let mut seen = Seen::default();
            let user = (&raw mut seen).cast();
            assert_eq!(lactea_playlist_add_presets(h, ptrs.as_ptr(), 2, false), 2);
            lactea_playlist_set_preset_switched_event_callback(h, Some(on_switched), user);
            assert_eq!(lactea_playlist_play_next(h, true), 1);
            assert_eq!(seen.switched, [(true, 1)]);
            lactea_playlist_set_preset_load_event_callback(h, Some(on_load), user);
            assert_eq!(lactea_playlist_play_next(h, false), 0);
            assert_eq!(lactea_playlist_play_last(h, true), 1);
            assert_eq!(lactea_playlist_get_position(h), 1);
            assert_eq!(
                seen.loads,
                [
                    (0, "/p/b.milk".to_string(), false),
                    (1, "/p/a.milk".to_string(), true)
                ]
            );
            assert_eq!(seen.switched.len(), 1);
            lactea_playlist_destroy(h);
            assert_eq!(lactea_playlist_size(null_mut()), 0);
            assert!(lactea_playlist_item(null_mut(), 0).is_null());
        }
    }

    #[test]
    fn connected_playlist_loads_files_skips_broken_ones_and_follows_the_engine() {
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        let dir = std::env::temp_dir().join(format!("lactea-capi-playlist-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["a.milk", "b.milk"] {
            std::fs::write(dir.join(f), lactea::IDLE_PRESET).unwrap();
        }
        let missing = dir.join("missing.milk");
        let path = |p: &Path| CString::new(p.to_str().unwrap()).unwrap();
        unsafe {
            let mut seen = Seen::default();
            let user = (&raw mut seen).cast();
            let h = lactea_playlist_create(e);
            lactea_playlist_set_preset_switched_event_callback(h, Some(on_switched), user);
            lactea_playlist_set_preset_switch_failed_event_callback(h, Some(on_failed), user);
            lactea_set_switch_requested_callback(e, Some(on_requested), user);
            assert_eq!(
                lactea_playlist_add_path(h, path(&dir).as_ptr(), false, false),
                2
            );
            assert!(lactea_playlist_add_preset(
                h,
                path(&missing).as_ptr(),
                false
            ));
            assert_eq!(lactea_playlist_size(h), 3);

            // the missing file is dropped and the next one plays
            assert_eq!(lactea_playlist_set_position(h, 2, true), 0);
            assert_eq!(lactea_playlist_size(h), 2);
            assert_eq!(seen.switched, [(true, 0)]);
            assert!(seen.failed.is_empty());
            // a soft cut blends the loaded file in
            assert_eq!(lactea_playlist_play_next(h, false), 1);
            assert!((*e).engine.transition_info().is_some());

            // an engine switch request plays the next preset, not the host callback
            let mut s = std::mem::MaybeUninit::<LacteaSwitchSettings>::uninit();
            lactea_get_switch_settings(e, s.as_mut_ptr());
            let mut s = s.assume_init();
            (s.preset_duration, s.easter_egg, s.soft_cut_duration) = (1.0, 0.0, 0.0);
            assert_eq!(lactea_set_switch_settings(e, &s), LacteaStatus::Ok);
            assert_eq!(lactea_playlist_set_position(h, 0, true), 0);
            for frame in 0..90u32 {
                assert_eq!(
                    lactea_render(e, f64::from(frame) / 60.0, frame),
                    LacteaStatus::Ok
                );
            }
            assert_eq!(lactea_playlist_get_position(h), 1);
            assert_eq!(seen.requested, 0);
            assert!(!lactea_poll_switch_request(e, null_mut()));

            // all retries used up: the failure is reported, the item stays
            lactea_playlist_clear(h);
            assert!(lactea_playlist_add_preset(
                h,
                path(&missing).as_ptr(),
                false
            ));
            lactea_playlist_set_retry_count(h, 1);
            lactea_playlist_set_position(h, 0, true);
            assert_eq!(seen.failed.len(), 1);
            assert!(
                seen.failed[0].0.ends_with("missing.milk"),
                "{:?}",
                seen.failed
            );
            assert_eq!(lactea_playlist_size(h), 1);

            // the engine can go first; the playlist then just has no engine
            lactea_destroy(e);
            assert_eq!(lactea_playlist_set_position(h, 0, true), 0);
            lactea_playlist_destroy(h);
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Counts the loads it is asked for and declines them (the playlist loads the file itself).
    unsafe extern "C" fn count_load(
        _index: u32,
        _f: *const c_char,
        _hard: bool,
        user: *mut c_void,
    ) -> bool {
        unsafe { &mut *user.cast::<Seen>() }.requested += 1;
        false
    }

    #[test]
    fn a_render_call_makes_a_bounded_number_of_load_attempts() {
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        let dir = std::env::temp_dir().join(format!("lactea-capi-retry-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let good = dir.join("zz-good.milk");
        std::fs::write(&good, lactea::IDLE_PRESET).unwrap();
        unsafe {
            let mut seen = Seen::default();
            let user = (&raw mut seen).cast();
            let h = lactea_playlist_create(e);
            lactea_playlist_set_preset_load_event_callback(h, Some(count_load), user);
            lactea_playlist_set_preset_switch_failed_event_callback(h, Some(on_failed), user);
            for i in 0..40 {
                let missing =
                    CString::new(dir.join(format!("missing-{i:02}.milk")).to_str().unwrap())
                        .unwrap();
                assert!(lactea_playlist_add_preset(h, missing.as_ptr(), false));
            }
            let good = CString::new(good.to_str().unwrap()).unwrap();
            assert!(lactea_playlist_add_preset(h, good.as_ptr(), false));
            assert_eq!(lactea_playlist_size(h), 41);

            let mut s = std::mem::MaybeUninit::<LacteaSwitchSettings>::uninit();
            lactea_get_switch_settings(e, s.as_mut_ptr());
            let mut s = s.assume_init();
            (s.preset_duration, s.easter_egg, s.soft_cut_duration) = (1.0, 0.0, 0.0);
            assert_eq!(lactea_set_switch_settings(e, &s), LacteaStatus::Ok);
            lactea_playlist_set_position(h, 40, true);
            seen.requested = 0;

            // the display time runs out: 40 broken presets lie ahead, 500 retries are allowed
            let mut most = 0;
            for frame in 0..180u32 {
                seen.requested = 0;
                assert_eq!(
                    lactea_render(e, f64::from(frame) / 60.0, frame),
                    LacteaStatus::Ok
                );
                most = most.max(seen.requested);
            }
            assert!(most > 0, "the switch request never loaded anything");
            assert!(
                most <= SWITCH_ATTEMPTS_PER_CALL,
                "{most} loads in one render call"
            );
            // the loop continued across calls (more broken presets were dropped than one call may try) until the
            // working preset was reached; nothing was reported as failed
            assert!(
                lactea_playlist_size(h) < 41 - SWITCH_ATTEMPTS_PER_CALL,
                "{}",
                lactea_playlist_size(h)
            );
            assert_eq!(lactea_playlist_get_position(h), lactea_playlist_size(h) - 1);
            assert!(seen.failed.is_empty(), "{:?}", seen.failed);
            lactea_playlist_destroy(h);
            lactea_destroy(e);
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Destroys the engine (`user` is the engine) from inside the load callback and counts the calls.
    unsafe extern "C" fn destroy_engine_on_load(
        _index: u32,
        _f: *const c_char,
        _hard: bool,
        user: *mut c_void,
    ) -> bool {
        let (engine, calls) = unsafe { &mut *user.cast::<(*mut LacteaEngine, u32)>() };
        *calls += 1;
        unsafe { lactea_destroy(*engine) };
        false
    }

    #[test]
    fn a_load_callback_that_destroys_the_engine_ends_the_loading() {
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        unsafe {
            let mut state = (e, 0u32);
            let h = lactea_playlist_create(e);
            lactea_playlist_set_preset_load_event_callback(
                h,
                Some(destroy_engine_on_load),
                (&raw mut state).cast(),
            );
            for name in [c"/nope/a.milk", c"/nope/b.milk", c"/nope/c.milk"] {
                assert!(lactea_playlist_add_preset(h, name.as_ptr(), false));
            }
            lactea_playlist_play_next(h, true);
            // the engine is gone: nothing is loaded into it and the retry loop does not go on asking
            assert_eq!(state.1, 1);
            assert_eq!(lactea_playlist_size(h), 3);
            assert!((*h).engine.get().is_null());
            lactea_playlist_destroy(h);
        }
    }
    #[test]
    fn strings_that_are_not_utf8_are_rejected_not_mangled() {
        unsafe {
            let h = lactea_playlist_create(null_mut());
            let bad = c"/p/\xff.milk";
            assert!(!lactea_playlist_add_preset(h, bad.as_ptr(), false));
            let msg = CStr::from_ptr(crate::lactea_last_error()).to_string_lossy();
            assert!(msg.contains("UTF-8"), "{msg}");
            assert_eq!(lactea_playlist_add_path(h, bad.as_ptr(), true, false), 0);
            // one bad name rejects the whole batch: nothing is added
            let names = [c"/p/a.milk".as_ptr(), bad.as_ptr()];
            assert_eq!(lactea_playlist_add_presets(h, names.as_ptr(), 2, false), 0);
            lactea_playlist_set_filter(h, [bad.as_ptr()].as_ptr(), 1);
            assert_eq!(lactea_playlist_size(h), 0);
            let mut n = 9;
            let got = lactea_playlist_get_filter(h, &mut n);
            assert_eq!(n, 0, "a rejected filter list leaves the filter alone");
            lactea_playlist_free_string_array(got);
            lactea_playlist_destroy(h);
        }
    }

    /// Engine failed-load callback that renders a frame past the display time: the frame's switch request is
    /// answered by the connected playlist while the failed load that raised the callback is still being reported.
    unsafe extern "C" fn render_on_failure(
        _preset: *const c_char,
        _message: *const c_char,
        user: *mut c_void,
    ) {
        let (engine, calls) = unsafe { &mut *user.cast::<(*mut LacteaEngine, u32)>() };
        *calls += 1;
        if *calls == 1 {
            assert_eq!(
                unsafe { lactea_render(*engine, 100.0, 1) },
                LacteaStatus::Ok
            );
        }
    }

    #[test]
    fn an_engine_callback_inside_a_playlist_call_may_trigger_another_playlist_switch() {
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        let dir = std::env::temp_dir().join(format!("lactea-capi-reenter-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = |name: &str| CString::new(dir.join(name).to_str().unwrap()).unwrap();
        for f in ["a.milk", "b.milk"] {
            std::fs::write(dir.join(f), lactea::IDLE_PRESET).unwrap();
        }
        unsafe {
            let mut seen = Seen::default();
            let user = (&raw mut seen).cast();
            let mut state = (e, 0u32);
            let h = lactea_playlist_create(e);
            lactea_playlist_set_preset_switched_event_callback(h, Some(on_switched), user);
            lactea_set_switch_failed_callback(e, Some(render_on_failure), (&raw mut state).cast());
            for name in ["a.milk", "missing.milk", "b.milk"] {
                assert!(lactea_playlist_add_preset(h, path(name).as_ptr(), false));
            }
            let mut s = std::mem::MaybeUninit::<LacteaSwitchSettings>::uninit();
            lactea_get_switch_settings(e, s.as_mut_ptr());
            let mut s = s.assume_init();
            (s.preset_duration, s.easter_egg, s.soft_cut_duration) = (1.0, 0.0, 0.0);
            assert_eq!(lactea_set_switch_settings(e, &s), LacteaStatus::Ok);
            assert_eq!(lactea_playlist_set_position(h, 0, true), 0);
            seen.switched.clear();

            // `missing.milk` fails and is dropped, the list wraps and `a.milk` plays (position 0); the failure
            // callback then renders a frame whose request plays the next preset, `b.milk` (position 1), before
            // the call returns
            assert_eq!(lactea_playlist_play_next(h, true), 0);
            assert_eq!(state.1, 1);
            assert_eq!(lactea_playlist_get_position(h), 1);
            assert_eq!(lactea_playlist_size(h), 2);
            // the nested switch is reported first, then the outer one
            assert_eq!(seen.switched, [(false, 1), (true, 0)]);
            lactea_playlist_destroy(h);
            lactea_destroy(e);
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Engine failed-load callback that destroys the playlist whose call raised it.
    unsafe extern "C" fn destroy_playlist_on_failure(
        _preset: *const c_char,
        _message: *const c_char,
        user: *mut c_void,
    ) {
        let h = unsafe { &mut *user.cast::<*mut LacteaPlaylist>() };
        unsafe { lactea_playlist_destroy(std::mem::replace(h, null_mut())) };
    }

    #[test]
    fn a_playlist_destroyed_by_an_engine_callback_reports_nothing_more() {
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        unsafe {
            let mut seen = Seen::default();
            let user = (&raw mut seen).cast();
            let mut h = lactea_playlist_create(e);
            lactea_playlist_set_preset_switched_event_callback(h, Some(on_switched), user);
            lactea_playlist_set_preset_switch_failed_event_callback(h, Some(on_failed), user);
            lactea_playlist_set_retry_count(h, 1);
            assert!(lactea_playlist_add_preset(
                h,
                c"/nope/missing.milk".as_ptr(),
                false
            ));
            let playlist = h;
            lactea_set_switch_failed_callback(
                e,
                Some(destroy_playlist_on_failure),
                (&raw mut h).cast(),
            );
            lactea_playlist_play_next(playlist, true);
            assert!(h.is_null(), "the engine callback did not run");
            assert!(seen.failed.is_empty(), "{:?}", seen.failed);
            assert!(seen.switched.is_empty(), "{:?}", seen.switched);
            lactea_destroy(e);
        }
    }

    #[test]
    fn a_preset_the_host_loads_ends_a_parked_retry() {
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        unsafe {
            let mut seen = Seen::default();
            let h = lactea_playlist_create(e);
            for i in 0..40 {
                let missing = CString::new(format!("/nope/missing-{i:02}.milk")).unwrap();
                assert!(lactea_playlist_add_preset(h, missing.as_ptr(), false));
            }
            lactea_playlist_set_preset_load_event_callback(
                h,
                Some(count_load),
                (&raw mut seen).cast(),
            );
            // as from the event delivery of a render call, which leaves the rest of the loop for the next call
            (*e).outbox.delivering = true;
            assert!(handle_switch_request(e, true));
            (*e).outbox.delivering = false;
            assert_eq!(seen.requested, SWITCH_ATTEMPTS_PER_CALL);
            assert!((*e).outbox.retry_playlist);
            let idle = lactea::IDLE_PRESET;
            assert_eq!(
                lactea_load_preset(e, idle.as_ptr(), idle.len(), null_mut()),
                LacteaStatus::Ok
            );
            assert_eq!(lactea_render(e, 0.0, 0), LacteaStatus::Ok);
            assert_eq!(
                seen.requested, SWITCH_ATTEMPTS_PER_CALL,
                "the playlist loaded over the host's preset"
            );
            lactea_playlist_destroy(h);
            lactea_destroy(e);
        }
    }

    /// What a load callback that uses the engine and the playlist from inside a `play_*` saw.
    struct Nested {
        engine: *mut LacteaEngine,
        playlist: *mut LacteaPlaylist,
        loads: Vec<u32>,
        /// The playlist's size as read by the load callback, and the error that call set.
        inside: Option<(u32, String)>,
        failures: u32,
        /// `loads` when the failed-load callback ran.
        loads_at_failure: usize,
    }

    /// Fails a load on the engine and renders past the display time, then declines.
    unsafe extern "C" fn nested_load(
        index: u32,
        _f: *const c_char,
        _hard: bool,
        user: *mut c_void,
    ) -> bool {
        let user = user.cast::<Nested>();
        unsafe {
            (*user).loads.push(index);
            if (*user).loads.len() == 1 {
                let (e, h) = ((*user).engine, (*user).playlist);
                // an empty preset is an error: raises the engine's failed-load callback
                assert_ne!(
                    lactea_load_preset(e, null_mut(), 0, null_mut()),
                    LacteaStatus::Ok
                );
                assert_eq!(lactea_render(e, 100.0, 1), LacteaStatus::Ok);
                let size = lactea_playlist_size(h);
                let error = CStr::from_ptr(lactea_last_error()).to_string_lossy().into();
                assert_eq!(lactea_playlist_play_next(h, true), 0);
                lactea_playlist_destroy(h);
                (*user).inside = Some((size, error));
            }
        }
        false
    }

    unsafe extern "C" fn play_next_on_failure(
        _preset: *const c_char,
        _message: *const c_char,
        user: *mut c_void,
    ) {
        let user = user.cast::<Nested>();
        unsafe {
            (*user).failures += 1;
            (*user).loads_at_failure = (*user).loads.len();
            lactea_playlist_play_next((*user).playlist, true);
        }
    }

    /// Everything the load callback raises on the engine waits until the playlist is no longer borrowed.
    #[test]
    fn a_load_callback_may_fail_loads_and_render_on_the_engine() {
        let Some(e) = engine() else {
            eprintln!("skipping: no wgpu adapter");
            return;
        };
        let dir = std::env::temp_dir().join(format!("lactea-capi-nested-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        unsafe {
            let h = lactea_playlist_create(e);
            for f in ["a.milk", "b.milk", "c.milk"] {
                let path = dir.join(f);
                std::fs::write(&path, lactea::IDLE_PRESET).unwrap();
                let path = CString::new(path.to_str().unwrap()).unwrap();
                assert!(lactea_playlist_add_preset(h, path.as_ptr(), false));
            }
            let mut s = std::mem::MaybeUninit::<LacteaSwitchSettings>::uninit();
            lactea_get_switch_settings(e, s.as_mut_ptr());
            let mut s = s.assume_init();
            (s.preset_duration, s.easter_egg, s.soft_cut_duration) = (1.0, 0.0, 0.0);
            assert_eq!(lactea_set_switch_settings(e, &s), LacteaStatus::Ok);
            assert_eq!(lactea_playlist_set_position(h, 0, true), 0);

            let mut state = Nested {
                engine: e,
                playlist: h,
                loads: Vec::new(),
                inside: None,
                failures: 0,
                loads_at_failure: 0,
            };
            let user = (&raw mut state).cast();
            lactea_playlist_set_preset_load_event_callback(h, Some(nested_load), user);
            lactea_set_switch_failed_callback(e, Some(play_next_on_failure), user);
            // plays b; the failure is reported afterwards and its callback plays c. The frame asked for no switch.
            assert_eq!(lactea_playlist_play_next(h, true), 1);
            assert_eq!(state.loads, [1, 2]);
            assert_eq!((state.failures, state.loads_at_failure), (1, 1));
            assert_eq!(lactea_playlist_get_position(h), 2);
            // the handle refused the calls made inside the load callback, its destruction included
            let (size, error) = state.inside.take().unwrap();
            assert_eq!(size, 0);
            assert!(error.contains("load callback"), "{error}");
            assert_eq!(lactea_playlist_size(h), 3);
            lactea_playlist_destroy(h);
            lactea_destroy(e);
        }
        let _ = std::fs::remove_dir_all(dir);
    }
}
