//! Skipping the title's Bink movies (`VICTORY_SKIP_BINK`). The title's own
//! Bink DLL stays loaded and opens every movie as before, but a movie that is
//! skipped is put on its last frame before its first one is shown and no
//! frame of it is decoded, so the title's own end-of-movie check ends it at
//! once. Off unless asked for: `1` skips the movies that do not loop (logos,
//! intros), `all` those that loop too (menu backgrounds, which then stay
//! dark).
//! `boot` skips only the first movie the title opens, its boot logo. The
//! opening cutscene has movies of its own, shown over a flat green card in
//! the scene; skipping those leaves the card in the picture.
//!
//! Only the exports a player loop calls on an open movie are wrapped; they
//! all take the movie first and at most three integer or pointer arguments,
//! so a wrapper passes all four argument registers on unchanged. Opening,
//! frame buffers, sound and the decoding threads go straight to the DLL.
//! Each movie is looked at once, on the first of these calls for it, when
//! its looping flag is final (`BinkSetWillLoop` may change it after opening).
//!
//! Imports bound by the loader are wrapped ([`SkipMovies`]): those of the
//! executable and its DLLs at startup (beneath the FidelityFX interposer,
//! which only looks at its own DLL), and those of DLLs the title loads
//! later. Bink exports looked up with `GetProcAddress` are wrapped too,
//! whether the DLL was loaded by the host or mapped as a title image. They
//! are wrapped even when no movie is skipped, to tell frame generation that
//! a movie is being shown. Only the first Bink DLL's export address can be
//! wrapped; a second one is reported and left alone.
//!
//! Written by C-GDev (fork PR 613, 75fe122c; the idea from XCL PR #1053,
//! code written anew for VIctory's loader), as carried in
//! CuteBooty/victory-8gb; moved under `modules` for this tree.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::ffi::OsStr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};

use victory_loader::{ImportResolver, Provenance, Resolution};
use victory_pe::ImportSymbol;

/// Which movies are skipped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Mode {
    Off,
    /// Movies that play once.
    NotLooping,
    All,
    /// The first movie the title opens (the boot logo); every later one plays.
    Boot,
}

fn parse_mode(value: Option<&OsStr>) -> Mode {
    let Some(value) = value.and_then(OsStr::to_str) else {
        return Mode::Off;
    };
    match value.trim() {
        "" | "0" => Mode::Off,
        "1" => Mode::NotLooping,
        v if v.eq_ignore_ascii_case("all") => Mode::All,
        v if v.eq_ignore_ascii_case("boot") => Mode::Boot,
        v => {
            tracing::warn!(
                value = v,
                "VICTORY_SKIP_MOVIE: expected 1, all or boot; not skipping"
            );
            Mode::Off
        }
    }
}

/// The start of the player's movie structure (`HBINK` points at it).
#[repr(C)]
#[allow(dead_code)] // the layout; not every field is read
struct Movie {
    width: u32,
    height: u32,
    frames: u32,
    /// The frame shown now, from 1.
    frame_num: u32,
    last_frame_num: u32,
    frame_rate: u32,
    frame_rate_div: u32,
    read_error: u32,
    open_flags: u32,
}
const _: () = assert!(std::mem::offset_of!(Movie, open_flags) == 0x20);

/// `open_flags`: the movie starts over after its last frame.
const WILL_LOOP: u32 = 0x80;

/// The wrapped exports, in the order of [`WRAPPERS`].
const NAMES: [&str; 9] = [
    "BinkClose",
    "BinkWait",
    "BinkShouldSkip",
    "BinkDoFrame",
    "BinkDoFrameAsync",
    "BinkDoFrameAsyncMulti",
    "BinkDoFrameAsyncWait",
    "BinkNextFrame",
    "BinkGoto",
];
const CLOSE: usize = 0;

type Export = extern "win64" fn(*mut Movie, usize, usize, usize) -> usize;

const WRAPPERS: [Export; 9] = [
    close,
    wait,
    should_skip,
    do_frame,
    do_frame_async,
    do_frame_async_multi,
    do_frame_async_wait,
    next_frame,
    goto,
];

/// The DLL's own address of each wrapped export (0 until bound).
static ORIGINALS: [AtomicUsize; 9] = [const { AtomicUsize::new(0) }; 9];
/// The [`Mode`] the wrappers were bound with.
static MODE: AtomicU8 = AtomicU8::new(Mode::Off as u8);
/// Open movies seen so far, and whether each is skipped.
static MOVIES: Mutex<Option<HashMap<usize, bool>>> = Mutex::new(None);
/// Whether a movie was decided yet: the one that finds this false is the boot logo.
static FIRST_SEEN: AtomicBool = AtomicBool::new(false);

/// The address an import of `dll!name` found at `address` is bound to: a
/// wrapper for a wrapped Bink export (whether or not movies are skipped).
pub fn wrap(dll: &str, name: &str, address: usize) -> usize {
    wrap_with(mode(), dll, name, address)
}
/// The [`Mode`] this run asks for, read from the environment once.
///
/// `VICTORY_SKIP_MOVIE` first: it is the name `victory-soak --skip-movie`
/// sets, and a headless run has nothing to show a movie on. The older
/// `VICTORY_SKIP_BINK` still works for a hand-run boot.
fn mode() -> Mode {
    static FROM_ENV: OnceLock<Mode> = OnceLock::new();
    *FROM_ENV.get_or_init(|| {
        let asked = std::env::var_os("VICTORY_SKIP_MOVIE")
            .or_else(|| std::env::var_os("VICTORY_SKIP_BINK"));
        let mode = parse_mode(asked.as_deref());
        if mode != Mode::Off {
            tracing::info!(?mode, "Bink movies are skipped");
        }
        mode
    })
}
/// Says what this run will do with movies, once, at startup.
///
/// Whether an export is wrapped is decided per import, and a title that never
/// looks a Bink export up would never log anything -- so a run whose movies
/// were meant to be skipped and whose title is stuck before its first
/// `BinkWait` looks the same as one that was never asked. This makes the
/// setting visible in a report either way, and a value that is not `1`,
/// `all` or `boot` is reported at startup instead of at the first movie.
pub fn announce() {
    let mode = mode();
    let asked = std::env::var_os("VICTORY_SKIP_MOVIE")
        .or_else(|| std::env::var_os("VICTORY_SKIP_BINK"))
        .and_then(|v| v.to_str().map(str::to_owned));
    // Printed, not logged: a report keeps the child's output either way, and
    // this has to be visible in a run that sets the wrong value.
    println!(
        "movies         {mode:?} (asked: {})",
        asked.as_deref().unwrap_or("nothing")
    );
}

fn wrap_with(mode: Mode, dll: &str, name: &str, address: usize) -> usize {
    let is_bink = dll
        .get(..4)
        .is_some_and(|start| start.eq_ignore_ascii_case("bink"));
    if !is_bink || address == 0 {
        return address;
    }
    let Some(i) = NAMES.iter().position(|&n| n == name) else {
        return address;
    };
    // One Bink DLL: the wrappers call the first one's exports.
    let first = ORIGINALS[i].compare_exchange(0, address, Ordering::AcqRel, Ordering::Acquire);
    if first.is_err_and(|bound| bound != address) {
        tracing::warn!(dll, name, "a second Bink DLL: its movies are not skipped");
        return address;
    }
    MODE.store(mode as u8, Ordering::Relaxed);
    victory_gpu::set_skip_all_movies(mode == Mode::All);
    WRAPPERS[i] as usize
}

/// Calls the DLL's own export `i`.
fn forward(i: usize, movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    let address = ORIGINALS[i].load(Ordering::Acquire);
    // SAFETY: only a wrapper calls this, and a wrapper is only bound once
    // its original is stored; every wrapped export has this shape (see the
    // module comment).
    let original: Export = unsafe { std::mem::transmute::<usize, Export>(address) };
    original(movie, a, b, c)
}

fn movies() -> parking_lot::MutexGuard<'static, Option<HashMap<usize, bool>>> {
    MOVIES.lock()
}

/// Whether `mode` skips a movie that loops or not, `first` being the first one opened.
fn skips(mode: u8, looping: bool, first: bool) -> bool {
    match mode {
        m if m == Mode::All as u8 => true,
        m if m == Mode::NotLooping as u8 => !looping,
        m if m == Mode::Boot as u8 => first,
        _ => false,
    }
}

/// Whether `movie` is skipped, deciding it the first time; a skipped movie
/// is (kept) on its last frame.
fn skipped(movie: *mut Movie) -> bool {
    if movie.is_null() {
        return false;
    }
    let mode = MODE.load(Ordering::Relaxed);
    let mut movies = movies();
    let movies = movies.get_or_insert_with(HashMap::new);
    let skip = *movies.entry(movie as usize).or_insert_with(|| {
        // SAFETY: the title passes the handle the DLL opened; it points at
        // the movie structure, which starts with `Movie`.
        let m = unsafe { &*movie };
        let looping = m.open_flags & WILL_LOOP != 0;
        let skip = if m.frames > 0 {
            let first = !FIRST_SEEN.swap(true, Ordering::Relaxed);
            skips(mode, looping, first)
        } else {
            false
        };
        // The conversion draws of a skipped movie are left out (its planes were never
        // decoded); those of a movie that plays must run.
        if mode == Mode::Boot as u8 && m.frames > 0 {
            victory_gpu::set_skip_all_movies(skip);
        }
        // The movie is on screen from the first player call until BinkClose,
        // including skipped movies held on their last frame and long gaps
        // between wrapped calls. Keep frame generation off for all of it.
        #[cfg(windows)]
        victory_gpu::streamline::bink_movie_opened();
        tracing::info!(
            width = m.width,
            height = m.height,
            frames = m.frames,
            looping,
            skip,
            "Bink movie"
        );
        skip
    });
    if skip {
        // SAFETY: as above; the title reads these fields, the DLL does not
        // run for this movie any more (except to close it).
        unsafe {
            let frames = (*movie).frames;
            (*movie).frame_num = frames;
            (*movie).last_frame_num = frames;
        }
        // A skipped movie is held on its last frame. The wrapper returns
        // before the normal Bink sign below, so without this the frame
        // generation gate's bounded idle lease would expire while the last
        // frame (and its letterbox borders) is still on screen.
        #[cfg(windows)]
        victory_gpu::streamline::note_bink_movie();
    }
    skip
}

extern "win64" fn close(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    let closed = {
        let mut guard = movies();
        if let Some(map) = guard.as_mut() {
            let was_skipped = map.remove(&(movie as usize));
            let any_skipped = map.values().any(|&s| s);
            (was_skipped, any_skipped)
        } else {
            (None, false)
        }
    };
    if let (Some(was_skipped), any_skipped) = closed {
        if was_skipped && !any_skipped && MODE.load(Ordering::Relaxed) == Mode::Boot as u8 {
            victory_gpu::set_skip_all_movies(false);
        }
        #[cfg(windows)]
        victory_gpu::streamline::bink_movie_closed();
    }
    forward(CLOSE, movie, a, b, c)
}

/// Generates the wrapper of export `$i` (in [`NAMES`]): it answers
/// `$skipped` for a skipped movie and calls the DLL for any other.
macro_rules! wrapper {
    ($name:ident, $i:literal, $skipped:expr) => {
        extern "win64" fn $name(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
            if skipped(movie) {
                return $skipped;
            }
            // A movie frame is being shown or worked on: hold frame
            // generation off, even with VICTORY_SKIP_BINK=0.
            #[cfg(windows)]
            victory_gpu::streamline::note_bink_movie();
            forward($i, movie, a, b, c)
        }
    };
}

// No waiting for the frame's time; nothing to skip; decoding done at once
// (a started asynchronous decode is reported started and finished); no
// advancing or seeking off the last frame.
wrapper!(wait, 1, 0);
wrapper!(should_skip, 2, 0);
wrapper!(do_frame, 3, 0);
wrapper!(do_frame_async, 4, 1);
wrapper!(do_frame_async_multi, 5, 1);
wrapper!(do_frame_async_wait, 6, 1);
wrapper!(next_frame, 7, 0);
wrapper!(goto, 8, 0);

/// Resolves through `inner`, binding the title's Bink exports to the
/// wrappers above when `VICTORY_SKIP_BINK` asks for it.
pub struct SkipMovies<'a> {
    pub inner: &'a dyn ImportResolver,
}

impl ImportResolver for SkipMovies<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        match (self.inner.resolve(dll, symbol), symbol) {
            (
                Resolution::Found {
                    address,
                    provenance: Provenance::Title,
                },
                ImportSymbol::Name { name, .. },
            ) => Resolution::Found {
                address: wrap(dll, name, address),
                provenance: Provenance::Title,
            },
            (found, _) => found,
        }
    }
}

#[cfg(test)]
mod tests;
