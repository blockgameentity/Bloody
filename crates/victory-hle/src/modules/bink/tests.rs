use super::*;

#[test]
fn mode_values() {
    let mode = |v: &str| parse_mode(Some(OsStr::new(v)));
    assert_eq!(parse_mode(None), Mode::Off);
    assert_eq!(mode(""), Mode::Off);
    assert_eq!(mode("0"), Mode::Off);
    assert_eq!(mode("1"), Mode::NotLooping);
    assert_eq!(mode("all"), Mode::All);
    assert_eq!(mode(" ALL "), Mode::All);
    assert_eq!(mode("Boot"), Mode::Boot);
    assert_eq!(mode("yes"), Mode::Off);
}

#[test]
fn boot_skips_the_first_movie_only() {
    let boot = Mode::Boot as u8;
    assert!(skips(boot, false, true));
    assert!(!skips(boot, false, false), "a cutscene's movie plays");
    assert!(!skips(boot, true, false), "a menu's movie plays");
    assert!(skips(Mode::All as u8, true, false));
    assert!(skips(Mode::NotLooping as u8, false, false));
    assert!(!skips(Mode::NotLooping as u8, true, true));
    assert!(!skips(Mode::Off as u8, false, true));
}

static CALLS: AtomicUsize = AtomicUsize::new(0);
static CLOSED: AtomicUsize = AtomicUsize::new(0);

extern "win64" fn dll_wait(_: *mut Movie, _: usize, _: usize, _: usize) -> usize {
    CALLS.fetch_add(1, Ordering::Relaxed);
    7
}
extern "win64" fn dll_next(movie: *mut Movie, _: usize, _: usize, _: usize) -> usize {
    CALLS.fetch_add(1, Ordering::Relaxed);
    // SAFETY: the test's own movie.
    unsafe { (*movie).frame_num += 1 };
    0
}
extern "win64" fn dll_close(_: *mut Movie, _: usize, _: usize, _: usize) -> usize {
    CLOSED.fetch_add(1, Ordering::Relaxed);
    0
}

fn movie(frames: u32, open_flags: u32) -> Box<Movie> {
    Box::new(Movie {
        width: 1920,
        height: 1080,
        frames,
        frame_num: 1,
        last_frame_num: 0,
        frame_rate: 30,
        frame_rate_div: 1,
        read_error: 0,
        open_flags,
    })
}

// The wrappers' state is global, so all of it in one test.
#[test]
fn skips_movies_and_passes_the_rest_through() {
    let bind = |mode, dll: &str, name: &str, f: Export| -> Export {
        let address = wrap_with(mode, dll, name, f as usize);
        // SAFETY: either `f` or a wrapper of the same type.
        unsafe { std::mem::transmute::<usize, Export>(address) }
    };
    let dll = "Bink2Scarlett.dll";
    // Other DLLs and exports that are not wrapped stay as they are.
    assert_eq!(wrap_with(Mode::Off, "game.dll", "BinkWait", 0x1000), 0x1000);
    assert_eq!(wrap_with(Mode::Off, dll, "BinkGetRects", 0x1000), 0x1000);
    assert_eq!(wrap_with(Mode::Off, dll, "BinkWait", 0), 0);

    // Bink exports are wrapped even when movies are not skipped.
    let wait = bind(Mode::Off, dll, "BinkWait", dll_wait);
    let next = bind(Mode::NotLooping, dll, "BinkNextFrame", dll_next);
    let close = bind(Mode::NotLooping, dll, "BinkClose", dll_close);
    let do_async = bind(Mode::NotLooping, dll, "BinkDoFrameAsyncMulti", dll_wait);
    // The same wrapper now serves the not-skipping mode.
    bind(Mode::NotLooping, dll, "BinkWait", dll_wait);
    assert_ne!(wait as usize, dll_wait as *const () as usize);
    // A second Bink DLL keeps its own exports.
    assert_eq!(
        wrap_with(Mode::NotLooping, "bink2other.dll", "BinkWait", 0x2000),
        0x2000
    );

    // A movie that plays once is on its last frame at its first wait,
    // and stays there; the DLL is not called until it is closed.
    let mut intro = movie(300, 0);
    let intro_ptr: *mut Movie = &mut *intro;
    assert_eq!(wait(intro_ptr, 0, 0, 0), 0);
    assert_eq!((intro.frame_num, intro.last_frame_num), (300, 300));
    assert_eq!(do_async(intro_ptr, 0, 0, 0), 1);
    assert_eq!(next(intro_ptr, 0, 0, 0), 0);
    assert_eq!(intro.frame_num, 300);
    assert_eq!(CALLS.load(Ordering::Relaxed), 0);

    // A looping one plays.
    let mut menu = movie(120, WILL_LOOP);
    let menu_ptr: *mut Movie = &mut *menu;
    assert_eq!(wait(menu_ptr, 0, 0, 0), 7);
    next(menu_ptr, 0, 0, 0);
    assert_eq!(menu.frame_num, 2);
    assert_eq!(CALLS.load(Ordering::Relaxed), 2);

    close(intro_ptr, 0, 0, 0);
    close(menu_ptr, 0, 0, 0);
    assert_eq!(CLOSED.load(Ordering::Relaxed), 2);
    assert!(movies().as_ref().unwrap().is_empty());

    // With `all`, looping movies are skipped too (decided per movie,
    // when it is first seen).
    bind(Mode::All, dll, "BinkWait", dll_wait);
    let mut menu = movie(120, WILL_LOOP);
    let menu_ptr: *mut Movie = &mut *menu;
    assert_eq!(wait(menu_ptr, 0, 0, 0), 0);
    assert_eq!(menu.frame_num, 120);
    close(menu_ptr, 0, 0, 0);
    // With `boot`, a zero-frame open must not consume the first-movie slot,
    // skipping the first real movie sets skip_all_movies, and closing it clears it.
    FIRST_SEEN.store(false, Ordering::Relaxed);
    bind(Mode::Boot, dll, "BinkWait", dll_wait);
    let mut empty = movie(0, 0);
    let empty_ptr: *mut Movie = &mut *empty;
    assert_eq!(wait(empty_ptr, 0, 0, 0), 7);
    assert!(!victory_gpu::skip_all_movies());
    close(empty_ptr, 0, 0, 0);

    let mut boot_logo = movie(450, 0);
    let boot_ptr: *mut Movie = &mut *boot_logo;
    assert_eq!(wait(boot_ptr, 0, 0, 0), 0);
    assert_eq!(boot_logo.frame_num, 450);
    assert!(victory_gpu::skip_all_movies());
    // A zero-frame open while the boot logo is open must not clobber skip_all_movies.
    let mut empty2 = movie(0, 0);
    let empty2_ptr: *mut Movie = &mut *empty2;
    assert_eq!(wait(empty2_ptr, 0, 0, 0), 7);
    assert!(victory_gpu::skip_all_movies());
    close(empty2_ptr, 0, 0, 0);
    assert!(victory_gpu::skip_all_movies());
    // Closing the skipped boot movie restores conversion draws before the next movie opens.
    close(boot_ptr, 0, 0, 0);
    assert!(!victory_gpu::skip_all_movies());

    let mut overlay = movie(217, 0);
    let overlay_ptr: *mut Movie = &mut *overlay;
    assert_eq!(wait(overlay_ptr, 0, 0, 0), 7);
    assert_eq!(overlay.frame_num, 1);
    assert!(!victory_gpu::skip_all_movies());
    close(overlay_ptr, 0, 0, 0);
    // A null handle (a failed open) goes to the DLL.
    assert_eq!(wait(std::ptr::null_mut(), 0, 0, 0), 7);
}
