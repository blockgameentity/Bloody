//! Cinematic bars and full-screen movies: our routines are run, with stand-ins for the title's.

use super::*;

const STOCK: f32 = 16.0 / 9.0;

fn output(width: u32, height: u32) -> Output {
    Output { width, height }
}

/// The share of the height one bar takes for a cutscene's picture.
fn top_bar(p: &Plan, picture: f32) -> f32 {
    (0.5 * (1.0 - f32s(p, data::BARS, 1)[0] / picture)).max(0.0)
}

#[test]
fn bars_shrink_or_go_on_a_wide_output() {
    let p = plan(WIDE);
    let load = edited(&p, BARS_TOP);
    assert_eq!(load.len(), 1);
    assert_eq!(load[0].mnemonic(), Mnemonic::Vbroadcastss);
    assert_eq!(load[0].ip_rel_memory_address(), (BLOCK + data::BARS) as u64);
    for picture in [STOCK, 1.85, 2.0, 2.35, 2.39, 2.4] {
        assert_eq!(top_bar(&p, picture), 0.0, "{picture}");
    }
    let (now, stock) = (top_bar(&p, 2.76), 0.5 * (1.0 - STOCK / 2.76));
    assert!(now > 0.05 && now < stock / 2.0, "{now} of {stock}");
    let wide = plan(output(2560, 1080));
    assert_eq!(top_bar(&wide, 2.39), 0.0);
}

#[test]
fn a_16_9_output_keeps_its_bars_and_movies() {
    let p = plan(output(2560, 1440));
    assert_eq!(f32s(&p, data::BARS, 3), [STOCK, STOCK, 1.75]);
    assert_eq!(f32s(&p, data::MOVIE_SCALE, 4), [1.0; 4]);
    assert_eq!(
        calls(&routine(&p, MOVIE_DRAW)),
        [0x3a1_ae00],
        "drawn once, as it was"
    );
}

#[test]
fn a_movie_keeps_its_shape_and_is_centred() {
    for (w, h) in [(3440, 1440), (2560, 1080), (3840, 1600), (2560, 1600)] {
        let scale = f32s(&plan(output(w, h)), data::MOVIE_SCALE, 4);
        let shape = scale[0] * w as f32 / (scale[1] * h as f32);
        assert!((shape - STOCK).abs() < 0.001, "{w}x{h}: {scale:?}");
        assert!(scale[0].max(scale[1]) == 1.0 && scale[2..] == [1.0, 1.0]);
    }
}

#[cfg(target_os = "linux")]
mod run {
    use super::super::super::install;
    use super::*;
    use crate::ultrawide::asm::Asm;
    use std::cell::RefCell;

    type Corner = [f32; 4];
    type Bars = extern "win64" fn(f32, f32) -> f32;
    type Colour = extern "win64" fn(f32, u32) -> u32;
    type Draw =
        extern "win64" fn(u32, u64, *mut Corner, *mut Corner, *mut Corner, *mut Corner, f32, u64);

    /// What the drawer reads of a movie: a pointer at +8, and at +514h whether a new frame waits.
    #[repr(C)]
    struct Movie {
        first: u64,
        info: *const [u8; 0x202],
        between: [u8; 0x504],
        pending: u8,
    }

    #[derive(Debug, PartialEq)]
    struct Drawn {
        handle: u32,
        second: u64,
        corners: [Corner; 4],
        opacity: f32,
        last: u64,
        pending: u8,
    }

    thread_local! {
        static MOVIE: RefCell<*mut Movie> = const { RefCell::new(std::ptr::null_mut()) };
        static DRAWN: RefCell<Vec<Drawn>> = const { RefCell::new(Vec::new()) };
    }

    extern "win64" fn movie(_handle: u32) -> *mut Movie {
        MOVIE.with_borrow(|m| *m)
    }

    #[allow(clippy::too_many_arguments)]
    extern "win64" fn draw(
        handle: u32,
        second: u64,
        a: *mut Corner,
        b: *mut Corner,
        c: *mut Corner,
        d: *mut Corner,
        opacity: f32,
        last: u64,
    ) {
        let movie = movie(handle);
        // SAFETY: the corners and the movie of the test below, which waits for this call.
        let (corners, pending) = unsafe {
            let pending = if movie.is_null() {
                0
            } else {
                std::mem::replace(&mut (*movie).pending, 0)
            };
            ([*a, *b, *c, *d], pending)
        };
        DRAWN.with_borrow_mut(|drawn| {
            drawn.push(Drawn {
                handle,
                second,
                corners,
                opacity,
                last,
                pending,
            })
        });
    }

    /// Makes the page of `at` ours to write and run, and puts `code` there.
    fn put(base: usize, at: usize, code: &[u8]) {
        let page = (base + at) & !0xfff;
        // SAFETY: pages inside the made-up image, which nothing else uses.
        unsafe {
            let rwx = libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC;
            assert_eq!(libc::mprotect(page as *mut _, 0x2000, rwx), 0);
            std::ptr::copy_nonoverlapping(code.as_ptr(), (base + at) as *mut u8, code.len());
        }
    }

    /// `mov rax, to ; jmp rax`
    fn far(to: usize) -> Vec<u8> {
        [&[0x48, 0xb8][..], &(to as u64).to_le_bytes(), &[0xff, 0xe0]].concat()
    }

    /// A made-up image with all patches in it.
    fn patched() -> memmap2::MmapMut {
        let mut image = memmap2::MmapMut::map_anon(IMAGE).expect("memory");
        let checked: Vec<Site> = sites::all()
            .into_iter()
            .map(|site| {
                let bytes = stock(site);
                image[site.at..site.at + site.len].copy_from_slice(&bytes);
                Site {
                    hash: victory_core::hash::hash(&bytes).to_hex().leak(),
                    ..site
                }
            })
            .collect();
        // SAFETY: our own memory, and nothing runs it yet.
        unsafe { install(image.as_ptr() as usize, IMAGE, WIDE, &checked) }.expect("patched");
        image
    }

    #[test]
    fn side_bars_are_measured_against_the_output_only_for_a_narrow_picture() {
        if !std::arch::is_x86_feature_detected!("avx") {
            return;
        }
        let image = patched();
        let base = image.as_ptr() as usize;
        let start = 0x191_4800;
        let mut enter = Asm::new(start);
        enter.hex("4883ec18").hex("c5f8113424"); // sub rsp, 18h ; vmovups [rsp], xmm6
        enter.hex("c5f828f1").hex("c5f828c8"); // vmovaps xmm6, xmm1 ; vmovaps xmm1, xmm0
        enter.to("e9", BARS_SIDE.at);
        put(base, start, enter.code());
        let mut leave = Asm::new(0);
        leave
            .hex("c5f828c6")
            .hex("c5f8103424")
            .hex("4883c418")
            .hex("c3");
        put(base, BARS_SIDE.at + BARS_SIDE.len, leave.code());
        // SAFETY: the code just put there, of this signature.
        let ratio: Bars = unsafe { std::mem::transmute(base + start) };
        let real = 3440f32 / 1440.0;
        for (picture, against) in [
            (4.0 / 3.0, real),
            (1.0, real),
            (STOCK, STOCK),
            (2.0, STOCK),
            (2.39, STOCK),
        ] {
            assert_eq!(ratio(picture, STOCK), against, "{picture}");
        }
    }

    #[test]
    fn vertices_are_black_only_when_asked() {
        if !std::arch::is_x86_feature_detected!("avx") {
            return;
        }
        let image = patched();
        let base = image.as_ptr() as usize;
        let start = 0x3a1_8200;
        let mut enter = Asm::new(start);
        enter.hex("4883ec18").hex("c5f8113424").hex("55"); // .. ; push rbp
        enter.hex("c5f828f0").hex("89d5"); // vmovaps xmm6, xmm0 ; mov ebp, edx
        enter.to("e9", MOVIE_COLOUR.at);
        put(base, start, enter.code());
        let mut leave = Asm::new(0);
        leave.hex("89e8").hex("5d").hex("c5f8103424"); // mov eax, ebp ; pop rbp ; ..
        leave.hex("4883c418").hex("c3");
        put(base, MOVIE_COLOUR.at + MOVIE_COLOUR.len, leave.code());
        // SAFETY: the code just put there, of this signature.
        let colour: Colour = unsafe { std::mem::transmute(base + start) };
        let black = f32s(&plan(WIDE), data::MOVIE_BLACK, 1)[0];
        for alpha in 0..=255u32 {
            let opacity = alpha as f32 / 255.0;
            // As the title: the opacity times 255, cut to an integer and shifted.
            let vertex = |opacity: f32| {
                let scaled = opacity * 255.0;
                colour(scaled, (scaled as i32 as u32) << 24)
            };
            assert_eq!(
                vertex(opacity) & 0xff_ffff,
                0x12_3456,
                "white for the title"
            );
            assert_eq!(vertex(opacity + black), alpha << 24, "black at {alpha}");
        }
    }

    #[test]
    fn an_opaque_movie_gets_black_behind_it_and_keeps_its_frame() {
        if !std::arch::is_x86_feature_detected!("avx") {
            return;
        }
        let image = patched();
        let base = image.as_ptr() as usize;
        let site = &image[MOVIE_DRAW.at..MOVIE_DRAW.at + MOVIE_DRAW.len];
        let stub = decode(site, MOVIE_DRAW.at)[0].near_branch_target() as usize;
        put(base, 0x5_1b60, &far(movie as *const () as usize));
        put(base, 0x3a1_ae00, &far(draw as *const () as usize));
        // SAFETY: our routine, called as the title calls it.
        let show: Draw = unsafe { std::mem::transmute(base + stub) };
        let full: [Corner; 4] = [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 1.0, 1.0],
        ];
        let side = 0.5 - 0.5 * STOCK / (3440.0 / 1440.0);
        for (clear, present) in [(0, true), (1, true), (0, false)] {
            let mut info = [0u8; 0x202];
            info[0x201] = clear;
            let mut playing = Movie {
                first: 0,
                info: &info,
                between: [0; 0x504],
                pending: 1,
            };
            assert_eq!(std::mem::offset_of!(Movie, pending), 0x514);
            let null = std::ptr::null_mut();
            MOVIE.set(if present { &raw mut playing } else { null });
            let [mut a, mut b, mut c, mut d] = full;
            show(
                7,
                0x11_2233_4455,
                &mut a,
                &mut b,
                &mut c,
                &mut d,
                0.5,
                0x66_7788_99aa,
            );
            let drawn = DRAWN.take();
            assert!(drawn.iter().all(|one| {
                (one.handle, one.second, one.last) == (7, 0x11_2233_4455, 0x66_7788_99aa)
                    && one.pending == u8::from(present)
            }));
            let backed = present && clear == 0;
            assert_eq!(drawn.len(), 1 + usize::from(backed));
            if backed {
                assert_eq!(drawn[0].corners, full);
                assert!(drawn[0].opacity > 2.5, "marked black");
            }
            let last = drawn.last().expect("the movie");
            assert_eq!(last.opacity, 0.5);
            for (now, was) in last.corners.iter().zip(&full) {
                let x = if was[0] == 0.0 { side } else { 1.0 - side };
                assert!((now[0] - x).abs() < 1e-6, "{now:?}");
                assert_eq!(now[1..], was[1..]);
            }
        }
    }
}
