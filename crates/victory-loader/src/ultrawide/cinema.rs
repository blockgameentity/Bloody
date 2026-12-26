//! Cinematic bars and full-screen movies on an output wider than 16:9. Ours, not VI-Ultrawide's.

use super::plan::{Plan, data};
use super::sites::{BARS_SIDE, BARS_TOP, MOVIE_COLOUR, MOVIE_DRAW};

const STOCK: f64 = 16.0 / 9.0;
/// A picture this much wider than the output gets no bars: 2.39:1 and 2.4:1 on 3440x1440 (2.389:1)
/// would keep a hairline.
const NEAR: f64 = 1.015;
/// Added to a movie's opacity to ask for black in its shape. The opacity is an 8-bit vertex colour:
/// times 255 this is 512 (and a quarter against rounding), whose bits are shifted out.
const BLACK: f64 = 512.25 / 255.0;

pub fn plan(p: &mut Plan) {
    let aspect = f64::from(p.output.width) / f64::from(p.output.height);
    let wide = aspect > STOCK * 1.001;
    bars(p, aspect, wide);
    movies(p, aspect, wide);
}

/// A cutscene asks for a picture (2:1, 2.39:1), and the title puts `1 - 16:9 / picture` of the height
/// in bars, as if the output were 16:9: thick bars over a picture that already is as wide. With the
/// output's own ratio they shrink or go. The bars at the sides keep 16:9, or every shot that asks for
/// nothing would get some, but for a picture narrower than 16:9, whose sides are really empty.
fn bars(p: &mut Plan, aspect: f64, wide: bool) {
    let (top, side) = if wide {
        (aspect * NEAR, aspect)
    } else {
        (STOCK, STOCK)
    };
    p.set_f32(data::BARS, &[top, side, 1.75]);
    let [top, side, narrow] = [0, 4, 8].map(|at| p.of(data::BARS + at));
    p.redirect(BARS_TOP, top);
    p.hook(BARS_SIDE);
    p.asm.to("c5f82e0d", narrow).short("73", "keep"); // vucomiss xmm1, [1.75] ; jae
    p.asm.to("c5fa1035", side).label("keep"); // vmovss xmm6, [side]
    p.moved(BARS_SIDE);
    p.back(BARS_SIDE);
}

/// A full-screen movie is drawn from corner to corner of its target whatever the target's shape. Here
/// its four corners are pulled in to a centred 16:9 rectangle (all movies seen are 16:9). An opaque
/// movie is first drawn over the whole target in black, with the same opacity, so that what is behind
/// it does not show at the sides; one with transparency is an overlay and gets no such backing.
fn movies(p: &mut Plan, aspect: f64, wide: bool) {
    const DRAW: usize = 0x3a1_ae00;
    /// The movie of a handle, or null.
    const MOVIE: usize = 0x5_1b60;
    let x = (STOCK / aspect).min(1.0);
    let y = (aspect / STOCK).min(1.0);
    let y = if y > 0.999 { 1.0 } else { y };
    let x = if wide { x } else { 1.0 };
    p.set_f32(data::MOVIE_SCALE, &[x, y, 1.0, 1.0]);
    p.set_f32(data::MOVIE_CENTRE, &[0.5, 0.5, 0.0, 0.0]);
    p.set_f32(data::MOVIE_BLACK, &[BLACK, 511.0]);
    let scale = p.of(data::MOVIE_SCALE);
    let centre = p.of(data::MOVIE_CENTRE);
    let black = p.of(data::MOVIE_BLACK);

    let stub = p.asm.here();
    p.redirect(MOVIE_DRAW, stub);
    let a = &mut p.asm;
    // The call's arguments: ecx handle, rdx, r8 and r9 corners; on the stack, from +0A0h in our frame,
    // two more corners, the opacity and a pointer.
    a.hex("535657").hex("4883ec60"); // push rbx ; push rsi ; push rdi ; sub rsp, 60h
    a.hex("894c2440").hex("4889542448"); // mov [rsp+40h], ecx ; mov [rsp+48h], rdx
    a.hex("4c89c6").hex("4c89cf"); // mov rsi, r8 ; mov rdi, r9
    if x < 1.0 || y < 1.0 {
        a.to("e8", MOVIE).hex("4885c0").jump("0f84", "fit"); // call ; test rax, rax ; je
        a.hex("4889c3").hex("488b4008"); // mov rbx, rax ; mov rax, [rax+8]
        a.hex("4885c0").jump("0f84", "fit"); // test rax, rax ; je
        a.hex("80b80102000000").jump("0f85", "fit"); // cmp byte [rax+201h], 0 (transparency) ; jne
        // A draw takes the movie's new frame: give it back for the real one.
        a.hex("8a8314050000").hex("88442450"); // mov al, [rbx+514h] ; mov [rsp+50h], al
        a.hex("488b8424a0000000").hex("4889442420"); // mov rax, [rsp+0A0h] ; mov [rsp+20h], rax
        a.hex("488b8424a8000000").hex("4889442428"); // the same for +0A8h
        a.hex("c5fa108424b0000000").to("c5fa5805", black); // vmovss xmm0, [rsp+0B0h] ; vaddss
        a.hex("c5fa11442430"); // vmovss [rsp+30h], xmm0
        a.hex("488b8424b8000000").hex("4889442438"); // the same for +0B8h
        a.hex("8b4c2440").hex("488b542448"); // mov ecx, [rsp+40h] ; mov rdx, [rsp+48h]
        a.hex("4989f0").hex("4989f9").to("e8", DRAW); // mov r8, rsi ; mov r9, rdi ; call
        a.hex("8a442450").hex("888314050000"); // mov al, [rsp+50h] ; mov [rbx+514h], al
        a.label("fit");
    }
    // The four corners: load, about the centre, store. They are locals of the caller, read by no one after.
    for (pointer, load, store) in [
        ("", "c5f81006", "c5f81106"),                 // [rsi]
        ("", "c5f81007", "c5f81107"),                 // [rdi]
        ("488b8424a0000000", "c5f81000", "c5f81100"), // mov rax, [rsp+0A0h] ; [rax]
        ("488b8424a8000000", "c5f81000", "c5f81100"),
    ] {
        a.hex(pointer).hex(load);
        a.to("c5f85c05", centre).to("c5f85905", scale); // vsubps ; vmulps xmm0, xmm0, [..]
        a.to("c5f85805", centre).hex(store); // vaddps
    }
    for (from, to) in [("a0", "20"), ("a8", "28"), ("b0", "30"), ("b8", "38")] {
        a.hex("488b8424").hex(from).hex("000000"); // mov rax, [rsp+from]
        a.hex("48894424").hex(to); // mov [rsp+to], rax
    }
    a.hex("8b4c2440").hex("488b542448");
    a.hex("4989f0").hex("4989f9").to("e8", DRAW);
    a.hex("4883c460").hex("5f5e5bc3").end(); // add rsp, 60h ; pop rdi ; pop rsi ; pop rbx ; ret

    // `or ebp, 0FFFFFFh` makes the vertices white; xmm6 still is the opacity times 255.
    p.hook(MOVIE_COLOUR);
    p.asm.to("c5f82e35", black + 4).short("77", "black"); // vucomiss xmm6, [511.0] ; ja
    p.moved(MOVIE_COLOUR);
    p.asm.label("black");
    p.back(MOVIE_COLOUR);
}
