//! Detile throughput for the layouts streamed textures use (`Layout::detile`).
use victory_formats::texture::{Desc, Dimension, Layout, PipeConfig, Swizzle};

fn main() {
    divan::main();
}

fn desc(w: u32, h: u32, mips: u32, bpe: u32, block: u32, swizzle: Swizzle) -> Desc {
    Desc { dimension: Dimension::Tex2d, width: w, height: h, depth: 1, mips, element_bytes: bpe, block, samples: 1, swizzle }
}

fn run(b: divan::Bencher, d: Desc, xor: bool) {
    let mut l = Layout::new(&d).unwrap();
    if xor {
        l.configure_xor(PipeConfig::Pipes32Packers8);
    }
    let tiled = vec![0x5au8; l.size as usize];
    let m = l.mips[0];
    let pitch = m.width as usize * d.element_bytes as usize;
    let mut out = vec![0u8; pitch * m.height as usize];
    b.counter(divan::counter::BytesCount::new(out.len()))
        .bench_local(|| l.detile(&tiled, 0, 0, &mut out, pitch, 0).unwrap());
}

#[divan::bench]
fn bc7_2048_64kb_d(b: divan::Bencher) {
    run(b, desc(2048, 2048, 12, 16, 4, Swizzle::SW_64KB_D), false);
}
#[divan::bench]
fn bc7_2048_64kb_d_xor(b: divan::Bencher) {
    run(b, desc(2048, 2048, 12, 16, 4, Swizzle::SW_64KB_D_X), true);
}
#[divan::bench]
fn bc1_1024_64kb_s(b: divan::Bencher) {
    run(b, desc(1024, 1024, 11, 8, 4, Swizzle::SW_64KB_S), false);
}
#[divan::bench]
fn rgba8_1024_4kb_s(b: divan::Bencher) {
    run(b, desc(1024, 1024, 11, 4, 1, Swizzle::SW_4KB_S), false);
}
#[divan::bench]
fn rgba8_128_small(b: divan::Bencher) {
    run(b, desc(128, 128, 8, 4, 1, Swizzle::SW_64KB_D), false);
}

// The committed-texture mix of a game load (b10: heap-scan detiles, 3.2 MB mean,
// title layouts `0x100 | swizzle`): XOR modes as the console streams them.
#[divan::bench]
fn bc7_2048_64kb_s_xor(b: divan::Bencher) {
    run(b, desc(2048, 2048, 12, 16, 4, Swizzle::SW_64KB_S_X), true);
}
#[divan::bench]
fn bc7_2048_64kb_r_xor(b: divan::Bencher) {
    run(b, desc(2048, 2048, 12, 16, 4, Swizzle::SW_64KB_R_X), true);
}
#[divan::bench]
fn bc1_2048_4kb_s(b: divan::Bencher) {
    run(b, desc(2048, 2048, 12, 8, 4, Swizzle::SW_4KB_S), false);
}
#[divan::bench]
fn bc1_2048_4kb_s_xor(b: divan::Bencher) {
    run(b, desc(2048, 2048, 12, 8, 4, Swizzle::SW_4KB_S_X), true);
}
#[divan::bench]
fn rgba8_1024_64kb_r_xor(b: divan::Bencher) {
    run(b, desc(1024, 1024, 11, 4, 1, Swizzle::SW_64KB_R_X), true);
}
#[divan::bench]
fn rgba16f_512_64kb_s_xor(b: divan::Bencher) {
    run(b, desc(512, 512, 10, 8, 1, Swizzle::SW_64KB_S_X), true);
}
