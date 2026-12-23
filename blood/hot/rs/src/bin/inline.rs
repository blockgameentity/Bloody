use rustc_hash::FxHashMap;
use std::hint::black_box;
use std::time::Instant;
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// "op" and the number, written into a string that needs no heap up to 23 bytes.
#[derive(PartialEq, Eq)]
struct Name { bytes: [u8; 23], len: u8 }
impl std::hash::Hash for Name { fn hash<H: std::hash::Hasher>(&self, h: &mut H) { h.write(self.as_bytes()) } }
impl Name { fn len(&self) -> usize { self.len.into() } fn as_bytes(&self) -> &[u8] { &self.bytes[..self.len()] } }
fn name(mut i: u64) -> Name {
    let mut digits = [0u8; 20]; let mut at = 20;
    loop { at -= 1; digits[at] = b'0' + (i % 10) as u8; i /= 10; if i == 0 { break } }
    let mut n = Name { bytes: [0; 23], len: (22 - at) as u8 };
    n.bytes[..2].copy_from_slice(b"op"); n.bytes[2..22 - at].copy_from_slice(&digits[at..]); n
}

#[derive(Clone, Copy)]
struct Slot { address: u64, stride: u32, kind: u32, epoch: u64 }

const SEED: u64 = 88172645463325252;
fn next(s: &mut u64) -> u64 { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; *s }

#[inline(never)]
fn books(n: u64, keys: u64) -> u64 {
    let mut m: FxHashMap<u64, Slot> = FxHashMap::default();
    let mut s = SEED;
    let mut sum = 0u64;
    for i in 0..n {
        let k = (next(&mut s) % keys) << 8;
        if let Some(old) = m.get(&k) {
            sum = sum.wrapping_add(old.address.wrapping_add(old.epoch));
            if u64::from(old.stride) != i % 7 { m.insert(k, Slot { address: k + i, stride: (i % 7) as u32, kind: 1, epoch: i }); }
        } else {
            m.insert(k, Slot { address: k, stride: 0, kind: 0, epoch: i });
        }
    }
    sum.wrapping_add(m.len() as u64)
}

#[inline(never)]
fn hits(n: u64, keys: u64) -> u64 {
    let mut m: FxHashMap<u64, Slot> = FxHashMap::default();
    for k in 0..keys { m.insert(k << 8, Slot { address: k, stride: 1, kind: 2, epoch: 3 }); }
    let mut s = SEED;
    let mut sum = 0u64;
    for _ in 0..n { if let Some(x) = m.get(&((next(&mut s) % keys) << 8)) { sum += x.address } }
    sum
}

#[inline(never)]
fn lists(n: u64) -> u64 {
    let mut s = SEED;
    let mut sum = 0u64;
    for i in 0..n {
        let mut v: Vec<Slot> = vec![];
        for j in 0..next(&mut s) % 24 { v.push(Slot { address: s.wrapping_add(j), stride: 1, kind: 2, epoch: i }) }
        for x in &v { sum = sum.wrapping_add(x.address ^ x.epoch) }
    }
    sum
}

#[inline(never)]
fn names(n: u64) -> u64 {
    let mut m: FxHashMap<Name, u64> = FxHashMap::default();
    for i in 0..n { if i % 7 == 0 { m.insert(name(i), i); } }
    let mut sum = 0;
    for i in 0..n { if m.contains_key(&name(i)) { sum += i } }
    sum
}

#[inline(never)]
fn text(n: u64) -> u64 {
    let mut sum = 0;
    for i in 0..n { let t = name(i); sum += t.len() as u64 + u64::from(t.as_bytes()[t.len() - 1]) }
    sum
}

fn timed(name: &str, runs: u64, f: impl Fn() -> u64) {
    let (mut best, mut answer) = (u128::MAX, 0);
    for _ in 0..runs {
        let a = Instant::now();
        answer = black_box(f());
        best = best.min(a.elapsed().as_nanos());
    }
    println!("{name} {} {answer}", best / 1000);
}

fn main() {
    timed("books_4k", 40, || books(black_box(1000000), black_box(4000)));
    timed("books_200k", 15, || books(black_box(1000000), black_box(200000)));
    timed("hits_4k", 40, || hits(black_box(1000000), black_box(4000)));
    timed("hits_200k", 15, || hits(black_box(1000000), black_box(200000)));
    timed("lists", 20, || lists(black_box(300000)));
    timed("names", 40, || names(black_box(200000)));
    timed("text", 40, || text(black_box(500000)));
}
