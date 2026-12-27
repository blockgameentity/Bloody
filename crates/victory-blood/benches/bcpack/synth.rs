//! Packed BCPack streams made from the shipped models (no game data), for the bench and the parity tests.

use std::collections::VecDeque;

use victory_formats::bcpack::{Layout, Tables, schedule};

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as u32
    }
}

/// A symbol's bucket.
fn bucket(symbol: u8) -> usize {
    (8 - symbol.leading_zeros()) as usize
}

/// One lane's symbols as one fragment that resets the lane's state at its end. `narrow` = bits the alphabet is cut by.
fn fragment(t: &Tables, width: u8, narrow: u8, shape: u8, symbols: &[u8]) -> Vec<u8> {
    const LOW: u32 = 1 << 24;
    let (freq, start) = t.model(usize::from((width - narrow) * 16 + shape));
    let mut x = LOW;
    let mut bytes = Vec::new();
    for &s in symbols.iter().rev() {
        let b = bucket(s);
        let (f, first) = match s {
            0 => (freq[0] - 1, 1),
            s => (freq[b], start[b] + (u32::from(s) - (1 << (b - 1))) * freq[b]),
        };
        assert!(f > 0, "symbol {s} has no slot in model {width}-{narrow}/{shape}");
        while u64::from(x) >= u64::from(f) << 16 {
            bytes.push(x as u8);
            x >>= 8;
        }
        x = ((x / f) << 16) + x % f + first;
    }
    bytes.extend_from_slice(&x.to_le_bytes());
    bytes.reverse();
    let mut out = vec![narrow << 6 | 0x10 | shape];
    if bytes.len() > 256 {
        out[0] |= 0x20;
        let n = u16::try_from(bytes.len() - 257).expect("a fragment holds at most 65792 bytes");
        out.extend_from_slice(&n.to_le_bytes());
    } else {
        out.push((bytes.len() - 1) as u8);
    }
    out.extend(bytes);
    out
}

/// `blocks` blocks of BC number `bc`, their symbols drawn from the models of `shapes` (0 = near uniform, 15 = most
/// skewed), in fragments of `run` symbols (even). Every fourth fragment of a wide lane uses a smaller alphabet.
pub fn stream(t: &Tables, bc: u8, blocks: usize, shapes: std::ops::RangeInclusive<u8>, run: usize, seed: u64) -> Vec<u8> {
    let layout = Layout::of(bc, 16).expect("a known format");
    let (widths, per) = (layout.widths, layout.per);
    let mut rng = Rng(seed);
    let codes: Vec<usize> = (0..512).filter(|&c| t.bc7_code(c)).collect();
    let span = u32::from(shapes.end() - shapes.start()) + 1;
    let rows = blocks * per;
    let mut lanes = vec![vec![0u8; rows]; widths.len()];
    let mut queues: Vec<VecDeque<u8>> = Vec::new();
    for (j, lane) in lanes.iter_mut().enumerate() {
        let mut shape = shapes.start() + (rng.next() % span) as u8;
        // The mode lanes of BC6H and BC7 hold fixed codes: half of them the common one.
        let mode = matches!(bc, 6 | 7) && j == 15;
        if mode {
            // Any code may come up, so every bucket must have slots.
            let whole = |s: &u8| {
                let freq = t.model(usize::from(widths[j] * 16 + s)).0;
                freq[0] > 1 && freq[1..usize::from(widths[j]) + 2].iter().all(|&f| f > 0)
            };
            shape = (shape..16).chain(0..shape).find(whole).expect("a model with every symbol");
        }
        let mut queue = VecDeque::new();
        for (n, part) in lane.chunks_mut(run).enumerate() {
            let narrow = u8::from(!mode && widths[j] > 3 && n % 4 == 3);
            let (freq, start) = t.model(usize::from((widths[j] - narrow) * 16 + shape));
            for s in part.iter_mut() {
                let slot = 1 + rng.next() % 65535;
                let b = start[1..].iter().filter(|&&s| s <= slot).count();
                *s = if b == 0 { 0 } else { ((1 << (b - 1)) + (slot - start[b]) / freq[b]) as u8 };
            }
            if mode {
                for pair in part.chunks_mut(2) {
                    let code = if rng.next() & 1 == 0 { codes[0] } else { codes[rng.next() as usize % codes.len()] };
                    let pick = if bc == 7 { [(code & 31) as u8, (code >> 5) as u8] } else { [(rng.next() % 14) as u8, pair[0]] };
                    let n = pair.len();
                    pair.copy_from_slice(&pick[..n]);
                }
            }
            queue.extend(fragment(t, widths[j], narrow, shape, part));
        }
        // A lane that is done holds a spare symbol and asks for nothing more; else it would take the bytes of the others.
        let spare = [lane[rows - 1]; 4];
        queue.extend(fragment(t, widths[j], u8::from(!mode && widths[j] > 3 && ((rows - 1) / run) % 4 == 3), shape, &spare));
        queues.push(queue);
    }
    // Interleaved as the console's schedule takes the bytes.
    let mut out = Vec::new();
    let mut records = vec![0u8; rows * widths.len()];
    let size: usize = queues.iter().map(VecDeque::len).sum();
    let fetch = |j: usize| {
        let b = queues[j].pop_front().unwrap_or(0);
        assert!(out.len() < size + 4096, "a lane never ends: BC{bc} blocks {blocks} run {run} shapes {shapes:?} lane {j} size {size}");
        out.push(b);
        Some(b)
    };
    schedule(t, widths, per, blocks, fetch, &mut records).expect("a stream made here decodes");
    for (row, record) in records.chunks_exact(widths.len() * per).enumerate() {
        for (at, s) in record.iter().enumerate() {
            assert_eq!(*s, lanes[at / per][row * per + at % per], "BC{bc} block {row} symbol {at}");
        }
    }
    out
}
