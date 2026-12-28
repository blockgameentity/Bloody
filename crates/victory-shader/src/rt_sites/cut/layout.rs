//! Writes the query loop of each matched walk over its [E, end).

use super::asm::{self, EXEC, VCC};
use super::matcher::{Found, Matched};
use super::input::Commit;
use super::{Cut, Op, SLOT_SIZE_WORD};

/// Instructions being placed at a byte offset, with the carriers among them.
struct Block {
    at: usize,
    words: Vec<u32>,
    ops: Vec<(usize, Op)>,
}

impl Block {
    fn new(at: usize) -> Self {
        Self { at, words: Vec::new(), ops: Vec::new() }
    }

    fn here(&self) -> usize {
        self.at + 4 * self.words.len()
    }

    fn push(&mut self, w: u32) {
        self.words.push(w);
    }

    fn carry(&mut self, dst: u8, src: u8, op: Op) {
        self.ops.push((self.here(), op));
        self.words.extend(asm::carrier(dst, src, 0x5254_0000));
    }

    /// Reserves a forward branch; returns its index.
    #[allow(dead_code)]
    fn forward(&mut self) -> usize {
        self.push(asm::S_NOP);
        self.words.len() - 1
    }

    #[allow(dead_code)]
    fn land(&mut self, branch: usize, encode: fn(i32) -> u32) {
        self.words[branch] = encode((self.words.len() - branch - 1) as i32);
    }
}

struct Loop {
    head: Block,
    tail: Block,
}

fn site(f: &Found) -> Result<Loop, String> {
    let (temp, lane) = (f.temp, f.lanes.1);
    let (save, spin) = (u32::from(f.save.0), u32::from(f.save.1));
    let slot = u32::from(f.ray.slot);
    // The head ends at C, so its length is found first with a throwaway start.
    let head = |at: usize, out: usize, done: usize| {
        let mut b = Block::new(at);
        b.push(asm::v_mov(temp, asm::int(1)));
        b.push(asm::v_lshlrev(temp, asm::v(lane), temp));
        b.push(asm::v_and(temp, u32::from(f.lanes.0), temp));
        b.push(asm::v_cmp_ne_u32(asm::int(0), temp));
        b.words.extend(asm::s_load_x4(slot, u32::from(f.table.0), f.table.1 + SLOT_SIZE_WORD));
        b.push(asm::s_and_saveexec(save, VCC));
        let skip = |b: &mut Block, to: usize| {
            let next = b.here() + 4;
            b.push(asm::s_cbranch_execz((to as i64 - next as i64) as i32 / 4));
        };
        skip(&mut b, done);
        b.carry(temp, lane, Op::Begin(f.ray.clone()));
        b.push(asm::s_mov(spin, EXEC));
        let top = b.here();
        b.carry(temp, lane, Op::Proceed { capped: true });
        b.push(asm::v_cmp_ne_u32(asm::int(0), temp));
        b.push(asm::s_and(EXEC, EXEC, VCC));
        skip(&mut b, out);
        b.carry(f.t, lane, Op::CandidateT);
        for &v in &f.triangle {
            b.push(asm::v_mov(v, asm::int(1)));
        }
        for &s in &f.instance {
            b.push(asm::s_mov(u32::from(s), asm::int(1)));
        }
        for &s in &f.zero {
            b.push(asm::s_mov(u32::from(s), asm::int(0)));
        }
        (b, top)
    };
    let length = 4 * head(0, 0, 0).0.words.len();
    let at = f.body.0.checked_sub(length).filter(|&at| at >= f.entry).ok_or("no room before the body")?;
    let top = head(at, 0, 0).1;

    let mut tail = Block::new(f.body.1);
    tail.carry(temp, lane, Op::Confirm { decision: f.decision, commit: Commit::Eq(u32::MAX), terminate: true });
    let next = tail.here() + 4;
    tail.push(asm::s_branch((top as i64 - next as i64) as i32 / 4));
    let out = tail.here();
    tail.push(asm::s_mov(EXEC, spin));
    for &(reg, meaning) in f.outputs {
        tail.carry(reg, reg, Op::Output(meaning));
    }
    tail.carry(temp, lane, Op::Commit);
    let done = tail.here();
    tail.push(asm::s_mov(EXEC, save));
    if f.end < f.exit {
        let next = tail.here() + 4;
        tail.push(asm::s_branch((f.exit as i64 - next as i64) as i32 / 4));
    }
    if tail.here() > f.end {
        return Err("no room after the body".into());
    }
    let (head, _) = head(at, out, done);
    Ok(Loop { head, tail })
}

pub fn write(code: &[u8], found: &Matched) -> Result<Cut, String> {
    let mut cut = Cut { code: code.to_vec(), refused: found.refused.clone(), ..Cut::default() };
    let put = |code: &mut Vec<u8>, at: usize, words: &[u32]| {
        for (i, w) in words.iter().enumerate() {
            code[at + 4 * i..at + 4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
    };
    for f in &found.sites {
        let block = match site(f) {
            Ok(b) => b,
            Err(why) => {
                cut.refused.push((f.index, why));
                continue;
            }
        };
        let nops = |from: usize, to: usize| vec![asm::S_NOP; (to - from) / 4];
        put(&mut cut.code, f.entry, &nops(f.entry, block.head.at));
        for b in [&block.head, &block.tail] {
            put(&mut cut.code, b.at, &b.words);
            cut.ops.extend(b.ops.iter().cloned());
        }
        put(&mut cut.code, block.tail.here(), &nops(block.tail.here(), f.end));
        if let Some((at, reg)) = f.root {
            put(&mut cut.code, at, &[asm::s_mov(u32::from(reg), asm::int(1)), asm::S_NOP]);
        }
        cut.ops.extend(f.loads.iter().map(|&(at, w)| (at, Op::Candidate(w))));
        cut.ops.extend(f.own.iter().map(|&(at, source)| (at, Op::OwnLane { source })));
        cut.bodies.push(f.body);
        cut.wired.push(f.index);
    }
    if !cut.wired.is_empty() {
        cut.ops.extend(found.post.iter().map(|&(at, w)| (at, Op::Committed(w))));
    }
    Ok(cut)
}
