//! Reuse the draw-coverage timeline and staging buffers for compute graph samples.
//! A tagged copy ties the sample to submission order even when lists record in parallel.
use super::*;

pub(super) fn record(this: This, push: fn(This, Command), hash: String, mut parts: Vec<skin_inputs::Part>) {
    let Some(queue) = crate::record::shared() else { return };
    let tag = skin_inputs::place(&mut parts, 0).next_multiple_of(16);
    if tag == 0 || tag + 16 > CHUNK {
        return;
    }
    let sample = |chunk, base| {
        let mut graph = parts.clone();
        for p in &mut graph {
            p.at += base;
        }
        Sample {
            graph, skin: None, chunk, color: None, depth: None, first: false,
            draw: String::new(), label: hash, tables: String::new(),
        }
    };
    let Some((id, chunk, base)) = keep(queue, tag, sample) else { return };
    let dst = chunk.staging().buffer();
    for p in &parts {
        let mut dst_offset = base + p.at;
        for &(src, src_offset, size) in &p.pieces {
            push(this, Command::CopyMemory(MemoryCopy { src: handles::buffer(src), src_offset, dst, dst_offset, size, note: 0 }));
            dst_offset += size;
        }
    }
    let at = base + tag;
    push(this, Command::CopyMemory(MemoryCopy { src: dst, src_offset: at, dst, dst_offset: at + 8, size: 8, note: NOTE | id }));
}
