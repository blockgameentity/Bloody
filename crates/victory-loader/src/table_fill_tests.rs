use super::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static SEEN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

extern "win64" fn note(block: u64, layout: u64, table: u64) {
    SEEN[0].store(block, Relaxed);
    SEEN[1].store(layout, Relaxed);
    SEEN[2].store(table, Relaxed);
    SEEN[3].fetch_add(1, Relaxed);
}

/// A function with the fills' prologue that answers `rcx + rdx + r8 + r9`
/// and restores what it pushed, as the title's do.
fn fake_function() -> memmap2::Mmap {
    let mut code = vec![
        0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, // pushes
        0x48, 0x83, 0xec, 0x28, // sub rsp, 0x28
        0x4c, 0x89, 0xc0, // mov rax, r8
        0x48, 0x01, 0xd0, // add rax, rdx
        0x48, 0x01, 0xc8, // add rax, rcx
        0x4c, 0x01, 0xc8, // add rax, r9
        0x48, 0x83, 0xc4, 0x28, // add rsp, 0x28
        0x5b, 0x5d, 0x5f, 0x5e, 0x41, 0x5c, 0x41, 0x5d, 0x41, 0x5e, 0x41, 0x5f, // pops
        0xc3,
    ];
    code.resize(4096, 0xcc);
    let mut m = memmap2::MmapMut::map_anon(4096).unwrap();
    m.copy_from_slice(&code);
    m.make_exec().unwrap()
}

#[test]
fn a_hooked_fill_tells_its_arguments_then_runs_as_before() {
    let f = fake_function();
    let base = f.as_ptr() as usize;
    let call: extern "win64" fn(u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(base) };
    assert_eq!(call(1, 20, 300, 4000), 4321, "before");
    let fills = [Fill { name: "fake", at: 0 }];
    // SAFETY: our own mapping; nothing runs it meanwhile.
    let done = unsafe { hook(base, 4096, &fills, note) };
    assert_eq!(done, vec![Patched::Done]);
    for k in 1..=3u64 {
        assert_eq!(call(k, 0x1_0000_0000, 0x7000_0000_0040, 9), k + 0x1_0000_0000 + 0x7000_0000_0040 + 9);
        assert_eq!(SEEN[0].load(Relaxed), k);
        assert_eq!(SEEN[1].load(Relaxed), 0x1_0000_0000);
        assert_eq!(SEEN[2].load(Relaxed), 0x7000_0000_0040);
    }
    assert_eq!(SEEN[3].load(Relaxed), 3, "one note per call");
}

#[test]
fn other_bytes_are_left_alone() {
    let mut m = memmap2::MmapMut::map_anon(4096).unwrap();
    m.fill(0x90);
    let f = m.make_exec().unwrap();
    let fills = [Fill { name: "fake", at: 0 }, Fill { name: "past", at: 4090 }];
    // SAFETY: our own mapping.
    let done = unsafe { hook(f.as_ptr() as usize, 4096, &fills, note) };
    assert!(matches!(done[0], Patched::Differs(_)));
    assert_eq!(done[1], Patched::Failed("outside the image"));
    assert!(f.iter().all(|&b| b == 0x90), "nothing written");
}
