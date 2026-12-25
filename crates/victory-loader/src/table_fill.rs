//! A note at each of the title's descriptor-table fills
//! (game_scarlett_master.exe 1.0.2.1), for `VICTORY_TABLE_FILL_HOOK=1`.
//!
//! The title makes a transient table by one call, `fill(binding block,
//! layout, table)` (graphics +0x4d9efd0, async compute +0x4eec8e0), which
//! writes the table whole from the layout, whose `u16` at +8 is its slot count;
//! the bind of that table follows. Without the count the stamper reads up to
//! 256 slots until a slot is no record, which on the transient page means the
//! tables written before this one: ~54 slots stamped for a table of a few.
//! Function names, RVAs and the argument order are those of vodka
//! (skuza-oss/vodka, GPL-3.0: `apps/larp/src/hooks.rs`, `crates/larp-gpu/src/tablefill.rs`).
//!
//! Both functions start with the same 16 bytes of position-independent prologue
//! (eight pushes and `sub rsp, 0x28`, compared by hash as `boot_patches` does).
//! They are moved into a stub that first calls the host's `note(block, layout,
//! table)` (Win64, argument registers kept), then runs them and jumps back to
//! the function at +16; the function's start becomes `jmp [rip]` to the stub.

use crate::boot_patches::Patched;

/// A fill function: where, and the hash of its first [`MOVED`] bytes.
pub struct Fill {
    pub name: &'static str,
    pub at: usize,
}

/// Bytes of prologue moved into the stub (whole instructions).
pub const MOVED: usize = 16;
/// XXH3-128 of the prologue both functions start with.
pub const PROLOGUE_HASH: &str = "5d27021b8fbfcf4ae5bcb64ed5456d96";

pub const FILLS: [Fill; 2] = [
    Fill { name: "descriptor_table_fill", at: 0x4d9efd0 },
    Fill { name: "cctx_descriptor_table_fill_impl", at: 0x4eec8e0 },
];

/// The host function a stub calls: `(binding block, layout, table)`.
pub type Note = extern "win64" fn(u64, u64, u64);

/// The stub for a function at `entry` whose first [`MOVED`] bytes are `moved`.
pub fn stub_code(entry: usize, moved: &[u8; MOVED], note: Note) -> Vec<u8> {
    let mut code = vec![
        0x51, // push rcx
        0x52, // push rdx
        0x41, 0x50, // push r8
        0x41, 0x51, // push r9   (rsp is 16-aligned again after the next line)
        0x48, 0x83, 0xec, 0x28, // sub rsp, 0x28 (shadow space + 8)
        0x48, 0xb8, // mov rax, imm64
    ];
    code.extend_from_slice(&(note as usize as u64).to_le_bytes());
    code.extend_from_slice(&[
        0xff, 0xd0, // call rax
        0x48, 0x83, 0xc4, 0x28, // add rsp, 0x28
        0x41, 0x59, // pop r9
        0x41, 0x58, // pop r8
        0x5a, // pop rdx
        0x59, // pop rcx
    ]);
    code.extend_from_slice(moved);
    code.extend_from_slice(&jump_to(entry + MOVED));
    code
}

/// `jmp [rip+0]` with the target after it (14 bytes, no register touched).
fn jump_to(target: usize) -> [u8; 14] {
    let mut j = [0u8; 14];
    j[..6].copy_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
    j[6..].copy_from_slice(&(target as u64).to_le_bytes());
    j
}

/// Places the stubs for `fills` in the image of `size` bytes at `base`.
///
/// # Safety
/// The image is mapped and no thread runs its code yet.
#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
pub unsafe fn hook(base: usize, size: usize, fills: &[Fill], note: Note) -> Vec<Patched> {
    let use_fast = crate::table_fill_fast::fast_enabled();
    let use_stats = !use_fast && crate::table_fill_fast::stats_enabled();
    if use_fast || use_stats {
        crate::table_fill_fast::configure(base, note);
    }
    let mut block = match memmap2::MmapMut::map_anon(4096) {
        Ok(m) => m,
        Err(_) => return fills.iter().map(|_| Patched::Failed("no memory for the stubs")).collect(),
    };
    let stubs = block.as_ptr() as usize;
    let mut used = 0;
    let mut out = Vec::new();
    let mut wanted = Vec::new();
    for fill in fills {
        // SAFETY: the caller's image, mapped for `size` bytes.
        match unsafe { crate::code::matches(base, size, fill.at, MOVED, PROLOGUE_HASH) } {
            Err(crate::code::Mismatch::Outside) => out.push(Patched::Failed("outside the image")),
            Err(crate::code::Mismatch::Differs(found)) => out.push(Patched::Differs(found)),
            Ok(()) => {
                let entry = base + fill.at;
                let target = if use_fast && let Some(fast) = crate::table_fill_fast::fast_entry_for(fill.at) {
                    tracing::info!(site = %format_args!("{:#x}", fill.at), name = fill.name, "table fill fast AVX2 replacement enabled");
                    fast as usize
                } else {
                    let chosen_note = if use_stats {
                        crate::table_fill_fast::stats_note_for(fill.at).unwrap_or(note)
                    } else {
                        note
                    };
                    // SAFETY: checked inside the image above.
                    let moved: [u8; MOVED] = unsafe { *(entry as *const [u8; MOVED]) };
                    let code = stub_code(entry, &moved, chosen_note);
                    block[used..used + code.len()].copy_from_slice(&code);
                    let at = stubs + used;
                    used = (used + code.len()).next_multiple_of(16);
                    at
                };
                wanted.push((out.len(), entry, target));
                out.push(Patched::Done);
            }
        }
    }
    match block.make_exec() {
        // Leaked: the title calls the stubs for the life of the process.
        Ok(exec) => std::mem::forget(exec),
        Err(_) => return fills.iter().map(|_| Patched::Failed("the stubs could not be made executable")).collect(),
    }
    for (i, entry, stub) in wanted {
        let mut jump = jump_to(stub).to_vec();
        jump.resize(MOVED, 0xcc);
        // SAFETY: inside the image (checked); nothing runs it yet.
        if let Err(why) = unsafe { crate::code::write(entry, &jump) } {
            out[i] = Patched::Failed(why);
        }
    }
    for (fill, done) in fills.iter().zip(&out) {
        let at = format_args!("{:#x}", fill.at);
        match done {
            Patched::Done => tracing::info!(site = %at, name = fill.name, "table fill hook placed"),
            Patched::Differs(found) => tracing::warn!(site = %at, name = fill.name, found = %found, "table fill hook not placed: not the bytes expected (another build?)"),
            Patched::Failed(why) => tracing::warn!(site = %at, name = fill.name, why, "table fill hook not placed"),
            Patched::Off => {}
        }
    }
    out
}

#[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
#[path = "table_fill_tests.rs"]
mod tests;
