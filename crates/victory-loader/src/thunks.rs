//! Stubs for imports nobody implements yet.
//!
//! Each unresolved import gets 32 bytes of generated code:
//!
//! ```text
//! mov rdi, <&'static ImportSite>   ; 48 BF imm64
//! mov rax, <unimplemented_import>  ; 48 B8 imm64
//! jmp rax                          ; FF E0
//! ```
//!
//! `rdi` and not `rcx`: the stub is reached by title code running on *this*
//! host, so it continues in the host's own calling convention. On x86-64
//! Linux that is SysV, whose first argument register is `rdi`; `rcx` is first
//! on Windows (Win64), which is where this file came from. A stub that loaded
//! `rcx` left the handler reading whatever the title had in `rdi` as a
//! pointer to its `ImportSite` — a fault inside the counter, several frames
//! into the title's first import call.
//!
//! The jump keeps the title's return address on the stack, so the handler
//! returns straight to the caller. Bring-up then shows exactly which API to
//! implement next, rather than failing at load time.
//!
//! The code itself is the same bytes on every host — it is x86-64, which is
//! what the title is — and the only platform-specific part is asking the host
//! for executable memory, which `memmap2` does on both Windows and Linux. So
//! there is one implementation of this, here, rather than one per platform.

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, bail};

/// What an unimplemented import does when called.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UnimplementedPolicy {
    /// Log, break into an attached debugger, then abort. The default:
    /// silently continuing usually crashes later and further from the cause.
    #[default]
    Trap,
    /// Log once per import and return 0. Useful to push through bring-up.
    ReturnZero,
}

/// Identifies one unresolved import. Leaked: lives as long as the process.
#[derive(Debug)]
pub struct ImportSite {
    /// The DLL the import came from, as the title names it.
    pub dll: String,
    /// The symbol, by name or `#ordinal`.
    pub symbol: String,
    /// What a call does.
    pub policy: UnimplementedPolicy,
    /// How many times it has been called.
    pub calls: AtomicU64,
}

static UNIMPLEMENTED_CALLS: AtomicU64 = AtomicU64::new(0);

/// The stub block's range, so a fault can say whether it landed in one.
///
/// A crash inside a stub is *our* bug (a bad site pointer, a truncated stub);
/// a crash just outside one is the title jumping to an address that was never
/// a function. The two have the same signature in a report, so the range is
/// recorded and reported.
static STUBS: parking_lot::RwLock<Option<(usize, usize)>> = parking_lot::RwLock::new(None);

/// Whether `address` is inside the import stubs this process emitted.
pub fn in_stubs(address: usize) -> bool {
    STUBS
        .read()
        .ok()
        .and_then(|range| *range)
        .is_some_and(|(start, end)| (start..end).contains(&address))
}

/// Total number of calls that reached an unimplemented-import stub.
pub fn unimplemented_call_count() -> u64 {
    UNIMPLEMENTED_CALLS.load(Ordering::Relaxed)
}

/// The stub's body: one `extern "system"` function every thunk jumps to.
///
/// The generated stub's `mov rdi, site` puts the site in the first-argument
/// register of the host's own convention (SysV on x86-64 Linux, Win64 on
/// Windows, which `extern "system"` names), so the signature here is the one
/// the stub actually calls: one pointer, one integer back.
extern "system" fn unimplemented_import(site: &'static ImportSite) -> u64 {
    UNIMPLEMENTED_CALLS.fetch_add(1, Ordering::Relaxed);
    let previous = site.calls.fetch_add(1, Ordering::Relaxed);
    match site.policy {
        UnimplementedPolicy::ReturnZero => {
            if previous == 0 {
                tracing::warn!(dll = %site.dll, symbol = %site.symbol, "unimplemented import called, returning 0");
            }
            0
        }
        UnimplementedPolicy::Trap => {
            tracing::error!(dll = %site.dll, symbol = %site.symbol, "unimplemented import called");
            // Into the crash log too: the abort below ends the process
            // without running the handlers that write it.
            let (dll, symbol) = (&site.dll, &site.symbol);
            let text = format!("VIctory: unimplemented import {dll}!{symbol} called");
            crate::crash_log::log_crash(&text);
            break_into_debugger();
            std::process::abort();
        }
    }
}

/// Breaks into an attached debugger, when there is one, on the host this was
/// compiled for.
fn break_into_debugger() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Diagnostics::Debug::{DebugBreak, IsDebuggerPresent};
        // SAFETY: plain Win32 calls without preconditions.
        unsafe {
            if IsDebuggerPresent() != 0 {
                DebugBreak();
            }
        }
    }
    #[cfg(not(windows))]
    {
        // A debugger that wants the process stopped has already attached to
        // the abort below; there is no portable way to raise the break.
    }
}


/// The tracing trampoline's template, assembled by the compiler.
///
/// Written as assembly with symbolic registers rather than as hand-computed
/// bytes: encoding `mov [rsp+n], rcx` by arithmetic is how the first three
/// attempts at this went wrong. The two immediates below are placeholders
/// that `emit_trace` patches in afterwards -- the site pointer and the real
/// export's address.
///
/// The spilling is what makes it invisible to the caller: the title's Win64
/// convention puts arguments in rcx, rdx, r8, r9 and xmm0-3, and any of them
/// could be live. xmm0-15 are saved because some exports take them, and the
/// call to `trace_enter` clobbers all volatile state. The forward is a `jmp`
/// so the title's return address stays where its own `call` left it.
#[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
::core::arch::global_asm!(
    concat!(
        ".text\n.p2align 4\n.globl victory_trace_stub\nvictory_trace_stub:\n",
        "subq $0x148, %rsp\n",
        "movq %rcx, 0x00(%rsp)\n",
        "movq %rdx, 0x08(%rsp)\n",
        "movq %r8,  0x10(%rsp)\n",
        "movq %r9,  0x18(%rsp)\n",
        "movq %rax, 0x20(%rsp)\n",
        "movq %r10, 0x28(%rsp)\n",
        "movq %r11, 0x30(%rsp)\n",
        "movdqu %xmm0,  0x40(%rsp)\n",
        "movdqu %xmm1,  0x50(%rsp)\n",
        "movdqu %xmm2,  0x60(%rsp)\n",
        "movdqu %xmm3,  0x70(%rsp)\n",
        "movdqu %xmm4,  0x80(%rsp)\n",
        "movdqu %xmm5,  0x90(%rsp)\n",
        "movdqu %xmm6,  0xa0(%rsp)\n",
        "movdqu %xmm7,  0xb0(%rsp)\n",
        "movdqu %xmm8,  0xc0(%rsp)\n",
        "movdqu %xmm9,  0xd0(%rsp)\n",
        "movdqu %xmm10, 0xe0(%rsp)\n",
        "movdqu %xmm11, 0xf0(%rsp)\n",
        "movdqu %xmm12, 0x100(%rsp)\n",
        "movdqu %xmm13, 0x110(%rsp)\n",
        "movdqu %xmm14, 0x120(%rsp)\n",
        "movdqu %xmm15, 0x130(%rsp)\n",
        "movabsq $0x1111111111111111, %rdi\n",
        "movabsq $0x2222222222222222, %rax\n",
        "callq *%rax\n",
"movdqu 0x40(%rsp),  %xmm0\n",
        "movdqu 0x50(%rsp),  %xmm1\n",
        "movdqu 0x60(%rsp),  %xmm2\n",
        "movdqu 0x70(%rsp),  %xmm3\n",
        "movdqu 0x80(%rsp),  %xmm4\n",
        "movdqu 0x90(%rsp),  %xmm5\n",
        "movdqu 0xa0(%rsp),  %xmm6\n",
        "movdqu 0xb0(%rsp),  %xmm7\n",
        "movdqu 0xc0(%rsp),  %xmm8\n",
        "movdqu 0xd0(%rsp),  %xmm9\n",
        "movdqu 0xe0(%rsp),  %xmm10\n",
        "movdqu 0xf0(%rsp),  %xmm11\n",
        "movdqu 0x100(%rsp), %xmm12\n",
        "movdqu 0x110(%rsp), %xmm13\n",
        "movdqu 0x120(%rsp), %xmm14\n",
        "movdqu 0x130(%rsp), %xmm15\n",
        "movq 0x00(%rsp), %rcx\n",
        "movq 0x08(%rsp), %rdx\n",
        "movq 0x10(%rsp), %r8\n",
        "movq 0x18(%rsp), %r9\n",
        "movq 0x20(%rsp), %rax\n",
        "addq $0x148, %rsp\n",
        "movabsq $0x3333333333333333, %rax\n",
        "jmpq *%rax\n",
    ),
    options(att_syntax)
);

/// The template's bytes, so `emit_trace` can patch its three immediates.
#[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
unsafe extern "C" {
    fn victory_trace_stub();
}

/// One bound import, recorded so a trampoline can report it.
#[derive(Debug)]
pub struct TraceSite {
    /// `dll!symbol`, leaked: lives for the process.
    pub name: &'static str,
    /// Where the export really is.
    pub target: usize,
}

/// The calls made so far, as a fixed ring: written out at exit.
///
/// Recorded through a lock-free index rather than a file handle: the earlier
/// version opened and closed the trace file per call and took a mutex each
/// time, which was slow enough to move the boot onto a different path than
/// the untraced one. A trace that changes what it observes is not a trace.
static CALLS: [std::sync::atomic::AtomicUsize; TRACE_DEPTH] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; TRACE_DEPTH];
static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How many calls the ring keeps before it wraps.
pub const TRACE_DEPTH: usize = 256;

/// Records one traced call. A relaxed increment and a relaxed store: no lock,
/// no syscall, and nothing the title can observe.
pub(crate) extern "C" fn trace_enter(site: &'static TraceSite) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TRACE_CALLS").is_some()) {
        return;
    }
    let slot = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    CALLS[slot % TRACE_DEPTH]
        .store(site as *const TraceSite as usize, std::sync::atomic::Ordering::Relaxed);
}

/// Writes the recorded calls to `target/calls.txt`, oldest first.
pub fn write_trace() {
    let next = NEXT.load(std::sync::atomic::Ordering::Relaxed);
    if next == 0 {
        return;
    }
    use std::io::Write;
    let Ok(mut f) = std::fs::File::create("target/calls.txt") else {
        return;
    };
    let from = next.saturating_sub(TRACE_DEPTH);
    for i in from..next {
        let at = CALLS[i % TRACE_DEPTH].load(std::sync::atomic::Ordering::Relaxed);
        if at != 0 {
            // SAFETY: only `trace_enter` stores here, and each one is a leaked
            // `TraceSite` that lives for the process.
            let site = unsafe { &*(at as *const TraceSite) };
            let _ = writeln!(f, "{}", site.name);
        }
    }
}
/// The template's bytes, as data the emitter can copy.
///
/// Emitted into `.rodata` by the assembler -- the same instructions as the
/// executable `victory_trace_stub`, but readable as an array so the emitter
/// can patch its three placeholders. Keeping the instruction text here and
/// copying it is deliberate: a hand-encoded `mov` is what went wrong three
/// times before, so the assembler writes these bytes, not arithmetic.
#[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
::core::arch::global_asm!(
    ".section .rodata\n.p2align 4\n.globl victory_trace_template\nvictory_trace_template:\n\
subq $0x148, %rsp\n\
movq %rcx, 0x00(%rsp)\n\
movq %rdx, 0x08(%rsp)\n\
movq %r8,  0x10(%rsp)\n\
movq %r9,  0x18(%rsp)\n\
movq %rax, 0x20(%rsp)\n\
movq %r10, 0x28(%rsp)\n\
movq %r11, 0x30(%rsp)\n\
movdqu %xmm0,  0x40(%rsp)\n\
movdqu %xmm1,  0x50(%rsp)\n\
movdqu %xmm2,  0x60(%rsp)\n\
movdqu %xmm3,  0x70(%rsp)\n\
movdqu %xmm4,  0x80(%rsp)\n\
movdqu %xmm5,  0x90(%rsp)\n\
movdqu %xmm6,  0xa0(%rsp)\n\
movdqu %xmm7,  0xb0(%rsp)\n\
movdqu %xmm8,  0xc0(%rsp)\n\
movdqu %xmm9,  0xd0(%rsp)\n\
movdqu %xmm10, 0xe0(%rsp)\n\
movdqu %xmm11, 0xf0(%rsp)\n\
movdqu %xmm12, 0x100(%rsp)\n\
movdqu %xmm13, 0x110(%rsp)\n\
movdqu %xmm14, 0x120(%rsp)\n\
movdqu %xmm15, 0x130(%rsp)\n\
movabsq $0x1111111111111111, %rdi\n\
movabsq $0x2222222222222222, %rax\n\
callq *%rax\n\
movdqu 0x40(%rsp),  %xmm0\n\
movdqu 0x50(%rsp),  %xmm1\n\
movdqu 0x60(%rsp),  %xmm2\n\
movdqu 0x70(%rsp),  %xmm3\n\
movdqu 0x80(%rsp),  %xmm4\n\
movdqu 0x90(%rsp),  %xmm5\n\
movdqu 0xa0(%rsp),  %xmm6\n\
movdqu 0xb0(%rsp),  %xmm7\n\
movdqu 0xc0(%rsp),  %xmm8\n\
movdqu 0xd0(%rsp),  %xmm9\n\
movdqu 0xe0(%rsp),  %xmm10\n\
movdqu 0xf0(%rsp),  %xmm11\n\
movdqu 0x100(%rsp), %xmm12\n\
movdqu 0x110(%rsp), %xmm13\n\
movdqu 0x120(%rsp), %xmm14\n\
movdqu 0x130(%rsp), %xmm15\n\
movq 0x00(%rsp), %rcx\n\
movq 0x08(%rsp), %rdx\n\
movq 0x10(%rsp), %r8\n\
movq 0x18(%rsp), %r9\n\
movq 0x20(%rsp), %rax\n\
addq $0x148, %rsp\n\
movabsq $0x3333333333333333, %rax\n\
jmpq *%rax\n\
victory_trace_template_end:\n",
    options(att_syntax)
);

#[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
unsafe extern "C" {
    static victory_trace_template: u8;
    static victory_trace_template_end: u8;
}/// Replaces the one little-endian occurrence of `from` in `code` with `to`.
///
/// The template's placeholders are chosen so they cannot appear as part of an
/// instruction: 0x1111_1111_1111_1111 and its siblings are immediate values
/// nothing else in the stub uses.
fn patch(code: &mut [u8], from: u64, to: u64) {
    let needle = from.to_le_bytes();
    let Some(at) = code.windows(8).position(|w| w == needle) else {
        return;
    };
    code[at..at + 8].copy_from_slice(&to.to_le_bytes());
}

const THUNK_SIZE: usize = 32;

/// Executable memory holding one stub per unresolved import.
pub struct ThunkBlock {
    /// The mapping, kept so it outlives the stubs: title code may hold these
    /// addresses for the life of the process, so it is never unmapped.
    memory: memmap2::MmapMut,
    used: usize,
}

impl ThunkBlock {
    /// Reserves room for `count` stubs, writable until [`Self::seal`].
    pub fn new(count: usize) -> Result<Self> {
        let len = (count.max(1) * THUNK_SIZE).next_multiple_of(4096);
        let memory = memmap2::MmapMut::map_anon(len)
            .map_err(|e| anyhow::anyhow!("reserving {len} bytes for import stubs: {e}"))?;
        // Recorded before anything can call a stub, so a fault handler running
        // on another thread sees the range.
        if let Ok(mut range) = STUBS.write() {
            let start = memory.as_ptr() as usize;
            *range = Some((start, start + memory.len()));
        }
        Ok(ThunkBlock { memory, used: 0 })
    }

    /// Reserves room for `count` tracing trampolines.
    ///
    /// A trace stub is the assembled template's length, not [`THUNK_SIZE`]:
    /// it spills sixteen XMM registers as well as the argument registers. A
    /// block sized by `THUNK_SIZE` runs out after a few hundred imports, which
    /// is what `import trace block is full` was.
    #[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
    pub fn new_for_trace(count: usize) -> Result<Self> {
        let stub = (&raw const victory_trace_template_end as usize)
            - (&raw const victory_trace_template as usize);
        let len = (count.max(1) * stub.next_multiple_of(16)).next_multiple_of(4096);
        let memory = memmap2::MmapMut::map_anon(len)
            .map_err(|e| anyhow::anyhow!("reserving {len} bytes for trace stubs: {e}"))?;
        Ok(ThunkBlock { memory, used: 0 })
    }
    /// Emits a stub for `site` and returns its address.
    pub fn emit(&mut self, site: &'static ImportSite) -> Result<usize> {
        if self.used + THUNK_SIZE > self.memory.len() {
            bail!("import stub block is full");
        }
        let mut code = [0xCC_u8; THUNK_SIZE]; // int3 padding
        // `mov rdi, imm64`: the first-argument register of the convention the
        // handler is declared with (`extern "system"`), which on this host is
        // the SysV one.
        code[0..2].copy_from_slice(&[0x48, 0xBF]);
        code[2..10].copy_from_slice(&(site as *const ImportSite as u64).to_le_bytes());
        code[10..12].copy_from_slice(&[0x48, 0xB8]);
        let handler = unimplemented_import as extern "system" fn(&'static ImportSite) -> u64;
        code[12..20].copy_from_slice(&(handler as *const () as u64).to_le_bytes());
        code[20..22].copy_from_slice(&[0xFF, 0xE0]);
        self.memory[self.used..self.used + THUNK_SIZE].copy_from_slice(&code);
        let at = self.memory.as_ptr() as usize + self.used;
        self.used += THUNK_SIZE;
        Ok(at)
    }

    /// Emits a tracing trampoline for `site`, answering its address.
    ///
    /// The bytes are the assembler's, copied out of `victory_trace_template`
    /// and patched: the site pointer, `trace_enter`, and the real export.
    /// Nothing here encodes an instruction, which is the point -- the three
    /// earlier attempts at this stub failed on hand-computed encodings.
    #[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
    pub fn emit_trace(&mut self, site: &'static TraceSite) -> Result<usize> {
        let template = unsafe {
            std::slice::from_raw_parts(
                &raw const victory_trace_template as *const u8,
                (&raw const victory_trace_template_end as usize)
                    - (&raw const victory_trace_template as usize),
            )
        };
        let mut code = template.to_vec();
        patch(&mut code, 0x1111_1111_1111_1111, site as *const TraceSite as u64);
        patch(&mut code, 0x2222_2222_2222_2222, trace_enter as *const () as u64);
        patch(&mut code, 0x3333_3333_3333_3333, site.target as u64);
        let len = code.len();
        if self.used + len > self.memory.len() {
            bail!("import trace block is full");
        }
        let at = self.memory.as_ptr() as usize + self.used;
        self.memory[self.used..self.used + len].copy_from_slice(&code);
        self.used += len.next_multiple_of(16);
        Ok(at)
    }
    /// Makes the block read and execute.
    ///
    /// On x86 the instruction cache is coherent with data stores, so there is
    /// no flush to make afterwards; `memmap2` drops the write permission,
    /// which is what makes a stray write into a stub fault instead of being
    /// silently ignored.
    pub fn seal(self) -> Result<()> {
        // The block is deliberately leaked: title code may hold these
        // addresses for the life of the process.
        let ThunkBlock { memory, used } = self;
        let len = memory.len();
        match memory.make_exec() {
            // Leaked on purpose: title code may hold these addresses for the
            // life of the process, so the mapping is never released.
            Ok(executable) => {
                std::mem::forget(executable);
                tracing::debug!(bytes = len, stubs = used / THUNK_SIZE, "import stubs sealed");
                Ok(())
            }
            Err(e) => bail!("making {len} bytes of import stubs executable: {e}"),
        }
    }

    /// How many stubs the block has room for.
    pub fn capacity(&self) -> usize {
        self.memory.len() / THUNK_SIZE
    }

    /// How many have been emitted.
    pub fn used(&self) -> usize {
        self.used / THUNK_SIZE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a_site() -> &'static ImportSite {
        Box::leak(Box::new(ImportSite {
            dll: "probe.dll".into(),
            symbol: "Missing".into(),
            policy: UnimplementedPolicy::ReturnZero,
            calls: AtomicU64::new(0),
        }))
    }

    /// The trampoline must be invisible: the target sees the caller's own
    /// arguments, and its return value comes back. This is the whole contract
    /// -- a stub that loses a register corrupts every import call -- so it is
    /// checked by actually calling through one.
    #[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
    #[test]
    fn a_traced_call_reaches_the_export_with_its_arguments() {
        // Win64, because that is the convention the stub preserves: a title
        // passes its arguments in rcx, rdx, r8 and r9, so a target declared
        // any other way would be testing a calling convention the stub is not
        // for. An `extern "sysv64"` target here would lose r8 to nothing.
        extern "win64" fn target(a: u64, b: u64, c: u64, d: u64) -> u64 {
            a.wrapping_add(b).wrapping_add(c).wrapping_add(d)
        }
        let site: &'static TraceSite = Box::leak(Box::new(TraceSite {
            name: "probe!Sum",
            target: target as *const () as usize,
        }));
        let mut block = ThunkBlock::new(1).expect("a page for one stub");
        let at = block.emit_trace(site).expect("a stub");
        block.seal().expect("executable");
        // SAFETY: the block is sealed and the address is the stub it emitted,
        // whose target is `target` with that signature.
        let sum: extern "win64" fn(u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(at) };
        assert_eq!(sum(1, 2, 3, 4), 10, "every argument arrives");
        assert_eq!(sum(0, 0, 0, 0), 0);
        assert_eq!(sum(10, 20, 30, 40), 100);
    }
    /// A stub is the bytes the module header says: `mov rdi`, `mov rax`,
    /// `jmp rax`, with the site and the handler as immediates.
    #[test]
    fn a_stub_is_mov_mov_jmp_with_its_site() {
        let mut block = ThunkBlock::new(1).expect("a page of stubs");
        let site = a_site();
        let at = block.emit(site).expect("room for one");
        // SAFETY: `at` is inside the block's own mapping, and 22 bytes of the
        // stub were just written there.
        let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, 22) };
        assert_eq!(&bytes[0..2], &[0x48, 0xBF], "mov rdi, imm64");
        assert_eq!(
            u64::from_le_bytes(bytes[2..10].try_into().unwrap()),
            site as *const ImportSite as u64
        );
        assert_eq!(&bytes[10..12], &[0x48, 0xB8], "mov rax, imm64");
        assert_eq!(&bytes[20..22], &[0xFF, 0xE0], "jmp rax");
        assert_eq!(block.used(), 1);
    }

    /// A block of `n` stubs takes `n` and refuses the next one rather than
    /// running off the end of its page.
    #[test]
    fn a_full_block_refuses_the_next_stub() {
        let mut block = ThunkBlock::new(1).expect("one stub");
        let capacity = block.capacity();
        assert_eq!(capacity, 4096 / THUNK_SIZE);
        for _ in 0..capacity {
            block.emit(a_site()).expect("within the page");
        }
        let refused = block.emit(a_site()).expect_err("past the page");
        assert!(refused.to_string().contains("full"), "{refused}");
    }

    /// A sealed block is executable, which is the whole point of it.
    #[test]
    fn a_sealed_block_is_executable() {
        let mut block = ThunkBlock::new(2).expect("two stubs");
        block.emit(a_site()).expect("room");
        block.seal().expect("executable memory is what a thunk needs");
    }

    /// A call reaches the stub's handler and is counted, without trapping:
    /// the policy `ReturnZero` is how a bring-up run gets past an import.
    #[test]
    fn a_stub_call_reaches_its_handler_and_is_counted() {
        let site = a_site();
        let before = unimplemented_call_count();
        // SAFETY: the handler is a plain function; calling it directly is
        // what the generated `jmp rax` does, minus the code generation.
        let returned = unimplemented_import(site);
        assert_eq!(returned, 0);
        assert_eq!(site.calls.load(Ordering::Relaxed), 1);
        assert!(unimplemented_call_count() > before);
    }
}
