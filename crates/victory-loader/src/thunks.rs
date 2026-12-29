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

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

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
static STUB_START: AtomicUsize = AtomicUsize::new(0);
static STUB_END: AtomicUsize = AtomicUsize::new(0);

/// Whether `address` is inside the import stubs this process emitted.
#[inline]
pub fn in_stubs(address: usize) -> bool {
    let start = STUB_START.load(Ordering::Acquire);
    if start == 0 {
        return false;
    }
    let end = STUB_END.load(Ordering::Acquire);
    end > start && (start..end).contains(&address)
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

// Return trampoline for traced HLE calls: saves `rax`, `rdx`, Win64 callee-saved
// `rdi`/`rsi` and `xmm0` + `xmm6..xmm15` (which SysV `trace_leave` may clobber),
// keeps `%rsp` 16-byte aligned before `callq`, records the return value, restores
// everything, and jumps to the caller's original return address (in volatile `r11`).
#[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
::core::arch::global_asm!(
    concat!(
        ".text\n.p2align 4\n.globl victory_trace_ret\nvictory_trace_ret:\n",
        "subq $0xd0, %rsp\n",
        "movq %rax, 0x00(%rsp)\n",
        "movq %rdx, 0x08(%rsp)\n",
        "movq %rdi, 0x10(%rsp)\n",
        "movq %rsi, 0x18(%rsp)\n",
        "movdqu %xmm0,  0x20(%rsp)\n",
        "movdqu %xmm6,  0x30(%rsp)\n",
        "movdqu %xmm7,  0x40(%rsp)\n",
        "movdqu %xmm8,  0x50(%rsp)\n",
        "movdqu %xmm9,  0x60(%rsp)\n",
        "movdqu %xmm10, 0x70(%rsp)\n",
        "movdqu %xmm11, 0x80(%rsp)\n",
        "movdqu %xmm12, 0x90(%rsp)\n",
        "movdqu %xmm13, 0xa0(%rsp)\n",
        "movdqu %xmm14, 0xb0(%rsp)\n",
        "movdqu %xmm15, 0xc0(%rsp)\n",
        "movq %rax, %rdi\n",
        "callq {trace_leave}\n",
        "movq %rax, %r11\n",
        "movdqu 0x20(%rsp), %xmm0\n",
        "movdqu 0x30(%rsp), %xmm6\n",
        "movdqu 0x40(%rsp), %xmm7\n",
        "movdqu 0x50(%rsp), %xmm8\n",
        "movdqu 0x60(%rsp), %xmm9\n",
        "movdqu 0x70(%rsp), %xmm10\n",
        "movdqu 0x80(%rsp), %xmm11\n",
        "movdqu 0x90(%rsp), %xmm12\n",
        "movdqu 0xa0(%rsp), %xmm13\n",
        "movdqu 0xb0(%rsp), %xmm14\n",
        "movdqu 0xc0(%rsp), %xmm15\n",
        "movq 0x00(%rsp), %rax\n",
        "movq 0x08(%rsp), %rdx\n",
        "movq 0x10(%rsp), %rdi\n",
        "movq 0x18(%rsp), %rsi\n",
        "addq $0xd0, %rsp\n",
        "jmpq *%r11\n",
    ),
    trace_leave = sym crate::trace::trace_leave,
    options(att_syntax)
);

#[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
unsafe extern "C" {
    fn victory_trace_ret();
}

/// Address of the return trampoline used by `trace_enter`.
#[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
pub fn trace_ret_addr() -> u64 {
    victory_trace_ret as *const () as u64
}

pub use crate::trace::{
    TraceSite, recent, recent_with_arguments, trace_enter, tracing, write_trace,
};

// The tracing trampoline's template, assembled into `.rodata` so `emit_trace`
// copies it and patches the three 64-bit placeholders. Passes the caller's
// return address (`0x148(%rsp)`) as arg 6 (`%r9`) to `trace_enter`, and stores
// the replacement return address back into `0x148(%rsp)` without shifting RSP
// (so Win64 stack arguments `[rsp+0x28..]` stay at their exact offsets). The title's own `rdi` and `rsi` (callee-saved in
// Win64, so a caller keeps live values in them across the import) are passed as the 7th and 8th arguments, on the stack
// (two pushes keep the 16-byte alignment): `Sleep(0)` spin loops keep their counter address and target there.
#[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
::core::arch::global_asm!(
    ".section .rodata\n.p2align 4\n.globl victory_trace_template\nvictory_trace_template:\n\
subq $0x148, %rsp\n\
movq %rcx, 0x00(%rsp)\n\
movq %rdx, 0x08(%rsp)\n\
movq %r8,  0x10(%rsp)\n\
movq %r9,  0x18(%rsp)\n\
movq %rdi, 0x38(%rsp)\n\
movq %rsi, 0x140(%rsp)\n\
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
movq 0x00(%rsp), %rsi\n\
movq 0x08(%rsp), %rdx\n\
movq 0x10(%rsp), %rcx\n\
movq 0x18(%rsp), %r8\n\
movq 0x148(%rsp), %r9\n\
pushq 0x140(%rsp)\n\
pushq 0x40(%rsp)\n\
movabsq $0x1111111111111111, %rdi\n\
movabsq $0x2222222222222222, %rax\n\
callq *%rax\n\
addq $0x10, %rsp\n\
movq %rax, 0x148(%rsp)\n\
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
movq 0x38(%rsp), %rdi\n\
movq 0x140(%rsp), %rsi\n\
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
}
/// Replaces the one little-endian occurrence of `from` in `code` with `to`.
///
/// The template's placeholders are chosen so they cannot appear as part of an
/// instruction: 0x1111_1111_1111_1111 and its siblings are immediate values
/// nothing else in the stub uses.
#[cfg(all(target_arch = "x86_64", not(target_os = "windows")))] fn patch(code: &mut [u8], from: u64, to: u64) {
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
        // on another thread sees the range without taking a lock.
        let start = memory.as_ptr() as usize;
        STUB_END.store(start + memory.len(), Ordering::Release);
        STUB_START.store(start, Ordering::Release);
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
        // `mov rdi, imm64` (SysV) or `mov rcx, imm64` (Win64): the first-argument
        // register of the convention the handler is declared with
        // (`extern "system"`). The SysV one on a Windows host put the site in a
        // register the handler never reads, and the first call died.
        let first_argument: [u8; 2] = if cfg!(windows) {
            [0x48, 0xB9]
        } else {
            [0x48, 0xBF]
        };
        code[0..2].copy_from_slice(&first_argument);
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

    /// Emits a zero-rebuild return-value override stub (`mov rax, imm64; ret`)
    /// for `VICTORY_HLE_RET=<Symbol>=<hex>`.
    pub fn emit_ret_const(&mut self, value: u64) -> Result<usize> {
        if self.used + THUNK_SIZE > self.memory.len() {
            bail!("import stub block is full");
        }
        let mut code = [0xCC_u8; THUNK_SIZE];
        code[0..2].copy_from_slice(&[0x48, 0xB8]); // mov rax, imm64
        code[2..10].copy_from_slice(&value.to_le_bytes());
        code[10] = 0xC3; // ret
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
                &raw const victory_trace_template,
                (&raw const victory_trace_template_end as usize)
                    - (&raw const victory_trace_template as usize),
            )
        };
        let len = template.len();
        if self.used + len > self.memory.len() {
            bail!("import trace block is full");
        }
        let dst = &mut self.memory[self.used..self.used + len];
        dst.copy_from_slice(template);
        patch(dst, 0x1111_1111_1111_1111, site as *const TraceSite as u64);
        patch(dst, 0x2222_2222_2222_2222, trace_enter as *const () as u64);
        patch(dst, 0x3333_3333_3333_3333, site.target as u64);
        let at = self.memory.as_ptr() as usize + self.used;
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
                tracing::debug!(
                    bytes = len,
                    stubs = used / THUNK_SIZE,
                    "import stubs sealed"
                );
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

/// Checks `VICTORY_HLE_RET=<Symbol>=<hex>[,<Dll!Symbol>=<hex>...]` for a
/// zero-rebuild return-value override for `dll!symbol`.
pub fn hle_ret_override(dll: &str, symbol: &str) -> Option<u64> {
    let raw = std::env::var("VICTORY_HLE_RET").ok()?;
    parse_hle_ret_spec(&raw, dll, symbol)
}

fn parse_hle_ret_spec(spec: &str, dll: &str, symbol: &str) -> Option<u64> {
    for entry in spec.split(',').map(str::trim).filter(|e| !e.is_empty()) {
        let Some((name, val_str)) = entry.split_once('=') else {
            continue;
        };
        let name = name.trim();
        let matched = if let Some((want_dll, want_sym)) = name.split_once('!') {
            want_dll.eq_ignore_ascii_case(dll) && want_sym == symbol
        } else {
            name == symbol
        };
        if matched {
            let trimmed = val_str.trim();
            let parsed = if let Some(hex) = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
            {
                u64::from_str_radix(hex, 16).ok()
            } else {
                trimmed.parse::<u64>().ok()
            };
            if parsed.is_some() {
                return parsed;
            }
        }
    }
    None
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
        let site: &'static TraceSite = Box::leak(Box::new(TraceSite::new(
            "probe!Sum",
            target as *const () as usize,
        )));
        let mut block = ThunkBlock::new(1).expect("a page for one stub");
        let at = block.emit_trace(site).expect("a stub");
        block.seal().expect("executable");
        // SAFETY: the block is sealed and the address is the stub it emitted,
        // whose target is `target` with that signature.
        let sum: extern "win64" fn(u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(at) };
        assert_eq!(sum(1, 2, 3, 4), 10, "every argument arrives");
        assert_eq!(sum(0, 0, 0, 0), 0);
        assert_eq!(sum(10, 20, 30, 40), 100);
        // Verify 6-argument calls (2 stack args) survive return-value hooking intact.
        extern "win64" fn sum6(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 {
            a + b + c + d + e + f
        }
        let site6: &'static TraceSite = Box::leak(Box::new(TraceSite::new(
            "probe!Sum6",
            sum6 as *const () as usize,
        )));
        let mut block6 = ThunkBlock::new_for_trace(1).expect("trace block");
        let at6 = block6.emit_trace(site6).expect("stub6");
        block6.seal().expect("seal6");
        let f6: extern "win64" fn(u64, u64, u64, u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(at6) };
        assert_eq!(
            f6(1, 2, 3, 4, 5, 6),
            21,
            "stack args and return value preserved"
        );
    }

    #[test]
    fn hle_ret_override_parses_bare_and_qualified_names() {
        let spec = "XGameRuntimeInitialize=0,kernel32.dll!GetLastError=0x5";
        assert_eq!(
            parse_hle_ret_spec(spec, "xgameruntime.dll", "XGameRuntimeInitialize"),
            Some(0)
        );
        assert_eq!(
            parse_hle_ret_spec(spec, "KERNEL32.dll", "GetLastError"),
            Some(5)
        );
        assert_eq!(parse_hle_ret_spec(spec, "other.dll", "GetLastError"), None);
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
        let first: [u8; 2] = if cfg!(windows) { [0x48, 0xB9] } else { [0x48, 0xBF] };
        assert_eq!(&bytes[0..2], &first, "mov rdi (SysV) or rcx (Win64), imm64");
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
        block
            .seal()
            .expect("executable memory is what a thunk needs");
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

    #[test]
    fn in_stubs_tracks_block_range_lock_free() {
        let mut block = ThunkBlock::new(2).expect("two stubs");
        let at = block.emit(a_site()).expect("stub");
        assert!(in_stubs(at));
        assert!(in_stubs(at + THUNK_SIZE));
        assert!(!in_stubs(at.saturating_sub(1)));
        assert!(!in_stubs(at + 4096));
    }
}
