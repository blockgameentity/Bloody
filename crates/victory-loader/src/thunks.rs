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
static STUBS: std::sync::RwLock<Option<(usize, usize)>> = std::sync::RwLock::new(None);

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
