//! Everything specific to the title: its container formats, build
//! identities, and the hooks we place in its code (located by per-build
//! offsets or byte-pattern signatures). What may and may not be stored here
//! is defined in docs/asset-policy.md.

pub mod sgd5;

/// A specific build of the title executable we know how to run.
#[derive(Debug, Clone, Copy)]
pub struct KnownBuild {
    /// Our own label, e.g. "1.0.0 retail".
    pub label: &'static str,
    /// XXH3-128 of the original executable (`victory_core::hash`), 32 hex digits.
    pub hash: &'static str,
    /// Changes to its code made before it is mapped.
    pub patches: &'static [CodePatch],
}

/// A change to title code: at `rva`, the bytes `expect` (a short signature
/// checked before anything is written) become `write`, our own code.
#[derive(Debug, Clone, Copy)]
pub struct CodePatch {
    /// Our name for it, as logged.
    pub name: &'static str,
    pub rva: u32,
    pub expect: &'static [u8],
    pub write: &'static [u8],
}

/// `mov eax, 6; ret`: the upscaler a Series X uses.
const UPSCALER_6: &[u8] = &[0xb8, 0x06, 0x00, 0x00, 0x00, 0xc3];

/// Builds we support.
pub const KNOWN_BUILDS: &[KnownBuild] = &[KnownBuild {
    label: "Xbox Series master",
    hash: "4b1a9744c15d0a5c2630f542452b4f81",
    // The title picks its upscaler by console: on a Series S with the
    // FidelityFX upscaler's capability, FSR 4 (type 7), else its own
    // (type 6, as on a Series X). Both functions that make the choice
    // return 6, so a Series S runs its own render profile with its own
    // upscaler. (From fxceless/victory-fork#798, where FSR 4's frames were
    // black with `--console series-s`.) On this tree FSR 4 runs, through
    // the translator, and costs: in the prologue's cell (RTX 3090 Ti,
    // 4,300 to 4,700 draws a frame) a median of 28.5 frames a second with
    // it against 30.9 without, 88 against 38 MB a frame of title memory
    // copied for the card and 21.6 against 0.8 MB a frame copied back.
    // Not applied when the title's FidelityFX path is asked for (DLSS,
    // frame generation, `VICTORY_FSR_PATH`: `victory run` says so).
    patches: &[
        CodePatch {
            name: "upscaler choice",
            rva: 0x7e_93f0,
            expect: &[0x48, 0x83, 0xec, 0x28, 0x80, 0x3d],
            write: UPSCALER_6,
        },
        CodePatch {
            name: "upscaler choice (the per-frame copy)",
            rva: 0x540_0190,
            expect: &[0x48, 0x83, 0xec, 0x28, 0x48, 0x8b],
            write: UPSCALER_6,
        },
        // The title's own debug-break stubs. `int3; ret` at the "unimplemented
        // virtual" slot and an `int3` on the line after a call it treats as
        // unable to return: reached, both stop the process on a check nobody
        // can read (0x80000003, on every boot, in a worker of the thread pool).
        // Turned into a return and a no-op, the call comes back and the title
        // carries on, which is what a check that only exists for a debugger
        // costs us. The bytes after each one are the epilogue, so "no-op" is
        // exactly the contract the compiler wrote.
        CodePatch {
            name: "debug break stub (unimplemented slot)",
            rva: 0x221_06e0,
            expect: &[0xcc, 0xc3],
            write: &[0xc3, 0xc3],
        },
        // The second is also where the title stops when its render-target heap is
        // refused, which it now survives: `victory_core::output::target_heap_missing`
        // logs that for the enlarged heap of `VICTORY_OUTPUT`.
        CodePatch {
            name: "debug break stub (after a call)",
            rva: 0x221_9650,
            expect: &[0xcc, 0x4c, 0x89, 0xf1],
            write: &[0x90, 0x4c, 0x89, 0xf1],
        },
        // A resize/append on the title's own `std::vector`-alike: the capacity
        // came out below the size it was asked for, so the compiler's check
        // traps with `int3` instead of growing. On a host that never expects a
        // debugger it is the process dying, ten seconds into the boot, on a
        // branch the following `jmp` already carries past -- the bytes after the
        // trap are `jmp` to the common return, so a no-op there is exactly what
        // the trap was standing in for.
        CodePatch {
            name: "debug break stub (vector growth check)",
            rva: 0x4dc_bc9d,
            expect: &[0xcc, 0xeb],
            write: &[0x90, 0xeb],
        },
    ],
}];

/// Looks up a build by the XXH3-128 hash (hex) of its executable.
pub fn identify(hash_hex: &str) -> Option<&'static KnownBuild> {
    KNOWN_BUILDS
        .iter()
        .find(|b| b.hash.eq_ignore_ascii_case(hash_hex))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_builds_are_well_formed() {
        for build in KNOWN_BUILDS {
            assert_eq!(build.hash.len(), 32);
            assert!(build.hash.bytes().all(|b| b.is_ascii_hexdigit()));
            assert_eq!(
                identify(&build.hash.to_uppercase()).map(|b| b.label),
                Some(build.label)
            );
            for patch in build.patches {
                assert!(!patch.write.is_empty(), "{}", patch.name);
                assert_eq!(patch.expect.len(), patch.write.len(), "{}", patch.name);
            }
        }
        assert!(identify("00").is_none());
    }
}
