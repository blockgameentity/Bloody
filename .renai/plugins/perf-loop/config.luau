-- Every candidate this project measures, and the command that measures it.
--
-- A candidate is a claim plus a bench: the claim is what is suspected, the bench is the
-- exact command that turns the suspicion into a number. Nothing else belongs here -- a
-- note that cannot be measured is a note, not a candidate.
--
-- This is the file a session edits first: `add_candidate` adds one at runtime, and a
-- candidate that stays worth measuring is copied here.

local CANDIDATES = {
    {
        id = "boot",
        area = "bringup",
        claim = "The title stops at a breakpoint after xgameruntime, and sometimes hangs instead",
        bench = "./target/debug/victory-soak --repeat 8 --parallel 8 --stall 2 --for 15 --no-cpu --vram 1024 -- ./target/debug/victory run <exe> --execute --unimplemented trap",
        metric = "faulted vs stalled, per 8 runs",
        -- `--scenario --trials` runs the pool in parallel; `--repeat` runs one at a
        -- time. Measured 30 runs of the same title: 1909 ms search versus 3017 ms
        -- repeat, 1.58x. Use `--repeat` only when you want its per-run summary of
        -- a SINGLE command; use the search path when you want throughput.,
        hint = "Measured: 378 HLE imports bound, xgameruntime init, GameInput created, then `_exit(0x80000003)` at ~178 ms. About 10% of runs instead park forever (10 of 40, 12 of 60). ptrace IS available: the debugger must be the PARENT (`r2 -d <binary>`), because `ptrace_scope=1` permits descendants only and `r2 -d attach://<pid>` is refused — that is yama, not capabilities. Getting a stack OF THE HANG is still unsolved, but the shape is now known: `victory-soak` is the child's PARENT, so it is the only process allowed to ptrace the hung title -- an external r2 cannot, and r2-as-parent needs an interactive interrupt that the `-c` script form cannot express. The next step is stack capture INSIDE the harness at the stall point (it already samples /proc there), not a debugger bolted on from outside. Measured for sizing: the title reaches 20 threads within 180 ms. The stall now resolves further: every waiting thread is in futex(202) op=0x80 (FUTEX_WAIT|FUTEX_PRIVATE), timeout=0 (infinite), and each guest-N waits on its OWN distinct address -- so it is not one contended lock but a pool whose wakeup never arrives. `title-main` is state S when stalled and R when healthy; that is the discriminator. CORRECTION on the fix: an earlier note here claimed holding `SetEvent`'s lock across `notify_all` fixed the hang, on 120 clean runs. A controlled revert disproved it -- with the fix reverted, 0 of 60 runs stalled too, and a further 520 consecutive runs have since shown no stall, so the hang has stopped reproducing and those runs had no power to attribute it. The guard is correct on its own terms (a waiter can race a freed lock) and stays, but it is NOT established as the cause. Treat this as unexplained-absent rather than fixed: if it returns, capture the stack inside the harness at the stall point.",
    },
    {
        id = "boot-dlls",
        area = "bringup",
        claim = "Every DLL the title needs attaches, and the run hangs anyway",
        bench = "./target/debug/victory-soak --stall 3 --for 30 -- <victory> run <exe> --execute --unimplemented zero",
        metric = "imports with missing>0, and s before the hang",
        -- Examined: see the hint. A flag rather than only a `settle` record, so
        -- the fact survives a session where that tool is not reachable.
        settled = true,
        hint = "Measured: 8 DLLs bound, 378 HLE imports, missing=0 on every one, then SIGKILL at 48 s. The old premise (`a DLL is refused at attach`) is disproven — do not re-test it. What is left is the hang, which is `boot`'s fault, not this one's.",
    },
    {
        id = "soak-findings",
        area = "quality",
        claim = "A mutated session reaches a place the spawn point cannot",
        -- Measured once, no improvement to claim: this is a quality signal, not
        -- a speed one. Retired so `next` moves to a candidate with a number.
        settled = true,
        bench = "./target/debug/victory-soak --scenario <file> --trials 100 --vram 1024 -- ./target/debug/victory run <title>",
        metric = "interesting seeds per 100",
        hint = "Measured: 40 of 40 seeds interesting at 472.7 ms/trial. The findings split into four kinds — `_exit(0x80000003)`, `victory+0x72c870`, guest `+0x4fac413`, and one stall — so the search does find distinct failures rather than one repeated symptom. A rate of zero would mean the mutation reaches no new code.",
    },
    -- The instrument, measured like anything else: a harness that spends a
    -- process per trial, or a reader that does a file read per line, is a number
    -- the loop pays on every iteration of every other candidate.
    {
        id = "harness-admit",
        area = "harness",
        claim = "Admission spawns `nvidia-smi` for every run",
        bench = "./target/debug/victory-soak --repeat 200 -- true",
        metric = "ms for 200 admitted runs",
        hint = "`budget::admit` calls the VRAM guard; a cached reading makes the per-run cost a mutex, not a process. Parallelism scales with the trial count, measured on the real title (median of 3, default 28 slots vs forced 14): 30 trials 2020 vs 2004 ms (1.0x -- a fixed start-up cost hides it), 60 trials 2585 vs 3887 (1.5x), 120 trials 2575 vs 7719 (3.0x). The 28-slot column barely grows with trial count; the 14-slot column grows linearly. So a search wants every core and a sample under ~60 trials cannot show it. `default_slots()` used to halve the thread count and cap at 16 -- that is fixed.",
    },
    {
        id = "harness-reader",
        area = "harness",
        claim = "The output reader costs a file read per line",
        bench = "./target/debug/victory-soak --for 2000 -- sh -c 'yes line | head -n 200000'",
        metric = "ms for 200k output lines",
        hint = "`resident_of` per line and `Vec::remove(0)` on a 2000-line ring, both per line printed.",
    },
    {
        id = "harness-trial",
        area = "harness",
        claim = "A search trial pays more harness work than the run itself",
        bench = "./target/debug/victory-soak --scenario <file> --trials 100 -- true",
        metric = "ms/trial with a trivial child",
        hint = "With `true` as the command, the number is pure harness: admission, spawn, read, verdict.",
    },
    {
        id = "frame-time",
        area = "end-to-end",
        claim = "Frame time has a long tail a mean would hide",
        settled = true,
        bench = "./target/debug/victory-soak --for 60 -- ./target/debug/victory run <title>",
        metric = "ms/frame p99",
        hint = "Not measurable on this title yet: 5 of 5 runs fault in 0.2 s, so no frame is ever drawn and p99 has no samples. This becomes measurable the moment `boot` stops faulting — it is blocked on that, not on the harness.",
    },
    {
        id = "spirv-build",
        area = "shader",
        claim = "Building one SPIR-V module costs more than it should",
        bench = "nix develop --impure --command cargo bench -p victory-spirv -- header_and_a_function",
        metric = "ns/module",
        hint = "The emitter allocates per instruction; a rented scratch arena only pays if the module cost is dominated by allocation.",
    },
    {
        id = "spirv-constants",
        area = "shader",
        claim = "Constant deduplication is a linear scan over every constant",
        bench = "nix develop --impure --command cargo bench -p victory-spirv -- a_thousand_constants",
        metric = "ns/module",
        hint = "`Builder::constant_cache` is a Vec searched by `(type, words)`; an ahash map over the same key is the measured winner for this shape.",
    },
    {
        id = "spirv-walk",
        area = "shader",
        claim = "Walking a finished module copies every operand",
        bench = "nix develop --impure --command cargo bench -p victory-spirv -- walking_a_finished_module",
        metric = "ns/module",
        hint = "`parse` allocates a Vec<u32> for the words and a Vec per instruction; a borrow of the module would remove both.",
    },
    {
        id = "region-query",
        area = "memory",
        claim = "VirtualQuery is a linear scan over every reservation",
        bench = "nix develop --impure --command cargo bench -p victory-linux -- query_the_last_reservation",
        metric = "ns/query",
        hint = "The table scans the reservations; an ordered index over bases makes the worst case logarithmic (xmem's portable half already does this with a BTreeMap).",
    },
    {
        id = "region-reserve",
        area = "memory",
        claim = "Reserve collects and sorts every reservation to find a gap",
        bench = "nix develop --impure --command cargo bench -p victory-linux -- reserve_and_release",
        metric = "ns/reserve",
        hint = "A single sorted Vec of free ranges would not re-collect on every call.",
    },
    {
        id = "heap-suballoc",
        area = "gpu",
        claim = "A title's small allocations still cost a driver call each",
        bench = "nix develop --impure --command cargo nextest run -p victory-vulkan -E 'test(heap_tests)'",
        metric = "reservations/heap",
        hint = "`Heap::reserve` is in place; the command layer must record with the offset rather than allocate its own VkDeviceMemory.",
    },
    {
        id = "xmem-reuse",
        area = "memory",
        claim = "Every console allocation is kept to the end of the process",
        bench = "nix develop --impure --command cargo nextest run -p victory-hle -E 'test(xmem)'",
        metric = "MiB held at end of run",
        hint = "The portable `XMemFree` keeps its blocks because a bare pointer's layout is not recoverable. A header word before each block would make free exact — measure whether the hold matters first.",
    },
    {
        id = "title-pin",
        area = "cpu",
        claim = "Title threads migrate onto E-cores mid-frame",
        bench = "./target/debug/victory-soak --for 60 -- ./target/debug/victory run <title>",
        metric = "ms/frame p99",
        hint = "`victory_core::tune::preferred_cpus()` is a no-op on a machine that is not a recognised hybrid part; on this one it is an experiment, not a given.",
    },
}

return {
    CANDIDATES = CANDIDATES,
}
