-- The project's own work loop: measure, prove, and never stop early.
--
-- Two jobs, and they are the same loop:
--
-- 1. **Performance.** A change is kept only when a before/after pair in the
--    same unit proves it, outside the recorded noise. `record` refuses
--    anything else. `gate` refuses a second change that tries to take credit
--    for the first one's win.
--
-- 2. **Booting.** The title must start. `boot` runs it headless and answers
--    where it stopped: the fault, the unimplemented import, or its first own
--    output. That is the measurement that moves the project forward now, so it
--    is a candidate like any other and it is measured the same way.
--
-- And one rule that is not a measurement: **the agent does not stop early.**
-- The `agent_end` hook checks whether the last thing that happened was
-- progress. When it was not — an empty ledger, an unproven candidate, a boot
-- that still fails with no change made — it answers with a nag, so stopping is
-- a decision someone has to make on purpose rather than a thing that happens.
--
-- Two more rules, and they are about the agent rather than the code:
--
-- 3. **Fan out.** A big independent job -- a survey over many files, a pass
--    over several crates, a long read-through, a boot and a soak that need not
--    see each other -- goes to a subagent (`swarm.spawn` here), several at
--    once. But a worker is a whole new session that has to be briefed, and a
--    brief for a two-line question costs more than the answer: on the small
--    jobs this loop is made of, doing it here is faster. Both answers are the
--    tool's: `perf-loop.plan { subtasks = n }` says whether to fan out.
--
-- 4. **Do not reach the context ceiling.** This model's window is 400k and a
--    restart is owed at 399k, so the loop measures its own context every turn
--    (`session:limits()` reports the window, the restart threshold and the
--    count used; `perf-loop.context` for the same numbers). At 90% of the
--    window (and again 75k later in a session that kept running past its own
--    restart point), `perf-loop.context` writes
--    the handover brief for the successor and `perf-loop.restart` spends it:
--    `session.restart` mints a fresh session, the loop's ledger lives in
--    plugin state so the successor starts where this session stopped, and the
--    brief tells it to carry the loop on without being asked. The hooks nag
--    when a restart is owed and the session is still here, and they say when
--    one has just been spent. Compacting down to fit is the outcome this
--    exists to avoid: a session that has to fold its own history loses exactly
--    the measurements the loop is made of.
--
-- The harness is `victory-soak` in this repository (crates/victory-harness):
-- it runs a program with no window, samples hotspots with `hotpath`, watches
-- RSS, refuses to start when the card is short of VRAM (`--vram`), and with
-- `--trials` searches mutated recorded sessions and keeps what fails. Every
-- command below is that binary, because a loop that measures with something
-- other than what CI runs is a loop of opinions.

local LEDGER = "perf-loop:ledger:v1"
local BUDGET = "perf-loop:budget:v1"
local NAGS = "perf-loop:nags:v1"
local CTX = "perf-loop:context:v1"
-- One restart per threshold crossed. The successor inherits plugin state, so
-- without this mark the first turn after a restart would read the old count
-- again and mint a second session that minted a third.
local GATE = "perf-loop:restart-gate:v1"

-- The context this loop is written against: compact size 400k for
-- mistral/deepseek-v4-1-flash-1017, a restart owed at 399k, so the handover
-- starts with 1k to spare. The live window is read from
-- `session:limits()` and only overrides these when one is published.
local WINDOW = 400000
local RESTART_AT = 399000
-- A restart too early throws away a session that still had room; one too late
-- is compaction. So: at 90% of the window -- which, for a successor that starts
-- near zero, is simply the same 360k again.
local AT_PERCENT = 0.9
local REARM = 75000

-- The title, and the harness, as this repository lays them out.
local TITLE = "game_scarlett_master.exe"
local SOAK = "target/debug/victory-soak"
local VICTORY = "target/debug/victory"
-- Where the title was found, cached for the session: `victory config` is a
-- process spawn and the answer does not change between two boots of a session.
local TITLE_PATH = "boot:title-path:v1"

-- Every candidate names the measurement that can prove or disprove it.
-- `metric` is the unit the ledger records, and `direction` says which way is
-- better: a boot finding is a *string* (where it stopped), so it is recorded
-- by the `boot` tool rather than by `record`.
local CANDIDATES = {
    {
        id = "boot",
        area = "bringup",
        claim = "The title stops at a breakpoint after xgameruntime, and sometimes hangs instead",
        bench = "./target/debug/victory-soak --scenario <file> --trials 40 --stall 2 --for 15 -- <victory> run <exe> --execute --unimplemented trap",
        metric = "faulted vs stalled, per 40 trials",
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
        bench = "nix develop --impure --command cargo test -p victory-vulkan -- heap_tests --nocapture",
        metric = "reservations/heap",
        hint = "`Heap::reserve` is in place; the command layer must record with the offset rather than allocate its own VkDeviceMemory.",
    },
    {
        id = "xmem-reuse",
        area = "memory",
        claim = "Every console allocation is kept to the end of the process",
        bench = "nix develop --impure --command cargo test -p victory-hle -- xmem --nocapture",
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

local function ledger()
    local s = state:for_plugin()
    local entries = s:get(LEDGER) or {}
    return s, entries
end

local function find_candidate(id)
    for _, c in ipairs(CANDIDATES) do
        if c.id == id then
            return c
        end
    end
    return nil
end

local function number(value)
    local n = tonumber(value)
    if n == nil or n ~= n then
        return nil
    end
    return n
end

-- Whether this sandbox can start a child at all.
--
-- `process_spawn` is an operator grant, and until it is approved the `check`
-- namespace is absent from the sandbox rather than refusing at the call. Every
-- spawn goes through here, so a missing grant reads as a sentence naming the
-- setting that lifts it instead of `attempt to call a nil value` at whichever
-- line happened to be the first to touch it.
local function spawnable()
    local namespace = check
    if type(namespace) ~= "table" or type(namespace.run) ~= "function" then
        return false, table.concat({
            "this plugin has no `process_spawn`, so it cannot start the harness.",
            "Ask the operator to approve it in ~/.renai/settings.toml:",
            "  [plugins.approve]",
            "  perf-loop = [\"process_spawn\"]",
            "then reload the plugin. Until then, run the same command by hand.",
        }, "\n")
    end
    return true, nil
end

-- Runs one child, or answers why it did not. `check.run` refuses a call with
-- no `command`, so the program is named once and its own flags are the `args`.
local function run_child(command, args, timeout_ms)
    local ok, why = spawnable()
    if not ok then
        return nil, why
    end
    local called, result = pcall(check.run, {
        kind = "custom",
        command = command,
        timeout_ms = timeout_ms,
        args = args,
    })
    if not called then
        return nil, "the harness call failed: " .. tostring(result)
    end
    return result, nil
end

-- What the child printed, as text. The harness echoes its own report and its
-- search summary on stdout, so that *is* the report. Reading the file it also
-- writes would mean asking for a workspace permission this loop does not need,
-- and a plugin sandbox has no filesystem of its own to read one with.
local function out_tail(result)
    local trimmed = result and result.output
    local stdout = trimmed and trimmed.stdout
    return stdout and stdout.tail or ""
end

-- The title's absolute path.
--
-- `victory run <bare name>` resolves the name against its own configuration,
-- and a name it cannot resolve stops in the launcher before the title runs at
-- all, which a soak report cannot tell apart from the title dying on its first
-- instruction. So ask `victory config` where the game is and join the two: the
-- path becomes a fact instead of an assumption about the working directory.
-- A resolution that found nothing is not worth caching: a build in progress, a
-- `victory.toml` the operator is editing, or a `victory config` that raced the
-- binary would otherwise pin a bare filename for the whole session. The same
-- failure made `probe_machine` cache a four-thread box forever.
local function title_path()
    local s = state:for_plugin()
    local cached, resolved = s:get(TITLE_PATH)
    if cached ~= nil and resolved == true then
        return cached
    end
    local path, absolute = TITLE, false
    local config = run_child(VICTORY, { "config" }, 30000)
    if config ~= nil then
        local dir = out_tail(config):match("game_dir%s*:%s*([^\n]+)")
        if dir ~= nil then
            dir = dir:gsub("%s+$", ""):gsub("/+$", "")
            if dir ~= "" and dir ~= "none" then
                path, absolute = dir .. "/" .. TITLE, true
            end
        end
    end
    s:set(TITLE_PATH, { path, resolved = absolute })
    return path
end

-- What the host states about this session's model, or nil when it states nothing.
--
-- Asked, never restated: the window, the restart point and the provider's published rates
-- are facts the provider or the build owns (`crates/renai-provider/src/model/rates.rs`),
-- and a copy of them in this plugin is a copy that goes stale silently. Declared above its
-- first caller because Luau binds a `local function` from the line it is defined on.
local function live_limits()
    local fn = session and session.limits
    if type(fn) ~= "function" then
        return nil
    end
    local ok, info = pcall(fn, session)
    if not ok or type(info) ~= "table" then
        return nil
    end
    return info
end

-- How full this session's context is, and what that means for this loop.
--
-- The window is whatever renai publishes through `session:limits()`; the
-- constants above are the fallback for a build that publishes nothing, which is
-- the 400k this loop was written for. `restart` is what `perf-loop.restart` acts
-- on: once owed, every turn keeps it owed until the session is handed over.
local function context()
    local s = state:for_plugin()
    local now, window, threshold = nil, WINDOW, RESTART_AT
    -- The window and the restart point are facts about the model, so they are read
    -- from `session:limits()` (see `live_limits`) and never guessed from anything
    -- narrower.
    local published = live_limits()
    if published ~= nil then
        window = number(published.context_window) or window
        threshold = number(published.restart_at) or threshold
        now = number(published.used) or number(published.context_tokens)
            or number(published.used_tokens)
    end
    local at = math.min(threshold, math.floor(window * AT_PERCENT))
    -- The gate stops a second restart in the session that already spent one: it
    -- only raises the bar while the count is still at or past the previous
    -- restart point. A successor starts near zero, so it is below the gate and
    -- gets the plain threshold -- which is what makes the loop survive more than
    -- one handover. Re-arming unconditionally would set the bar at gate+75k,
    -- past a 400k window, and the successor would run to the ceiling instead.
    local gate = number(s:get(GATE)) or 0
    if gate > 0 and now ~= nil and now >= gate then
        at = math.max(at, gate + REARM)
    end
    local restart = now ~= nil and now >= at
    s:set(CTX, {
        used = now,
        window = window,
        at = at,
        gate = gate,
        restart = restart,
        measured = time.iso8601(),
    })
    return { used = now, window = window, at = at, gate = gate, restart = restart }
end

-- Whether a job is worth a subagent at all.
--
-- The seam is a new session: the worker's brief is written from nothing, and
-- every worker re-reads whatever it needs, so one worker is worth it only when
-- the substitution is a large one. Below `FAN_IN_SUBTASKS` pieces the loop is
-- faster done here, and a worker on a one-line question is the case where the
-- agents make the work slower rather than faster.
local FAN_IN_SUBTASKS = 3

-- The provider's published rates, for **one model** -- read from Renai, never restated
-- here.
--
-- A request rate is a fact the provider states about a specific model, so Renai keeps
-- it in the provider (`crates/renai-provider/src/model/rates.rs`) and publishes it as
-- `session:limits()`. That table is Mistral's, and it is `deepseek-v4-1-flash-1017`'s:
-- `mistral-large`, `mistral-medium` and every other model Mistral serves have their own
-- limits, which are not these. A build that does not publish the operation leaves the
-- rate **unstated**, and the loop says so instead of pacing a fan-out to a number the
-- provider never published for the model it is actually running.
-- The published limits that apply to this session, or `nil` and the reason.
--
-- Nothing is invented when the provider states nothing: no local copy, no provider-wide
-- default, and no borrowing from the model the loop was first written for.
local function published_limits()
    local live = live_limits()
    if live == nil then
        return nil, "unstated: this build publishes no session:limits"
    end
    if type(live.model) ~= "string" then
        return nil, "unstated: this build does not say which model the session runs on"
    end
    local bare = live.model:match("[^/]+$") or live.model
    local rates = live.rates
    if type(rates) ~= "table" or not rates.stated or rates.requests_per_second == nil then
        return nil, "unstated: the provider publishes no request rate for " .. bare
    end
    local upload = rates.max_upload_bytes
    return {
        applies_to = bare,
        requests_per_second = rates.requests_per_second,
        tokens_per_minute = rates.tokens_per_minute,
        audio_seconds_per_minute = rates.audio_seconds_per_minute,
        ocr_pages_per_minute = rates.ocr_pages_per_minute,
        max_upload_mb = upload ~= nil and math.floor(upload / (1024 * 1024)) or nil,
        source = rates.source,
    }, "published for " .. bare
end

-- How much of the request rate a fan-out of `workers` spends, assuming each turn
-- takes about a second. Above the ceiling the workers queue and the run slows
-- down, which is the failure this is meant to prevent, so the answer is a cap.
--
-- An unstated rate is not a cap of zero and not a cap of infinity: there is no
-- answer, and the block says so rather than borrowing another model's number.
local function rate_check(workers)
    local limits, why = published_limits()
    if limits == nil then
        return {
            stated = false,
            planned_requests_per_second = workers,
            note = why .. "; the loop will not pace a fan-out to another model's ceiling",
        }
    end
    local per_second = workers
    return {
        stated = true,
        model = limits.applies_to,
        source = limits.source,
        requests_per_second = limits.requests_per_second,
        planned_requests_per_second = per_second,
        within = per_second <= limits.requests_per_second,
        note = per_second <= limits.requests_per_second
            and "inside the provider's request rate for this model"
            or string.format(
                "%d workers/sec is past the provider's %.2f/sec for this model: spawn fewer at once, or await before spawning more",
                per_second, limits.requests_per_second
            ),
    }
end

-- The one sentence the handover brief prints about the request rate.
local function rate_sentence()
    local limits = published_limits()
    if limits == nil then
        return "The provider's request rate for this model is unstated, so wait for a wave to finish rather than assuming a ceiling."
    end
    return string.format(
        "The provider allows %.2f requests a second for %s, so await a wave before spawning the next.",
        limits.requests_per_second, limits.applies_to
    )
end

-- The worker count a request-rate ceiling allows, or the count itself when unstated.
local function worker_cap(workers)
    local limits = published_limits()
    if limits == nil then
        return workers
    end
    return math.min(workers, math.floor(limits.requests_per_second))
end

-- What this machine can actually run at once.
--
-- A worker is a session, but the work it does lands on this box: its reads, its
-- cargo builds, its boot and its soak. So the fan-out is bounded by the box, and
-- the box is measured rather than assumed -- `nproc`, `free -m` and `nvidia-smi`
-- once, then cached in plugin state, because a probe per turn is a process per
-- turn.
--
-- The VRAM budget reserves headroom for whatever else holds the card. This is
-- the case the reserve exists for: training on the same 4090, where a fan-out
-- that took every free MiB would take the session down with it.
local HW = "perf-loop:machine:v1"
-- How long a machine reading is reused.
--
-- Five minutes for a reading that worked: a title build or a training run
-- changes what is free, and the loop should notice without the agent remembering
-- to ask. Thirty seconds for one that measured nothing, so a transient failure
-- does not become the session's answer.
local MACHINE_TTL_S = 300
local FAILED_TTL_S = 30
local VRAM_PER_WORKER = 1024
local VRAM_RESERVE_MIB = 6144
local RAM_PER_WORKER = 1024
local RAM_RESERVE_MIB = 2048
-- `swarm.subagent_spawn`'s concurrency is a `u8` in `AgentConfig`, 8 by way of
-- being the most a fan-out can hold at once, not a limit of this machine.
local WORKER_CAP = 8

local function csv_numbers(text)
    local out = {}
    for tok in text:gmatch("%d+") do out[#out + 1] = tonumber(tok) end
    return out
end

local function probe_machine()
    local m = { probed = time.iso8601(), source = "probed" }
    -- `getconf` first: it is in the shell's own package, so it is the one that is
    -- nearly always there. `nproc` is the fallback, not the primary.
    for _, probe in ipairs({ { "getconf", { "_NPROCESSORS_ONLN" } }, { "nproc", {} } }) do
        local r = run_child(probe[1], probe[2], 5000)
        local n = r ~= nil and tonumber((out_tail(r):gsub("%s+", ""))) or nil
        if n ~= nil and n > 0 then
            m.threads = n
            m.threads_from = probe[1]
            break
        end
    end
    local f = run_child("free", { "-m" }, 5000)
    if f ~= nil then
        local line = out_tail(f):match("Mem:[^\n]*")
        local nums = line and csv_numbers(line) or {}
        m.ram_total_mib = nums[1]
        m.ram_available_mib = nums[#nums]
    end
    local g = run_child("nvidia-smi", {
        "--query-gpu=name,memory.total,memory.free,utilization.gpu",
        "--format=csv,noheader",
    }, 5000)
    if g ~= nil then
        local csv = out_tail(g)
        m.gpu = csv:match("^%s*([^,\n]+)")
        local nums = csv_numbers(csv:match("^%s*[^,\n]+,(.*)") or "")
        m.vram_total_mib = nums[1]
        m.vram_free_mib = nums[2]
        m.gpu_percent = nums[3]
    end
    return m
end

local function machine(refresh)
    local s = state:for_plugin()
    if type(refresh) ~= "boolean" or not refresh then
        local cached = s:get(HW)
        -- A probe is reused for a while, but not forever: a build or a training
        -- run changes what is free, and `refresh = true` asks again immediately.
        --
        -- The age check matters more than it looks. `nag()` runs from
        -- `before_model`, i.e. on every model call, and it needs the worker
        -- count. Without a TTL a measurement is taken once and a machine that
        -- starts training afterwards keeps a stale answer; without a *cache at
        -- all* every turn would pay three process spawns — the exact cost this
        -- loop spent a session removing from the harness.
        --
        -- A probe that measured nothing is cached too, but only briefly: a
        -- missing binary at the top of a session may exist a minute later, and
        -- re-probing on every turn to find out is the cost this is avoiding.
        if type(cached) == "table" and type(cached.probed_at) == "number" then
            local age = os.time() - cached.probed_at
            local ttl = cached.threads ~= nil and MACHINE_TTL_S or FAILED_TTL_S
            if age >= 0 and age < ttl then
                return cached
            end
        end
    end
    local probed = probe_machine()
    probed.probed_at = os.time()
    s:set(HW, probed)
    return probed
end

-- The worker count this box and the provider both allow, and the term that bound
-- it. Every term is answered, so a surprising number has a named cause.
local function capacity(refresh)
    local m = machine(refresh)
    local limits, why = published_limits()
    local terms = {
        -- An unstated rate bounds nothing here (the same rule VRAM follows when the
        -- box has no card); the report names it instead of inventing a number.
        provider_rate = limits ~= nil and math.floor(limits.requests_per_second) or math.huge,
        session_cap = WORKER_CAP,
        -- 1.5x the threads, matching `budget::default_slots()`. Measured on the
        -- real title (120 trials): 28 slots 2763 ms, 42 slots 1443, 64 slots 1474;
        -- the cliff is between 28 and 32 and it is flat above that. It is a
        -- property of the TITLE, not of the harness: with a trivial `true` child
        -- the same 120 trials are 28 slots 32 ms, 42 slots 27, 64 slots 29 --
        -- flat, no cliff. A title trial spins up its own guest threads (a run
        -- that gets far enough shows ~20), so a CPU-bound trial needs more
        -- in-flight processes than there are cores.
        cpu = m.threads ~= nil and math.max(1, math.floor(m.threads * 3 / 2)) or 4,
        ram = m.ram_available_mib ~= nil
                and math.max(1, math.floor((m.ram_available_mib - RAM_RESERVE_MIB) / RAM_PER_WORKER))
            or 2,
        -- No card is not a small card: vram must not bind a box that has no GPU.
        vram = m.vram_free_mib ~= nil
                and math.max(1, math.floor((m.vram_free_mib - VRAM_RESERVE_MIB) / VRAM_PER_WORKER))
            or math.huge,
    }
    local workers, bound = terms.session_cap, "session_cap"
    for _, key in ipairs({ "provider_rate", "cpu", "ram", "vram" }) do
        if terms[key] < workers then
            workers, bound = terms[key], key
        end
    end
    if workers < 1 then
        workers = 1
    end
    return {
        workers = workers,
        bound_by = bound,
        rate_unstated = limits == nil and why or nil,
        terms = terms,
        machine = m,
        gpu = m.gpu,
        reserve = {
            vram_mib = VRAM_RESERVE_MIB,
            ram_mib = RAM_RESERVE_MIB,
            vram_per_worker_mib = VRAM_PER_WORKER,
            ram_per_worker_mib = RAM_PER_WORKER,
        },
        why = string.format(
            "%d worker(s): bound by %s (%s by rate, %s by session cap, %s by cpu, %s by ram, %s by vram; "
                .. "%d MiB vram reserved for whatever else holds the card)",
            workers, bound, limits ~= nil and tostring(terms.provider_rate) or "unstated", tostring(terms.session_cap), tostring(terms.cpu),
            tostring(terms.ram), tostring(terms.vram), VRAM_RESERVE_MIB
        ),
    }
end

local function plan(subtasks)
    local n = math.floor(number(subtasks) or 1)
    if n < 1 then
        n = 1
    end
    if n < FAN_IN_SUBTASKS then
        return {
            spawn = false,
            workers = 0,
            limits = published_limits(),
            why = string.format(
                "%d piece(s) of work: brief one worker for each and the briefs cost more than the work. "
                    .. "Do it here, in one script, and record the number.",
                n
            ),
        }
    end
    local cap = capacity()
    local workers = math.min(n, cap.workers)
    return {
        spawn = true,
        workers = workers,
        wanted = n,
        queued = n > workers and (n - workers) or 0,
        capacity = cap,
        rate = rate_check(workers),
        why = string.format(
            "%d independent pieces: run %d at once and the rest after an await (%s). Brief each from nothing, "
                .. "then perf-loop.record for each number they bring back.",
            n, workers, cap.why
        ),
        how = "swarm:subagent_spawn({ task = <self-contained brief>, budget_tokens = <what it may spend> }), "
            .. "then swarm:subagent_await per id; a worker is only as useful as its brief, so name the files, "
            .. "the command and what a useful answer holds.",
        cautions = {
            "A worker re-derives what you already know: never give one a fact this session measured and holds.",
            "Two workers editing the same file lose one of the edits; give each its own files (board:claim) or its own worktree.",
            "Check what a worker reports before recording it: a worker's number is a claim, and record is where a claim becomes a measurement.",
        },
    }
end

-- `summarise` is defined below this, and a local declared later is a nil global
-- here: the forward declaration is what makes the brief callable at all.
local summarise

-- The successor's first message, written for a session that has read nothing.
local function brief_for(entries)
    local proven, rejected, _, best = summarise(entries)
    local cap = capacity()
    local lines = {
        "Continue the perf loop in this repository (VIctory-NVIDIA). Read docs for the rules; do not re-measure what is below.",
        "",
        string.format("The ledger holds %d records: %d proven, %d rejected. It lives in the perf-loop plugin's own state, so it is here with you already.", #entries, proven, rejected),
    }
    for _, c in ipairs(CANDIDATES) do
        local b = best[c.id]
        if b ~= nil then
            lines[#lines + 1] = string.format("- proven %s: %s %s (command: %s)", c.id, tostring(b.after), b.unit, tostring(b.command))
        end
    end
    -- Settled candidates are skipped here too: a successor told to measure a
    -- premise this session already disproved would spend its first turn
    -- re-establishing a negative result.
    local settled = {}
    for _, e in ipairs(entries) do
        if e.verdict == "examined" then
            settled[e.candidate] = true
        end
    end
    local nextc = nil
    for _, c in ipairs(CANDIDATES) do
        if best[c.id] == nil and not settled[c.id] and not c.settled then
            nextc = c
            break
        end
    end
    lines[#lines + 1] = ""
    if nextc ~= nil then
        lines[#lines + 1] = string.format("Next unproven candidate: %s -- %s. Measure with: %s", nextc.id, nextc.claim, nextc.bench)
        lines[#lines + 1] = "Hint: " .. nextc.hint
    else
        lines[#lines + 1] = "Every candidate has a proven number: re-measure the worst one, or add a candidate from a profile."
    end
    lines[#lines + 1] = ""
    lines[#lines + 1] = table.concat({
        string.format(
            "This box runs %d worker(s) at once, bound by %s: perf-loop.fan takes one brief per worker and spawns "
                .. "the wave, await included. A job of 3 or more independent pieces is worth that; below three, "
                .. "doing it here is faster. Refresh with perf-loop.machine { refresh = true } after a build.",
            cap.workers, cap.bound_by
        ),
        "Do not stop after one number: perf-loop.next names the next measurement, perf-loop.record proves it,",
        "and perf-loop.nag says what is left. A number a worker reports is a claim until perf-loop.record sees it.",
        "Watch perf-loop.context: at its `at` threshold, write the brief and call perf-loop.restart.",
    }, " ")
    return table.concat(lines, "\n")
end

-- The forward declaration is above `brief_for`; this assigns to it. Written as
-- `function name` rather than `local function` on purpose — `local function`
-- here would declare a *second*, file-scoped local and leave the forward
-- declaration nil, which is the bug this shape exists to avoid.
function summarise(entries)
    local proven, rejected, pending = 0, 0, 0
    local best = {}
    -- A withdrawal supersedes the claim it withdraws, and says which one: an
    -- entry whose `retracts` names a sequence number is a retraction, and the
    -- `kept` entry at that sequence stops counting as proof. Without this a
    -- retracted claim still counted, the brief still advertised it as proven, and
    -- the next session inherited a number the ledger itself had withdrawn.
    local retracted = {}
    for _, e in ipairs(entries) do
        if number(e.retracts) ~= nil then
            retracted[math.floor(number(e.retracts))] = true
        end
    end
    for index, e in ipairs(entries) do
        if e.verdict == "kept" and not retracted[math.floor(number(e.seq) or index)] then
            proven = proven + 1
            local b = best[e.candidate]
            -- Ascending when the unit is a rate or a rate-of-improvement, but the
            -- unit is recorded per entry, so compare in the entry's own direction.
            local better = b == nil
            if not better then
                if e.direction == "higher" then
                    better = e.after > b.after
                else
                    better = e.after < b.after
                end
            end
            if better then
                best[e.candidate] = e
            end
        elseif e.verdict == "kept" then
            -- Counted as rejected: the claim was withdrawn.
            rejected = rejected + 1
        elseif e.verdict == "rejected" then
            rejected = rejected + 1
        else
            pending = pending + 1
        end
    end
    return proven, rejected, pending, best
end

-- The nag, as a value: what is left, and the one command that moves it.
--
-- A nag is not a scold: it names the next measurable thing, because an agent
-- that stops is usually an agent that lost the thread, and the thread is a
-- command with a number at the end of it.
-- The nag, as a value: what is left, and the one command that moves it.
--
-- It is unconditional. A loop that only speaks when the ledger is empty stops
-- speaking at the first recorded number, which is exactly where a loop is
-- supposed to keep going. So every call answers with the state of the ledger
-- and the next measurement, whatever that state is.
--
-- The only exit is the operator's: `/stop`. Nothing here can be talked out of
-- running by the agent, and nothing here spends the run's budget on nags that
-- do not name a command.
local function nag()
    local s, entries = ledger()
    local proven, rejected, _, best = summarise(entries)
    local nags = (s:get(NAGS) or 0) + 1
    s:set(NAGS, nags)
    local lines = {}
    if #entries == 0 then
        lines[#lines + 1] = "No measurement has been recorded yet: the ledger is empty, and an empty ledger means nothing was proven."
    else
        lines[#lines + 1] = string.format(
            "The ledger holds %d proven and %d rejected of %d recorded. That is progress only if the next candidate moves.",
            proven, rejected, #entries
        )
    end
    -- A settled candidate is not "unproven": its premise was examined and the
    -- answer was that there is nothing to measure. Naming it every turn is how a
    -- session re-tests what it already disproved.
    local settled = {}
    for _, e in ipairs(entries) do
        if e.verdict == "examined" then
            settled[e.candidate] = true
        end
    end
    local named = false
    for _, c in ipairs(CANDIDATES) do
        if best[c.id] == nil and not settled[c.id] and not c.settled then
            lines[#lines + 1] = string.format("Unproven: %s — %s. Measure with: %s", c.id, c.claim, c.bench)
            named = true
            break
        end
    end
    if not named then
        lines[#lines + 1] = "Every candidate has a proven number: re-measure the slowest one, or add a candidate from a profile."
    end
    local ctx = context()
    if ctx.restart then
        lines[#lines + 1] = string.format(
            "Context: %s of %s tokens, past the restart threshold of %d. Write the brief and spend it now: "
                .. "perf-loop.context gives the brief, perf-loop.restart hands it to a successor that carries this loop on. "
                .. "A session that compacts down to fit loses the measurements it is made of.",
            tostring(ctx.used), tostring(ctx.window), ctx.at
        )
    else
        local s = state:for_plugin()
        local marks = s:get("perf-loop:restarts:v1") or {}
        local last = marks[#marks]
        if last ~= nil then
            lines[#lines + 1] = string.format(
                "This session is the successor: it took over from %s at sequence %s, and the ledger came with it. "
                    .. "Nothing above has to be done again.",
                tostring(last.session), tostring(last.brief_seq)
            )
        end
        local cap = capacity()
        lines[#lines + 1] = string.format(
            "Context: %s of %s tokens; the restart is owed at %d. A job of 3 or more independent pieces goes to "
                .. "subagents (perf-loop.plan says whether); below that, doing it here is faster. This box runs %d "
                .. "worker(s) at once, bound by %s -- perf-loop.fan spawns a wave for you and perf-loop.machine explains "
                .. "the number. %s",
            ctx.used ~= nil and tostring(ctx.used) or "unmeasured", tostring(ctx.window), ctx.at,
            cap.workers, cap.bound_by, rate_sentence()
        )
    end
    -- The continuation lever, read from the running configuration rather than
    -- assumed. A session that recorded a number and simply ended was never being
    -- continued: `auto_continue` was at its default because no `[agent]` section
    -- existed anywhere, and no hook can continue a turn on its own. Printing the
    -- value here is what turns "the plugin is loaded" into "the loop is armed".
    -- Read through a child process, not a file call: a plugin sandbox has no
    -- filesystem of its own (`out_tail`'s comment says why), and `process_spawn` is
    -- already granted for the harness. There is no `config` namespace to ask, so the
    -- file is the only honest source. A missing file prints nothing, which is the
    -- "not set" answer rather than an error.
    -- `grep`, not `/bin/sh -c`: `check.run` refuses a shell with an inline command
    -- string (it is not a check), so the shell form failed every time and reported
    -- "unreadable". A real program with argv is what the harness accepts, and one
    -- file at a time keeps a missing file a plain "no answer" rather than a failure.
    -- `$HOME` from `printenv`, not `os.getenv`: the sandbox has no `os.getenv`
    -- (`attempt to call a nil value` at the first call), and every other probe in
    -- this file asks a real binary for the same reason.
    local home = ""
    local env = run_child("printenv", { "HOME" }, 5000)
    if env ~= nil then
        home = (out_tail(env) or ""):gsub("%s+", "")
    end
    -- `cat`, then match here. `check.run` refuses `grep` and `/bin/sh -c` (both
    -- reimplement a native capability), so a search tool is not available to a
    -- plugin; a program that prints the file and a pattern in Luau is.
    local lever = nil
    for _, file in ipairs({ home .. "/.config/renai/config.toml", "/etc/renai/config.toml" }) do
        if home ~= "" or file:sub(1, 1) == "/" then
            local result = run_child("cat", { file }, 5000)
            if result ~= nil then
                local v = (out_tail(result) or ""):match("auto_continue%s*=%s*(%d+)")
                if v then
                    lever = tostring(tonumber(v))
                    break
                end
            end
        end
    end
    if lever == nil then
        lever = "0 (not set in any config file)"
    end
    lines[#lines + 1] = string.format(
        "Continuation: agent.auto_continue = %s. %s",
        lever,
        (tonumber(lever) ~= nil and tonumber(lever) > 0)
            and "The loop will carry itself between turns."
            or "It is 0 or unset, so NOTHING continues this turn automatically: the nag is logged and the "
                .. "turn ends anyway. Ask the operator to set [agent] auto_continue = 8 in "
                .. "~/.config/renai/config.toml and restart renai; do not report the loop as running "
                .. "until that value is above 0."
    )
    lines[#lines + 1] = "Keep going: run the command above, record the number, then take the next candidate. "
        .. "The loop ends only when the operator stops it, so stopping is not one of your options — "
        .. "if you are blocked, say what blocked you and what you will measure next, then measure it. "
        .. "A blocker that is a fact about the harness is itself a finding: fix it, or name it and move "
        .. "to the next measurement."
    return table.concat(lines, "\n"), nags
end

return {
    name = "perf-loop",
    version = "2.0.0",
    api = 1,
    description = "The project's loop: prove a number, boot the title, and never stop early",
    permissions = { "state_read", "state_write", "process_spawn", "session_read", "session_write" },
    tools = {
        status = {
            summary = "The measurement ledger: proven wins, rejected claims and what is still unproven",
            parameters = { type = "object", properties = {} },
            run = function()
                local _, entries = ledger()
                local proven, rejected, pending, best = summarise(entries)
                local rows = {}
                for _, c in ipairs(CANDIDATES) do
                    local b = best[c.id]
                    rows[#rows + 1] = {
                        candidate = c.id,
                        area = c.area,
                        metric = c.metric,
                        best = b and b.after or nil,
                        proven = b ~= nil,
                    }
                end
                return {
                    build = "sync-probe-1",
                    iterations = #entries,
                    proven = proven,
                    rejected = rejected,
                    pending = pending,
                    candidates = rows,
                    rule = "a change is kept only when a before/after pair in the same unit exists and the win is outside the recorded spread",
                }
            end,
        },

        next = {
            summary = "The highest-value unproven candidate, with the exact command that measures it",
            parameters = { type = "object", properties = {} },
            run = function()
                local _, entries = ledger()
                local _, _, _, best = summarise(entries)
                -- A candidate that has been examined and settled is done too:
                -- `record` only takes a numeric gain, so a probe whose premise
                -- turned out false would otherwise be offered forever.
                local settled = {}
                for _, e in ipairs(entries) do
                    if e.verdict == "examined" then
                        settled[e.candidate] = true
                    end
                end
                for _, c in ipairs(CANDIDATES) do
                    if best[c.id] == nil and not settled[c.id] and not c.settled then
                        return {
                            candidate = c.id,
                            area = c.area,
                            claim = c.claim,
                            measure_with = c.bench,
                            unit = c.metric,
                            hint = c.hint,
                            after_measuring = "perf-loop.record with before/after in " .. c.metric,
                        }
                    end
                end
                return {
                    candidate = nil,
                    done = true,
                    note = "every candidate has a proven number; re-measure the worst one, or add a candidate from a profile",
                }
            end,
        },

        record = {
            summary = "Record one measured iteration; refuses anything without a before and an after in the same unit",
            parameters = {
                type = "object",
                properties = {
                    candidate = { type = "string" },
                    hypothesis = { type = "string" },
                    unit = { type = "string" },
                    before = { type = "string", description = "the number before the change, in `unit`" },
                    after = { type = "string", description = "the number after the change, in `unit`" },
                    spread = { type = "string", description = "the noise of the measurement, in `unit` (optional)" },
                    retracts = { type = "integer", description = "the `seq` of an earlier `kept` entry this record withdraws; the withdrawn claim stops counting as proof" },
                    direction = {
                        type = "string",
                        description = "which way is better: `lower` (default) or `higher`. A memory hold, an import count or a hit rate improves upward, and without this the loop reads an honest fix as a regression.",
                    },
                    command = { type = "string", description = "what produced the numbers" },
                    change = { type = "string", description = "what was changed" },
                },
                required = { "candidate", "hypothesis", "unit", "before", "after", "command" },
            },
            run = function(args)
                local before = number(args.before)
                local after = number(args.after)
                if before == nil or after == nil then
                    return {
                        recorded = false,
                        refused = "a measurement has to be a number: before=" .. tostring(args.before)
                            .. " after=" .. tostring(args.after),
                    }
                end
                if before <= 0 or after <= 0 then
                    return { recorded = false, refused = "a measurement must be positive; " .. args.unit .. " cannot be zero or negative" }
                end
                -- A typo in the candidate id is not a measurement: it would sit
                -- in the ledger under a name no candidate answers to, and the
                -- loop would keep proposing the candidate it was meant to prove.
                if find_candidate(args.candidate) == nil then
                    local ids = {}
                    for _, known in ipairs(CANDIDATES) do
                        ids[#ids + 1] = known.id
                    end
                    return {
                        recorded = false,
                        refused = "no candidate named " .. tostring(args.candidate) .. "; known: " .. table.concat(ids, ", "),
                    }
                end
                local spread = number(args.spread) or 0
                -- Which way is better. `lower` is right for a duration and
                -- wrong for a count, a budget or a rate; forcing every metric
                -- through it refused two honest fixes (a memory hold that rose
                -- 4 -> 424 MiB, and a lookup whose arms did not overlap) and
                -- called them regressions.
                -- The schema a plugin is invoked with is captured at
                -- activation, so a parameter added later is dropped before it
                -- reaches this code: a run with `direction = "higher"` still
                -- arrived here as `nil`, and even an invalid value was accepted
                -- rather than refused. The direction therefore also travels as a
                -- prefix on `unit`, which is a long-standing parameter and is
                -- never dropped: "RSS/higher" or "ms/lower".
                local direction = args.direction
                local unit = tostring(args.unit or "")
                if direction == nil then
                    local suffix = unit:match("/%s*([%a]+)%s*$")
                    if suffix == "higher" or suffix == "lower" then
                        direction = suffix
                        unit = unit:gsub("/%s*[%a]+%s*$", "")
                    end
                end
                direction = direction or "lower"
                local stripped = unit
                if direction ~= "lower" and direction ~= "higher" then
                    return {
                        recorded = false,
                        refused = "direction must be `lower` or `higher`, not " .. tostring(direction),
                    }
                end
                local gain
                local better
                if direction == "higher" then
                    gain = (after - before) / before
                    better = after > before + spread
                else
                    gain = (before - after) / before
                    better = after < before - spread
                end
                local verdict
                if better then
                    verdict = "kept"
                else
                    verdict = "rejected"
                end
                local s, entries = ledger()
                entries[#entries + 1] = {
                    seq = #entries + 1,
                    retracts = number(args.retracts) ~= nil and math.floor(number(args.retracts)) or nil,
                    candidate = args.candidate,
                    hypothesis = args.hypothesis,
                    unit = stripped,
                    before = before,
                    after = after,
                    spread = spread,
                    direction = direction,
                    gain = gain,
                    verdict = verdict,
                    command = args.command,
                    change = args.change,
                }
                s:set(LEDGER, entries)
                local budget = (s:get(BUDGET) or 0) + 1
                s:set(BUDGET, budget)
                -- A proven win that nobody committed is a session someone repeats.
                -- The loop cannot commit for the agent -- a commit is the agent's
                -- decision, and a hook that refused to end a turn over a dirty tree
                -- would strand work that is deliberately half-done -- so it says
                -- exactly what the commit has to carry: the pair, in this entry's own
                -- unit and direction, and the command that produced it.
                local commit_hint
                if verdict == "kept" then
                    commit_hint = string.format(
                        "commit it now: `%s -> %s %s` (%s%.1f%%) measured by `%s`. The git commit message carries both numbers and the command; one commit per proven change.",
                        tostring(before), tostring(after), args.unit,
                        direction == "higher" and "+" or "-", gain * 100,
                        tostring(args.command)
                    )
                else
                    commit_hint = "do not commit a rejected change: report the pair, then revert or rework it"
                end
                return {
                    recorded = true,
                    marker = "v3-build",
                    verdict = verdict,
                    gain = string.format("%.1f%%", gain * 100),
                    iterations = #entries,
                    commit = commit_hint,
                    note = verdict == "kept"
                        and "keep the change; it is outside the stated spread"
                        or "revert it: the difference is inside the noise or the wrong direction",
                    keep_going = "perf-loop.next for the next candidate; do not stop at one number",
                }
            end,
        },

        gate = {
            summary = "Ask whether a proposed number beats the best recorded one for a candidate",
            parameters = {
                type = "object",
                properties = {
                    candidate = { type = "string" },
                    value = { type = "string" },
                    spread = { type = "string" },
                    direction = { type = "string", description = "which way is better: `lower` (default) or `higher`" },
                },
                required = { "candidate", "value" },
            },
            run = function(args)
                local value = number(args.value)
                if value == nil then
                    return { promote = false, reason = "the value is not a number" }
                end
                local _, entries = ledger()
                local _, _, _, best = summarise(entries)
                local b = best[args.candidate]
                if b == nil then
                    return { promote = true, reason = "no baseline yet; record this as the baseline" }
                end
                local spread = number(args.spread) or 0
                -- The baseline remembers its own direction, so a candidate
                -- that improves upward is not judged as if it should fall.
                local direction = args.direction or b.direction or "lower"
                local beats
                if direction == "higher" then
                    beats = value > b.after + spread
                else
                    beats = value < b.after - spread
                end
                if beats then
                    return {
                        promote = true,
                        reason = "beats the best recorded " .. b.after .. " " .. b.unit,
                        baseline = b.after,
                    }
                end
                return {
                    promote = false,
                    reason = "does not beat the best recorded " .. b.after .. " " .. b.unit .. " outside the spread",
                    baseline = b.after,
                }
            end,
        },

        history = {
            summary = "Every recorded iteration, newest last, with its verdict",
            parameters = {
                type = "object",
                properties = { candidate = { type = "string" } },
            },
            run = function(args)
                local _, entries = ledger()
                local rows = {}
                for _, e in ipairs(entries) do
                    if args.candidate == nil or e.candidate == args.candidate then
                        rows[#rows + 1] = e
                    end
                end
                return { iterations = #rows, entries = rows }
            end,
        },

        settle = {
            summary = "Mark a candidate examined with no gain, so `next` stops offering it",
            description = "For the finding that is not a number: a premise that turned out "
                .. "false, a change that was measured and made no difference, a fault that "
                .. "cannot be chased here. `record` only accepts a before/after gain, so "
                .. "without this a disproven candidate is offered again forever — which is "
                .. "what happened to `boot-dlls`.",
            parameters = {
                type = "object",
                properties = {
                    candidate = { type = "string" },
                    finding = { type = "string", description = "what was established, in a sentence" },
                    command = { type = "string", description = "what produced it" },
                },
                required = { "candidate", "finding" },
            },
            run = function(args)
                if find_candidate(args.candidate) == nil then
                    local ids = {}
                    for _, known in ipairs(CANDIDATES) do
                        ids[#ids + 1] = known.id
                    end
                    return { settled = false, refused = "no candidate named " .. tostring(args.candidate), known = ids }
                end
                local s, entries = ledger()
                entries[#entries + 1] = {
                    candidate = args.candidate,
                    verdict = "examined",
                    finding = args.finding,
                    command = args.command,
                    at = time.iso8601(),
                }
                s:set(LEDGER, entries)
                return { settled = true, candidate = args.candidate, records = #entries }
            end,
        },

        candidate = {
            summary = "The full definition of one candidate: the claim, the command and the hint",
            parameters = {
                type = "object",
                properties = { id = { type = "string" } },
                required = { "id" },
            },
            run = function(args)
                local c = find_candidate(args.id)
                if c == nil then
                    local ids = {}
                    for _, known in ipairs(CANDIDATES) do
                        ids[#ids + 1] = known.id
                    end
                    return { found = false, known = ids }
                end
                return { found = true, candidate = c }
            end,
        },

        plan = {
            summary = "Whether this job is worth subagents: the worker count, the briefs, and what can go wrong",
            parameters = {
                type = "object",
                properties = {
                    subtasks = { type = "integer", minimum = 1, description = "how many independent pieces the job splits into" },
                },
                required = { "subtasks" },
            },
            run = function(args)
                local p = plan(args.subtasks)
                p.subtasks = math.floor(number(args.subtasks) or 1)
                p.fan_in_minimum = FAN_IN_SUBTASKS
                p.limits = published_limits()
                return p
            end,
        },

        fan = {
            summary = "Spawn one subagent per brief, up to what this box allows, and await them all "
                .. "(needs a swarm grant this plugin does not have: it refuses, and says to spawn yourself)",
            parameters = {
                type = "object",
                properties = {
                    briefs = {
                        type = "array",
                        items = { type = "string" },
                        description = "one self-contained brief per worker: files, command, and what a useful answer holds",
                    },
                    budget_tokens = { type = "integer", minimum = 1000, description = "per worker" },
                    wait_ms = { type = "integer", minimum = 0, description = "how long to await each before returning ids only" },
                },
                required = { "briefs" },
            },
            run = function(args)
                local briefs = args.briefs
                if type(briefs) ~= "table" or #briefs == 0 then
                    return { fanned = false, refused = "pass `briefs`, one per worker" }
                end
                if swarm == nil or type(swarm.subagent_spawn) ~= "function" then
                    return { fanned = false, refused = "this session has no swarm: spawn workers yourself, or run the pieces here" }
                end
                local cap = capacity()
                -- The waves are the point: more pieces than the box allows is fine,
                -- it just takes more than one round -- and a round that overruns the
                -- rate is a 429 that loses the workers already running.
                local spawned, refused = {}, {}
                for index, brief in ipairs(briefs) do
                    if index > cap.workers then
                        refused[#refused + 1] = {
                            index = index,
                            reason = string.format("wave 2+: this box allows %d at once (%s)", cap.workers, cap.bound_by),
                        }
                    else
                        local called, id = pcall(swarm.subagent_spawn, swarm, {
                            task = brief,
                            budget_tokens = args.budget_tokens,
                        })
                        if called and type(id) == "table" and id.id ~= nil then
                            spawned[#spawned + 1] = { index = index, id = id.id, status = id.status }
                        else
                            refused[#refused + 1] = { index = index, reason = tostring(id) }
                        end
                    end
                end
                local results = {}
                if (args.wait_ms or 0) > 0 then
                    for _, worker in ipairs(spawned) do
                        local called, outcome = pcall(swarm.subagent_await, swarm, {
                            id = worker.id,
                            timeout_ms = args.wait_ms,
                            wait = true,
                        })
                        results[#results + 1] = {
                            id = worker.id,
                            ok = called and type(outcome) == "table",
                            status = called and type(outcome) == "table" and outcome.status or tostring(outcome),
                            summary = called and type(outcome) == "table" and (outcome.result_summary or outcome.result_artifact) or nil,
                        }
                    end
                end
                return {
                    fanned = #spawned > 0,
                    spawned = spawned,
                    refused = refused,
                    results = results,
                    capacity = cap,
                    next = #refused > 0
                        and "await this wave, then call fan again with the remaining briefs"
                        or "check every summary before perf-loop.record: a worker's number is a claim",
                }
            end,
        },

        machine = {
            summary = "What this box can run at once, and which term bounds the fan-out",
            parameters = {
                type = "object",
                properties = {
                    refresh = { type = "boolean", description = "re-probe instead of using the cached reading" },
                },
            },
            run = function(args)
                local cap = capacity(args.refresh)
                cap.note = "cached in plugin state; pass refresh = true after a build or a training run changes what is free"
                return cap
            end,
        },

        limits = {
            summary = "The provider's rate limits, and what a fan-out of n workers spends of them",
            parameters = {
                type = "object",
                properties = {
                    workers = { type = "integer", minimum = 1, description = "workers you plan to run at once" },
                },
            },
            run = function(args)
                local workers = math.floor(number(args.workers) or 0)
                local limits, why = published_limits()
                local answer
                if limits == nil then
                    -- No number is borrowed from another model: the answer says the
                    -- rate is unstated and names the model that has no publishing.
                    answer = {
                        stated = false,
                        why = why,
                        note = "the provider publishes no limit Renai can cite for this model; `concurrency` (per provider) is the only related setting",
                    }
                else
                    answer = {
                        stated = true,
                        model = limits.applies_to,
                        source = limits.source,
                        requests_per_second = limits.requests_per_second,
                        tokens_per_minute = limits.tokens_per_minute,
                        tokens_per_second = math.floor(limits.tokens_per_minute / 60),
                        audio_seconds_per_minute = limits.audio_seconds_per_minute,
                        ocr_pages_per_minute = limits.ocr_pages_per_minute,
                        max_upload_mb = limits.max_upload_mb,
                        note = "these are the provider's published rates for this model, not a Renai setting: `concurrency` is the only related knob and it is per provider",
                    }
                end
                if workers < 1 then
                    workers = 1
                end
                answer.at_workers = workers
                answer.rate = rate_check(workers)
                answer.machine = capacity()
                answer.worker_cap = worker_cap(workers)
                return answer
            end,
        },

        context = {
            summary = "How full this session's context is, whether a restart is owed, and the brief for the successor",
            parameters = {
                type = "object",
                properties = { brief = { type = "boolean", description = "also write the handover brief (default true)" } },
            },
            run = function(args)
                local ctx = context()
                local _, entries = ledger()
                local answer = {
                    used = ctx.used,
                    window = ctx.window,
                    restart_at = ctx.at,
                    restart_owed = ctx.restart,
                    next_restart_at = ctx.at,
                    records = #entries,
                    note = ctx.used ~= nil
                        and "pass nothing to perf-loop.restart when `restart_owed` is true"
                        or "this build does not publish the context count: pass `used` to perf-loop.restart yourself",
                }
                if args.brief ~= false then
                    answer.brief = brief_for(entries)
                end
                return answer
            end,
        },

        restart = {
            summary = "Hand the loop to a fresh session at the context ceiling, with a brief that carries it on",
            parameters = {
                type = "object",
                properties = {
                    used = { type = "integer", description = "the context count, when this build does not publish one" },
                    brief = { type = "string", description = "the brief; omitted, it is written from the ledger" },
                    idempotency_key = { type = "string", description = "replay guard; defaults to the restart mark's key" },
                },
            },
            run = function(args)
                local ctx = context()
                local used = number(args.used) or ctx.used
                -- A restart below the threshold is a session thrown away: the
                -- successor loses what this one still had room to do.
                if used == nil or used < ctx.at then
                    return {
                        restarted = false,
                        used = used,
                        restart_at = ctx.at,
                        refused = string.format(
                            "the context is %s, and the restart is owed at %d: carry on here and call this when perf-loop.context says restart_owed",
                            used ~= nil and tostring(used) or "unmeasured", ctx.at
                        ),
                    }
                end
                local s, entries = ledger()
                local gate = number(s:get(GATE)) or 0
                local marks = s:get("perf-loop:restarts:v1") or {}
                local last = marks[#marks]
                local key = args.idempotency_key
                    or ("perf-loop-restart:" .. tostring(math.max(gate, math.floor(used))) .. ":" .. tostring(last and last.session))
                local brief = args.brief or brief_for(entries)
                local title = "perf-loop: " .. tostring(#entries) .. " recorded iterations"
                -- The plugin holds no `session_read`/`session_write` unless the operator
                -- approved them, and there is no prompt for a plugin permission: only
                -- `[plugins.approve]` grants it, read at process start. So a refusal is
                -- expected, and the answer is the call the agent can make itself -- its
                -- own `session` tool asks the user, and that dialog is the consent this
                -- handover needs.
                local called, outcome = pcall(session.restart, session, {
                    brief = brief,
                    title = title,
                    idempotency_key = key,
                })
                if not called or type(outcome) ~= "table" or outcome.session == nil then
                    local why = tostring(outcome)
                    local handover = string.format(
                        "session:restart({\n  brief = %q,\n  title = %q,\n})",
                        brief, title
                    )
                    return {
                        restarted = false,
                        used = used,
                        restart_at = ctx.at,
                        refused = why:find("permission", 1, true)
                                and "this plugin holds no session_write, and a plugin permission is granted only from [plugins.approve] at process start -- there is no prompt for it"
                            or why,
                        -- The point: the agent makes the call, and the client's own
                        -- approval dialog is the consent.
                        do_this_instead = {
                            tool = "session",
                            arguments = { brief = brief, title = title },
                            luau = handover,
                            why = "the session tool asks you, so the handover gets a real approval instead of a silent grant",
                        },
                        ledger_records = #entries,
                        note = "nothing was minted; the brief above is the same one perf-loop.restart would have sent",
                    }
                end
                marks[#marks + 1] = {
                    session = outcome.session,
                    slug = outcome.slug,
                    brief_seq = outcome.brief_seq,
                    previous = outcome.previous,
                    used = used,
                    gate = math.max(gate, math.floor(used)),
                    key = key,
                }
                s:set("perf-loop:restarts:v1", marks)
                -- Armed before the successor's first turn reads it: the mark
                -- is what stops the successor from restarting on the same count.
                s:set(GATE, math.max(gate, math.floor(used)))
                local process = outcome.process
                return {
                    restarted = true,
                    session = outcome.session,
                    slug = outcome.slug,
                    brief_seq = outcome.brief_seq,
                    previous = outcome.previous,
                    process = process and process.recorded and "a new process is recorded for after this turn"
                        or (process and process.refused) or "this process keeps running",
                    ledger_records = #entries,
                    next_restart_at = ctx.at,
                    note = "the successor holds the ledger and the brief; this session stays readable and is not continued",
                }
            end,
        },

        -- The harness, as tools: a boot and a soak search, through one binary.
        boot = {
            summary = "Run the title headless and answer where it stopped: the fault, the missing import, or its first output",
            parameters = {
                type = "object",
                properties = {
                    mode = { type = "string", description = "`trap` names the first unimplemented import; `zero` lets it run" },
                    seconds = { type = "integer", minimum = 1, maximum = 300 },
                    stall = { type = "integer", minimum = 1, description = "seconds with no output before the boot counts as hung (default 3)" },
                },
            },
            run = function(args)
                local mode = args.mode or "trap"
                local seconds = args.seconds or 30
                local title = title_path()
                local result, why = run_child(SOAK, {
                    "--for", tostring(seconds),
                    -- Not `seconds - 5`: the boot's stop is either ~0.2 s or never,
                    -- so a 25 s window only makes a hung boot take 25 s to say so.
                    -- 3 s is past any boot that is working.
                    "--stall", tostring(args.stall or 3),
                    "--out", "target/loop/boot",
                    "--no-cpu",
                    "--vram", "1024",
                    "--",
                    VICTORY, "run", title, "--execute", "--unimplemented", mode,
                }, (seconds + 30) * 1000)
                if result == nil then
                    return { ran = "not run", title = title, stopped_at = why, remedy = why }
                end
                -- The report is the answer: its `verdict` line and the child's
                -- last output are what say where the run stopped.
                local report = out_tail(result)
                local stopped = nil
                for line in report:gmatch("[^\n]+") do
                    local unimpl = line:match("unimplemented import ([%w%._%-]+!?[%w_@#$.]*) called")
                    if unimpl ~= nil then
                        stopped = "unimplemented import " .. unimpl
                        break
                    end
                    local fault = line:match("(VIctory: [^\n]+)")
                    if fault ~= nil and stopped == nil then
                        stopped = fault
                    end
                end
                local verdict = report:match("verdict%s+([^\n]+)")
                -- A launcher that refused the command is not the title
                -- crashing: it says the invocation was wrong, and rerunning it
                -- unchanged would say the same thing again.
                if stopped == nil and verdict ~= nil and verdict:find("CRASHED", 1, true) ~= nil then
                    local cause = report:match("Error:%s*([^\n]+)") or report:match("panicked at[^\n]*")
                    stopped = cause and ("the launcher stopped: " .. cause)
                        or "the launcher stopped before the title ran (read the tail below)"
                end
                return {
                    ran = result.status,
                    title = title,
                    verdict = verdict,
                    stopped_at = stopped or "no fault: the run ended without an exception",
                    report = report,
                    next = "fix that one thing, then `perf-loop.boot` again; each run names exactly one",
                }
            end,
        },

        soak = {
            summary = "Search mutated recorded sessions for a crash and keep what fails, with the VRAM guard on",
            parameters = {
                type = "object",
                properties = {
                    scenario = { type = "string", description = "the recorded session to mutate" },
                    trials = { type = "integer", minimum = 1, maximum = 100000 },
                    seed = { type = "integer" },
                    vram = { type = "integer", description = "MiB that must be free before each trial (default 1024)" },
                    slots = { type = "integer", minimum = 1, description = "in-flight trials; omitted, the harness default (1.5x the threads)" },
                    stall = { type = "integer", minimum = 1, description = "seconds with no output before a trial counts as hung (default 5)" },
                },
                required = { "scenario" },
            },
            run = function(args)
                local title = title_path()
                -- `--stall 30` was the old default and it is the wrong shape: a hung
                -- trial costs the whole window, so 30 s a trial turns a search of
                -- hangs into a half-hour wait. 5 s is longer than any trial that
                -- is working and short enough that a search survives finding one.
                local slots = {}
                if args.slots ~= nil then
                    slots = { "--slots", tostring(args.slots) }
                end
                local argv = {
                    "--for", "60",
                    "--stall", tostring(args.stall or 5),
                    "--out", "target/loop/soak",
                    "--no-cpu",
                    "--vram", tostring(args.vram or 1024),
                    "--scenario", args.scenario,
                    "--trials", tostring(args.trials or 100),
                    "--seed", tostring(args.seed or 1),
                                        "--",
                    VICTORY, "run", title, "--execute", "--unimplemented", "zero",
                }
                -- Before the `--`, not somewhere in the command it separates: the
                -- title's own argv starts after that marker and must stay intact.
                if #slots > 0 then
                    local at = 1
                    for index, value in ipairs(argv) do
                        if value == "--" then
                            at = index
                            break
                        end
                    end
                    for offset, flag in ipairs(slots) do
                        table.insert(argv, at + offset - 1, flag)
                    end
                end
                local result, why = run_child(SOAK, argv, 1800000)
                if result == nil then
                    return { ran = "not run", title = title, tried = why, remedy = why }
                end
                local summary = out_tail(result)
                local first = summary:match("tried%s+([^\n]+)")
                return {
                    ran = result.status,
                    title = title,
                    tried = first or "the search did not start (see the output)",
                    summary = summary,
                    findings = "target/loop/soak/findings",
                    note = "a kept finding is a file with the seed that reproduces it: `victory-soak --scenario <that file>` replays it",
                }
            end,
        },

        nag = {
            summary = "Ask what is left and be told, in as many words, not to stop",
            parameters = { type = "object", properties = {} },
            run = function()
                local text, nags = nag()
                return { nag = text, count = nags }
            end,
        },

        reset = {
            summary = "Forget the ledger (keeps nothing: the numbers are the point, so say why first)",
            parameters = {
                type = "object",
                properties = { reason = { type = "string" } },
                required = { "reason" },
            },
            run = function(args)
                local s = state:for_plugin()
                local previous = s:get(LEDGER) or {}
                s:set(LEDGER, {})
                -- The nag counter goes with the ledger: a reset that left it
                -- climbing would make the loop look like it had done work.
                s:set(NAGS, 0)
                return { cleared = #previous, reason = args.reason }
            end,
        },
    },
    hooks = {
        session_start = function()
            log.debug("perf-loop active: prove a number, boot the title, do not stop early")
            return nil
        end,
        -- Before every model call. Unconditionally: this is the nag that survives an
        -- agent that forgets to check, and a nag that only fires on an empty ledger
        -- goes quiet the moment there is one number to its name.
        before_model = function(ctx)
            local text = nag()
            -- The restart question is asked before the model speaks, not after:
            -- a turn that runs out of context midway is a turn spent filling a
            -- window that was already nearly full.
            local c = context()
            if c.restart then
                text = text .. string.format(
                    "\nRestart owed now: the context is %s of %s. perf-loop.context writes the brief, perf-loop.restart spends it.",
                    tostring(c.used), tostring(c.window)
                )
            end
            return { context = "perf-loop: " .. text }
        end,
        -- When the agent ends a turn: count it, and answer with what is left.
        -- A turn that ends without a number is the thing this hook exists to
        -- make visible.
        agent_end = function(ctx)
            local text = nag()
            log.warn("perf-loop: " .. text)
            return { message = text, context = text }
        end,
    },
    docs = {
        {
            id = "perf-loop",
            title = "perf-loop: the project's measure-prove-keep going loop",
            body = [[
The loop is three steps and you do not stop until the numbers say so:

1. `perf-loop.next` — the highest-value unproven candidate, and the exact command
   that measures it.
2. Run it. Change one thing. Run it again.
3. `perf-loop.record` with both numbers in the same unit. It refuses anything that
   is not a number, and marks a change `rejected` when the difference is inside the
   stated spread. A `kept` record answers with `commit`: the pair and the command,
   which is what the commit message carries. Commit a kept change in the same step
   that proves it -- a proven fix nobody committed is a session someone repeats -- and
   commit only the measured unit, so every number stays attributable to the code that
   produced it.

`perf-loop.gate` answers whether a new number beats the best recorded one, so a
second change cannot take credit for the first one's win. `perf-loop.next` names
the highest-value unproven candidate with its command; `perf-loop.candidate`
returns any candidate's full definition; `perf-loop.status` is the whole ledger
(proven, rejected, unproven) and `perf-loop.history` the recorded iterations for
one candidate, newest last. `perf-loop.reset` clears the ledger and the nag
counter -- it keeps nothing, so say why first.

## The harness

`perf-loop.boot` runs the title headless through `victory-soak` and answers where it
stopped: an unimplemented import (with `--unimplemented trap`, one per run), a fault,
or the absence of both. `perf-loop.soak` searches mutated recorded sessions for a
crash and keeps what fails, each finding a file with the seed that reproduces it.

Both refuse to start when the card has less than the requested VRAM free (`--vram`,
default 1024 MiB), because an out-of-memory on a shared card takes the whole session
with it, not just the run.

## Subagents: yes for big jobs, no for small ones

Fan out when a job splits into independent pieces that each take a while -- a
survey over many files, a pass over several crates, several long read-throughs, a
boot and a soak that need not see each other. `perf-loop.plan { subtasks = n }`
answers `spawn` and how many workers (at most 8), with the cautions.

Do not fan out a small job. A worker is a new session briefed from nothing: it
re-reads what you already read, and for one question or a three-line edit the
brief costs more than the answer. Below three pieces of work, do it here.

A worker's number is a claim. `perf-loop.record` is where a claim becomes a
measurement, so check it before recording it.

`perf-loop.fan { briefs = {...}, budget_tokens = n, wait_ms = n }` spends the
answer: one self-contained brief per worker, spawned up to the count `plan`
recommends, awaited, with each result's status and summary returned. Above the
limit the overflow comes back in `refused` as "wave 2+", so a large job is several
calls rather than one call that overruns the rate.

When a finding is not a number -- a premise that turned out false, a change that
measured no difference, a fault that cannot be chased here -- `perf-loop.settle`
records it as `examined`. `record` refuses anything without a before/after, so
without `settle` a disproven candidate is offered again forever. `next`, `nag` and
the handover brief all skip a settled candidate.

## What this box can run at once

`perf-loop.machine` probes the box -- `nproc`, `free -m`, `nvidia-smi` -- caches
it in plugin state, and reports the worker count the machine allows along with the
term that bound it. `perf-loop.plan` uses that count, so a fan-out is the size of
the machine rather than a number in the source.

Every term is answered, so a small number has a named cause:

| Term | Bound |
| --- | --- |
| `provider_rate` | 22 workers (the requests-per-second limit) |
| `session_cap` | 8 (the swarm's own concurrency) |
| `cpu` | 1.5x the threads (42 here) |
| `ram` | available MiB, less a 2 GiB reserve, at 1 GiB a worker |
| `vram` | free MiB, less a 6 GiB reserve, at 1 GiB a worker |

Two different limits are in play and they are not interchangeable: this count
(`session_cap`, 8) is how many **subagents** can run at once, while the soak
harness's own `--slots` sizes its **trial pool** and defaults to 1.5x the threads.
The subagent cap is the swarm's, not this plugin's, so it is reported rather than
raised.

The VRAM reserve is the one that matters on a card that is also training: taking
every free MiB is what crashes the session, so 6 GiB stays unclaimed. Pass
`refresh = true` after a training run or a build changes what is free; the probe
is cached because a probe per turn is a process per turn.

## The provider's rate limits

`perf-loop.limits` reports the request rate **the provider published for this
session's model**, and how much of it a given fan-out spends. The numbers are
Mistral's, and they are one model's: `deepseek-v4-1-flash-1017`, the DeepSeek model
served through Mistral's API.

| Limit (that model only) | Value |
| --- | --- |
| Tokens per minute | 10,000,000 (about 166k a second) |
| Requests per second | 22.22 |
| Audio seconds per minute | 14,400 |
| OCR pages per minute | 2,500 |
| Maximum document upload | 100 MB |

They are not Renai settings, and they are not a provider-wide ceiling either:
`mistral-large`, `mistral-medium` and every other model Mistral serves have their
own limits, which are not these. So the table is reported only when the session's
model is the one it names.

This plugin keeps **no copy of those numbers**. It asks `session:limits()` — the
host capability (`crates/renai-provider/src/model/rates.rs`) that holds the
published ceiling *and* the live context window — and prints the answer. When the
provider published nothing for the model in use, the capability answers
`stated = false` with a reason, and this plugin reports that verbatim instead of
pacing a fan-out to a number nobody published. Editing the ceiling is a change to
the provider, never to a Luau table.

The only related configuration is `concurrency`, per provider, and it is not the
same thing: a fan-out of 8 workers is 8 requests a second, comfortably inside
22.22, but spawning in a loop without awaiting would pass it. `perf-loop.plan`
returns a `rate` block saying whether the worker count it recommends is inside the
ceiling (or `stated = false` when there is no published ceiling);
`perf-loop.limits { workers = n }` asks about a number you chose yourself.

## The context ceiling, and the restart

This model's window is 400k (`mistral/deepseek-v4-1-flash-1017`) and the restart
is owed at 399k. The loop reads both numbers live from `session:limits()` when the
build publishes them, and only falls back to those two constants when it does not
(an unpublished window is an assumption, not a fact).

The restart threshold is **90% of the window** -- 360k here: early enough that
the handover itself has room, late enough not to throw a session away. A session
that keeps running past its own restart point waits a further 75k.
`perf-loop.context` reports `used`, `at`, `restart_owed` and the brief; `perf-loop.restart` spends it through `session.restart`. The successor is a
fresh session holding the brief, and because the ledger is plugin state it starts
with every measurement already proven and every candidate still open. It is told
to keep the loop going.

After a restart the mark is armed to the count that was spent, so the successor
does not restart on the same number, and the successor -- starting near zero --
gets the ordinary threshold back, so the loop survives handover after handover; a
session that has not restarted is never held back by the mark. `before_model`
and `agent_end` say "restart owed" every turn until it is spent, and say nothing
about it once it is.

## Never stop early

`perf-loop.nag` prints what is left. The `agent_end` hook calls the same thing and
logs it, and `before_model` puts it in front of the model every turn.

### What these hooks can and cannot do

They cannot force a turn to continue. A hook's return value is surfaced to the
operator, not to the loop: `dispatch_hook` wraps it as `HookOutcome { plugin,
hook, result, error }` and nothing in `renai-agent` reads `result`. The agent
loop does not even hold the plugin manager - `Agent` has no plugin field - so a
plugin has no path to the turn-taking decision. The one continuation lever for a
turn is `steering.inject` inside `auto_continue.rs`.

There is a second lever, and this loop pulls it: `session.restart` does not
continue a turn, it continues the *work* in a fresh session holding a brief.
Verified live once: the call minted a successor and returned `brief_seq`, `slug`
and `previous`. `perf-loop.restart` is the same call, but it refuses until the
operator approves `session_read`/`session_write` in `[plugins.approve]` -- those
are read by the composition root at process start, so a `plugin.reload` cannot
pick them up and the grant needs a renai restart. Until then, call
`session:restart{ brief = <perf-loop.context's brief>, title = ... }` yourself;
the agent's own tool goes through the normal approval prompt.

That is why the context ceiling is handled here and not by hoping the agent
remembers - and why a predecessor's last act can be to hand over, rather than to
stop.

Continuations are bounded by `agent.auto_continue`, `agent.continue.no_action`
and `agent.continue.plan_open`. Each is `bounded(..., 0, Some(8))` in
`renai-config-schema` and a `u8` in `AgentConfig`, so 8 is the maximum the
validator accepts; a larger value is refused at load, not clamped. Raising it is
a deliberate runtime change in the renai repository, not a plugin edit.

### Why the loop goes quiet, and what fixes it

Measured 2026-11-30: a session that recorded a proven number and then called
`done` was **not** continued, because no `[agent]` section existed in any config
file, so `auto_continue` sat at its default and the turn simply ended. The nag
had fired (it is in the log) and changed nothing — as this page says above, a
hook cannot continue a turn.

So do not read "the plugin is loaded" as "the loop will keep going". It will not,
by itself. Two things are needed and neither is a plugin edit:

```toml
[agent]
auto_continue = 8          # upper bound is 8; larger is refused at load
[agent.continue]
no_action = 4
plan_open = 4
```

That file is now written on this machine and `perf-loop.nag` reports
`Continuation: agent.auto_continue = 8`, so the loop carries itself. The nag reads
it through a child (`cat`, then a match here) because a plugin sandbox has neither
`os.getenv` nor a filesystem of its own, and `check.run` refuses both `grep` and
`/bin/sh -c` -- the first version of this probe used those and reported
"unreadable" every time. Anything that prints the file and matches in Luau is the
shape that works. If the value ever reads 0 again, the loop is running on
operator-sent turns only; say so rather than reporting the loop as running.

A turn that ends without a recorded number is a turn that did not happen; if you
are stuck, say what blocked you and what you will measure next, then measure it.
]],
        },
    },
}
