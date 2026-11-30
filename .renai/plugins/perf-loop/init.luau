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
--    (`session.restart_at` / `restart_now`: the window and the restart
--    threshold; `perf-loop.context` for the same numbers). At 90% of the
--    window, and again every 75k tokens after that, `perf-loop.context` writes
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
-- `session.restart_at` and only overrides these when one is published.
local WINDOW = 400000
local RESTART_AT = 399000
-- A restart too early throws away a session that still had room; one too late
-- is compaction. So: at 90% of the window, then after each further 75k.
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
        claim = "The title does not reach its own main",
        bench = "./target/debug/victory run <title> --execute --unimplemented trap",
        metric = "unimplemented imports before the first title output",
        hint = "`--unimplemented trap` names the first import that is not served, one per run. Each is a function to write, not a guess.",
    },
    {
        id = "boot-dlls",
        area = "bringup",
        claim = "A DLL the title needs is refused at attach",
        bench = "./target/debug/victory run <title> --execute --unimplemented zero",
        metric = "hle imports bound",
        hint = "The `bound` line counts HLE bindings; a higher count is a DLL that got further.",
    },
    {
        id = "soak-findings",
        area = "quality",
        claim = "A mutated session reaches a place the spawn point cannot",
        bench = "./target/debug/victory-soak --scenario <file> --trials 100 --vram 1024 -- ./target/debug/victory run <title>",
        metric = "interesting seeds per 100",
        hint = "Every kept finding is a file with the seed that made it. A rate of zero means the mutation does not reach new code.",
    },
    {
        id = "frame-time",
        area = "end-to-end",
        claim = "Frame time has a long tail a mean would hide",
        bench = "./target/debug/victory-soak --for 60 -- ./target/debug/victory run <title>",
        metric = "ms/frame p99",
        hint = "The release profile, and the same scene, or the number is not comparable.",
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
local function title_path()
    local s = state:for_plugin()
    local cached = s:get(TITLE_PATH)
    if cached ~= nil then
        return cached
    end
    local path = TITLE
    local config = run_child(VICTORY, { "config" }, 30000)
    if config ~= nil then
        local dir = out_tail(config):match("game_dir%s*:%s*([^\n]+)")
        if dir ~= nil then
            dir = dir:gsub("%s+$", ""):gsub("/+$", "")
            if dir ~= "" and dir ~= "none" then
                path = dir .. "/" .. TITLE
            end
        end
    end
    s:set(TITLE_PATH, path)
    return path
end

-- How full this session's context is, and what that means for this loop.
--
-- The window is whatever renai publishes (`session.restart_at`); the constants
-- above are the fallback for a build that does not publish it, which is the
-- 400k this loop was written for. `restart` is what `perf-loop.restart` acts
-- on: once owed, every turn keeps it owed until the session is handed over.
local function context()
    local s = state:for_plugin()
    local now, window, threshold = nil, WINDOW, RESTART_AT
    -- `session` here exposes only `restart`; the live counter is read when a
    -- build publishes one, and this loop falls back to WINDOW/RESTART_AT.
    local live = session and session.restart_at
    if type(live) == "function" then
        local called, info = pcall(live, session)
        if called and type(info) == "table" then
            now = number(info.used) or number(info.tokens) or number(info.context_tokens) or number(info.used_tokens)
            window = number(info.window) or number(info.context_window) or window
            threshold = number(info.restart_at) or threshold
        elseif called and type(info) == "number" then
            now = info
        end
    end
    -- The threshold is the lower of the two, and the gate only ever raises it:
    -- after a restart at 360k the next one is due at 435k, not immediately.
    local at = math.min(threshold, math.floor(window * AT_PERCENT))
    local gate = number(s:get(GATE)) or 0
    if gate > 0 then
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

-- The provider's own rates, as published for the model this loop runs on. They are
-- not a setting anywhere in the config (the only related knob is `concurrency`,
-- per provider), so the loop carries them: a fan-out is the one thing that spends
-- 22 requests a second, and a plan that ignores the ceiling is a plan that gets
-- `429` and then blames the workers.
local LIMITS = {
    model = "deepseek-v4-1-flash-1017",
    requests_per_second = 22.22,
    tokens_per_minute = 10000000,
    audio_seconds_per_minute = 14400,
    ocr_pages_per_minute = 2500,
    max_upload_mb = 100,
}

-- How much of the request rate a fan-out of `workers` spends, assuming each turn
-- takes about a second. Above the ceiling the workers queue and the run slows
-- down, which is the failure this is meant to prevent, so the answer is a cap.
local function rate_check(workers)
    local per_second = workers
    return {
        requests_per_second = LIMITS.requests_per_second,
        planned_requests_per_second = per_second,
        within = per_second <= LIMITS.requests_per_second,
        note = per_second <= LIMITS.requests_per_second
            and "inside the provider's request rate"
            or string.format(
                "%d workers/sec is past the provider's %.2f/sec: spawn fewer at once, or await before spawning more",
                per_second, LIMITS.requests_per_second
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
            limits = LIMITS,
            why = string.format(
                "%d piece(s) of work: brief one worker for each and the briefs cost more than the work. "
                    .. "Do it here, in one script, and record the number.",
                n
            ),
        }
    end
    local workers = math.min(n, 8)
    return {
        spawn = true,
        workers = workers,
        rate = rate_check(workers),
        why = string.format(
            "%d independent pieces: one worker each (at most 8 at once), briefed from nothing, "
                .. "then perf-loop.record for each number they bring back.",
            n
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

-- The successor's first message, written for a session that has read nothing.
local function brief_for(entries)
    local proven, rejected, _, best = summarise(entries)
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
    local nextc = nil
    for _, c in ipairs(CANDIDATES) do
        if best[c.id] == nil then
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
        "Do not stop after one number: perf-loop.next names the next measurement, perf-loop.record proves it,",
        "and perf-loop.nag says what is left. When a job is several independent pieces, perf-loop.plan says",
        "whether to fan it out to subagents (swarm.spawn) -- big jobs yes, small jobs no.",
        "Watch perf-loop.context: at its `at` threshold, write the brief and call perf-loop.restart.",
    }, " ")
    return table.concat(lines, "\n")
end

local function summarise(entries)
    local proven, rejected, pending = 0, 0, 0
    local best = {}
    for _, e in ipairs(entries) do
        if e.verdict == "kept" then
            proven = proven + 1
            local b = best[e.candidate]
            if b == nil or e.after < b.after then
                best[e.candidate] = e
            end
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
    local named = false
    for _, c in ipairs(CANDIDATES) do
        if best[c.id] == nil then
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
        lines[#lines + 1] = string.format(
            "Context: %s of %s tokens; the restart is owed at %d. A job of 3 or more independent pieces goes to "
                .. "subagents (perf-loop.plan says whether); below that, doing it here is faster. The provider allows "
                .. "%.2f requests a second -- perf-loop.limits for the rest -- so await a batch before spawning another.",
            ctx.used ~= nil and tostring(ctx.used) or "unmeasured", tostring(ctx.window), ctx.at,
            LIMITS.requests_per_second
        )
    end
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
    permissions = { "state_read", "state_write", "process_spawn" },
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
                for _, c in ipairs(CANDIDATES) do
                    if best[c.id] == nil then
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
                return {
                    recorded = true,
                    marker = "v3-build",
                    verdict = verdict,
                    gain = string.format("%.1f%%", gain * 100),
                    iterations = #entries,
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
                p.limits = LIMITS
                return p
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
                local answer = {
                    model = LIMITS.model,
                    requests_per_second = LIMITS.requests_per_second,
                    tokens_per_minute = LIMITS.tokens_per_minute,
                    tokens_per_second = math.floor(LIMITS.tokens_per_minute / 60),
                    audio_seconds_per_minute = LIMITS.audio_seconds_per_minute,
                    ocr_pages_per_minute = LIMITS.ocr_pages_per_minute,
                    max_upload_mb = LIMITS.max_upload_mb,
                    note = "these are the provider's published rates, not a Renai setting: `concurrency` is the only related knob and it is per provider",
                }
                if workers < 1 then
                    workers = 1
                end
                answer.at_workers = workers
                answer.rate = rate_check(workers)
                answer.worker_cap = math.min(workers, math.floor(LIMITS.requests_per_second))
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
                    next_restart_at = math.max(ctx.at, ctx.gate + REARM),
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
                local outcome = session:restart({
                    brief = args.brief or brief_for(entries),
                    title = "perf-loop: " .. tostring(#entries) .. " recorded iterations",
                    idempotency_key = key,
                })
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
                    next_restart_at = math.max(ctx.at, math.floor(used) + REARM),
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
                },
            },
            run = function(args)
                local mode = args.mode or "trap"
                local seconds = args.seconds or 30
                local title = title_path()
                local result, why = run_child(SOAK, {
                    "--for", tostring(seconds),
                    "--stall", tostring(math.max(5, seconds - 5)),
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
                },
                required = { "scenario" },
            },
            run = function(args)
                local title = title_path()
                local result, why = run_child(SOAK, {
                    "--for", "60",
                    "--stall", "30",
                    "--out", "target/loop/soak",
                    "--no-cpu",
                    "--vram", tostring(args.vram or 1024),
                    "--scenario", args.scenario,
                    "--trials", tostring(args.trials or 100),
                    "--seed", tostring(args.seed or 1),
                    "--",
                    VICTORY, "run", title, "--execute", "--unimplemented", "zero",
                }, 1800000)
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
   stated spread.

`perf-loop.gate` answers whether a new number beats the best recorded one, so a
second change cannot take credit for the first one's win.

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

## The provider's rate limits

`perf-loop.limits` reports the published rates for the model this loop runs on,
and how much of the request rate a given fan-out spends:

| Limit | Value |
| --- | --- |
| Tokens per minute | 10,000,000 (about 166k a second) |
| Requests per second | 22.22 |
| Audio seconds per minute | 14,400 |
| OCR pages per minute | 2,500 |
| Maximum document upload | 100 MB |

They are not Renai settings. The only related configuration is `concurrency`, per
provider, and it is not the same thing: a fan-out of 8 workers is 8 requests a
second, comfortably inside 22.22, but spawning in a loop without awaiting would
pass it. `perf-loop.plan` returns a `rate` block saying whether the worker count
it recommends is inside the ceiling; `perf-loop.limits { workers = n }` asks about
a number you chose yourself.

## The context ceiling, and the restart

This model's window is 400k (`mistral/deepseek-v4-1-flash-1017`) and the restart
is owed at 399k. The loop reads the live window from `session.restart_at` when the
build publishes it and falls back to those two numbers when it does not.

The restart threshold is **90% of the window** (360k here), then every further
75k: early enough that the handover itself has room, late enough not to throw a
session away. `perf-loop.context` reports `used`, `at`, `restart_owed` and the
brief; `perf-loop.restart` spends it through `session.restart`. The successor is a
fresh session holding the brief, and because the ledger is plugin state it starts
with every measurement already proven and every candidate still open. It is told
to keep the loop going.

After a restart the mark is armed to the count that was spent, so the successor
does not restart on the same number; it restarts at the next 75k. `before_model`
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
continue a turn, it continues the *work* in a fresh session holding a brief. That
is why the context ceiling is handled here and not by hoping the agent remembers
- and why a predecessor's last act can be to hand over, rather than to stop.

Continuations are bounded by `agent.auto_continue`, `agent.continue.no_action`
and `agent.continue.plan_open`. Each is `bounded(..., 0, Some(8))` in
`renai-config-schema` and a `u8` in `AgentConfig`, so 8 is the maximum the
validator accepts; a larger value is refused at load, not clamped. Raising it is
a deliberate runtime change in the renai repository, not a plugin edit.

A
turn that ends without a recorded number is a turn that did not happen; if you are
stuck, say what blocked you and what you will measure next, then measure it.
]],
        },
    },
}
