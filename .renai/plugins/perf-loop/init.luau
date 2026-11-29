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
-- The harness is `victory-soak` in this repository (crates/victory-harness):
-- it runs a program with no window, samples hotspots with `hotpath`, watches
-- RSS, refuses to start when the card is short of VRAM (`--vram`), and with
-- `--trials` searches mutated recorded sessions and keeps what fails. Every
-- command below is that binary, because a loop that measures with something
-- other than what CI runs is a loop of opinions.

local LEDGER = "perf-loop:ledger:v1"
local BUDGET = "perf-loop:budget:v1"
local NAGS = "perf-loop:nags:v1"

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

## Never stop early

`perf-loop.nag` prints what is left. The `agent_end` hook calls the same thing and
logs it, and `before_model` puts it in front of the model every turn.

### What these hooks can and cannot do

They cannot force a turn to continue. A hook's return value is surfaced to the
operator, not to the loop: `dispatch_hook` wraps it as `HookOutcome { plugin,
hook, result, error }` and nothing in `renai-agent` reads `result`. The agent
loop does not even hold the plugin manager - `Agent` has no plugin field - so a
plugin has no path to the turn-taking decision. The one continuation lever is
`steering.inject` inside `auto_continue.rs`.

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
