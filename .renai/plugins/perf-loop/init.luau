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
-- 4. **Do not reach the context ceiling.** The window is 1,048,560 tokens
--    (neuralwatt/deepseek-v4.1-flash) and a restart is owed at 500,000 -- the
--    point this project chose, comfortably inside the window rather than at
--    its 90% mark, so a handover always has room to be written in,
--    so the loop measures its own context every turn
--    (`session:limits()` reports the window, the restart threshold and the
--    count used; `perf-loop.context` for the same numbers). At 500,000 tokens
--    (and again 75k later in a session that kept running past its own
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
-- 5. **Commit the moment a number moves.** A proven improvement is the only
--    thing this loop produces, and a report is worth nothing once the next
--    edit lands on top of it: the moment `record` accepts a win, commit it with
--    the measurement in the message. So the turn is measure -> prove ->
--    **commit** -> next candidate, never a tidy-up commit at the end (by then
--    the diff is several unrelated fixes and nobody can say which one paid).
--    `perf-loop.record` says so in the answer it gives a kept win, and so does
--    `git status` when you look at it: paths under a `kept` entry that are
--    still uncommitted are the loop's one outstanding debt.
--
-- The harness is `victory-soak` in this repository (crates/victory-harness):
-- it runs a program with no window, samples hotspots with `hotpath`, watches
-- RSS, refuses to start when the card is short of VRAM (`--vram`), and with
-- `--trials` searches mutated recorded sessions and keeps what fails. Every
-- command below is that binary, because a loop that measures with something
-- other than what CI runs is a loop of opinions.

-- One file per job. Each module `require`s the ones below it and binds only the

-- helpers it names, so there is no shared global and no single file that has to be

-- edited to add a tool: `keys` and `config` are data, `core`/`harness`/`limits`/

-- `brief` are the helpers, `tools/*` are the descriptor's entries, `docs` is what

-- the model reads.


local keys = require("keys.luau")

local config = require("config.luau")

local core = require("core.luau")

local harness = require("harness.luau")

local limits = require("limits.luau")

local brief = require("brief.luau")
local compact_status = brief.compact_status
local nag = brief.nag


local tools_ledger = require("tools/ledger.luau")

local tools_record = require("tools/record.luau")

local tools_measure = require("tools/measure.luau")

local tools_session = require("tools/session.luau")

local tools_boot = require("tools/boot.luau")

local tools_soak = require("tools/soak.luau")

local docs = require("docs.luau")


-- One `tools` table, built from the per-area ones. A duplicate name is a refusal

-- rather than a silent overwrite: two modules claiming `perf-loop.record` would

-- leave whichever loaded last answering, and nothing would say so.

local function merge(parts)

    local out = {}

    for _, part in ipairs(parts) do

        for name, tool in pairs(part) do

            if out[name] ~= nil then

                error("perf-loop: two modules declare the tool `" .. tostring(name) .. "`", 0)

            end

            out[name] = tool

        end

    end

    return out

end


return {

    name = "perf-loop",

    version = "2.1.0",

    api = 1,

    description = "The project's loop: prove a number, boot the title, and never stop early",

    permissions = { "state_read", "state_write", "process_spawn", "session_read", "session_write" },

    tools = merge({

        tools_ledger,

        tools_record,

        tools_measure,

        tools_session,

        tools_boot,

        tools_soak,

    }),


    hooks = {
        session_start = function()
            log.debug("perf-loop active: prove a number, boot the title, do not stop early")
            return nil
        end,
        -- Before every model call: compact 2-3 line delta (cached auto_continue,
        -- single context() call, no NAGS inflation or 200-token wall per turn).
        before_model = function(ctx)
            return { context = "perf-loop: " .. compact_status() }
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
    docs = docs,
}
