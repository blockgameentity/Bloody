-- The ledger and the candidate list: what has been proven, and what can be.
--
-- `number` is here because every other module parses a number with it, and a second
-- parser would be a second answer to "is this a measurement". `summarise` is the one
-- place a ledger becomes proven / rejected / best.

local keys = require("keys.luau")
local DYNAMIC_CANDIDATES = keys.DYNAMIC_CANDIDATES
local HINT_OVERRIDES = keys.HINT_OVERRIDES
local LEDGER = keys.LEDGER

local config = require("config.luau")
local CANDIDATES = config.CANDIDATES

local function ledger()
    local s = state:for_plugin()
    local entries = s:get(LEDGER) or {}
    return s, entries
end

-- Merges static CANDIDATES with dynamic candidates and hint overrides stored in plugin state.
local function all_candidates()
    local s = state:for_plugin()
    local overrides = s:get(HINT_OVERRIDES) or {}
    local dyn = s:get(DYNAMIC_CANDIDATES) or {}
    local out = {}
    local seen = {}
    for _, c in ipairs(CANDIDATES) do
        local copy = {
            id = c.id,
            area = c.area,
            claim = c.claim,
            bench = c.bench,
            metric = c.metric,
            settled = c.settled,
            hint = overrides[c.id] or c.hint,
        }
        out[#out + 1] = copy
        seen[c.id] = #out
    end
    for _, c in ipairs(dyn) do
        if type(c) == "table" and type(c.id) == "string" then
            local copy = {
                id = c.id,
                area = c.area or "dynamic",
                claim = c.claim or "",
                bench = c.bench or "",
                metric = c.metric or "",
                settled = c.settled,
                hint = overrides[c.id] or c.hint or "",
                dynamic = true,
            }
            if seen[c.id] ~= nil then
                out[seen[c.id]] = copy
            else
                out[#out + 1] = copy
                seen[c.id] = #out
            end
        end
    end
    return out
end

local function find_candidate(id)
    for _, c in ipairs(all_candidates()) do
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

local function summarise(entries)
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
-- Cached `agent.auto_continue` probe (read once per 10 minutes instead of
-- spawning `printenv` + `cat` on every single model turn).

return {
    ledger = ledger,
    all_candidates = all_candidates,
    find_candidate = find_candidate,
    number = number,
    summarise = summarise,
}
