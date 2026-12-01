-- Tools the descriptor publishes, kept beside the helpers they call.
--
-- `init.luau` merges these tables into one `tools` field, so a tool that needs a helper
-- binds it from the module that owns it rather than from a shared global.

local keys = require("keys.luau")
local BUDGET = keys.BUDGET
local LEDGER = keys.LEDGER

local core = require("core.luau")
local all_candidates = core.all_candidates
local find_candidate = core.find_candidate
local ledger = core.ledger
local number = core.number
local summarise = core.summarise

local harness = require("harness.luau")
local out_tail = harness.out_tail
local run_child = harness.run_child

return {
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
            if before < 0 or after < 0 then
                return { recorded = false, refused = "a measurement cannot be negative; " .. tostring(args.unit) }
            end
            -- A typo in the candidate id is not a measurement: it would sit
            -- in the ledger under a name no candidate answers to, and the
            -- loop would keep proposing the candidate it was meant to prove.
            if find_candidate(args.candidate) == nil then
                local ids = {}
                for _, known in ipairs(all_candidates()) do
                    ids[#ids + 1] = known.id
                end
                return {
                    recorded = false,
                    refused = "no candidate named " .. tostring(args.candidate) .. "; known: " .. table.concat(ids, ", ")
                        .. " (or add one with perf-loop.add_candidate)",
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
                gain = before > 0 and ((after - before) / before) or (after > 0 and 1.0 or 0.0)
                better = after > before + spread
            else
                if before <= 0 then
                    return { recorded = false, refused = "before must be > 0 when direction is lower" }
                end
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

    measure = {
        summary = "Run a command N times (with optional warmup), extract a numeric metric, compute median + MAD spread, and check gate",
        parameters = {
            type = "object",
            properties = {
                candidate = { type = "string", description = "candidate id to gate against" },
                command = { type = "string", description = "executable path" },
                args = { type = "array", items = { type = "string" }, description = "argv list" },
                pattern = { type = "string", description = "Lua pattern with one numeric capture (default matches `p50 ([%d%.]+)` or `ran%s+([%d%.]+)s`)" },
                samples = { type = "integer", minimum = 1, maximum = 25, description = "measured runs (default 5)" },
                warmup = { type = "integer", minimum = 0, maximum = 5, description = "unmeasured warmup runs (default 1)" },
                direction = { type = "string", description = "`lower` (default) or `higher`" },
                timeout_ms = { type = "integer", minimum = 1000, description = "per-run timeout ms (default 60000)" },
            },
            required = { "command" },
        },
        run = function(args)
            local samples = math.max(1, math.min(25, math.floor(number(args.samples) or 5)))
            local warmup = math.max(0, math.min(5, math.floor(number(args.warmup) or 1)))
            local timeout = math.floor(number(args.timeout_ms) or 60000)
            local argv = type(args.args) == "table" and args.args or {}
            local pattern = args.pattern

            local function extract(text)
                if type(pattern) == "string" and pattern ~= "" then
                    return number(text:match(pattern))
                end
                return number(text:match("p50%s+([%d%.]+)"))
                    or number(text:match("([%d%.]+)%s+ms each"))
                    or number(text:match("ran%s+([%d%.]+)s"))
            end

            for _ = 1, warmup do
                local r, why = run_child(args.command, argv, timeout)
                if r == nil then
                    return { measured = false, refused = why }
                end
            end

            local vals = {}
            local raw_last = ""
            for _ = 1, samples do
                local r, why = run_child(args.command, argv, timeout)
                if r == nil then
                    return { measured = false, refused = why }
                end
                raw_last = out_tail(r)
                local v = extract(raw_last)
                if v ~= nil then
                    vals[#vals + 1] = v
                end
            end
            if #vals == 0 then
                return {
                    measured = false,
                    refused = "could not extract a numeric metric from output",
                    tail = raw_last:sub(-800),
                }
            end

            table.sort(vals)
            local median = vals[math.ceil(#vals / 2)]
            local devs = {}
            for i, v in ipairs(vals) do
                devs[i] = math.abs(v - median)
            end
            table.sort(devs)
            local mad = devs[math.ceil(#devs / 2)]
            local min_v, max_v = vals[1], vals[#vals]

            local gate_res = nil
            if type(args.candidate) == "string" and args.candidate ~= "" then
                local _, entries = ledger()
                local _, _, _, best = summarise(entries)
                local b = best[args.candidate]
                if b == nil then
                    gate_res = { promote = true, reason = "no baseline yet" }
                else
                    local dir = args.direction or b.direction or "lower"
                    local beats = dir == "higher" and (median > b.after + mad) or (median < b.after - mad)
                    gate_res = {
                        promote = beats,
                        baseline = b.after,
                        unit = b.unit,
                        reason = beats and "beats best outside MAD spread" or "inside spread or worse than best",
                    }
                end
            end

            return {
                measured = true,
                samples = #vals,
                values = vals,
                median = median,
                spread_mad = mad,
                min = min_v,
                max = max_v,
                gate = gate_res,
            }
        end,
    },
}
