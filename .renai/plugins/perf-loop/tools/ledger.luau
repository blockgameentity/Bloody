-- Tools the descriptor publishes, kept beside the helpers they call.
--
-- `init.luau` merges these tables into one `tools` field, so a tool that needs a helper
-- binds it from the module that owns it rather than from a shared global.

local keys = require("keys.luau")
local DYNAMIC_CANDIDATES = keys.DYNAMIC_CANDIDATES
local HINT_OVERRIDES = keys.HINT_OVERRIDES
local LEDGER = keys.LEDGER
local NAGS = keys.NAGS

local core = require("core.luau")
local all_candidates = core.all_candidates
local find_candidate = core.find_candidate
local ledger = core.ledger
local number = core.number
local summarise = core.summarise

local brief = require("brief.luau")
local nag = brief.nag

return {
    status = {
        summary = "The measurement ledger: proven wins, rejected claims and what is still unproven",
        parameters = { type = "object", properties = {} },
        run = function()
            local _, entries = ledger()
            local proven, rejected, pending, best = summarise(entries)
            local rows = {}
            for _, c in ipairs(all_candidates()) do
                local b = best[c.id]
                rows[#rows + 1] = {
                    candidate = c.id,
                    area = c.area,
                    metric = c.metric,
                    best = b and b.after or nil,
                    proven = b ~= nil,
                    dynamic = c.dynamic or false,
                }
            end
            return {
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
            for _, c in ipairs(all_candidates()) do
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
                note = "every candidate has a proven number; re-measure the worst one, or add a candidate with perf-loop.add_candidate",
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
                for _, known in ipairs(all_candidates()) do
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
                for _, known in ipairs(all_candidates()) do
                    ids[#ids + 1] = known.id
                end
                return { found = false, known = ids }
            end
            return { found = true, candidate = c }
        end,
    },

    add_candidate = {
        summary = "Add or update a dynamic candidate in plugin state without editing init.luau",
        parameters = {
            type = "object",
            properties = {
                id = { type = "string", description = "short kebab-case id" },
                area = { type = "string", description = "subsystem area (bringup, gpu, shader, memory, harness, etc.)" },
                claim = { type = "string", description = "what is suspected or being measured" },
                bench = { type = "string", description = "exact command that measures it" },
                metric = { type = "string", description = "unit of measurement" },
                hint = { type = "string", description = "notes, clues, or measurements so far" },
            },
            required = { "id", "claim", "bench", "metric" },
        },
        run = function(args)
            local id = tostring(args.id or ""):gsub("^%s+", ""):gsub("%s+$", "")
            if id == "" then
                return { added = false, refused = "id must be non-empty" }
            end
            local s = state:for_plugin()
            local dyn = s:get(DYNAMIC_CANDIDATES) or {}
            local entry = {
                id = id,
                area = args.area or "dynamic",
                claim = args.claim,
                bench = args.bench,
                metric = args.metric,
                hint = args.hint or "",
                added_at = time.iso8601(),
            }
            local replaced = false
            for i, existing in ipairs(dyn) do
                if type(existing) == "table" and existing.id == id then
                    dyn[i] = entry
                    replaced = true
                    break
                end
            end
            if not replaced then
                dyn[#dyn + 1] = entry
            end
            s:set(DYNAMIC_CANDIDATES, dyn)
            return { added = true, replaced = replaced, candidate = entry, total_dynamic = #dyn }
        end,
    },

    update_hint = {
        summary = "Update a candidate's hint in plugin state as new evidence arrives",
        parameters = {
            type = "object",
            properties = {
                id = { type = "string" },
                hint = { type = "string" },
            },
            required = { "id", "hint" },
        },
        run = function(args)
            if find_candidate(args.id) == nil then
                return { updated = false, refused = "no candidate named " .. tostring(args.id) }
            end
            local s = state:for_plugin()
            local overrides = s:get(HINT_OVERRIDES) or {}
            overrides[args.id] = args.hint
            s:set(HINT_OVERRIDES, overrides)
            return { updated = true, id = args.id, hint = args.hint }
        end,
    },

    milestone = {
        summary = "Record a qualitative bring-up progression milestone (e.g. fault moved to a later RVA or more HLE calls reached)",
        parameters = {
            type = "object",
            properties = {
                candidate = { type = "string", description = "candidate id (usually `boot`)" },
                fault_site = { type = "string", description = "new fault site, import name, or state reached" },
                hle_calls = { type = "integer", description = "traced HLE calls reached before stopping" },
                elapsed_ms = { type = "number", description = "ms elapsed before stopping" },
                note = { type = "string", description = "what changed and why this is forward progress" },
                command = { type = "string", description = "command that verified it" },
            },
            required = { "candidate", "fault_site", "note" },
        },
        run = function(args)
            if find_candidate(args.candidate) == nil then
                return { recorded = false, refused = "no candidate named " .. tostring(args.candidate) }
            end
            local s, entries = ledger()
            entries[#entries + 1] = {
                seq = #entries + 1,
                candidate = args.candidate,
                verdict = "milestone",
                fault_site = args.fault_site,
                hle_calls = number(args.hle_calls),
                elapsed_ms = number(args.elapsed_ms),
                note = args.note,
                command = args.command,
                at = time.iso8601(),
            }
            s:set(LEDGER, entries)
            return { recorded = true, seq = #entries, verdict = "milestone", candidate = args.candidate, fault_site = args.fault_site }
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
}
