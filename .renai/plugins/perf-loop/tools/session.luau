-- Tools the descriptor publishes, kept beside the helpers they call.
--
-- `init.luau` merges these tables into one `tools` field, so a tool that needs a helper
-- binds it from the module that owns it rather than from a shared global.

local keys = require("keys.luau")
local GATE = keys.GATE

local core = require("core.luau")
local ledger = core.ledger
local number = core.number

local limits = require("limits.luau")
local context = limits.context

local brief = require("brief.luau")
local brief_for = brief.brief_for

return {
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
}
