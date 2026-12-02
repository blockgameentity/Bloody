-- The handover brief, the live context reading, and the nag that refuses a quiet stop.
--
-- A brief is written for a session that has read nothing; a nag is written for one that
-- is about to stop with the loop unfinished.

local keys = require("keys.luau")
local AUTO_CONTINUE_CACHE = keys.AUTO_CONTINUE_CACHE
local CHECKPOINT = keys.CHECKPOINT
local NAGS = keys.NAGS

local core = require("core.luau")
local all_candidates = core.all_candidates
local ledger = core.ledger
local summarise = core.summarise

local harness = require("harness.luau")
local out_tail = harness.out_tail
local run_child = harness.run_child

local limits = require("limits.luau")
local capacity = limits.capacity
local context = limits.context
local rate_sentence = limits.rate_sentence

local function brief_for(entries)
    local s = state:for_plugin()
    local proven, rejected, _, best = summarise(entries)
    local cap = capacity()
    local cands = all_candidates()
    local lines = {
        "Continue the perf loop in this repository (VIctory-NVIDIA). Read docs for the rules; do not re-measure what is below.",
        "",
        string.format("The ledger holds %d records: %d proven, %d rejected. It lives in the perf-loop plugin's own state, so it is here with you already.", #entries, proven, rejected),
    }
    for _, c in ipairs(cands) do
        local b = best[c.id]
        if b ~= nil then
            lines[#lines + 1] = string.format("- proven %s: %s %s (command: %s)", c.id, tostring(b.after), b.unit, tostring(b.command))
        end
    end

    -- Include recent bring-up milestones and rejected hypotheses so the successor
    -- does not repeat dead ends or lose track of where bring-up stopped.
    local milestones, rejections, examined = {}, {}, {}
    for _, e in ipairs(entries) do
        if e.verdict == "milestone" then
            milestones[#milestones + 1] = e
        elseif e.verdict == "rejected" then
            rejections[#rejections + 1] = e
        elseif e.verdict == "examined" then
            examined[#examined + 1] = e
        end
    end
    if #milestones > 0 then
        lines[#lines + 1] = ""
        lines[#lines + 1] = "Recent bring-up milestones:"
        local start = math.max(1, #milestones - 4)
        for i = start, #milestones do
            local m = milestones[i]
            lines[#lines + 1] = string.format(
                "- [%s] %s (hle_calls=%s, elapsed_ms=%s): %s",
                tostring(m.candidate), tostring(m.fault_site or "?"),
                tostring(m.hle_calls or "?"), tostring(m.elapsed_ms or "?"),
                tostring(m.note or "")
            )
        end
    end
    if #rejections > 0 then
        lines[#lines + 1] = ""
        lines[#lines + 1] = "Recent rejected attempts (do not repeat unchanged):"
        local start = math.max(1, #rejections - 5)
        for i = start, #rejections do
            local r = rejections[i]
            lines[#lines + 1] = string.format(
                "- %s (%s -> %s %s): %s",
                tostring(r.candidate), tostring(r.before), tostring(r.after),
                tostring(r.unit or ""), tostring(r.hypothesis or "")
            )
        end
    end
    if #examined > 0 then
        lines[#lines + 1] = ""
        lines[#lines + 1] = "Settled / disproven premises:"
        for _, ex in ipairs(examined) do
            lines[#lines + 1] = string.format("- %s: %s", tostring(ex.candidate), tostring(ex.finding or ""))
        end
    end

    local cp = s:get(CHECKPOINT)
    if type(cp) == "table" then
        lines[#lines + 1] = ""
        lines[#lines + 1] = "Active working checkpoint:"
        if cp.fault then lines[#lines + 1] = "- active fault: " .. tostring(cp.fault) end
        if cp.next_hypothesis then lines[#lines + 1] = "- next hypothesis: " .. tostring(cp.next_hypothesis) end
        if cp.watch then lines[#lines + 1] = "- watch: " .. tostring(cp.watch) end
        if cp.files then lines[#lines + 1] = "- files: " .. tostring(cp.files) end
        if cp.ruled_out then lines[#lines + 1] = "- ruled out: " .. tostring(cp.ruled_out) end
        if cp.last_boot then lines[#lines + 1] = "- last boot: " .. tostring(cp.last_boot) end
    end

    local settled = {}
    for _, e in ipairs(entries) do
        if e.verdict == "examined" then
            settled[e.candidate] = true
        end
    end
    local nextc = nil
    for _, c in ipairs(cands) do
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
        lines[#lines + 1] = "Every candidate has a proven number: re-measure the worst one, or add a candidate with perf-loop.add_candidate."
    end
    lines[#lines + 1] = ""
    lines[#lines + 1] = table.concat({
        string.format(
            "This box allows %d concurrent subagent(s), bound by %s (spawn directly when a job has 3+ independent pieces; below 3, do it here).",
            cap.workers, cap.bound_by
        ),
        "Do not stop after one number: perf-loop.next names the next measurement, perf-loop.boot runs bring-up with baseline diff + auto-disasm,",
        "perf-loop.measure runs repeated samples with median+spread, perf-loop.record proves it, and perf-loop.checkpoint saves active context.",
        "Watch perf-loop.context: at its `at` threshold, write the brief and call perf-loop.restart.",
    }, " ")
    return table.concat(lines, "\n")
end

local function auto_continue_value()
    local s = state:for_plugin()
    local cached = s:get(AUTO_CONTINUE_CACHE)
    if type(cached) == "table" and type(cached.at) == "number" then
        local age = os.time() - cached.at
        if age >= 0 and age < 600 then
            return cached.value
        end
    end
    local home = ""
    local env = run_child("printenv", { "HOME" }, 5000)
    if env ~= nil then
        home = (out_tail(env) or ""):gsub("%s+", "")
    end
    local lever = nil
    -- The file this build actually reads first. It adopts `~/.renai` as its
    -- configuration root (`renai-config/src/dirs.rs`), so probing only
    -- `~/.config/renai/config.toml` read a file nothing loads -- and a loop
    -- that reports the wrong lever reports a loop that works when it does not.
    for _, file in ipairs({
        home .. "/.renai/settings.toml",
        home .. "/.config/renai/config.toml",
        "/etc/renai/settings.toml",
        "/etc/renai/config.toml",
    }) do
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
    s:set(AUTO_CONTINUE_CACHE, { value = lever, at = os.time() })
    return lever
end

-- Compact 2-3 line status injected by `before_model` to avoid wasting
-- hundreds of context tokens and child spawns on every LLM turn.
local function compact_status()
    local _, entries = ledger()
    local proven, rejected, _, best = summarise(entries)
    local settled = {}
    for _, e in ipairs(entries) do
        if e.verdict == "examined" then
            settled[e.candidate] = true
        end
    end
    local next_id = "none (add with perf-loop.add_candidate)"
    for _, c in ipairs(all_candidates()) do
        if best[c.id] == nil and not settled[c.id] and not c.settled then
            next_id = c.id
            break
        end
    end
    local ctx = context()
    local lines = {
        string.format(
            "ledger %d (%d proven, %d rejected) | next: %s | ctx: %s/%s (restart at %d)",
            #entries, proven, rejected, next_id,
            ctx.used ~= nil and tostring(ctx.used) or "?", tostring(ctx.window), ctx.at
        ),
    }
    if ctx.restart then
        lines[#lines + 1] = "RESTART OWED NOW: call perf-loop.context then perf-loop.restart."
    end
    local lever = auto_continue_value()
    if tonumber(lever) == nil or tonumber(lever) <= 0 then
        lines[#lines + 1] = "WARNING: agent.auto_continue = " .. lever .. " (turns will not auto-continue)."
    end
    return table.concat(lines, "\n")
end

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
    local settled = {}
    for _, e in ipairs(entries) do
        if e.verdict == "examined" then
            settled[e.candidate] = true
        end
    end
    local named = false
    for _, c in ipairs(all_candidates()) do
        if best[c.id] == nil and not settled[c.id] and not c.settled then
            lines[#lines + 1] = string.format("Unproven: %s — %s. Measure with: %s", c.id, c.claim, c.bench)
            named = true
            break
        end
    end
    if not named then
        lines[#lines + 1] = "Every candidate has a proven number: re-measure the slowest one, or add a candidate with perf-loop.add_candidate."
    end
    local ctx = context()
    if ctx.restart then
        lines[#lines + 1] = string.format(
            "Context: %s of %s tokens, past the restart threshold of %d. Call perf-loop.context then perf-loop.restart.",
            tostring(ctx.used), tostring(ctx.window), ctx.at
        )
    else
        local cap = capacity()
        lines[#lines + 1] = string.format(
            "Context: %s/%s tokens (restart at %d). Box allows %d concurrent subagent(s) (bound by %s). %s",
            ctx.used ~= nil and tostring(ctx.used) or "unmeasured", tostring(ctx.window), ctx.at,
            cap.workers, cap.bound_by, rate_sentence()
        )
    end
    local lever = auto_continue_value()
    lines[#lines + 1] = string.format(
        "Continuation: agent.auto_continue = %s. %s",
        lever,
        (tonumber(lever) ~= nil and tonumber(lever) > 0)
            and "The loop will carry itself between turns."
            or "It is 0 or unset, so NOTHING continues this turn automatically. Ask the operator to set [agent] auto_continue = 8 in ~/.renai/settings.toml (this build's configuration root; ~/.config/renai/config.toml is not read)."
    )
    lines[#lines + 1] = "Keep going: run the command above, record the number, then take the next candidate. Do not call `done()`: it ends the run and no hook can continue it."
    -- `done()` is a tool call, and the harness only continues a turn that made
    -- none (`crates/renai-agent/src/turn/mod.rs`), so a hook cannot resume a run
    -- that finished with `done`. The loop has to be told not to call it.
    lines[#lines + 1] = "Do not call `done()` while the loop is running: it ends the run, and no hook can continue it. Finish a turn with the next candidate named and a change in the tree."
    return table.concat(lines, "\n"), nags
end

return {
    brief_for = brief_for,
    auto_continue_value = auto_continue_value,
    compact_status = compact_status,
    nag = nag,
}
