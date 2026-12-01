-- How much of the box and of the provider this session may actually use.
--
-- Every term of the worker count is answered -- VRAM, RAM, the provider's published
-- rate and this project's own cap -- so a surprising number has a named cause. `plan`
-- turns that answer into "fan out or do it here", so the decision belongs to the tool
-- and not to a hunch.

local keys = require("keys.luau")
local AT_PERCENT = keys.AT_PERCENT
local CTX = keys.CTX
local GATE = keys.GATE
local REARM = keys.REARM
local RESTART_AT = keys.RESTART_AT
local WINDOW = keys.WINDOW

local core = require("core.luau")
local number = core.number

local harness = require("harness.luau")
local RAM_PER_WORKER = harness.RAM_PER_WORKER
local RAM_RESERVE_MIB = harness.RAM_RESERVE_MIB
local VRAM_PER_WORKER = harness.VRAM_PER_WORKER
local VRAM_RESERVE_MIB = harness.VRAM_RESERVE_MIB
local WORKER_CAP = harness.WORKER_CAP
local machine = harness.machine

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
-- the window this loop was written for. `restart` is what `perf-loop.restart` acts
-- on: once owed, every turn keeps it owed until the session is handed over.
local function context()
    local s = state:for_plugin()
    local now, window, threshold = nil, WINDOW, RESTART_AT
    -- The window is a fact about the model, so it is read from
    -- `session:limits()` (see `live_limits`) and never guessed from anything
    -- narrower. The restart point is the project's own choice and is *not*
    -- taken from the host: a host that publishes 90% of the window would put
    -- the handover at the ceiling, and this loop restarts at `RESTART_AT`.
    local published = live_limits()
    if published ~= nil then
        window = number(published.context_window) or window
        now = number(published.used) or number(published.context_tokens)
            or number(published.used_tokens)
    end
    local at = math.min(threshold, math.floor(window * AT_PERCENT))
    -- With `RESTART_AT` well inside the window (500,000 of 1,048,560) the
    -- percentage never binds; it stays as the guard for a model whose window
    -- is smaller than the threshold.
    -- The gate stops a second restart in the session that already spent one: it
    -- only raises the bar while the count is still at or past the previous
    -- restart point. A successor starts near zero, so it is below the gate and
    -- gets the plain threshold -- which is what makes the loop survive more than
    -- one handover. Re-arming unconditionally would set the bar at gate+75k,
    -- past a 1,048,560-token window, and the successor would run to the ceiling.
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
-- `session:limits()`. neuralwatt publishes no request or token rate for
-- `neuralwatt/deepseek-v4.1-flash`, and every other model a provider serves has its
-- own limits, which are not this one's. So the rate is **unstated** here as a fact
-- rather than a failure, and the loop says so instead of pacing a fan-out to a
-- number nobody published for the model it is actually running.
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
        how = "swarm:subagent_spawn({ task = <self-contained brief> }), "
            .. "then swarm:subagent_await per id; a worker is only as useful as its brief, so name the files, "
            .. "the command and what a useful answer holds.",
        cautions = {
            "A worker re-derives what you already know: never give one a fact this session measured and holds.",
            "Two workers editing the same file lose one of the edits; give each its own files (board:claim) or its own worktree.",
            "Check what a worker reports before recording it: a worker's number is a claim, and record is where a claim becomes a measurement.",
        },
    }
end

return {
    live_limits = live_limits,
    context = context,
    FAN_IN_SUBTASKS = FAN_IN_SUBTASKS,
    published_limits = published_limits,
    rate_check = rate_check,
    rate_sentence = rate_sentence,
    worker_cap = worker_cap,
    capacity = capacity,
    plan = plan,
}
