-- Tools the descriptor publishes, kept beside the helpers they call.
--
-- `init.luau` merges these tables into one `tools` field, so a tool that needs a helper
-- binds it from the module that owns it rather than from a shared global.

local keys = require("keys.luau")
local CHECKPOINT = keys.CHECKPOINT

local core = require("core.luau")
local number = core.number

local harness = require("harness.luau")
local machine = harness.machine
local out_tail = harness.out_tail
local run_child = harness.run_child

local limits = require("limits.luau")
local FAN_IN_SUBTASKS = limits.FAN_IN_SUBTASKS
local capacity = limits.capacity
local plan = limits.plan
local published_limits = limits.published_limits
local rate_check = limits.rate_check
local worker_cap = limits.worker_cap

return {
    checkpoint = {
        summary = "Save or read active working state so 500k-token handovers lose zero context",
        parameters = {
            type = "object",
            properties = {
                fault = { type = "string", description = "current active fault site or blocker" },
                next_hypothesis = { type = "string", description = "the next thing to test" },
                ruled_out = { type = "string", description = "hypotheses already disproved" },
                watch = { type = "string", description = "active --watch address or +RVA" },
                files = { type = "string", description = "key files currently under investigation/edit" },
                clear = { type = "boolean", description = "clear the checkpoint" },
            },
        },
        run = function(args)
            local s = state:for_plugin()
            if args.clear == true then
                s:set(CHECKPOINT, nil)
                return { cleared = true }
            end
            local cp = s:get(CHECKPOINT)
            if type(cp) ~= "table" then
                cp = {}
            end
            local updated = false
            for _, field in ipairs({ "fault", "next_hypothesis", "ruled_out", "watch", "files" }) do
                if args[field] ~= nil then
                    cp[field] = args[field]
                    updated = true
                end
            end
            if updated then
                cp.updated_at = time.iso8601()
                s:set(CHECKPOINT, cp)
            end
            return { checkpoint = cp, updated = updated }
        end,
    },

    ab = {
        summary = "Interleaved A/B benchmark (A, B, A, B, ...) to cancel thermal/load drift and compute paired deltas + win rate",
        parameters = {
            type = "object",
            properties = {
                candidate = { type = "string", description = "optional candidate id to gate B against" },
                a_command = { type = "string", description = "baseline executable" },
                a_args = { type = "array", items = { type = "string" } },
                b_command = { type = "string", description = "candidate executable (defaults to a_command)" },
                b_args = { type = "array", items = { type = "string" } },
                pattern = { type = "string", description = "Lua pattern with one numeric capture" },
                pairs = { type = "integer", minimum = 2, maximum = 25, description = "interleaved A/B pairs (default 7)" },
                warmup = { type = "integer", minimum = 0, maximum = 5, description = "warmup pairs (default 1)" },
                direction = { type = "string", description = "`lower` (default) or `higher`" },
                timeout_ms = { type = "integer", minimum = 1000, description = "per-run timeout ms (default 60000)" },
            },
            required = { "a_command" },
        },
        run = function(args)
            local pairs_n = math.max(2, math.min(25, math.floor(number(args.pairs) or 7)))
            local warmup = math.max(0, math.min(5, math.floor(number(args.warmup) or 1)))
            local timeout = math.floor(number(args.timeout_ms) or 60000)
            local a_cmd = args.a_command
            local b_cmd = args.b_command or a_cmd
            local a_argv = type(args.a_args) == "table" and args.a_args or {}
            local b_argv = type(args.b_args) == "table" and args.b_args or a_argv
            local dir = args.direction or "lower"
            local pattern = args.pattern

            local function extract(text)
                if type(pattern) == "string" and pattern ~= "" then
                    return number(text:match(pattern))
                end
                return number(text:match("p50%s+([%d%.]+)"))
                    or number(text:match("([%d%.]+)%s+ms each"))
                    or number(text:match("ran%s+([%d%.]+)s"))
            end

            local function med(list)
                local copy = {}
                for i, v in ipairs(list) do copy[i] = v end
                table.sort(copy)
                return copy[math.ceil(#copy / 2)]
            end

            for _ = 1, warmup do
                run_child(a_cmd, a_argv, timeout)
                run_child(b_cmd, b_argv, timeout)
            end

            local a_vals, b_vals, deltas = {}, {}, {}
            local wins = 0
            for p = 1, pairs_n do
                -- Alternate A/B vs B/A order on odd/even pairs to eliminate order bias.
                local ra, rb
                if p % 2 == 1 then
                    ra = run_child(a_cmd, a_argv, timeout)
                    rb = run_child(b_cmd, b_argv, timeout)
                else
                    rb = run_child(b_cmd, b_argv, timeout)
                    ra = run_child(a_cmd, a_argv, timeout)
                end
                local va = ra and extract(out_tail(ra)) or nil
                local vb = rb and extract(out_tail(rb)) or nil
                if va ~= nil and vb ~= nil then
                    a_vals[#a_vals + 1] = va
                    b_vals[#b_vals + 1] = vb
                    local d = vb - va
                    deltas[#deltas + 1] = d
                    if (dir == "lower" and vb < va) or (dir == "higher" and vb > va) then
                        wins = wins + 1
                    end
                end
            end
            if #deltas == 0 then
                return { measured = false, refused = "no complete A/B pairs extracted a numeric metric" }
            end

            local med_a = med(a_vals)
            local med_b = med(b_vals)
            local med_delta = med(deltas)
            local devs = {}
            for i, d in ipairs(deltas) do devs[i] = math.abs(d - med_delta) end
            local delta_mad = med(devs)
            local improved = (dir == "lower" and med_delta < -delta_mad)
                or (dir == "higher" and med_delta > delta_mad)

            return {
                measured = true,
                pairs = #deltas,
                direction = dir,
                median_a = med_a,
                median_b = med_b,
                median_paired_delta = med_delta,
                delta_spread_mad = delta_mad,
                wins = string.format("%d of %d pairs improved", wins, #deltas),
                clear_win = improved,
                a_values = a_vals,
                b_values = b_vals,
            }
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
                    -- No token budget: a worker has none (#209), and every worker
                    -- that was given one died of it rather than of finishing.
                    local called, id = pcall(swarm.subagent_spawn, swarm, {
                        task = brief,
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
}
