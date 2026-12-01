-- Running the harness, and the machine it runs on.
--
-- Every spawn goes through `run_child`, so a missing grant or a timeout reads as a
-- reported sentence instead of a silently empty result. `machine` caches one probe
-- with a TTL, because it is asked on every model call and a probe is three spawns.

local keys = require("keys.luau")
local TITLE = keys.TITLE
local TITLE_PATH = keys.TITLE_PATH
local VICTORY = keys.VICTORY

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

-- The dev shell, and every run of the title goes through it.
--
-- Outside `nix develop --impure`, `vulkan-loader` is not on `LD_LIBRARY_PATH`
-- and no ICD is found, so `victory` records the console's command stream and
-- never submits it. The run still presents frames and reports no crash, so the
-- report reads healthy while nothing has reached the card at all -- a missing
-- device is a silent number, not an error. A soak an agent starts by hand from
-- inside the shell hides that; a soak this plugin starts is outside it by
-- construction, so the shell is part of the command instead of something a
-- caller might remember. `--impure` because the shell reads the working tree.
local SHELL = { "nix", "develop", "--impure", "--command" }

-- `run_child` takes the program separately from its arguments, so the binary
-- `nix` is named once and the shell's own words are the ones that follow it.
local function run_in_shell(command, args, timeout_ms)
    local argv = {}
    for i = 2, #SHELL do argv[#argv + 1] = SHELL[i] end
    argv[#argv + 1] = command
    for _, v in ipairs(args) do argv[#argv + 1] = v end
    return run_child(SHELL[1], argv, timeout_ms)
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
-- A resolution that found nothing is not worth caching: a build in progress, a
-- `victory.toml` the operator is editing, or a `victory config` that raced the
-- binary would otherwise pin a bare filename for the whole session. The same
-- failure made `probe_machine` cache a four-thread box forever.
local function title_path()
    local s = state:for_plugin()
    local cached = s:get(TITLE_PATH)
    if type(cached) == "table" and cached.resolved == true and type(cached.path) == "string" then
        return cached.path
    end
    local path, absolute = TITLE, false
    local config = run_child(VICTORY, { "config" }, 30000)
    if config ~= nil then
        local dir = out_tail(config):match("game_dir%s*:%s*([^\n]+)")
        if dir ~= nil then
            dir = dir:gsub("%s+$", ""):gsub("/+$", "")
            if dir ~= "" and dir ~= "none" then
                path, absolute = dir .. "/" .. TITLE, true
            end
        end
    end
    s:set(TITLE_PATH, { path = path, resolved = absolute })
    return path
end

-- What the host states about this session's model, or nil when it states nothing.
--
-- Asked, never restated: the window, the restart point and the provider's published rates
-- are facts the provider or the build owns (`crates/renai-provider/src/model/rates.rs`),
-- and a copy of them in this plugin is a copy that goes stale silently. Declared above its
-- first caller because Luau binds a `local function` from the line it is defined on.

local HW = "perf-loop:machine:v1"
-- How long a machine reading is reused.
--
-- Five minutes for a reading that worked: a title build or a training run
-- changes what is free, and the loop should notice without the agent remembering
-- to ask. Thirty seconds for one that measured nothing, so a transient failure
-- does not become the session's answer.
local MACHINE_TTL_S = 300
local FAILED_TTL_S = 30
local VRAM_PER_WORKER = 1024
local VRAM_RESERVE_MIB = 6144
local RAM_PER_WORKER = 1024
local RAM_RESERVE_MIB = 2048
-- `swarm.subagent_spawn`'s concurrency is a `u8` in `AgentConfig`, 8 by way of
-- being the most a fan-out can hold at once, not a limit of this machine.
local WORKER_CAP = 8

local function csv_numbers(text)
    local out = {}
    for tok in text:gmatch("%d+") do out[#out + 1] = tonumber(tok) end
    return out
end

local function probe_machine()
    local m = { probed = time.iso8601(), source = "probed" }
    -- `getconf` first: it is in the shell's own package, so it is the one that is
    -- nearly always there. `nproc` is the fallback, not the primary.
    for _, probe in ipairs({ { "getconf", { "_NPROCESSORS_ONLN" } }, { "nproc", {} } }) do
        local r = run_child(probe[1], probe[2], 5000)
        local n = r ~= nil and tonumber((out_tail(r):gsub("%s+", ""))) or nil
        if n ~= nil and n > 0 then
            m.threads = n
            m.threads_from = probe[1]
            break
        end
    end
    local f = run_child("free", { "-m" }, 5000)
    if f ~= nil then
        local line = out_tail(f):match("Mem:[^\n]*")
        local nums = line and csv_numbers(line) or {}
        m.ram_total_mib = nums[1]
        m.ram_available_mib = nums[#nums]
    end
    local g = run_child("nvidia-smi", {
        "--query-gpu=name,memory.total,memory.free,utilization.gpu",
        "--format=csv,noheader",
    }, 5000)
    if g ~= nil then
        local csv = out_tail(g)
        m.gpu = csv:match("^%s*([^,\n]+)")
        local nums = csv_numbers(csv:match("^%s*[^,\n]+,(.*)") or "")
        m.vram_total_mib = nums[1]
        m.vram_free_mib = nums[2]
        m.gpu_percent = nums[3]
    end
    return m
end

local function machine(refresh)
    local s = state:for_plugin()
    if type(refresh) ~= "boolean" or not refresh then
        local cached = s:get(HW)
        -- A probe is reused for a while, but not forever: a build or a training
        -- run changes what is free, and `refresh = true` asks again immediately.
        --
        -- The age check matters more than it looks. `nag()` runs from
        -- `before_model`, i.e. on every model call, and it needs the worker
        -- count. Without a TTL a measurement is taken once and a machine that
        -- starts training afterwards keeps a stale answer; without a *cache at
        -- all* every turn would pay three process spawns — the exact cost this
        -- loop spent a session removing from the harness.
        --
        -- A probe that measured nothing is cached too, but only briefly: a
        -- missing binary at the top of a session may exist a minute later, and
        -- re-probing on every turn to find out is the cost this is avoiding.
        if type(cached) == "table" and type(cached.probed_at) == "number" then
            local age = os.time() - cached.probed_at
            local ttl = cached.threads ~= nil and MACHINE_TTL_S or FAILED_TTL_S
            if age >= 0 and age < ttl then
                return cached
            end
        end
    end
    local probed = probe_machine()
    probed.probed_at = os.time()
    s:set(HW, probed)
    return probed
end

-- The worker count this box and the provider both allow, and the term that bound
-- it. Every term is answered, so a surprising number has a named cause.

return {
    spawnable = spawnable,
    run_child = run_child,
    run_in_shell = run_in_shell,
    out_tail = out_tail,
    title_path = title_path,
    HW = HW,
    MACHINE_TTL_S = MACHINE_TTL_S,
    FAILED_TTL_S = FAILED_TTL_S,
    VRAM_PER_WORKER = VRAM_PER_WORKER,
    VRAM_RESERVE_MIB = VRAM_RESERVE_MIB,
    RAM_PER_WORKER = RAM_PER_WORKER,
    RAM_RESERVE_MIB = RAM_RESERVE_MIB,
    WORKER_CAP = WORKER_CAP,
    csv_numbers = csv_numbers,
    probe_machine = probe_machine,
    machine = machine,
}
