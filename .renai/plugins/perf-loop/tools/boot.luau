-- Tools the descriptor publishes, kept beside the helpers they call.
--
-- `init.luau` merges these tables into one `tools` field, so a tool that needs a helper
-- binds it from the module that owns it rather than from a shared global.

local keys = require("keys.luau")
local BOOT_SLOT = keys.BOOT_SLOT
local CHECKPOINT = keys.CHECKPOINT
local SOAK = keys.SOAK
local VICTORY = keys.VICTORY

local core = require("core.luau")
local number = core.number

local harness = require("harness.luau")
local out_tail = harness.out_tail
local run_child = harness.run_child
local run_in_shell = harness.run_in_shell
local title_path = harness.title_path

return {
    boot = {
        summary = "Run the title headless via victory-soak with optional repeat/parallel, trace_calls, watch, auto-baseline diff, and auto-disasm on guest faults",
        parameters = {
            type = "object",
            properties = {
                mode = { type = "string", description = "`trap` names the first unimplemented import; `zero` lets it run" },
                seconds = { type = "number", minimum = 0.25, maximum = 300, description = "max duration per run (default 20)" },
                stall = { type = "number", minimum = 0.2, description = "seconds with no output before hung (default 3)" },
                repeat_count = { type = "integer", minimum = 1, maximum = 64, description = "runs in a batch (default 1; pass 8 for bring-up flake/fault rates)" },
                parallel = { type = "integer", minimum = 1, maximum = 32, description = "concurrent runs when repeat_count > 1 (default min(repeat_count, 8))" },
                trace_calls = { type = "boolean", description = "set VICTORY_TRACE_CALLS=1 for HLE call trace & common_calls" },
                watch = { type = "string", description = "address or +RVA (comma-separated) passed to --watch" },
                break_rva = { type = "string", description = "int3 probes passed to --break (`<rva>[:count[:[reg+off]]],...`); hits in <out>/run-*.log.probes" },
                watch_write = { type = "string", description = "hardware write watchpoints passed to --watch-write (`[*]0xVA|+RVA[+off][:len[:count]],...`, max 4); hits in <out>/run-*.log.probes" },
                patch = { type = "string", description = "zero-rebuild guest code patch for VICTORY_TITLE_PATCH (`<rva>:<old>:<new>,...`)" },
                hle_ret = { type = "string", description = "zero-rebuild HLE return override for VICTORY_HLE_RET (`<Symbol>=<hex>,...`)" },
                env = { type = "array", items = { type = "string" }, description = "extra `KEY=VAL` env vars for the child" },
                stop_on = { type = "string", description = "stop early with PASSED as soon as output contains this substring" },
                fail_fast = { type = "boolean", description = "abort --repeat batch on the first crash or stall" },
                baseline = { type = "boolean", description = "compare against the previous boot slot (default true when repeat_count > 1)" },
                rebuild = { type = "boolean", description = "run `nix develop --impure --command cargo build -p victory -p victory-harness` first" },
                disasm = { type = "boolean", description = "auto-run `victory inspect --disasm <rva>` on guest fault RVAs (default true)" },
            },
        },
        run = function(args)
            local stale_warning = nil
            if args.rebuild == true then
                local b, bwhy = run_child("nix", {
                    "develop", "--impure", "--command",
                    "cargo", "build", "-p", "victory", "-p", "victory-harness",
                }, 300000)
                if b == nil then
                    return { ran = "not run", stopped_at = "build failed to spawn: " .. tostring(bwhy) }
                end
                if b.status ~= "ok" and b.exit_code ~= 0 then
                    return { ran = "build_failed", stopped_at = "cargo build failed", report = out_tail(b) }
                end
            else
                -- Detect stale binary vs modified Rust files so an agent never measures an old build.
                local bin_stat = run_child("stat", { "-c", "%Y", VICTORY }, 5000)
                local bin_mtime = bin_stat and tonumber((out_tail(bin_stat):gsub("%s+", ""))) or nil
                if bin_mtime ~= nil then
                    local diff = run_child("git", { "diff", "--name-only", "HEAD", "--", "crates", "apps" }, 5000)
                    if diff ~= nil then
                        for file in out_tail(diff):gmatch("[^\n]+") do
                            if file:sub(-3) == ".rs" then
                                local fs = run_child("stat", { "-c", "%Y", file }, 5000)
                                local fm = fs and tonumber((out_tail(fs):gsub("%s+", ""))) or nil
                                if fm ~= nil and fm > bin_mtime then
                                    stale_warning = file .. " is newer than " .. VICTORY .. " (pass rebuild = true)"
                                    break
                                end
                            end
                        end
                    end
                end
            end

            local mode = args.mode or "trap"
            local seconds = number(args.seconds) or 20
            local stall = number(args.stall) or 3
            local rep = math.max(1, math.floor(number(args.repeat_count) or 1))
            local par = math.max(1, math.floor(number(args.parallel) or math.min(rep, 8)))
            local title = title_path()

            -- Alternate between two boot output slots (`a` and `b`) so every run
            -- automatically has the previous run available as `--baseline`.
            local s = state:for_plugin()
            local prev_slot = s:get(BOOT_SLOT)
            local curr_slot = (prev_slot == "a") and "b" or "a"
            local out_dir = "target/loop/boot-" .. curr_slot
            local prev_dir = prev_slot ~= nil and ("target/loop/boot-" .. prev_slot) or nil
            s:set(BOOT_SLOT, curr_slot)

            local argv = {
                "--for", tostring(seconds),
                "--stall", tostring(stall),
                "--out", out_dir,
                "--no-cpu",
                "--vram", "1024",
            }
            if rep > 1 then
                argv[#argv + 1] = "--repeat"
                argv[#argv + 1] = tostring(rep)
                argv[#argv + 1] = "--parallel"
                argv[#argv + 1] = tostring(par)
                if args.baseline ~= false and prev_dir ~= nil then
                    argv[#argv + 1] = "--baseline"
                    argv[#argv + 1] = prev_dir
                end
            end
            if type(args.watch) == "string" and args.watch ~= "" then
                argv[#argv + 1] = "--watch"
                argv[#argv + 1] = args.watch
            end
            for _, flag in ipairs({ { "break_rva", "--break" }, { "watch_write", "--watch-write" } }) do
                local value = args[flag[1]]
                if type(value) == "string" and value ~= "" then
                    argv[#argv + 1] = flag[2]
                    argv[#argv + 1] = value
                end
            end
            if type(args.stop_on) == "string" and args.stop_on ~= "" then
                argv[#argv + 1] = "--stop-on"
                argv[#argv + 1] = args.stop_on
            end
            if args.fail_fast == true then
                argv[#argv + 1] = "--fail-fast"
            end
            argv[#argv + 1] = "--"
            local env_vars = {}
            if args.trace_calls == true then
                env_vars[#env_vars + 1] = "VICTORY_TRACE_CALLS=1"
            end
            if type(args.patch) == "string" and args.patch ~= "" then
                env_vars[#env_vars + 1] = "VICTORY_TITLE_PATCH=" .. args.patch
            end
            if type(args.hle_ret) == "string" and args.hle_ret ~= "" then
                env_vars[#env_vars + 1] = "VICTORY_HLE_RET=" .. args.hle_ret
            end
            if type(args.env) == "table" then
                for _, kv in ipairs(args.env) do
                    if type(kv) == "string" and kv:find("=", 1, true) ~= nil then
                        env_vars[#env_vars + 1] = kv
                    end
                end
            end
            if #env_vars > 0 then
                argv[#argv + 1] = "env"
                for _, kv in ipairs(env_vars) do
                    argv[#argv + 1] = kv
                end
            end
            argv[#argv + 1] = VICTORY
            argv[#argv + 1] = "run"
            argv[#argv + 1] = title
            argv[#argv + 1] = "--execute"
            argv[#argv + 1] = "--unimplemented"
            argv[#argv + 1] = mode

            -- The extra 20 s is the shell's own start-up, which a cold Nix
            -- evaluation can spend a few seconds on before the soak begins.
            local timeout = math.floor((seconds * math.ceil(rep / par) + 65) * 1000)
            local result, why = run_in_shell(SOAK, argv, timeout)
            if result == nil then
                return { ran = "not run", title = title, stopped_at = why, remedy = why }
            end
            local report = out_tail(result)
            -- A child that never started looks exactly like a run with nothing
            -- to say, and the two want opposite responses: one is a broken
            -- spawn (a missing binary, a refused grant), the other is a title
            -- that printed nothing. Carry the spawn's own answer when the
            -- output is empty so the first is never mistaken for the second.
            local spawn = nil
            if report == "" then
                local out = result.output or {}
                spawn = {
                    status = result.status,
                    exit_code = result.exit_code,
                    stderr = text.elide((out.stderr and out.stderr.tail) or "", 600),
                    notice = result.notice,
                    failures = result.failures,
                }
            end
            local stopped = nil
            local fault_rva = nil
            local diff_lines = {}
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
                if fault_rva == nil then
                    local rva = line:match("%.exe%+0x([0-9a-fA-F]+)")
                    if rva ~= nil then
                        fault_rva = "0x" .. rva
                    end
                end
                if line:match("^%s+gone%s+") or line:match("^%s+new%s+") or line:match("^%s+still there%s+") then
                    diff_lines[#diff_lines + 1] = line:gsub("^%s+", "")
                end
            end
            -- A soak that found no Vulkan device still presents frames and
            -- reports no fault, so this is the one line that says the numbers
            -- above describe a recorder rather than the card.
            local no_device = report:find("no Vulkan device on this machine", 1, true) ~= nil
            local verdict = report:match("verdict%s+([^\n]+)")
            if stopped == nil and verdict ~= nil and verdict:find("CRASHED", 1, true) ~= nil then
                local cause = report:match("Error:%s*([^\n]+)") or report:match("panicked at[^\n]*")
                stopped = cause and ("the launcher stopped: " .. cause)
                    or "the launcher stopped before the title ran (read the tail below)"
            end

            -- Auto-disassemble guest fault RVA so the agent gets `.pdata` function
            -- bounds, bytes, and branch target without spending an extra turn.
            local disasm_out = nil
            if args.disasm ~= false and fault_rva ~= nil then
                local d = run_child(VICTORY, { "inspect", title, "--disasm", fault_rva }, 15000)
                if d ~= nil then
                    disasm_out = out_tail(d)
                end
            end

            -- Auto-save into working checkpoint for lossless handovers.
            local cp = s:get(CHECKPOINT)
            if type(cp) ~= "table" then cp = {} end
            cp.last_boot = string.format("%s | %s (out=%s)", tostring(verdict or "?"), tostring(stopped or "clean"), out_dir)
            if stopped ~= nil then cp.fault = stopped end
            cp.updated_at = time.iso8601()
            s:set(CHECKPOINT, cp)

            return {
                ran = result.status,
                title = title,
                out_dir = out_dir,
                baseline_dir = (rep > 1 and args.baseline ~= false) and prev_dir or nil,
                stale_warning = stale_warning,
                verdict = verdict,
                vulkan = no_device and "NO DEVICE: the run was recorded, not submitted" or nil,
                stopped_at = stopped or "no fault: the run ended without an exception",
                fault_rva = fault_rva,
                disasm = disasm_out,
                baseline_diff = #diff_lines > 0 and diff_lines or nil,
                report = report,
                spawn = spawn,
                next = "fix that one thing, then `perf-loop.boot` again; use `perf-loop.milestone` when the fault advances",
            }
        end,
    },

    probe_ret = {
        summary = "Sweep VICTORY_HLE_RET=<sym>=<val> over the last non-zero HLE calls (or an explicit list) to find which return value moves the fault site",
        parameters = {
            type = "object",
            properties = {
                symbols = { type = "array", items = { type = "string" }, description = "optional list of `dll!symbol` or `symbol` names; omitted, reads the last non-zero calls from the latest boot trace" },
                override_value = { type = "string", description = "return value to test (default `0`; e.g. `0` for S_OK, `1` for TRUE)" },
                limit = { type = "integer", minimum = 1, maximum = 16, description = "max distinct non-zero symbols to probe (default 8)" },
                seconds = { type = "number", minimum = 0.5, maximum = 30, description = "per-probe --for seconds (default 5)" },
                stall = { type = "number", minimum = 0.2, maximum = 10, description = "per-probe --stall seconds (default 2)" },
                mode = { type = "string", description = "`trap` (default) or `zero`" },
            },
        },
        run = function(args)
            local title = title_path()
            local val = tostring(args.override_value or "0")
            local limit = math.max(1, math.min(16, math.floor(number(args.limit) or 8)))
            local seconds = number(args.seconds) or 5
            local stall = number(args.stall) or 2
            local mode = args.mode or "trap"

            local function extract_fault(text)
                for line in text:gmatch("[^\n]+") do
                    local unimpl = line:match("unimplemented import ([%w%._%-]+!?[%w_@#$.]*) called")
                    if unimpl ~= nil then return "unimplemented import " .. unimpl end
                    local fault = line:match("(VIctory: [^\n]+)")
                    if fault ~= nil then return fault end
                end
                return text:match("verdict%s+([^\n]+)") or "unknown"
            end

            local s = state:for_plugin()
            local cp = s:get(CHECKPOINT)
            local baseline_fault = type(cp) == "table" and cp.fault or nil

            local targets = {}
            if type(args.symbols) == "table" and #args.symbols > 0 then
                for _, sym in ipairs(args.symbols) do
                    if type(sym) == "string" and sym ~= "" then
                        targets[#targets + 1] = sym
                    end
                end
            else
                local slot = s:get(BOOT_SLOT) or "a"
                local boot_dir = "target/loop/boot-" .. slot
                local ls = run_child("ls", { "-t", boot_dir }, 5000)
                local trace_file = nil
                if ls ~= nil then
                    for name in out_tail(ls):gmatch("[^\n]+") do
                        if name:match("^calls%-.*%.txt$") then
                            trace_file = boot_dir .. "/" .. name
                            break
                        end
                    end
                end
                if trace_file == nil then
                    return { probed = false, refused = "no calls-*.txt found in " .. boot_dir .. "; run perf-loop.boot first or pass `symbols`" }
                end
                local cat = run_child("cat", { trace_file }, 5000)
                if cat == nil then
                    return { probed = false, refused = "could not read " .. trace_file }
                end
                local all_lines = {}
                for line in out_tail(cat):gmatch("[^\n]+") do
                    all_lines[#all_lines + 1] = line
                end
                local seen = {}
                for i = #all_lines, 1, -1 do
                    local sym, ret = all_lines[i]:match("^([^%s]+)%s*%->%s*0x([0-9a-fA-F]+)$")
                    if sym ~= nil and ret ~= nil and ret ~= "0" and not seen[sym] then
                        seen[sym] = true
                        targets[#targets + 1] = sym
                        if #targets >= limit then
                            break
                        end
                    end
                end
            end

            if #targets == 0 then
                return { probed = false, refused = "no non-zero HLE return values found to probe" }
            end

            local results, moved = {}, {}
            for idx, sym in ipairs(targets) do
                local out_dir = "target/loop/probe-ret-" .. tostring(idx)
                local r = run_in_shell(SOAK, {
                    "--for", tostring(seconds),
                    "--stall", tostring(stall),
                    "--out", out_dir,
                    "--no-cpu",
                    "--vram", "1024",
                    "--",
                    "env", "VICTORY_HLE_RET=" .. sym .. "=" .. val,
                    VICTORY, "run", title, "--execute", "--unimplemented", mode,
                }, math.floor((seconds + 15) * 1000))
                local text = r and out_tail(r) or ""
                local fault = extract_fault(text)
                local verdict = text:match("verdict%s+([^\n]+)") or "unknown"
                local did_move = baseline_fault ~= nil and fault ~= baseline_fault
                local row = {
                    symbol = sym,
                    override = val,
                    verdict = verdict,
                    fault = fault,
                    moved = did_move,
                }
                results[#results + 1] = row
                if did_move then
                    moved[#moved + 1] = row
                end
            end

            return {
                probed = true,
                baseline_fault = baseline_fault,
                tested = #results,
                moved_count = #moved,
                moved = moved,
                results = results,
            }
        end,
    },
}
