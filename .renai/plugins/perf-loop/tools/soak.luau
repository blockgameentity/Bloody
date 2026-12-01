-- Tools the descriptor publishes, kept beside the helpers they call.
--
-- `init.luau` merges these tables into one `tools` field, so a tool that needs a helper
-- binds it from the module that owns it rather than from a shared global.

local keys = require("keys.luau")
local SOAK = keys.SOAK
local VICTORY = keys.VICTORY

local core = require("core.luau")
local number = core.number

local harness = require("harness.luau")
local out_tail = harness.out_tail
local run_in_shell = harness.run_in_shell
local title_path = harness.title_path

return {
    soak = {
        summary = "Search mutated recorded sessions for a crash and keep deduplicated findings, with the VRAM guard on",
        parameters = {
            type = "object",
            properties = {
                scenario = { type = "string", description = "the recorded session to mutate" },
                trials = { type = "integer", minimum = 1, maximum = 100000 },
                seed = { type = "integer" },
                vram = { type = "integer", description = "MiB that must be free before each trial (default 1024)" },
                slots = { type = "integer", minimum = 1, description = "in-flight trials; omitted, the harness default (1.5x the threads)" },
                stall = { type = "number", minimum = 0.2, description = "seconds with no output before a trial counts as hung (default 5)" },
                for_seconds = { type = "number", minimum = 0.5, description = "max seconds per trial (default 60)" },
                mode = { type = "string", description = "`zero` (default) or `trap`" },
                shrink = { type = "integer", minimum = 0, description = "shrink rounds per unique finding (default 40; 0 skips shrinking)" },
                dedup = { type = "boolean", description = "deduplicate identical failures before shrinking (default true)" },
                out = { type = "string", description = "output directory (default target/loop/soak)" },
            },
            required = { "scenario" },
        },
        run = function(args)
            local title = title_path()
            local out_dir = args.out or "target/loop/soak"
            local argv = {
                "--for", tostring(number(args.for_seconds) or 60),
                "--stall", tostring(number(args.stall) or 5),
                "--out", out_dir,
                "--no-cpu",
                "--vram", tostring(args.vram or 1024),
                "--scenario", args.scenario,
                "--trials", tostring(args.trials or 100),
                "--seed", tostring(args.seed or 1),
            }
            if args.slots ~= nil then
                argv[#argv + 1] = "--slots"
                argv[#argv + 1] = tostring(args.slots)
            end
            if args.shrink ~= nil then
                argv[#argv + 1] = "--shrink"
                argv[#argv + 1] = tostring(math.max(0, math.floor(number(args.shrink) or 40)))
            end
            if args.dedup == false then
                argv[#argv + 1] = "--no-dedup"
            end
            argv[#argv + 1] = "--"
            argv[#argv + 1] = VICTORY
            argv[#argv + 1] = "run"
            argv[#argv + 1] = title
            argv[#argv + 1] = "--execute"
            argv[#argv + 1] = "--unimplemented"
            argv[#argv + 1] = args.mode or "zero"

            local result, why = run_in_shell(SOAK, argv, 1800000)
            if result == nil then
                return { ran = "not run", title = title, tried = why, remedy = why }
            end
            local summary = out_tail(result)
            local first = summary:match("tried%s+([^\n]+)")
            return {
                ran = result.status,
                title = title,
                tried = first or "the search did not start (see the output)",
                summary = summary,
                findings = out_dir .. "/findings",
                note = "a kept finding is a file with the seed that reproduces it: `victory-soak --scenario <that file>` replays it",
            }
        end,
    },
}
