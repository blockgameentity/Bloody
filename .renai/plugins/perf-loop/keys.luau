-- The plugin-state keys, and where the title and the harness live.
--
-- One key per stored thing, so two modules can never disagree about which key a fact
-- lives under. The paths are this repository's own layout.

local LEDGER = "perf-loop:ledger:v1"
local BUDGET = "perf-loop:budget:v1"
local NAGS = "perf-loop:nags:v1"
local CTX = "perf-loop:context:v1"
local DYNAMIC_CANDIDATES = "perf-loop:candidates:v1"
local HINT_OVERRIDES = "perf-loop:hints:v1"
local CHECKPOINT = "perf-loop:checkpoint:v1"
-- `v2` because `v1` was written by a probe that read a file this build does
-- not load: a cached wrong answer is worse than a slow right one, so the
-- version moves with the probe and an old reading is never replayed.
local AUTO_CONTINUE_CACHE = "perf-loop:auto-continue:v3"
local BOOT_SLOT = "perf-loop:boot-slot:v1"
-- One restart per threshold crossed. The successor inherits plugin state, so
-- without this mark the first turn after a restart would read the old count
-- again and mint a second session that minted a third.
local GATE = "perf-loop:restart-gate:v1"

-- The context this loop is written against: a 1,048,560-token window for
-- neuralwatt/deepseek-v4.1-flash, with the restart owed at 500,000. The live
-- window is read from `session:limits()` and only overrides the window when
-- one is published; the threshold is this project's choice and stays.
local WINDOW = 1048560
local RESTART_AT = 500000
-- A restart too early throws away a session that still had room; one too late
-- is compaction. 500,000 is roughly half the window, which is the point this
-- project picked: the handover brief is long, and a successor starts near zero.
local AT_PERCENT = 0.9
local REARM = 75000

-- The title, and the harness, as this repository lays them out.
local TITLE = "game_scarlett_master.exe"
local SOAK = "target/debug/victory-soak"
local VICTORY = "target/debug/victory"
-- Where the title was found, cached for the session: `victory config` is a
-- process spawn and the answer does not change between two boots of a session.
local TITLE_PATH = "boot:title-path:v1"

-- Every candidate names the measurement that can prove or disprove it.
-- `metric` is the unit the ledger records, and `direction` says which way is
-- better: a boot finding is a *string* (where it stopped), so it is recorded
-- by the `boot` tool rather than by `record`.

return {
    LEDGER = LEDGER,
    BUDGET = BUDGET,
    NAGS = NAGS,
    CTX = CTX,
    DYNAMIC_CANDIDATES = DYNAMIC_CANDIDATES,
    HINT_OVERRIDES = HINT_OVERRIDES,
    CHECKPOINT = CHECKPOINT,
    AUTO_CONTINUE_CACHE = AUTO_CONTINUE_CACHE,
    BOOT_SLOT = BOOT_SLOT,
    GATE = GATE,
    WINDOW = WINDOW,
    RESTART_AT = RESTART_AT,
    AT_PERCENT = AT_PERCENT,
    REARM = REARM,
    TITLE = TITLE,
    SOAK = SOAK,
    VICTORY = VICTORY,
    TITLE_PATH = TITLE_PATH,
}
