# bconform

`bconform` is a Blood program (`bconform.main`, in this package) that runs existing binaries; it does not build the tools it checks or install anything. It unifies three conformance layers under one runner and JSON report format:

- **Process behavior** (`--suite process`, default): broken-pipe, signal, input-mode, `/dev/full`, closed-stdout, and locale cases declared in `tools/bconform/manifests/*.json`, recording exit codes, signals, SHA-256 digests, wall time, and peak RSS (from `wait4`'s resource usage).
- **Differential suites** (`--diff` or `--suite diff`): deterministic hostile-corpus byte-for-byte differential oracles comparing `bgrep` vs `rg` (49 cases), `bfd` vs `fd` (89 cases), `bjq` vs `jq` (233 cases, including fast-path vs general-evaluator self-checks), and `bdiff` vs GNU `diff` (92 cases).
- **Universal CLI contract** (`--suite contract`): black-box checks requiring no external counterpart across all 24 `apps/*` binaries (or any binary via `--tool PATH`): `--help`/`--version` cleanliness (normal, poisoned config env, and `/dev/full`), unknown long/short flags, raw non-UTF-8 flags without `U+FFFD`, `--` option termination, and `--completions bash` validity or explicit exit-2 refusal.

```sh
# Process behavior manifests (default)
tools/bconform/check bawk
tools/bconform/check --all
tools/bconform/check bjq --json /tmp/bjq-report.json
tools/bconform/check bgrep --case early-close@rg

# Differential suites
tools/bconform/check --diff bgrep
tools/bconform/check --diff bjq --tool /tmp/bjq --counterpart /usr/bin/jq
tools/bconform/check --diff bdiff --filter ignore-blank
tools/bconform/check --diff --all

# Universal CLI contract suite
tools/bconform/check --suite contract bgrep --tool /tmp/bgrep
tools/bconform/check --suite contract --all --require-all

# Process manifests, differential suites, and universal CLI contract together
tools/bconform/check --suite all bgrep
tools/bconform/check --suite all --all
```

`--case` selects one exact case id (with or without `@<counterpart>`). `--filter` runs every case whose id contains a substring. Neither can be combined with `--update`. `--tool` and `--counterpart` override the resolved binaries for a single tool run. The default report is `tools/bconform/report.json` (ignored by git).

The command exits 0 when at least one case passes and none diff (other cases may SKIP), 1 for DIFF, and 2 for usage or setup errors, zero-match `--case`/`--filter` selections, runs where every matched case is SKIP, or missing binaries under `--require-all` (after writing the JSON report). Every process case is capped at 10 seconds (`early-close` defaults to 2 seconds, and `maxMs` can choose a shorter bound), with a 55-second suite deadline (remaining cases after the deadline are marked `DIFF` with `suite deadline reached` so expiry exits 1); differential cases are capped at 120 seconds each. Cases run one after another. Each child runs in its own process group with `SIGHUP`, `SIGINT`, `SIGQUIT`, `SIGALRM` and `SIGTERM` at their defaults and `SIGPIPE` ignored (so a closed reader shows up as `EPIPE`, as the recorded manifests expect); the runner kills the group on timeout and after the child exits.

## Build bconform

`tools/bconform/check` is a POSIX `sh` launcher: it runs `${BCONFORM_BIN:-tools/bconform/.build/bconform}` with `BCONFORM_ROOT` set to `tools/bconform`, and prints the build command when the binary is missing. Build it from a disposable workspace that places `std` beside `tools/bconform` (or set `BLOOD_STD_STORE` to a sealed `std` store):

```sh
WORK=$(mktemp -d)
mkdir -p "$WORK/tools"
cp -R std "$WORK/std"
cp -R tools/bconform "$WORK/tools/bconform"
mkdir -p tools/bconform/.build
printf 'Workspace { members: ["std", "tools/bconform"] }\n' > "$WORK/workspace.blood"

(cd "$WORK" && blood load . && blood check tools/bconform/ && blood test tools/bconform/src/)
ROOT="$PWD"
(cd "$WORK" && blood build bconform.main -o "$ROOT/tools/bconform/.build/bconform")
```

## Install the binaries

The Blood tools must already be on `PATH`. Any binary can be overridden with `BCONFORM_<NAME>` (or `--tool` / `--counterpart` for a single tool):

```sh
BCONFORM_BWC=/existing/bin/bwc tools/bconform/check bwc
BCONFORM_BGREP=/tmp/bgrep tools/bconform/check --diff bgrep
```

The override name is `BCONFORM_` plus the uppercase command name. A missing tool produces a SKIP that names its override variable. A missing counterpart produces a SKIP that names the command and override variable.

Counterparts on macOS:

```sh
brew install gawk mawk ripgrep fd jq zstd diffutils
```

`du` and `wc` are supplied by macOS. On Ubuntu:

```sh
sudo apt-get install gawk mawk ripgrep fd-find jq zstd diffutils
BCONFORM_FD="$(command -v fdfind)" tools/bconform/check bfd
BCONFORM_FD="$(command -v fdfind)" tools/bconform/check --diff bfd
```

Ubuntu provides `du` and `wc` through coreutils. `/dev/full` cases run on Linux and SKIP on macOS. TTY cases currently SKIP everywhere: the runner has no pseudo-terminal support yet.

## Results and expectations

- **PASS**: the selected observables match.
- **DIFF**: an observed value differs, either side times out, a required non-zero exit or signal is missing, either side exits before SIGINT is sent, the tool fails to spawn, a `sigint` case changes the tool's temporary workspace, a differential fast-path self-check / post-check fails, or the process suite deadline passed (unrun cases are reported with `suite deadline reached`). The JSON report includes the differing fields.
- **SKIP**: a binary or platform facility is unavailable, a counterpart version/capability gate skips the case, the case sets `skip` or uses `tty`, or the manifest lists it in `divergences`. Every divergence and explicit skip needs a non-empty one-line reason; validation rejects blank reasons.

A process case's `expect` is one of:

- `"counterpart"`: compare live with the selected counterpart.
- `"record"`: compare live with the counterpart until `--update` replaces it with the counterpart's exact values.
- An object such as `{ "exitCode": 0 }`: compare exact values. Only named fields are compared unless `observe` is present.

`observe` selects from `exitCode`, `exitClass`, `signal`, `stdoutSha256`, `stdoutTrimmed`, and `stderrSha256`. `exitClass` is `success`, `failure`, or `signal`; usage cases use it instead of comparing implementation-specific codes or diagnostics. `normalizeStdout: "trim"` adds `stdoutTrimmed` for count-only comparisons. `--update` rewrites **only** `"record"` expectations in process manifests.

## Tests

`tools/bconform/src/bconform_tests.blood` covers the normalizers, the command line, manifest validation, the differential runner against mock binaries, every suite's case count, and live process cases. Run it in the disposable workspace above:

```sh
(cd "$WORK" && blood test tools/bconform/src/)
```

## Add a tool or suite

- **Process manifest**: copy the closest manifest in `tools/bconform/manifests/`, update `tool` and `counterparts`, set new expectations to `"record"`, run `tools/bconform/check TOOL --update`, and review `git diff`.
- **Differential suite**: add `tools/bconform/src/suites/<tool>.blood` with a `prepare_<tool>` function, then add a `SuiteId` variant in `src/types.blood` and its arm in `prepare_suite` (`src/suites/index.blood`).

To accept an intentional process difference, add its full case id (`<id>@<counterpart>`) to `divergences` with a one-line reason.

## CI

The **Process behavior** workflow (`.github/workflows/bconform.yml`) runs on non-draft pull requests under `anomalyco` that touch `tools/bconform/` or the workflow: it builds this commit's compiler from the pinned seed, builds `bconform` with it (`--dev`), and runs `blood check` and `blood test` on the harness. The matrix itself runs only on a manual dispatch. Supply a `tar.gz` with existing Blood tool binaries at its root, its HTTPS URL, and its SHA-256, then choose `--all` or one of the listed dispatch manifests (`bawk`, `bgrep`, `bfd`, `bjq`, `bdu`, `bwc`). The job builds this commit's compiler from the pinned seed, builds `bconform` with it (`--dev`), installs counterparts, downloads and verifies that archive, runs the matrix, and uploads `bconform-report.json` as the `bconform-<tool>` artifact. A DIFF or exit-2 error fails the job; whenever a report is written, it is uploaded either way.
