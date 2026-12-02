-- The plugin's documentation, as the model reads it. `init.luau` merges it.

return {
    {
        id = "perf-loop",
        title = "perf-loop: the project's measure-prove-keep going loop",
        body = [[
The loop is three steps and you do not stop until the numbers say so. It is split
across `keys`/`config`/`core`/`harness`/`limits`/`brief`/`tools/*`/`docs`, each
under 400 lines: split a `.luau` file the same way rather than growing one:

1. `perf-loop.next` — the highest-value unproven candidate, and the exact command
   that measures it.
2. Run it. Change one thing. Run it again.
3. `perf-loop.record` with both numbers in the same unit. It refuses anything that
   is not a number, and marks a change `rejected` when the difference is inside the
   stated spread. A `kept` record answers with `commit`: the pair and the command,
   which is what the commit message carries. Commit a kept change in the same step
   that proves it -- a proven fix nobody committed is a session someone repeats -- and
   commit only the measured unit, so every number stays attributable to the code that
   produced it.

`perf-loop.gate` answers whether a new number beats the best recorded one, so a
second change cannot take credit for the first one's win. `perf-loop.next` names
the highest-value unproven candidate with its command; `perf-loop.candidate`
returns any candidate's full definition; `perf-loop.status` is the whole ledger
(proven, rejected, unproven) and `perf-loop.history` the recorded iterations for
one candidate, newest last. `perf-loop.reset` clears the ledger and the nag
counter -- it keeps nothing, so say why first.

## The harness

`perf-loop.boot` runs the title headless through `victory-soak` and answers where it
stopped: an unimplemented import (with `--unimplemented trap`, one per run), a fault,
or the absence of both. `perf-loop.soak` searches mutated recorded sessions for a
crash and keeps what fails, each finding a file with the seed that reproduces it.

Both refuse to start when the card has less than the requested VRAM free (`--vram`,
default 1024 MiB), because an out-of-memory on a shared card takes the whole session
with it, not just the run.

## Subagents: yes for big jobs, no for small ones

Fan out when a job splits into independent pieces that each take a while -- a
survey over many files, a pass over several crates, several long read-throughs, a
boot and a soak that need not see each other. `perf-loop.plan { subtasks = n }`
answers `spawn` and how many workers (at most 8), with the cautions.

Do not fan out a small job. A worker is a new session briefed from nothing: it
re-reads what you already read, and for one question or a three-line edit the
brief costs more than the answer. Below three pieces of work, do it here.

A worker's number is a claim. `perf-loop.record` is where a claim becomes a
measurement, so check it before recording it.

`perf-loop.fan { briefs = {...}, wait_ms = n }` spends the
answer: one self-contained brief per worker, spawned up to the count `plan`
recommends, awaited, with each result's status and summary returned. Above the
limit the overflow comes back in `refused` as "wave 2+", so a large job is several
calls rather than one call that overruns the rate.

When a finding is not a number -- a premise that turned out false, a change that
measured no difference, a fault that cannot be chased here -- `perf-loop.settle`
records it as `examined`. `record` refuses anything without a before/after, so
without `settle` a disproven candidate is offered again forever. `next`, `nag` and
the handover brief all skip a settled candidate.

## What this box can run at once

`perf-loop.machine` probes the box -- `nproc`, `free -m`, `nvidia-smi` -- caches
it in plugin state, and reports the worker count the machine allows along with the
term that bound it. `perf-loop.plan` uses that count, so a fan-out is the size of
the machine rather than a number in the source.

Every term is answered, so a small number has a named cause:

| Term | Bound |
| --- | --- |
| `provider_rate` | the provider's published requests-per-second, when there is one |
| `session_cap` | 8 (the swarm's own concurrency) |
| `cpu` | 1.5x the threads (42 here) |
| `ram` | available MiB, less a 2 GiB reserve, at 1 GiB a worker |
| `vram` | free MiB, less a 6 GiB reserve, at 1 GiB a worker |

`provider_rate` only appears once the provider publishes a request rate for the
session's model; neuralwatt publishes none for `neuralwatt/deepseek-v4.1-flash`,
so the term is absent and the box is what bounds a fan-out.

Two different limits are in play and they are not interchangeable: this count
(`session_cap`, 8) is how many **subagents** can run at once, while the soak
harness's own `--slots` sizes its **trial pool** and defaults to 1.5x the threads.
The subagent cap is the swarm's, not this plugin's, so it is reported rather than
raised.

The VRAM reserve is the one that matters on a card that is also training: taking
every free MiB is what crashes the session, so 6 GiB stays unclaimed. Pass
`refresh = true` after a training run or a build changes what is free; the probe
is cached because a probe per turn is a process per turn.

## The provider's rate limits

`perf-loop.limits` reports the request rate **the provider published for this
session's model**, and how much of it a given fan-out spends. This loop is written
for `neuralwatt/deepseek-v4.1-flash`, and neuralwatt publishes **no** rate table
for it: no tokens a minute, no requests a second, no upload ceiling.

| Limit (that model) | Value |
| --- | --- |
| Tokens per minute | unstated |
| Requests per second | unstated |
| Audio seconds per minute | unstated |
| OCR pages per minute | unstated |
| Maximum document upload | unstated |

That is not a gap to fill in with someone else's numbers. Rates belong to one
model at one provider -- every other model neuralwatt (or any other provider)
serves has its own -- so `perf-loop.limits` reports `stated = false` and the reason
rather than a ceiling nobody published. A fan-out is paced by the box instead (see
`perf-loop.capacity`), and by awaiting a wave before spawning the next.

This plugin keeps **no copy of those numbers**. It asks `session:limits()` — the
host capability (`crates/renai-provider/src/model/rates.rs`) that holds the
published ceiling *and* the live context window — and prints the answer. When the
provider published nothing for the model in use, the capability answers
`stated = false` with a reason, and this plugin reports that verbatim instead of
pacing a fan-out to a number nobody published. Editing the ceiling is a change to
the provider, never to a Luau table.

The only related configuration is `concurrency`, per provider, and it is not the
same thing: it bounds how many requests a provider handles at once, while a fan-out
that spawns in a loop without awaiting is a request per turn. `perf-loop.plan`
returns a `rate` block saying whether the worker count it recommends is inside the
ceiling (here `stated = false`: there is none); `perf-loop.limits { workers = n }`
asks about a number you chose yourself.

## The context ceiling, and the restart

The window is 1,048,560 tokens (`neuralwatt/deepseek-v4.1-flash`) and the
restart is owed at **500,000** -- this project's own point, not the host's 90%
mark, so a handover always has room to be written in. The loop reads the window
live from
`session:limits()` when the build publishes them, and only falls back to those two
constants when it does not (an unpublished window is an assumption, not a fact).

The restart threshold is **500,000 tokens**: early enough that
the handover itself has room, late enough not to throw a session away. A session
that keeps running past its own restart point waits a further 75k.
`perf-loop.context` reports `used`, `at`, `restart_owed` and the brief; `perf-loop.restart` spends it through `session.restart`. The successor is a
fresh session holding the brief, and because the ledger is plugin state it starts
with every measurement already proven and every candidate still open. It is told
to keep the loop going.

After a restart the mark is armed to the count that was spent, so the successor
does not restart on the same number, and the successor -- starting near zero --
gets the ordinary threshold back, so the loop survives handover after handover; a
session that has not restarted is never held back by the mark. `before_model`
and `agent_end` say "restart owed" every turn until it is spent, and say nothing
about it once it is.

## Never stop early

`perf-loop.nag` prints what is left. The `agent_end` hook calls the same thing and
logs it, and `before_model` puts it in front of the model every turn.

### What these hooks can and cannot do

They cannot force a turn to continue. A hook's return value is surfaced to the
operator, not to the loop: `dispatch_hook` wraps it as `HookOutcome { plugin,
hook, result, error }` and nothing in `renai-agent` reads `result`. The agent
loop does not even hold the plugin manager - `Agent` has no plugin field - so a
plugin has no path to the turn-taking decision. The one continuation lever for a
turn is `steering.inject` inside `auto_continue.rs`.

There is a second lever, and this loop pulls it: `session.restart` does not
continue a turn, it continues the *work* in a fresh session holding a brief.
Verified live once: the call minted a successor and returned `brief_seq`, `slug`
and `previous`. `perf-loop.restart` is the same call, but it refuses until the
operator approves `session_read`/`session_write` in `[plugins.approve]` -- those
are read by the composition root at process start, so a `plugin.reload` cannot
pick them up and the grant needs a renai restart. Until then, call
`session:restart{ brief = <perf-loop.context's brief>, title = ... }` yourself;
the agent's own tool goes through the normal approval prompt.

That is why the context ceiling is handled here and not by hoping the agent
remembers - and why a predecessor's last act can be to hand over, rather than to
stop.

Continuations are bounded by `agent.auto_continue`, `agent.continue.no_action`
and `agent.continue.plan_open`. Each is `bounded(..., 0, Some(8))` in
`renai-config-schema` and a `u8` in `AgentConfig`, so 8 is the maximum the
validator accepts; a larger value is refused at load, not clamped. Raising it is
a deliberate runtime change in the renai repository, not a plugin edit.

### Why the loop goes quiet, and what fixes it

Measured 2026-11-30: a session that recorded a proven number and then called
`done` was **not** continued, because no `[agent]` section existed in any config
file, so `auto_continue` sat at its default and the turn simply ended. The nag
had fired (it is in the log) and changed nothing — as this page says above, a
hook cannot continue a turn.

So do not read "the plugin is loaded" as "the loop will keep going". It will not,
by itself. Two things are needed and neither is a plugin edit:

```toml
[agent]
auto_continue = 8          # upper bound is 8; larger is refused at load
[agent.continue]
no_action = 4
plan_open = 4
```

Measured 2026-12-02 on this machine: the file that is actually read is
`~/.renai/settings.toml` -- this build adopts `~/.renai` as its configuration
root -- and it says `auto_continue = 255`, "no bound"
(`bounded(..., 0, Some(255))` in `renai-config-schema`). The nag reported `8`
for a whole session because its probe read `~/.config/renai/config.toml`,
which nothing loads. A plugin that reports the lever must read the file the
runtime reads, or it reports a loop that works when it does not.

The nag reads
it through a child (`cat`, then a match here) because a plugin sandbox has neither
`os.getenv` nor a filesystem of its own, and `check.run` refuses both `grep` and
`/bin/sh -c` -- the first version of this probe used those and reported
"unreadable" every time. Anything that prints the file and matches in Luau is the
shape that works. If the value ever reads 0 again, the loop is running on
operator-sent turns only; say so rather than reporting the loop as running.

A turn that ends without a recorded number is a turn that did not happen; if you
are stuck, say what blocked you and what you will measure next, then measure it.
]],
    },
}
