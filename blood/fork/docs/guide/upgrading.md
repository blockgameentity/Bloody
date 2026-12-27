# Upgrading Blood

Pre-alpha; no backward compatibility before 1.0. Order: compiler, notes, lockfile, rewrites, checks (see 4 for `--to` vs `RULES.blood`).

## 1. Compiler and pin

```sh
blood update --check # 0 current/no rollout, 1 available, 2 error
blood update # stable; installs + sets default (POSIX)
blood toolchain use X.Y.Z # pin manifest (pass --from in step 4 if run first)
```

- `blood update` flags: `--check`, `--offline` (plus non-store globals like `--json`; `--offline`/`BLOOD_OFFLINE=1` exits 2). `--check` also exits 0 when newer, paused, or outside a rollout cohort. POSIX updates only `~/.blood/toolchains/`, prints `UPGRADE.md` path if present, never edits `toolchain:`. Windows prints `install.ps1` steps.
- `blood toolchain`: `install|default|use <X.Y.Z>` (no `v`), `list`. Windows lacks `install`, auto-download, `default`. Env vars: `blood guide packages`.

## 2. Notes, API diff, and skill

Archives ship migrations and skill (also release assets `UPGRADE.md`, `api-diff.txt`):

| Platform | Default root | Migrations | Skill |
|---|---|---|---|
| Linux/macOS | `~/.blood/toolchains/v<X.Y.Z>/` | `share/migrations/{UPGRADE.md,api-diff.txt,to-*.blood}` | `share/skill/` |
| Windows | `%LOCALAPPDATA%\Programs\Blood\` | `share/blood/migrations/{UPGRADE.md,api-diff.txt,to-*.blood}` | `share/blood/skill/` |

Read `UPGRADE.md` and `api-diff.txt` first. Skill dir: `SKILL.md`, `references/`, `examples/`, `std.sig`, `pkg.sig`, `.version`; refresh local copies.

## 3. Packages

```sh
blood pkg update [NAME] # rewrites package.lock only
blood pkg fetch # fetch/verify package.lock
```

- `source: .Blood` locks to `refs/tags/v<X.Y.Z>` (no `@ref`/`--tag`/`--branch`/`--rev`). Run `blood pkg update` (`--dry-run`, `--offline`; no `--frozen`); if still on an older pin, prefix `BLOOD_TOOLCHAIN=X.Y.Z` (or `local`).
- `blood pkg fetch` (`--offline`) keeps `package.lock`; `--frozen` checks cache read-only, offline.

## 4. `blood rewrite`

```sh
blood rewrite --list # built-in passes (standalone; --json ok)
blood rewrite --to X.Y.Z [--from A.B.C] [--apply] # bundled (from, to]; stops at bridge
blood rewrite --pass NAME [--apply] [--in DIR]... # preview by default
blood rewrite RULES.blood [--from A.B.C] [--apply] # Migration file
```

- `--to`/`--pass`/`RULES.blood`: Linux/macOS live fs only (Windows exits 2); repeatable relative `--in DIR`; `--json` ok. `--list` rejects other flags.
- Syntax-only `--pass`/`RULES.blood` commit per file (earlier edits stay on error); planned runs (incl. `leading-dot`) and `--to` commit as one batch (`--to` bumps `toolchain:` unless `--in`; unpinned/pre-bumped needs `--from`).
- `--apply` needs a clean Git tree (untracked counts; pass `--allow-dirty`; one untracked `RULES.blood` allowed).

Idempotent passes:

| Pass | Rewrites |
|---|---|
| `namespace-semicolon` | Strips trailing `;` on `namespace` lines |
| `explicit-visibility` | Adds `pub` to bare top-level items (not `test`/`impl`) and non-`priv` struct fields |
| `bare-match-variant` | Drops empty `{}`/`{ .. }` on leading-dot variants in `match`, `is`, `let ... else` |
| `leading-dot` | Shortens `E.V` to `.V` where type-check stays clean (batch) |
| `callable-type` | Pipe closure types to `A -> R`; drops extra single-param parens |
| `attribute-syntax` | `=`-keyed attr args (`@target(os = "linux")`) to `:`; drops empty `@attr()` parens |

**`flip-visibility` is disabled:** reserved non-idempotent private-by-default cutover; omitted from `--list`, refused (exit 2).

`Migration` (`schema_version` default `1`; optional `to`, `bridge`, `.Pass.from_before`, `origin`: `.Std`/`.Blood`/`.Workspace`/`.Git`):

```text
Migration { rules: [
  .Rename { from: "cache.Old", to: "cache.New", origin: .Blood }
  .Replace { pattern: r#"cache.old($x)"#, to: r#"cache.new($x)"# }
  .Note { symbol: "cache.gone", message: "use cache.New", origin: .Blood }
  .Pass { name: "namespace-semicolon" }
] }
```

- Order: `.Rename`/`.Note`, `.Replace` (typed, exact live `pub` paths; before bumping), `leading-dot`, syntax `.Pass`. `--to` overlays removed externals for `.Rename`/`.Note` only, isolates `.Replace`, holds pin if deferred or unbound (`std`, present pkg, bare).
- `.Rename` re-stages (blocked: exit 1); skips `x.method()` (blocks unpaired local moves; notes external/merge; paired ok).

## 5. `blood lint --fix` and verify

```sh
blood lint --fix --dry-run # preview (--dry-run requires --fix)
blood lint --fix # writes after in-memory re-check
```

- Writes immediately (no clean-tree check); aborts if overlay check fails. `--frozen` rejects `--fix` without `--dry-run`.
- Autofixable (4): `redundant_self_copy`, `needless_clone` (read-borrow advice gated out), `dead_provide_arena`, `needless_get_cloned`. `unmarked_copy` excluded (`@derive(Copy)` changes ownership).
- Finish: `blood test`, `blood check`, `blood lint` (`blood build` for binaries).
