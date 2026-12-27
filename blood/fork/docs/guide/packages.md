# Packages and First-Party Libraries

One `package.blood` per package; `workspace.blood` groups members. `blood show` and `blood map` cover `std`, workspace members and added packages.

## Manifest (`package.blood`)

```blood
Package {
    name: "app"
    entry: "app.main" // `blood run` starts this
    deps: [
        Dep { name: "regex", source: .Blood }
        Dep { name: "http", source: .Blood, caps: [.Clock, .Fs, .Net, .Process, .Random, .Scheduler] }
    ]
    test_deps: [Dep { name: "verify", source: .Blood }]
    grants: [
        Grant { via: ["http", "schedule"], caps: [.Clock] }
        Grant { via: ["http", "tls"], caps: [.Fs] }
        Grant { via: ["http", "tls.io"], caps: [.Fs, .Net] }
    ]
}
```

Only `name` is required: up to 128 ASCII letters, digits, `_`, `-` and `.`, such as `app` or `ui.app`. Each part between dots starts with a letter or `_`.

- **Programs:** every public `fn main()` in your package is a program: `blood run app.tools.main`. `entry` is the default. If it's set, other `main`s can't `provide { std.Unsafe }`. In a workspace, a member that others depend on may get no host access in its `main`s until you set its `entry`.
- **Sources:** `.Blood` fetches at your compiler's `vX.Y.Z` tag. `.Path { path: "../shared" }` names a workspace folder relative to this package; without `source`, find the member by name. `.Git { url, tag | branch | rev, path? }` names a repository (`path` picks a subfolder). `package.lock` pins contents.
- **Capabilities:** `caps` limits host access to `.Fs .Net .Process .Env .Stdio .Tty .Clock .Random .Db .Scheduler`, or `[]` for none (omitted allows all). `std.perf.now_ns()` needs no `.Clock`, and `dbg` needs no `.Stdio`. `caps` bounds what the package may `provide`, what its `main`s may need, and what you grant to deps. Tests also get `test_caps`. For a workspace dep, your `caps` and its `Dep.caps` must both cover what it declares and passes on (`test_caps` count in `test_deps`).
- **Set `caps` in every workspace package you want to limit.** One without it may use all, even if your `caps` and its `Dep.caps` are `[]`. `caps` doesn't limit caller-passed access: a function with `needs { std.sys.Env }` can read the environment even with `caps: []`.
- **Downloaded packages are checked too.** `blood check` refuses functions needing ungranted access. A direct dep gets at most `Dep { caps }`, narrowed by its own `caps`. A transitive dep needing access needs a `Grant` whose `via` starts at your direct dep. `blood pkg add http` prints these lines (`--caps` covers only the `Dep`); then run `blood pkg lock`. A direct dep can't also have a `Grant`.
- **`grants`** go in `workspace.blood`, or standalone `package.blood`. Keep one `Grant` per target (last name in `via`), merge `caps`, `allow_ffi` and `allow_callbacks`, and root `via` in `deps` outside tests; `via` only covers missing `caps` on its final parent and `allow_ffi` along that chain. Fetched `grants` are ignored and their `test_deps` aren't fetched.
- **C code** needs `ffi`, `allow_ffi` or `allow_callbacks`: see `blood guide ffi`.
- **Windows:** PE `VERSIONINFO` uses `name` and SemVer `version` (parts `<= 65535`). Optional `windows: Windows { icon, product, description, company, copyright }` needs no `ffi` or `rc.exe`: strings (non-empty, `<= 512` UTF-16 units) map to `ProductName`, `FileDescription`, `CompanyName`, `LegalCopyright`; `icon` is a package-relative `.ico` (`<= 64` images, 4 MiB, group 1).
- **Other fields:** `trust`, `version`, `src`, `batches`, `unloaded`, and `toolchain` (standalone). A name can't be in both `deps` and `test_deps`.

## Workspace and tests

```blood
Workspace { members: ["app", "pkg/*"] }
```

`members` is required (`pkg/*` is one level, `pkg/**` all). Optional: `grants`, `toolchain` (below), `default` (no effect yet). Commands cover every member unless you name what to check or test. Start with `blood new [PATH]` (`--lib`, `--workspace`), then `blood check && blood test && blood build app.main -o ./demo` (Clang 16+).

Put tests in a sibling `foo_tests.blood` (`*_spec.blood`, `tests.blood` and inline `test` also work). Without `batches`, test files go in their own batch that builds skip. With it, say so yourself: `Batch { name: "tests", marks: [.Test, .Leaf], include: [...], exclude: [...] }`. The first matching batch claims a file. In a workspace, paths start at its root (`pkg/app/*.blood`), else at the package. Here `*` matches in subfolders too, and a folder name covers its contents.

## `blood pkg`

```sh
blood pkg add csv                      # one of Blood's own packages
blood pkg add github:owner/repo@v1.0.0 # a Git tag or 40-hex SHA
blood pkg add ../local-lib             # a workspace member
blood pkg remove NAME [--test] [--dry-run]
blood pkg update [NAME] [--dry-run] [--offline]
blood pkg lock [--offline]
blood pkg fetch [--offline]
blood pkg why NAME
blood pkg info NAME
```

`add` also takes `--name`, `--test`, `--path`, `--hash`, `--caps`, `--allow-ffi`, `--allow-callback IDENT`, `--dry-run` and `--offline`; a Git URL takes one of `--tag`, `--branch` or `--rev`.

`.Blood` uses the release tag, so `csv@ref`, `--tag`, `--branch` and `--rev` are refused. Between releases a source build can keep the last version number while `std` changes. To match that build, use its full lowercase commit SHA for each direct dependency: change `http`'s `source` to `.Git { url: "https://github.com/anomalyco/blood.git", rev: "SHA", path: "pkg/http" }`, keep `caps` and `grants`, then run `blood pkg lock`. Workspace siblings follow that commit.

**Publishing:** there's no central registry. Run `blood new mylib --lib`, push it to Git and tag it (`git tag v0.1.0 && git push --tags`). Others add `github:owner/mylib@v0.1.0`, with `--path` for a folder in a bigger repository. Put its programs, such as examples, in a workspace member of their own. A `main` in the library's package has to be granted the access it needs wherever it's fetched, and one that provides a host layer such as `std.tasks.PoolTasks` is refused there.

## Compiler version

`toolchain: "X.Y.Z"` pins the compiler (no `v`; if too old, the error names the oldest allowed). Put it in `workspace.blood`, or `package.blood` without a workspace. `blood` checks your folder and parents, switches before loading, and asks before downloading a missing one.

```sh
blood toolchain use X.Y.Z      # write the pin
blood toolchain install X.Y.Z  # download a version
blood toolchain default X.Y.Z  # point ~/.blood/bin/blood at an installed version
blood toolchain list           # * marks the version you're running
```

`BLOOD_TOOLCHAIN=X.Y.Z` overrides the pin; `BLOOD_TOOLCHAIN=local` ignores it. `BLOOD_TOOLCHAIN_AUTO=1` skips asking, even with no terminal. Otherwise it fails without a terminal, in CI, or under agents; `=0`, `BLOOD_OFFLINE=1`, `--offline` and `--frozen` always refuse. Downloads and `default` don't work on Windows yet: [install each version yourself](../releasing.md#use-a-release-in-another-repository).

Blood's own packages lock to `refs/tags/vX.Y.Z`, so run `blood pkg update` after changing `X.Y.Z`.

## Environment variables

- `BLOOD_TOOLCHAIN_REPO=owner/repo`: the GitHub repository for compilers and Blood's own packages, normally `anomalyco/blood`. If it's unset, compiler downloads try `BLOOD_RELEASE_REPO`.
- `BLOOD_PKG_OFFICIAL_REPO`: changes the official repository URL, keeping the release tag for `.Blood`. Use `https://` or a clone's full path.
- `BLOOD_PKG_CACHE`: package cache (outside checkout); default `~/.cache/blood/v1/pkgs` (`%LOCALAPPDATA%\blood\cache\v1\pkgs` on Windows).
- `BLOOD_PKG_ALLOW_LOCAL=1`: for testing, lets packages you fetch depend on local `file://` repositories. Your own `deps` never need it.
- `BLOOD_STD_STORE`: the precompiled standard library, normally the `std-store` folder beside `blood`. Outside a workspace with `std/package.blood` (and for single-file `blood run`), `0`, lowercase `off`/`none`, or blank turns it off with no `std` fallback until you unset it or set it to a `std-store` path. A path is ignored when `blood` switches versions (disabled values stay set).

Keep these set for `blood check`, `test` and `build` too, not only for `blood pkg`. For a private GitHub repository, run `gh auth login` for compilers, and set up Git credentials for packages, for example with `gh auth setup-git`.

See also: `blood guide std`, `blood guide language`, `blood guide ui`. This list is [`pkg/README.md`](../../pkg/README.md):

<!-- include: pkg/README.md -->
