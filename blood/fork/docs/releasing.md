# Releasing

Two GitHub Actions workflows publish releases: one for the command-line tools in `apps/`, one for
the compiler. Both run on `dev` or `production`, and neither changes a file it has already published.

## Release a tool

[`.github/release/tools.json`](../.github/release/tools.json) lists the tools and their targets.
Each tool is its own app at `https://anoma.ly/release/<tool>` with its own version.

1. Bump the `VERSION_TRIPLE` (or `VERSION`) const in the tool's app and merge it to `dev`. The version
   lives nowhere else, and the built binary must print it for `--version`. `bawk` is `apps/bawk2`;
   every other tool is `apps/<tool>`.
2. Run **Actions → Release a tool** on `dev` with the tool and the `dev` channel.
3. Check `https://anoma.ly/release/<tool>/cli/dev.json`.
4. Run it again on `production` with the `stable` channel.

A `stable` run also updates the `<tool>-bin` AUR package and the formula in
[anomalyco/homebrew-tap](https://github.com/anomalyco/homebrew-tap), then tags the commit
`<tool>-v<version>`. Pull requests that touch a tool build and check its archives without
publishing. To fix a bad release, publish a new version or roll back with the release service's
`promote`.

| Target | Runs on |
|---|---|
| `linux-x64` | x86-64-v3 (AVX2), glibc 2.34 or newer |
| `linux-x64-baseline` | any x86-64, glibc 2.34 or newer |
| `linux-arm64` | aarch64, glibc 2.34 or newer |
| `macos-arm64` | Apple silicon |
| `windows-x64` | x86-64-v3 (AVX2), Windows 10 or newer |

Users download from `https://anoma.ly/release/<tool>/cli/stable/<target>`, or install `<tool>-bin`
from the AUR or `anomalyco/tap/<tool>` with Homebrew.

### Add a tool

1. Give its app a `VERSION_TRIPLE` const and print `<tool> <version>` for `--version`. For Windows,
   add a row to `tools/win-release-targets.tsv` and a smoke test to `tools/win-release-smoke.sh`.
2. Add it to `.github/release/tools.json`: summary, homepage, targets, `depends` for tools it needs,
   and `aur_provides: false` if another AUR package owns the name.
3. Add it to `release-tool.yml`: the `tool` choice and the `pull_request` paths.
4. Ask a maintainer to register it on the release service.
5. Release `dev`, then `stable`. The first stable run creates the AUR package and the formula.

## Release the compiler

The version is in [`compiler/ir/version.blood`](../compiler/ir/version.blood) and the tag is
`v<version>`.

1. Bump `compiler/ir/version.blood` (`.github/workflows/windows.yml` reads it automatically).
2. Run `sh tools/release-diff.sh`. It lists API changes, commits and breaking changes. Write
   `releases/pending/v<version>.md` from them, 4 KB at most, and check it with
   `blood-dev release-diff --check releases/pending/v<version>.md`.
3. Merge both, then start the release:

   ```sh
   gh workflow run compiler-release.yml --ref dev -f publish=true -f tag=v<version>
   ```

4. Review and merge the `ci/seed-v<version>` pull request it opens. That moves the pinned compiler in
   `.github/release/seed.json` and the version in `skills/blood/SKILL.md`, and files the release notes under
   `releases/`.

Each version can be released once, from `dev` or from `production` (`--ref production`), and GitHub
marks it as the latest release either way. In the public `anomalyco/blood` repository, a run also
updates the release service: the `dev` channel from `dev`, and `stable` from `production` or a `v*`
tag. Before publishing, the workflow checks that the commit's `.github/workflows/` matches the default
branch, so keep `production` in step with it.

To try `blood pkg add` before the tag is public, export `BLOOD_PKG_OFFICIAL_REPO` as the `https://` or
`file://` URL of a repository that has it. Once the tag is public, unset it and run `blood pkg fetch`.

| Input | Use |
|---|---|
| `publish` | Off by default: build and check the archives, publish nothing |
| `release_sha` | Release an earlier commit on the same branch |
| `include_linux_arm64` | On by default |
| `include_windows` | On by default: build and include the experimental Windows x86-64 archive ([below](#windows)) |
| `open_seed_pr` | On by default: open the pull request in step 4 |
| `initial_release` | For a check run with no earlier release to compare against |
| `mirror_tag` | Public repository only, with `publish` off: copy a published tag to the release service without rebuilding it |

A release holds the Linux x86-64, Linux arm64, macOS arm64 and Windows x86-64 archives,
`SHA256SUMS.txt`, `UPGRADE.md` (your notes), `api-diff.txt` and `api-sigs.tar.gz`.

### When a release fails

- **Before the tag exists:** the log names a leftover draft. Delete the draft and run it again.
- **After the tag exists:** nothing can be replaced. Fix the problem in a new version.
- **CI doesn't start on the seed pull request:** close and reopen it. If Actions may not open pull
  requests, the log has the `gh pr create` command to run.

### Windows

Windows x86-64 is experimental in `0.x` and is built automatically during `compiler-release.yml`
by calling `.github/workflows/windows.yml` cold-bootstrap on the release commit (builds the compiler
until two stages match, verifies the archive, and tests the installer). Both GitHub Releases and
`anoma.ly/release` (`windows-x64`) include it by default; pass `-f include_windows=false` to omit
it.

### Before you change an archive

- The Linux and macOS archives hold `blood`, `blood-dev`, a sealed `std-store/`, `share/`, the README and
  the licenses. The Windows ZIP has `blood.exe` and `bdev.exe` in `bin/`, `std-store/` and the shared files in
  `share/blood/`, and the README, licenses, `uninstall.ps1` and `.blood-proof-mtimes` at its root.
- `std-store/` is sealed against one exact binary, so strip and sign `blood` first.
- The compiler trusts the bundled proof of `std` by its file times; if those are lost, a user's first check
  verifies `std` again. Tar archives keep them with the pax format, and the Windows ZIP lists them in
  `.blood-proof-mtimes`. `tools/check-packaged-std.sh` tests this in an empty home directory.
- Keep an installed `std-store/` read-only. To delete one, run `chmod -R u+rwX` on it first.
- The compiler pinned in `.github/release/seed.json` builds the new one from only the packages in
  `tools/bootstrap-members.txt`, so other packages can't break that step. The archive and its checks also
  use `apps/bdev`, `pkg/tar`, `pkg/toml` and `pkg/tls`, so those four can still stop a release.
- `tools/check-release-tarball.sh --strict` must pass on every archive.
- `tools/build-linux-compiler-release.sh` documents the Linux build. It links against glibc 2.28,
  so `blood` needs no symbol newer than 2.27.

On Linux, glibc 2.28 or earlier lacks `posix_spawn_file_actions_addchdir_np`: `std.sys.Command`
starts a child in another directory via `fork`, `chdir`, and `execve`; direct `std.sys.actions_dir`
callers (`bbench`, `bconform`, `scheduler-eval`) get `ENOSYS`. The archive doesn't run on musl
systems such as Alpine. Programs you build link against your own machine's C library.

## Security

- Build jobs run repository code with read-only access and no publishing credentials.
- Publishing jobs run in the `release` environment, which only `dev`, `production` and `v*` tags can
  use. They check out only `.github/release/` and never run what a build job produced. They check
  every digest before and after upload.
- Tools publish with the job's short-lived OIDC token. The AUR and Homebrew keys come from AWS Secrets
  Manager through the role in `RELEASE_OIDC_ROLE_ARN`.

## Use a release in another repository

Pin a compiler with `toolchain: "X.Y.Z"` in the root `workspace.blood` or `package.blood`, and manage
installed versions with `blood toolchain install|list|default|use`. `install` works on macOS arm64 and
Linux x86-64, and on Linux arm64 if the release has that archive. On Windows, install that version into
its own folder instead:

```powershell
pwsh -File tools/install/install.ps1 -Version X.Y.Z `
    -InstallRoot "$env:LOCALAPPDATA\Blood\toolchains\vX.Y.Z" -NoPathUpdate
```

In GitHub Actions:

```yaml
- uses: anomalyco/blood/.github/actions/setup-blood@v<version>
```

It reads the `toolchain` pin and caches the compiler and fetched packages. Passing `token:` signs
`gh` in on the runner, so use that only on throwaway runners.

Tool releases from before Anomaly Releases stay at `https://blood-lang.org/releases/<tool>/` so old
installers keep working.
