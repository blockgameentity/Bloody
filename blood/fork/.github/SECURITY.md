# Security Policy

> [!WARNING]
> **Blood is early pre-alpha. Its cryptography and TLS are unaudited. Do not use them in production.**

## Report a vulnerability

Report it privately through [GitHub Security Advisories](https://github.com/anomalyco/blood/security/advisories/new). Please don't open a public issue. Include:

- The component and its version (`blood --version` or `<tool> --version`) or commit.
- Your operating system and architecture.
- The smallest example that shows the problem, and what an attacker could do with it.

We'll acknowledge your report, work on a fix with you and agree when to make it public. Only the latest release and `dev` get fixes.

## What's in scope

Anything in this repository, including:

- **Compiler:** compiled code that breaks memory safety, missed ownership or `needs` errors, ways around `caps` or `ffi` checks, and crashes on untrusted source code.
- **Standard library and packages:** memory-safety bugs, and mistakes in cryptography, TLS, certificate validation, native bindings or the parsing of untrusted input.
- **Command-line tools:** the tools in `apps/`, their downloads and installers, and their Homebrew and AUR packages.
- **Build and release tooling:** anything that lets untrusted code reach release credentials or change a published file.

## What Blood does and doesn't protect

- **Memory safety:** unsafe memory operations need `std.Unsafe`. Only `std`, the compiler and local packages that declare `ffi` can use it. Packages you download can't, even with `allow_ffi`, so their Blood code can't create or dereference arbitrary raw pointers. Safety also depends on the compiler, the runtime, `std`, LLVM and any native code you link.
- **Known gaps:** the ownership checker is early pre-alpha and still accepts some unsafe programs. If safe code crashes or corrupts memory, please report it privately.
- **Native code is trusted:** the compiler refuses a package you download if it needs a host service, such as files or the network, or native code that you haven't granted. In your own workspace, `caps` limits a package only if that package's own `package.blood` sets it, and it doesn't limit services that a caller passes in. `allow_ffi: true` lets a package run native code with all of your program's privileges. It is not a sandbox. Running native code or registering callbacks without permission is a vulnerability.
- **Build cache:** don't use a `.blood/` folder that came with a repository you don't trust; delete it and let Blood rebuild it. Projects made with `blood new` keep `.blood/` out of Git.
- **Contracts:** `requires` and `ensures` are checked while the program runs. They are not proofs.
- **Hash maps:** use `std.SecureMap` for untrusted keys. `std.Map` has a predictable hash.
- **Windows** support is experimental throughout `0.x`.
- **Command log:** `~/.blood/calls.jsonl` is off unless you set `BLOOD_CALLS`, and Blood never sends it anywhere. When on, it records Blood's arguments, paths, timings, test failures, hostname and agent session ID.

## Cryptography and TLS

These are early pre-alpha, and nobody independent has audited them: `std.crypto`, BLAKE3 in `std.hash`, `pkg/bls`, `pkg/jwt`, `pkg/kzg`, `pkg/merkle`, `pkg/secp256k1`, `pkg/tls`, `pkg/tls/io` and `pkg/http/tls`. Their APIs will change.

For a production server, handle TLS in front of Blood with Caddy, nginx, HAProxy or Cloudflare, or link an audited native library. `blood update` downloads with `curl` or `gh`, not `pkg/tls`.

CI runs constant-time checks and known test vectors. That is not an audit, and there are gaps:

- `arm64` has no dynamic constant-time test, and hardware-accelerated code may not get one either.
- `--dev` builds have no constant-time tests. Never use real secrets in one.
- Argon2 is outside these checks.

See the full list of [checks and gaps](../pkg/tls/README.md#ci-verification-coverage), the [`std.crypto` limits](../std/crypto/README.md) and the [guide for auditors](../pkg/tls/tls-audit-onboarding.md).
