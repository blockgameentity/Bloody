# bproto

Protobuf v3 schema binding generator for Blood: emits deterministic message codecs (`.pb.blood`),
optional typed gRPC service sidecars (`.grpc.blood`), and a sorted `bproto.manifest`; `check`
verifies a generated tree byte for byte against the schemas and manifest.

## CLI

    bproto generate --out DIR [--proto-path DIR] [--grpc] [--prune] <files...>
    bproto check    --out DIR [--proto-path DIR] [--grpc] <files...>
    bproto generate --out DIR [--grpc] [--prune] --descriptor-set FILE
    bproto check    --out DIR [--grpc] --descriptor-set FILE
    bproto export   --out DIR [--proto-path DIR] [--edition proto3|2024] [--descriptor-out FILE] [--check] (<files...> | --descriptor-set FILE)
    bproto lock     (--init|--update) [--lock FILE] [--proto-path DIR] [--grpc] [--edition proto3|2024] (<files...> | --descriptor-set FILE)
    bproto check    --against FILE [--rules WIRE_JSON|WIRE|PACKAGE|FILE] [--proto-path DIR] [--grpc] [--edition proto3|2024] (<files...> | --descriptor-set FILE)
    bproto --help
    bproto --version

- `--out DIR` is required for `generate` and for `check` without `--against`. `--proto-path DIR` defaults to `.`.
- `<files...>` are schema paths relative to `--proto-path` (a leading `./` or the full
  `--proto-path/...` prefix is accepted; on Windows, `\` separators and `.\` are also accepted in
  CLI path arguments and `<files...>` normalize to canonical `/`). Imports load transitively from
  `--proto-path`.
- `--grpc` adds `<stem>.grpc.blood` for schema files that declare services; generated sidecars
  need the `grpc` package dependency. Message-only files get no sidecar.
- `--descriptor-set FILE` reads a binary `FileDescriptorSet` instead of `.proto` operands and
  cannot be combined with `<files...>`.
- `--prune` on `generate` allows replacing a manifest-owned schema set: stale generated
  outputs must have a generated header matching the source SHA-256 in the old `bproto.manifest`.
  For source inputs, each stale file must match a rebuild of the old schema. Every source and
  import in that rebuild must be present, unchanged, and tracked. When both runs use descriptor
  sets, pruning checks each output's SHA-256 from the old manifest and the output path derived
  from the schema name. The old descriptor set can be replaced.
  For an older descriptor manifest without output hashes, regenerate with the original set
  once before pruning. Hand edits or unverifiable files stop the whole prune before writes.
- `export` emits canonical, sorted `.proto` text for the requested operands (or all files in a
  `--descriptor-set`) under `--out`; `--edition` selects `proto3` or `2024` syntax.
  `--descriptor-out FILE` also writes a deterministic binary `FileDescriptorSet`, and
  `--check` compares expected bytes against disk without writing.

## Output and exit codes

`generate` writes all expected outputs plus `bproto.manifest` under `--out`, creating missing
parent directories. One command owns an output tree: list every schema file for that tree in the
same invocation, or pass `--prune` to safely replace the manifest's schema set and remove its
verified stale outputs. `check` reports missing outputs, outdated bytes, a missing or outdated
manifest, and stale `.pb.blood` / `.grpc.blood` files. `export --check` reports missing or
outdated exported `.proto` files and `--descriptor-out` without writing.

- exit `0`: generated, or `check` clean
- exit `1`: `check` found missing, outdated, or stale generated files
- exit `2`: usage, I/O, schema diagnostics, or refused unsafe output

## Safety

Paths and generated names are validated before writes. Traversal, absolute/`.`/`..`/empty
components, control bytes, and backslashes in import, descriptor, and manifest paths (and in CLI
schema operands on POSIX) are refused; the CLI rejects NUL/control bytes in path arguments and
non-UTF-8 arguments. On Windows, host path arguments also refuse UNC, device-namespace,
NT-namespace (`\??\`, `/??/`), drive-relative (`C:foo`), incomplete or multi-separator rooted,
alternate-data-stream (`:`), and non-verbatim trailing-dot/space component paths, and relative
schema/output paths also refuse `<>:"|?*`,
trailing dots or spaces, and reserved DOS device names (`CON`, `PRN`, `AUX`, `NUL`, `COM0`-`COM9`,
`LPT0`-`LPT9`). Inputs,
descriptor files, `--out`, output parents/targets, and `--out/bproto.manifest` must not be
symbolic links, and symlinks anywhere under the output tree are refused. `--out` must be an
existing directory or absent, never a file. `generate` refuses a malformed manifest, a manifest
whose source/output row set differs from the generated set without `--prune`, stale generated
files, output/input collisions (including descriptor inputs and prefix collisions between output
paths), and untracked files whose bytes differ. `--prune` deletes verified manifest-owned orphans
only after the new outputs and manifest are written. Untracked files and case-only aliases of
the same existing file on a case-insensitive filesystem are never pruned.
Identical untracked files are accepted only before a manifest exists. `export` refuses unsafe
descriptor paths and equal, nested, or aliased collisions between `--descriptor-out`, the output
directory, inputs, outputs, and the manifest.
Writes are atomic per file; preflight checks run before writes, but a failed multi-file
invocation can leave earlier outputs without an updated manifest, and checks are not atomic
against concurrent filesystem mutation.

## Layout

`testdata/` holds schemas. `tests/generated/` keeps the generated gRPC, message codec,
and map fixtures out of production builds.
`bproto_tests.blood` checks the tree and its manifest. Build the executable with
`blood build bproto.main -o <output>`.