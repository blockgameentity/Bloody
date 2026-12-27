# git

A modular, read-only local Git library in pure Blood (`caps: [.Env, .Fs]` for `walk` monotonicity; library functions need at most `std.sys.Fs`, no own FFI (`diff` and `walk` declare `ffi` and carry `allow_ffi: true`), zero `unsafe`, zero
shell-outs). Every filesystem operation declares granular `needs { std.sys.Fs }`, pure decoders
require no capabilities, and malformed or oversized inputs fail closed with typed errors.

## Modules

| Namespace | Files | Scope |
|---|---|---|
| `git` | `oid.blood`, `repo.blood` | `Oid` (SHA-1 & SHA-256), `ObjectFormat`, `ObjectKind`, `Error`, `Repo`, `discover`, `open`, `open_bare`, `Repo.object_format` |
| `git.index` | `index/{format,parse,repo}.blood` | Bounded SIMD `.git/index` v2–v4 reader (SHA-1 & SHA-256, v4 prefix compression, optional OID/`mtime_ns`/`TREE` cache-tree capture, zero extra cost when path-only) |
| `git.pack` | `pack.blood` | `.idx` v2 + `.pack` v2/v3 reader (`OBJ_OFS_DELTA`, `OBJ_REF_DELTA`), `apply_delta`, bounded depth/cycle checks, sliding read window for large packs, base cache |
| `git.object` | `object.blood` | Loose + packed `Store`, header probing, blob/tree/commit/tag parsers, abbreviated OID prefix resolution |
| `git.refs` | `refs.blood` | Loose refs, `packed-refs`, symbolic refs (cycle-bounded), worktree-aware per-worktree vs common refs |
| `git.rev` | `rev.blood` | `rev_parse` (`@`, 6-rule ref lookup, OID prefix, `~N`, `^N`, `^{type}`, `rev:path`), `Walk` (`CommitDate`, `Topo`, `--first-parent`, `A..B`, `A...B`), `merge_base` |
| `git.diff` | `diff.blood`, `diff/lfs.blood` | Tree-to-tree (skipping unchanged subtrees), tree-to-index, index-to-worktree (racy-git safe, pure-Blood `filter=lfs` v1 pointer matching), blob diff & unified patch rendering via `pkg/diff` |
| `git.status` | `status.blood` | Staged, unstaged, unmerged conflicts, untracked (`-uall` / `-unormal`), and `.gitignore` / `.git/info/exclude` via `pkg/walk`'s pure `walk.Ignore` |

## Usage

### Tracked files (index-only, zero worktree `stat` / `readdir`)

```blood
let files: Vec<str> = git.index.tracked_under(cwd, git.index.Options.default())?

// Byte-preserving listing (e.g. `bfd --tracked`)
let (repo, ix): (git.Repo, git.index.Index) = git.index.open_with(cwd, git.index.Options.all())?
let slab: [u8] = ix.path_slab()
for l in ix.list(repo.prefix, git.index.Options.all()) {
    let path: [u8] = l.path_in(slab)
}
```

### Objects, refs, revision traversal, diffs, and status

```blood
let repo: git.Repo = git.open(".")?
let store: git.object.Store = git.object.Store.open(repo)?

let head: git.Oid = git.rev.rev_parse(repo, mut store, "HEAD")?
let walk: git.rev.Walk = git.rev.Walk.new(git.rev.WalkOptions { max_count: 10u64 })
walk.push(head)
let commits: Vec<git.rev.Entry> = walk.walk(mut store)?

let entries: Vec<git.status.Entry> = git.status.status(repo, git.status.Options.default())?
```

## Limits & non-goals

- Read-only local Git only; no network/transport protocol (a future `pkg/git/transport/package.blood`
  can layer transport independently when needed).
- Index extensions: optional uppercase extensions are skipped (with `TREE` cache-tree decoded on demand when `include_oids: true`); mandatory split-index (`link`) and
  sparse-directory (`sdir`) extensions are refused fail-closed with `git.index.Error.UnsupportedExtension`.
- Pack indexes: `.idx` v2 (32-bit and 64-bit offsets); legacy `.idx` v1 and multi-pack-index
  (`multi-pack-index`) are not yet implemented.
- Ref storage: loose refs and `packed-refs`; `reftable` is not yet implemented.
- Clean filters: repository-aware worktree checks verify `filter=lfs` paths against canonical
  extension-free Git LFS v1 pointer blobs in pure Blood (reading `<common_dir>/info/attributes` and
  worktree `.gitattributes`, matching raw-byte patterns via `walk.glob_at_plain_bytes`, and
  streaming SHA-256 without loading whole files). Smudged LFS streaming is not capped at the 64 MiB
  raw-blob buffer limit (it streams up to SHA-256's `2^61 - 1`-byte limit, failing
  `git.Error.ObjectTooLarge` above it). `FileDiff.new_oid` is `.None` for modified LFS entries whose
  content differs from the pointer (mode-only changes keep `new_oid: old_oid`). Attribute files
  larger than 4 MiB are skipped, and an active ancestor chain whose parsed `filter` rules exceed
  the approximate 16 MiB per-call retention budget fails closed with `git.Error.ObjectTooLarge`.
  Permission-denied errors encountered when reading `.gitattributes` or `info/attributes` during
  lookup for a stat-dirty regular file fail `status`, `diff_index_to_worktree`, and
  `check_worktree_entry` with `std.sys.IoKind.Denied` (other non-ignored I/O errors propagate
  unchanged, while `NotFound`, `NotDir`, `IsDir`, `Invalid`, and `ELOOP` are skipped;
  higher-precedence matches can avoid opening lower-precedence files), even in non-LFS
  repositories. `[filter "lfs"]` config is not checked, arbitrary external `filter.<name>.clean`
  commands are never executed (no `std.sys.Process`), and `[attr]` macros, `core.ignorecase`,
  non-UTF-8 index paths and directory segments (skipped during LFS checks to avoid `U+FFFD`
  aliasing while worktree paths are `str`), global/system config or attribute files, and
  index-only `.gitattributes` are not evaluated.
