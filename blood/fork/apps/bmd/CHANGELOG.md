# Changelog

## Unreleased

- Generate help, shell completions and usage errors from the command specification.
  Invalid widths now name the rejected value, escaping non-UTF-8 bytes.
- Read `argv` as raw OS bytes through `std.cli`: a non-UTF-8 path survives byte-for-byte,
  a non-UTF-8 `--width` is a width error, and `-- -` stays a literal file named `-`.
- `--commonmark` and `--gfm` select a dialect and default to HTML. Combine either with
  `--ansi` for terminal output. In these dialects `--unsafe-html` trusts raw HTML and all
  URL schemes; GFM still filters disallowed tags.
- Resolve references across block and input boundaries. Recognize indented code, HTML blocks,
  nested and loose lists, Unicode emphasis boundaries, GFM autolinks and task lists.
- Render nested lists, quotes, brackets and emphasis with explicit stacks. The terminal caps
  displayed indentation without truncating the parsed document.
- Replay large regular files for forward references through `std.sys.Fs`. When pending stdin
  data reaches 64 KiB, spool the unread suffix in a private temporary file and replay from the
  same open descriptor (failing with an error if temporary storage cannot be created).

## 0.1.0 — 2026-12-10

First public release.

- Render Markdown as ANSI (default) or semantic HTML5 (`--html`).
- `--width N` wraps terminal output; `--unsafe-html` passes raw HTML through.
- Read a file, `-` or standard input. Preserve non-UTF-8 path bytes; `-- -` names a literal `-`.
- Exit quietly on a broken output pipe.
