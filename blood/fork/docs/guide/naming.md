# Naming (The Blood Lexicon)

Reuse the standard library's words so each name tells callers what a call does.

With `["Ada", "Bo", "Cam", "Dee"]` and `i = 1`, `remove` keeps order:

```blood
let gone = names.remove(i)?
```

That leaves Ada, Cam, Dee. With the same four names:

```blood
let gone = names.swap_remove(i)?
```

Now you have Ada, Dee, Cam. Both calls return Bo. `remove` shifts every later
name up one place, and `swap_remove` fills the gap with the last name. The longer name signals giving up order.

## What goes in a name

Callers write `csv.parse_row`, so name it `parse_row`, not `parse_csv_row`. The verb says
whether a call reads, copies, changes or takes the value before the dot. Don't add
`_exn`, `io_` or `_async` for errors and effects, because `fails` and
`needs` already show them.

Use snake_case for files, functions, and fields, UpperCamel for types and
variants, kebab-case for app folders and app package names, and `*_tests.blood`
for tests.

## Ownership and conversion

`as_*` reads the same data another way: a view, or an `Option` from a tagged value
(`json.as_i64()`). Target: `as_*` borrows only with no `to_*` twin (chain `.to_owned()` to copy);
copying `as_str` and `as_str_view` are retiring. `to_*` borrows and returns an owned value,
`into_*` consumes the receiver, and `from_*` constructs or validates. For a
`Vec<u8>`, `buf.to_str()?` copies the bytes and `buf.into_str()?` takes the buffer
and reuses its storage.

`to_*`, `into_*`, and `from_*` may declare `fails`; never add `try_from_*` for
validation. A failed consuming conversion must dispose of ownership or return a
`Result` holding the input.

## Mutation, removal, and lifecycle

`xs.sort()` edits `xs` in place. Clone only when you need to sort while
preserving the original: `let ranked = xs.clone()`, then `ranked.sort()`.
One exception today: `s.trim()` returns an owned copy.

`with_*` borrows a `Copy` receiver and consumes an owning one. `Vec.with_capacity` is a constructor. Getters are bare nouns like
`timeout()`.

`take()` empties a slot, `pop()` shortens, and `remove(k)` removes an element.
Builders end with `finish`.

Most `close` calls consume the handle, like `grpc.Channel.close(move ch)`;
`std.sync.Channel.close(ch)` instead borrows so live sinks get `Closed` while the
owner drains buffered items.

## Lookup, failure, and predicates

`m.get(k)` fails `NotFound` and clones on a hit; `m.get_view(k)` and
`m.get_cloned(k)` give `Option`; the first borrows, the second clones.
`m.get(k) ?? fallback` gives a default on a miss. Reserve `try_*` for immediate non-blocking/non-growing calls (`try_with`, `try_send`, `Vec.try_push`). `contains(x)`, `has_body()`,
`is_open()`, and `is_empty()` ask questions; `len()` counts elements; `capacity()` replaces `cap()`.

## Nouns, companions, and services

`Error` is a typed recoverable failure, `Options` holds defaulted per-call
choices, `Config` holds long-lived settings, and `Context` carries
request-scoped information, not hidden services. Spell out `Options`, `Config`,
and `Context` in new names, not `Opts`, `Cfg`, or `Ctx`. Ambient capabilities belong in
`needs`; write `service Fs`, not `service FsService`.

Use `Owner.Companion` for one type's helpers (`Record.Kind`, `Client.Request`).
Package errors stay bare (`sql.Error`, never `*Err`); shared-field errors use `kind: Error.Kind`.

Name a layer after its service: `std.sys.Net.Live` for production,
`std.sys.Dns.Memory` for in-memory use. Other suffixes describe behavior:
`provide { std.sys.Clock.Fixed }`.

## Modifiers and order

Put representation before encoding. `std.bytes.load_u32_le` is `load` (verb),
`u32` (representation), and `_le` (little-endian encoding). `into_*` consumes
the receiver and reuses storage; `_into` writes into a destination you pass.

To check non-test paths outside `std/` and `pkg/`, set `{"lexicon": true}` in `blood-lint.json` (see `blood lint --help`).

See: `blood guide style`, `blood guide language`, `blood guide ownership`,
`blood map --sig std.Map.get_view`
