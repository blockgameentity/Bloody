# proto

Reusable Protobuf wire codecs and typed field helpers for Blood-generated message codecs. Pure
Blood (`caps: []`), no FFI, no I/O, no schema parser or generator. The schema generator emits
message structs and calls this package; see [`pkg/proto/gen`](gen/) (`proto.gen`, invoked by `apps/bproto`) for schema parsing and
code generation.

```blood
let w = proto.Writer.new()
w.string(1, "run-7")
w.enum_i32(2, Stage.to_i32(.Test))
if msg.duration_ms is .Some(v) { w.present_uint64(3, v) }
w.packed_uint32(4, msg.counts.view_of())
if msg.child is .Some(c) {
    let bytes = Child.encode(c)
    w.message(5, bytes.view_of())
}
w.unknown_fields(msg.unknown)
let wire = w.finish()
```

## Writer

`Writer.new()`, `with_capacity(n)`, `len()`, `view_of()`, `clear()`, `finish() -> Vec<u8>`,
`finish_bytes() -> std.bytes.Bytes`. Field writers take a refined `proto.FieldNumber` in
`1..=536_870_911` and are infallible. Default-eliding proto3 writers omit defaults:
`uint32`, `uint64`, `int32`, `int64`, `sint32`, `sint64`, `bool`, `enum_i32`,
`fixed32`, `sfixed32`, `float`, `fixed64`, `sfixed64`, `double`, `string`, `bytes`.
`float`/`double` omit only `+0.0` raw bits, so `-0.0` and NaN are written.

Use `present_<type>` for optional fields, active oneof arms and map entry keys and values,
including defaults. `message(field, payload)` always emits the tag and length, so an empty
submessage keeps presence. `group(field, payload)` writes start tag, content and matching end
tag. Packed numeric writers (`packed_uint32`, `packed_uint64`, `packed_int32`,
`packed_int64`, `packed_sint32`, `packed_sint64`, `packed_bool`, `packed_enum_i32`,
`packed_fixed32`, `packed_sfixed32`, `packed_float`, `packed_fixed64`,
`packed_sfixed64`, `packed_double`) emit nothing for an empty slice. `raw(bytes)`,
`raw_varint(value)` and `unknown_fields(u)` append raw wire bytes. `UnknownFields` also
provides `iter()`, `get(field)`, `remove(field)` and `merge(other)` for structured inspection
and in-place editing of retained fields in wire order.

## Reader

`Reader.new(data, opts)` checks `max_message_bytes`; `next(data)?` returns
`Option<Field>`, stopping at the end of the reader's slice, and leaves the reader's cursor and field
count unchanged on error.

```blood
let r = proto.Reader.new(data, opts)?
while r.next(data)? is .Some(f) {
    match f.number() {
        1 if f.wire() is .LengthDelimited => msg.run_id = r.string(data, f)?,
        2 if f.wire() is .Varint => msg.stage = Stage.from_i32(r.enum_i32(data, f)?),
        3 if f.wire() is .Varint => msg.duration_ms = .Some(r.uint64(data, f)?),
        4 if f.wire() is .Varint | .LengthDelimited => r.read_repeated_uint32(data, f, mut msg.counts)?,
        5 if f.wire() is .LengthDelimited => {
            let sub = r.child(data, f)?
            // decode field 5's submessage with `sub` and the same `data`
        },
        _ => r.keep_unknown(data, f, mut msg.unknown)?,
    }
}
```

`Field` carries `number()`, `wire()`, `start()`, `end()`, `raw(data)` and
`payload(data)`. Typed readers check the wire type and fail `UnexpectedWire` otherwise:

- varint: `uint64`, `uint32`, `int64`, `int32`, `sint32`, `sint64`, `bool`,
  `enum_i32`
- fixed little-endian: `fixed32`, `sfixed32`, `float`, `fixed64`, `sfixed64`,
  `double`
- length-delimited: `string` (validates UTF-8, returns owned `str`, fails `InvalidUtf8` at
  the absolute byte offset), `bytes_view` (borrowed raw payload), `bytes` (owned `Vec<u8>`),
  `child` (nested message / map entry reader at `depth + 1`), `group` (child reader over a
  group's content without its end tag)
- repeated numeric: `read_repeated_*` appends one unpacked value or all values from a packed
  `.LengthDelimited` payload, accepting both forms. Bad packed fixed widths fail
  `BadPackedLength`; packed varints fail like scalar varints and leave `out` at its prior length.
  Repeated strings, bytes and
  messages can be pushed by the generated loop from the singular reader.
- unknown: `keep_unknown(data, f, mut unknown)?` copies the complete encoded field, including
  nested group content and end tag, in wire order unless `discard_unknown` is set; it enforces
  `max_unknown_bytes` with `UnknownLimit`.

All readers share one immutable `data` slice: child readers keep absolute offsets, so pass the
same slice to every child method. `Reader` is `Copy`; call sites that pass a reader into a
helper with a `mut r` parameter write `mut r` as Blood requires.

## Wire rules and errors

- Tags are base-128 varints decoded to a 32-bit key: key values above `0xFFFFFFFF` fail
  `InvalidKey`, field number 0 fails `InvalidFieldNumber`, wire types 6/7 fail
  `InvalidWireType`. Keys encode field number in the upper 29 bits and wire type in the low 3.
- Varints accept 1..10 bytes. EOF fails `TruncatedVarint`; a 10th byte above `1` (including a
  continuation bit) fails `VarintOverflow`. Non-minimal encodings inside 10 bytes are accepted;
  the writer always emits minimal varints.
- `int32`/`int64` use two's-complement varints; negative `int32` encodes sign-extended as 10
  bytes. Decoding keeps the low 32/64 bits. `sint32`/`sint64` use zigzag. `bool` is any
  nonzero varint.
- Fixed32/64 require 4/8 bytes (`TruncatedFixed`). Length prefixes must fit the remaining bytes
  (`LengthOutOfBounds`). Floats decode from raw IEEE bits.
- Groups skip their full nested content under the same depth and field budgets; mismatched end
  tags fail `MismatchedEndGroup`, top-level end tags `UnexpectedEndGroup`, EOF
  `UnterminatedGroup`. Proto3 generated codecs route groups to `keep_unknown`.

`Options` defaults: `max_message_bytes = 4_194_304`, `max_depth = 100`,
`max_fields = 1_048_576`, `max_unknown_bytes = 4_194_304`, `discard_unknown = false`.
`max_depth` counts nested messages and groups (a child reader is `depth + 1`);
`max_fields` counts keys parsed per message, including keys skipped inside groups;
`max_message_bytes` is checked at `Reader.new`; `max_unknown_bytes` bounds one
`UnknownFields` through `keep_unknown`. Every failure is `proto.Error { at, fault }` with
absolute byte offsets.

## Generated codec shape

```blood
@derive(Eq, Show, std.Default)
pub struct Child {
    pub a: i32 = 0
    pub note: str = ""
    pub unknown: proto.UnknownFields = proto.UnknownFields.empty()
}

pub fn Child.encode(c: Child) -> Vec<u8> {
    let w = proto.Writer.new()
    w.int32(1, c.a)
    w.string(2, c.note)
    w.unknown_fields(c.unknown)
    w.finish()
}

pub fn Child.decode(data: [u8], opts: proto.Options) -> Child fails { proto.Error } {
    let c = Child {}
    let r = proto.Reader.new(data, opts)?
    Child.merge_reader(move c, mut r, data)?
}

pub fn Child.merge_reader(move c: Child, mut r: proto.Reader, data: [u8])
    -> Child fails { proto.Error } {
    let out: Child = c
    while r.next(data)? is .Some(f) {
        match f.number() {
            1 if f.wire() is .Varint => out.a = r.int32(data, f)?,
            2 if f.wire() is .LengthDelimited => out.note = r.string(data, f)?,
            _ => r.keep_unknown(data, f, mut out.unknown)?,
        }
    }
    out
}
```

Generated decoders treat a known number with an incompatible wire type as unknown.
Malformed payloads on a matching wire type still fail. Packable repeated fields accept
both packed and unpacked values regardless of the schema's encoding preference.

Open enums emit `Unknown(i32)` and an explicit `impl std.Default` (Blood does not derive
`Default` on enums). Nested messages use `r.child` + `Type.merge_reader` so repeated
occurrences merge. Map entries use a child reader and supply defaults for missing keys
(field 1) and values (field 2). The [generated codec tests](../../apps/bproto/generated_tests.blood)
check these rules against exact wire vectors.

## Tests

```sh
blood test apps/bproto/ pkg/proto/
```

Vectors include the Protobuf encoding guide's `uint64 150` (`08 96 01`), `"testing"`,
packed `[3, 270, 86942]` (`22 06 03 8e 02 9e a7 05`), signed/zigzag bounds, fixed little-endian
and IEEE-754 floats, plus malformed keys, varints, lengths, UTF-8, packed payloads, groups,
unknown fields and limit boundaries. Run with `BLOOD_RT_SCRUB=1 BLOOD_RT_NOCACHE=1 blood test --engine native pkg/proto/`
to check native memory paths.

## Not here

Schema parsing/code generation, gRPC framing/status/transport, compression, and `google.protobuf.*`
well-known wrappers live outside this package. `FieldNumber` enforces the wire range only; schema
validation (duplicate/reserved numbers, proto3 rules) belongs to the generator.
