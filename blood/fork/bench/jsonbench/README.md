# jsonbench

`std.json` against serde_json on dtolnay's [json-benchmark](https://github.com/serde-rs/json-benchmark)
corpora, timed the way that harness times them: the fastest of N trials (default 256), the parsed
value dropped outside the timer, stringify writing into a buffer allocated outside the timer.

```sh
git clone --depth 1 https://github.com/serde-rs/json-benchmark /path/to/json-benchmark
# `bench/jsonbench` is opt-in, not a default workspace member: add "bench/jsonbench"
# to workspace.blood's members first.
blood build jsonbench.main -o jsonbench
./jsonbench /path/to/json-benchmark/data [TRIALS]         # the DOM / STRUCT table
./jsonbench once struct /path/to/json-benchmark/data/twitter.json   # one parse, for /usr/bin/time -l
./jsonbench loop struct /path/to/json-benchmark/data/twitter.json 4000   # for a sampler
```

`schema.blood` is json-benchmark's `src/canada.rs`, `src/copy/citm_catalog.rs` and
`src/copy/twitter.rs` field for field; `codecs.blood` holds the small hand-written codecs serde
gets from custom impls there (`PrimStr`, `Color`, `(u8, u8)`, `(f32, f32)`, `()`, `empty::Array`,
integer-keyed `BTreeMap`).
