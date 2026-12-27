# trie

Arena-backed adaptive compressed radix/Patricia tries (`RadixMap<V>`, `RadixSet`) and 8-bit-stride IPv4/IPv6 CIDR routing tables (`Ipv4Table<V>`, `Ipv6Table<V>`, `IpTable<V>`) with exact, prefix, and longest-prefix lookup. Pure Blood: `caps: []`, no FFI, zero `unsafe`.

## Example

```blood
let routes: trie.RadixMap<str> = trie.RadixMap.new()
routes.insert_str("/api/v1/", "v1-default")
routes.insert_str("/api/v1/users/", "users-service")
if routes.longest_prefix_str("/api/v1/users/42/profile") is .Some((matched_len, svc)) {
    // matched_len == 14, svc == "users-service"
}

let fib: trie.IpTable<u32> = trie.IpTable.new()
fib.insert(trie.IpNet.parse("0.0.0.0/0")?, 1u32)
fib.insert(trie.IpNet.parse("10.0.0.0/8")?, 10u32)
fib.insert(trie.IpNet.parse("2001:db8::/32")?, 60u32)
let next_hop: Option<view u32> = fib.longest_prefix_view(.V4(std.sys.Ipv4Addr.parse("10.42.0.1")?))
```

## API

### Radix trie

`RadixMap<V>`: `new`, `with_capacity`, `len`, `is_empty`, `clear`, `compact`; mutation `insert`, `insert_str`, `replace`, `replace_str`, `remove`, `remove_str`, `remove_prefix -> u64`; lookup `get_view`, `get_str`, `get_cloned`, `contains`, `contains_str`, `longest_prefix`, `longest_prefix_str`, `longest_prefix_cloned`, `for_each_prefixes_of`, `has_prefix`, `count_prefix`; scans `for_each`, `for_each_prefix`, `keys_with_prefix`, `entries_with_prefix_cloned`, `min_cloned`, `max_cloned`.

`RadixSet` wraps `RadixMap<()>`: `insert`, `insert_str`, `contains`, `contains_str`, `remove`, `remove_prefix`, `longest_prefix_len`, `has_prefix`, `count_prefix`, `for_each`, `for_each_prefix`.

Callback shapes: `RadixMap.for_each_prefixes_of` takes `(u64, V) -> () fails E`; `RadixMap.for_each` and `for_each_prefix` take `([u8], V) -> () fails E`; `RadixSet.for_each` and `for_each_prefix` take `([u8]) -> () fails E`; callbacks propagate `fails E`. `get_view` and `get_str` return `Option<view V>`, while `longest_prefix` and `longest_prefix_str` return `Option<(u64, view V)>` (matched byte length plus value view), without requiring `Clone`, `Default`, or `Storable` on `V`; cloned variants require `V: std.Clone`.

### CIDR and IP routing

`Error` variants: `InvalidPrefixLen { len: u8, max: u8 }`, `NonZeroHostBits`, `MalformedCidr { at: u64 }`.

`Ipv4Net` and `Ipv6Net` are canonical CIDR prefix types built on `std.sys.Ipv4Addr` / `Ipv6Addr`; `IpNet` wraps `.V4` / `.V6`. Constructors guarantee `prefix_len <= 32` / `<= 128` with masked host bits; `new_strict` / `parse_strict` reject non-zero host bits. Shared methods: `parse`, `parse_strict`, `prefix_len`, `contains`, `contains_net`, `overlaps`; `Ipv4Net` and `Ipv6Net` also provide `new`, `new_strict`, and `supernet`; `Ipv4Net` additionally provides `from_bits(bits, prefix_len)` and `mask`.

`Ipv4Table<V>`, `Ipv6Table<V>`, and `IpTable<V>`: `new`, `insert`, `replace`, `remove`, `get_view`, `contains`, `longest_prefix`, `longest_prefix_view`, `for_each`, `overlaps` (`Ipv4Table` and `Ipv6Table` also provide `for_each_matching`, `for_each_supernet`, and `for_each_subnet`). Table callbacks use `(Ipv4Net, V) -> () fails E` (or the matching IPv6/`IpNet` type). `longest_prefix` returns `Option<(Net, view V)>`; `longest_prefix_view` returns `Option<view V>`.

## Properties and limits

- `RadixMap` uses a flat arena of 32-byte `RadixNode` entries indexed by `u32` IDs with free-list recycling and no per-node heap allocations. Adaptive fanout uses `NodeLeaf`, `NodeOne`, inline `NodeTwo` / `NodeThree` (for `<= 8`-byte edge prefixes), `Node4`, SIMD `Node16` (`std.simd.u8x16`), `Node48`, and `Node256`, with shrink hysteresis (`36 / 12 / 3`).
- Edge prefixes up to 16 bytes are inline (`prefix_lo`, `prefix_hi`); longer prefixes live in `prefix_pool: buf<u8>` with disjoint ownership and compaction via `compact`. Values live in `values: buf<V>` with O(1) swap-remove via `val_owner`. Deletes re-compress Patricia chains by merging single-child non-value internal nodes without temporary heap buffers for `<= 256`-byte merges.
- `get_view`, `get_str`, `contains`, `longest_prefix`, `longest_prefix_str`, `has_prefix`, and `for_each_prefixes_of` allocate zero heap memory. `for_each` / `for_each_prefix` use a stack-only fast path for keys up to 128 bytes and depth up to 24, spilling transparently for deeper or longer keys.
- IP tables use 8-bit-stride compressed nodes. Sub-stride prefixes `/0..=/7` use a 256-bit `[u64; 4]` bitset with `[u8; 4]` popcount offsets and a 32-entry ancestor mask table; exact `/8` entries without a child node are parent-slot `fringe` entries (otherwise stored at the child node's root prefix bit) and lone deeper routes are path-compressed `leaf` entries. `Ipv6Table` stores multi-octet skips in `skips: buf<V6Key>` and jumps to the first diverging byte; non-skipping hops compute the next octet speculatively. Depth 0 uses a 256-entry `root_children` array. Prefix/child lists share a bucketed `U32Slab` arena (`2..=256`, free-bucket reuse). `remove` collapses empty and single-child stride nodes.
- Tables are mutable single-owner structures, not persistent copy-on-write tries.
- Arena capacity is bounded to `2^24 - 1` skipped IPv6 internal nodes, `2^30 - 1` entries/nodes for `Ipv4Table` / `Ipv6Table`, and `2^32 - 1` for `RadixMap`.
- IPv6 path compression adds mutation overhead during splits and bottom-up delete promotion, trading churn cost for faster lookups on deep shared IPv6 host chains. `RadixMap`'s 32-byte arena and inline-prefix storage trade some memory for lookup speed.

## Verification

```sh
blood test pkg/trie/
```
