# merkle

> [!WARNING]
> **The Blood `pkg/merkle` package is early pre-alpha and unaudited. Do not use it in production.** APIs will change.

Reusable, domain-separated binary Merkle trees in pure Blood (`caps: []`, no FFI, zero `unsafe`).

Implements **RFC 6962 §2.1 / RFC 9162 §2.1** (Certificate Transparency Merkle Tree Hash and
inclusion audit paths) over SHA-256 (`HashAlg.Sha256`) and the same domain-separated binary tree
construction over 32-byte BLAKE3 (`HashAlg.Blake3`).

## Construction & Security Properties

Given an ordered sequence of `n` leaves `D = [d_0, d_1, ..., d_{n-1}]`:

- **Empty tree (`n = 0`):** `MTH({}) = H("")`
- **Single leaf (`n = 1`):** `MTH({d_0}) = H(0x00 || d_0)`
- **Multiple leaves (`n > 1`):** split at `k`, the largest power of two strictly less than `n`
  (`k < n <= 2k`), and compute:
  `MTH(D[0..n]) = H(0x01 || MTH(D[0..k]) || MTH(D[k..n]))`

Key invariants:

1. **Domain separation:** empty trees (0 bytes), leaf preimages (`0x00 || data`), and interior nodes
   (`0x01 || left || right`, 65 bytes) occupy disjoint preimage domains, preventing leaf/node
   second-preimage confusion.
2. **No duplicate-leaf malleability:** unpaired trailing subtrees are promoted rather than
   duplicated, so every tree size `n` has a unique canonical shape (`[A, B, C]` never collides with
   `[A, B, C, C]`).
3. **Strict, `TreeHead`-pinned verification:** every `Proof.verify*` method takes a committed
   `TreeHead { alg, tree_size, root }` and rejects empty trees, algorithm mismatches, `tree_size`
   mismatches, out-of-range leaf indices, truncated proofs, and trailing extra siblings before
   hashing interior nodes. Use `Proof.verify_at` (or `Proof.verify_leaf_hash_at`) to additionally
   pin `leaf_index` (important whenever duplicate leaf payloads can exist in a tree).
4. **Constant-time digest equality:** `Digest` implements `Eq` via `std.crypto.ct_eq_fixed`.
5. **Low-allocation hot paths:** leaf/node hashing, `RootHasher`, `root_from_leaf_hashes`, and
   `Proof.verify*` perform zero heap allocations; `Tree.from_leaf_hashes`, `Tree.from_strs`, and
   pre-sized `Builder.with_capacity` + `Builder.finish` build the full tree in one contiguous
   allocation.

## API

### Constants & Core Types

```blood
pub const DIGEST_LEN: u64 = 32
pub const LEAF_PREFIX: u8 = 0x00
pub const NODE_PREFIX: u8 = 0x01
pub const MAX_PROOF_DEPTH: u64 = 64

@derive(Copy, Eq, Show)
pub enum HashAlg { Sha256, Blake3 }

@derive(Copy)
pub struct Digest { pub bytes: [u8; 32] } // Eq (constant-time), std.Show (lowercase hex)

@derive(Copy, Eq, Show)
pub struct TreeHead {
    pub alg: HashAlg,
    pub tree_size: u64,
    pub root: Digest,
}

@derive(Copy, Eq, Show)
pub enum Error {
    EmptyTree,
    IndexOutOfRange { index: u64, tree_size: u64 },
    InvalidProofLength { expected: u64, actual: u64 },
    AlgorithmMismatch { expected: HashAlg, actual: HashAlg },
    TreeSizeMismatch { expected: u64, actual: u64 },
    LeafIndexMismatch { expected: u64, actual: u64 },
    RootMismatch,
    InvalidDigestLength { actual: u64 },
    InvalidHex { at: u64 },
    MalformedEncoding { at: u64 },
}
```

### Digest & Domain-Separated Hashing

```blood
pub fn Digest.zero() -> Digest
pub fn Digest.from_bytes(bytes: [u8]) -> Digest fails { Error }
pub fn Digest.from_hex(hex: str) -> Digest fails { Error }
pub fn Digest.to_hex(d: Digest) -> str

pub fn HashAlg.empty_root(alg: HashAlg) -> Digest
pub fn HashAlg.hash_leaf(alg: HashAlg, data: [u8]) -> Digest
pub fn HashAlg.hash_node(alg: HashAlg, left: Digest, right: Digest) -> Digest
pub fn expected_proof_len(leaf_index: u64, tree_size: u64) -> u64 fails { Error }
```

### Streaming Root Computation (`O(log n)` stack space, zero heap allocations)

```blood
pub struct RootHasher {
    // private: a 64-slot power-of-two frontier
}

pub fn RootHasher.new(alg: HashAlg) -> RootHasher
pub fn RootHasher.alg(h: RootHasher) -> HashAlg
pub fn RootHasher.len(h: RootHasher) -> u64
pub fn RootHasher.is_empty(h: RootHasher) -> bool
pub fn RootHasher.reset(mut h: RootHasher)
pub fn RootHasher.push_leaf(mut h: RootHasher, data: [u8])
pub fn RootHasher.push_leaf_hash(mut h: RootHasher, leaf_hash: Digest)
pub fn RootHasher.root(h: RootHasher) -> Digest
pub fn RootHasher.head(h: RootHasher) -> TreeHead

pub fn root_from_leaf_hashes(alg: HashAlg, leaves: [Digest]) -> Digest
pub fn root_from_strs(alg: HashAlg, leaves: [str]) -> Digest
```

### Tree Construction & Inclusion Proof Generation

```blood
pub struct Builder {
    // private: a flat leaf/node buffer
}

pub fn Builder.new(alg: HashAlg) -> Builder
pub fn Builder.with_capacity(alg: HashAlg, leaf_cap: u64) -> Builder
pub fn Builder.alg(b: Builder) -> HashAlg
pub fn Builder.len(b: Builder) -> u64
pub fn Builder.is_empty(b: Builder) -> bool
pub fn Builder.push_leaf(mut b: Builder, data: [u8])
pub fn Builder.push_leaf_hash(mut b: Builder, leaf_hash: Digest)
pub fn Builder.finish(move b: Builder) -> Tree

pub struct Tree {
    // private: all levels' digests in a single allocation
}

pub fn Tree.new(alg: HashAlg) -> Tree
pub fn Tree.from_leaf_hashes(alg: HashAlg, leaves: [Digest]) -> Tree
pub fn Tree.from_strs(alg: HashAlg, leaves: [str]) -> Tree
pub fn Tree.alg(t: Tree) -> HashAlg
pub fn Tree.len(t: Tree) -> u64
pub fn Tree.is_empty(t: Tree) -> bool
pub fn Tree.root(t: Tree) -> Digest
pub fn Tree.head(t: Tree) -> TreeHead
pub fn Tree.leaf_hash(t: Tree, index: u64) -> Digest fails { Error }
pub fn Tree.proof(t: Tree, index: u64) -> Proof fails { Error }
```

### Inclusion Proofs, Strict Verification & Wire Codec

```blood
pub struct Proof {
    pub alg: HashAlg,
    pub leaf_index: u64,
    pub tree_size: u64,
    pub siblings: Vec<Digest>,
} // implements Eq

pub fn Proof.new(alg: HashAlg, leaf_index: u64, tree_size: u64, move siblings: Vec<Digest>) -> Proof
pub fn Proof.depth(p: Proof) -> u64
pub fn Proof.validate_shape(p: Proof) fails { Error }
pub fn Proof.compute_root(p: Proof, leaf_data: [u8]) -> Digest fails { Error }
pub fn Proof.compute_root_from_leaf_hash(p: Proof, leaf_hash: Digest) -> Digest fails { Error }
pub fn Proof.verify(p: Proof, head: TreeHead, leaf_data: [u8]) fails { Error }
pub fn Proof.verify_at(p: Proof, head: TreeHead, leaf_index: u64, leaf_data: [u8]) fails { Error }
pub fn Proof.verify_leaf_hash(p: Proof, head: TreeHead, leaf_hash: Digest) fails { Error }
pub fn Proof.verify_leaf_hash_at(p: Proof, head: TreeHead, leaf_index: u64, leaf_hash: Digest) fails { Error }
pub fn Proof.encode(p: Proof) -> Vec<u8> fails { Error }
pub fn Proof.decode(bytes: [u8]) -> Proof fails { Error }
```

#### Canonical Proof Wire Format (`Proof.encode` / `Proof.decode`)

All multi-byte integers are big-endian:

| Offset | Size | Field |
| --- | ---: | --- |
| `0` | 1 | Version (`0x01`) |
| `1` | 1 | Algorithm (`0x01` = `Sha256`, `0x02` = `Blake3`) |
| `2` | 8 | `leaf_index` (`u64` BE) |
| `10` | 8 | `tree_size` (`u64` BE) |
| `18` | 2 | `sibling_count` (`u16` BE, must be `<= 64` and equal `expected_proof_len(leaf_index, tree_size)`) |
| `20` | `32 * sibling_count` | Sibling digests from leaf level up to root |

`Proof.decode` rejects unknown version or algorithm tags, empty trees, out-of-range indices,
sibling counts above `MAX_PROOF_DEPTH` or not matching `expected_proof_len`, truncated buffers,
and any trailing bytes.

## Example

```blood
let b: merkle.Builder = merkle.Builder.new(.Sha256)
b.push_leaf("record-0")
b.push_leaf("record-1")
b.push_leaf("record-2")
let tree: merkle.Tree = b.finish()

let head: merkle.TreeHead = tree.head()
let proof: merkle.Proof = tree.proof(1)?
let wire: Vec<u8> = proof.encode()?

// Strict verification on the verifier side:
let decoded: merkle.Proof = merkle.Proof.decode(wire.view_of())?
decoded.verify_at(head, 1, "record-1")?
```

## Verification

Run focused checks, tests, and lints in `pkg/merkle/`:

```sh
blood check pkg/merkle/
blood test pkg/merkle/
blood lint pkg/merkle/
```