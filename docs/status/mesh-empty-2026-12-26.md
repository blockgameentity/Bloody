# Mesh workgroups that emit nothing: the probe, and what the console does (2026-12-26)

Shadow and depth draws cost 2.22 ms/frame over ~480 draws. Nobody knew how many mesh workgroups of them draw nothing.
Diagnostic only; not yet run on a device.

## The probe

`VICTORY_MESH_PROBE=empty` (off; keyed, so the first load with it needs a warm with the same value). It adds five counters
per workgroup right after `OpSetMeshOutputsEXT`, and one per vertex exported at `(0, 0, 0, 1)`. No output changes. The
counters are in host memory: **take no times from a run with it**.

The run rewrites `<out>/mesh-empty-<suffix>.tsv` once a second, whole-run totals by mesh program:

| column | meaning |
|---|---|
| `groups` | workgroups that reached the allocation (every one that ran, in a program whose allocation is unconditional) |
| `zero_groups` | allocated 0 vertices or 0 primitives |
| `dummy_groups` | allocated 1 or 2 vertices: no triangle. The title's "nothing" is (1, 1) with a null primitive |
| `verts`, `prims` | totals allocated |
| `killed_verts` | exported at exactly `(0, 0, 0, 1)`: a hidden instance, all its triangles degenerate |
| `empty_pct` | `(zero_groups + dummy_groups) / groups`; `killed_verts` is not in it |
| `shares_with` | other programs in the same counter bucket: their counts are in this row too |

A mesh program drawn with several pixel programs, or in several passes, has one row. Join with a `w309-by.tsv` cost table:

```sh
awk -F'\t' 'NR==FNR { if (FNR > 1) row[$1] = $0; next }
  match($0, /mesh:[0-9a-f]+/) { h = substr($0, RSTART + 5, RLENGTH - 5); if (h in row) print $1 "\t" $2 "\t" row[h] }' \
  <out>/mesh-empty-1-1.tsv w309-by.tsv
```

## When the console knows (`af41f5f825a9a42f`, `155208331182899f`, native code)

Both programs start with the same code. Offsets are `af41` / `1552`.

1. **Allocated counts: `+0x384`, before any vertex is fetched.** `s76`/`s77` (`s78`/`s79`) = vertices and primitives of the
   meshlet header (each 7 bits + 1, so never 0) times the instances in this workgroup, `min(first + (1 << shift), count) - first`.
   Not batched (`shift` = 0): the counts are 1..=128 and never empty. Batched: empty only when the workgroup starts at or
   past the instance count.
   In both cases below the program allocates the (1, 1) dummy, so expect `zero_groups` = 0 and read `dummy_groups`.
   - `first == count`: 0 vertices. `v_cmpx_lt_u32 v0, v19` at `+0x38c` skips the vertex body (to `+0x3cd4` / `+0x4328`).
   - `first > count`: the difference wraps to a huge unsigned number, so **all 128 lanes run the whole vertex body** and the
     result is thrown away at `+0x3d40..0x3d88` (`+0x4394..0x43dc`), where a count of 0 or over 128 becomes the (1, 1) dummy.
     The console pays this too. Whether the title ever dispatches such a workgroup is not known; the probe counts both.
2. **Hidden instance: used only at the end (`+0x3cac` / `+0x42fc`), knowable at `+0x5c0` / `+0x820`.** The mask bit is
   `mask[id >> 5] >> (id & 31)` and `id` is loaded at `+0x5a0` / `+0x7f8`. The console skins the vertex, applies the wind and
   only then replaces the position by `(0, 0, 0, 1)`. The allocated counts stay full: `zero_groups` and `dummy_groups` do
   not see it, `killed_verts` does.
3. The export code holds no other cull: a primitive is null only when an index is past the vertex count. Frustum or cone
   culling must happen before the draw (inferred, not traced).

## What ours does before that point

Static counts from the 2026-12-24 module (`dis/b0`; labels, merges and variables left out; ours without the bodies of the
six inlined guard helpers it calls there):

| part | `af41` console | `af41` ours | `1552` console | `1552` ours |
|---|---|---|---|---|
| before the count is known | 176 (12 loads) | 318 (13 loads, 6 guard calls) | 176 (12) | 316 (13, 6) |
| vertex body | 2,704 (320 loads and samples) | 10,976 (319 loads, 45 samples) | 2,984 (332) | 11,967 (331, 50) |
| body to allocation | in the tail | 80 (1 load) | in the tail | 80 (1) |
| tail | 81 (2 loads) | 174 | 81 (2) | 176 |

Ours keeps the console's branch: an `OpBranchConditional` on `LocalInvocationIndex < vertices` jumps over the whole vertex
body. So a `first == count` workgroup is already cheap in ours: ~570 static instructions plus the guard helpers. An early
exit can only gain on `first > count` workgroups (`dummy_groups`; the probe does not split the two cases) and on hidden
instances (`killed_verts`).
