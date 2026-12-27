# graph

`graph` provides directed and undirected graphs and core graph algorithms in pure Blood: `caps: []`, no FFI, and zero `unsafe`.

## Representations

Both representations use dense `0..node_count` `u32` node indices (`NodeId`) and `u32` edge indices (`EdgeId`):

- **Dynamic SoA adjacency: `DiGraph<N, E>`, `UnGraph<N, E>`** — store packed 8-byte `Link { node: u32, next: u32 }` entries separately from node weights `N`, edge weights `E`, and symmetric packed 8-byte `NodeHead { head: u32, deg: u32 }` arrays (`out_adj`/`in_adj` on `DiGraph`, `adj` on `UnGraph`). Support parallel edges and self-loops, `O(1)` `out_degree`/`in_degree`/`degree`, `O(1)` zero-allocation in-place `DiGraph.reverse`, and dense swap-remove (`remove_edge`, `remove_node`). `UnGraph` stores two half-edges per non-loop edge and one linked entry for a self-loop.
- **Static CSR: `CsrDiGraph<N, E>`, `CsrUnGraph<N, E>`** — built via `from_edges`/`from_weighted_edges` (`O(V + E)` counting sort) or `DiGraph.to_csr`/`UnGraph.to_csr`. Store neighbors and weights in contiguous slices with zero pointer chasing, preserving parallel edges and self-loops.

## API overview

| Area | Operations | Notes |
|---|---|---|
| Core types | `NodeId`, `EdgeId`, `EdgeRef`, `Error`, `Components`, `BfsTree`, `DistancesU64`, `ShortestPathsU64`, `DistancesF64`, `ShortestPathsF64`, `ShortestPathsI64`, `PathU64`, `PathF64` | Typed `fails { Error }`; no panics on invalid IDs, negative weights, NaN/Inf, or overflow |
| Graphs | `DiGraph<N, E>`, `UnGraph<N, E>`, `CsrDiGraph<N, E>`, `CsrUnGraph<N, E>` | `add_node`, `add_edge`, `remove_edge`, `remove_node`, `out_degree`/`in_degree`/`degree` (`O(1)`), `find_edge` (shorter-list), `DiGraph.reverse`, `to_csr`, `for_each_*` (zero-alloc) |
| Traversal & connectivity | `bfs`, `bfs_tree`, `dfs_preorder`, `dfs_postorder`, `has_path`, `connected_component_count`, `connected_components`, `is_cyclic` | Iterative, no recursion |
| Shortest paths | `dijkstra_distances_{u64,f64}`, `dijkstra_{u64,f64}`, `dijkstra_{u64,f64}_to`, `dijkstra_u64_by`, `bidirectional_dijkstra_u64`, `bidirectional_dijkstra_cost_u64`, `astar_u64`, `bellman_ford_{i64,f64}` | Specialized paths for `u64`, `f64`, and signed `i64`; `dijkstra_u64_by` accepts arbitrary edge types |
| Ordering & components | `toposort`, `is_acyclic`, `is_cyclic`, `tarjan_scc` | `toposort` returns a verified cycle witness on `Error.Cycle`; iterative Tarjan SCC packs results into one flat `Components` buffer in reverse topological order |

## Example

```blood
let g: graph.DiGraph<(), u64> = graph.DiGraph.with_capacity<(), u64>(4, 4)
let a: graph.NodeId = g.add_node(())?
let b: graph.NodeId = g.add_node(())?
let c: graph.NodeId = g.add_node(())?
let _ = g.add_edge(a, b, 3u64)?
let _ = g.add_edge(b, c, 4u64)?
let _ = g.add_edge(a, c, 10u64)?

let path: Option<graph.PathU64> = g.dijkstra_u64_to(a, c)? // Some(PathU64 { cost: 7, nodes: [a, b, c] })
let order: Vec<graph.NodeId> = g.toposort()?               // [a, b, c]
let sccs: graph.Components = g.tarjan_scc()                // 3 singleton SCCs (sinks first)
```

## Limitations and trade-offs

- Dynamic construction and edge removal pay for `O(1)` degree maintenance, separate SoA link storage, and checked `fails { Error }` validation; packing `(head, deg)` symmetrically into 8-byte `NodeHead` halves random node cache misses during construction/removal and keeps `DiGraph.reverse` `O(1)` zero-alloc at the cost of wider per-node head reads on deep random traversals. Single-pair `u64` shortest-path queries (`dijkstra_u64_to`, `bidirectional_dijkstra*_u64`, `astar_u64`) return `.None` when `goal` is unreachable even if an unrelated branch overflows, return `.Some` when a finite shortest path exists, and fail `Error.DistanceOverflow` only when `goal` is reachable and every path overflows `u64.MAX - 1`.
- Bidirectional Dijkstra uses a 4-bit-flagged `SparseDistMap` sized initially for `O(sqrt(V))` entries (growing up to `O(V)` in the worst case). `start == goal` returns cost `0`.
- Node and edge indices are `u32`: `MAX_NODES = u32.MAX`, `MAX_UNDIRECTED_EDGES = (u32.MAX - 1) / 2`. Removing a node or edge swap-removes the last live element into the freed slot, invalidating saved IDs of the moved last element; there is no generational `StableGraph` yet.
- All-pairs shortest paths (Floyd-Warshall / Johnson), minimum spanning trees, and max-flow are not included.
- `astar_u64` requires a deterministic, admissible heuristic (`h(v) <= d*(v, goal)`) for optimality and reopens closed nodes when a strictly shorter `g`-score is found, so inconsistent admissible heuristics stay optimal; with a consistent heuristic, nodes reopen only when `g + h` saturates at `u64.MAX - 1` and creates a priority tie.
- `dijkstra_f64_to` assumes non-negative finite weights and stops as soon as `start == goal` or `goal` is popped; only edges scanned before stopping are checked for negative, non-finite, or overflowing weights (use `dijkstra_f64` for full reachable validation or `bellman_ford_f64` for negative weights).

## Verification

```sh
blood test pkg/graph/
```
