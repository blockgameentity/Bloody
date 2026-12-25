# How much of a frame could overlap (2026-12-25)

Question: the GPU draws 192 W of 450 and waits on drains. How much would perfect reordering, or an async queue, give?
Answer: **at most ~2.4 ms of a ~32 ms GPU frame by reordering, realistically 1-2 ms, and a chain of 13-20 ms of jobs that depend on
each other stays however much overlaps.** To go below that the jobs on the chain must get cheaper.

## How it was read

`VICTORY_FRAME_JOBS=1` with `--frame-dump` writes `frame-jobs.txt`: every dispatch, pass, draw, barrier and copy of the frame in
recorded order, with the buffers and images its root tables name (format: `victory-gpu/src/frame_dump/jobs.rs`). The example
`used_all` (`victory-harness/examples`) lists which table slots each console program really uses. Joined with the per-pipeline
times of the same load (`w301-jobs`, frame 24737: 2,196 dispatches, 122 passes, 155 copies).

| schedule of the compute work (21.1 ms if run one by one) | ms |
|---|---|
| the title's order and barriers (640 waves) | 15.4 |
| reordered inside a window of 8 jobs | 14.8 |
| 32 jobs | 14.2 |
| 128 jobs | 13.2 |
| no window limit (364 waves) | 13.0 |

Critical path (longest chain of real dependencies): 10.0 ms with compute alone; 13.2 ms with passes, 19.8 ms when copies of unknown
address are taken as dependent on everything. Only 118 jobs matched the mark trace one to one; the others carry the mean of their
pipeline, so read these figures to ~10 %.

The heaviest links of the chain (ms): G-buffer passes 2.27, 1.13, 0.70, 0.49, 0.42; `VS_TiledLighting` 1.26;
`CS_Gather_Classified_2` 0.90; light proxies 0.54; `SkyRadianceCache_Camera_Gather` 0.49; `e93df671` 0.47; shadow mask `b2c93c42` 0.44;
`FinalGather` 0.40; TAA 0.35.

## What a boundary costs (gate G28)

RTX 4090, 96 small dispatches with a barrier each:

| split | us a part |
|---|---|
| one command buffer each, or one submission each | +1.5 |
| the same with a timestamp at both ends | +3.4 |
| the same, and 8,192 queries cleared first | +8.3 to +10.2 |

The last row is what every timestamped run did until today (`TimestampPool::reset`), `VICTORY_GPU_TIMESTAMPS=submit` included: ~150 command
buffers a frame, **0.7-1.0 ms a frame of GPU time that was the measurement itself**. Now only the queries written last time are cleared,
by the CPU where the device has `hostQueryReset`. Merging the title's lists into fewer command buffers would give ~0.2 ms: not worth it.

Checked live (w302 against w299, `submit` marks): gaps inside a submission 9.2 -> 2.0 us (184k gaps, 1,691 -> 333 ms over ~52 s), between
queued submissions 18.5 -> 8.8 us, together ~1.5 ms a frame. The frame time did not follow (+4 % at the same scene, noise): the queue
ran dry for longer (8.8 s against 3.6 s of the window; the machine swapped 5.4 GB in that run), so this run waited for the CPU.
