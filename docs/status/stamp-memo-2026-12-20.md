# Descriptor address reuse on the street

The optional runtime switch `VICTORY_STAMP_MEMO_TILE=1` lets a thread keep
a VRAM address while the same tile map and mirror generation are published.
A mapping must cover the original length at exactly the address returned by
the resolver. An odd publication generation, a changed mapping or a shortened
view requires another lookup. A tile entry carries `gens = u64::MAX` so it
cannot be used to skip a slot through a witness. Shared entries omit the local
proof. A subsequent full host import can restore normal generation checks.
The local memo entry remains 128 bytes and the shared entry size is unchanged.

## Measurements

Native windowed runs at 04d73d05, 68 seconds each, warm binary cache, RT off,
GPU timestamps on, VRAM tiles and GPU-written tiles on, small shadows off.
The overrides in the two reports differ only by the switch. Pipeline store
prefetch stops at 1536 MiB PSS. There were no dumps or reported GPU Xids.
The steady FPS estimate and the frame profiler use different time windows.

| Measure | w189-control, off | w188-recover, on |
| --- | ---: | ---: |
| Steady FPS | 11.0 | 12.1 |
| Frame profiler, ms | 87.5 | 78.0 |
| GPU timestamps, ms/frame | 54.1 | 51.9 |
| Table stamp, µs/call | 10.2 | 8.3 |
| Table stamps/frame | 5,488 | 5,211 |
| Table stamp across workers, ms/frame | 55.83 | 43.36 |
| Busiest stamp worker, ms/frame | 11.9 | 8.9 |
| Memo hits | 9,166,848 | 7,531,008 |
| Re-resolved / hit | 53.1% | 32.3% |
| Re-resolved without a fixed mapping | 3,116,544 | 420,608 |
| Tile address reused | 0 | 822,272 |
| Host coverage recovered | 0 | 5,120 |
| E-core utilization | 62% | 37% |
| Peak PSS, MiB | 18,041 | 17,628 |

Counters are batched per thread. The on run came first. Host contention,
different submitted work and different GPU time make a single pair insufficient
to attribute the FPS change. Leave the switch off by default. In particular,
the 822k reuses do not by themselves explain the raw difference in lookup counts.

w187-tile predates host recovery and is excluded. Its texture worker faulted
inside libnvidia-glcore after the kernel logged NV_ERR_NO_MEMORY. The soak
reported a child with no remaining memory and no Xid. Later runs waited for
23 GiB system memory available and quiet compiler activity, checked RAM during
the load and interrupted the soak below 3 GiB available. They used the reduced
pipeline prefetch setting above. No live asset pool was resized.

## Default on (2026-12-20 afternoon)

`VICTORY_STAMP_MEMO_TILE` is now on by default (`=0` = old). The w193 device loss it was suspected of was a freed
import read by the GPU (`docs/status/w193-import-retire-2026-12-20.md`, fixed by `VICTORY_RETIRE_GROUP`); the fault
address was a host import, which the tile proof never hands out, and w194 ran the w193 switches (this one on) 106 s
without a fault. Reason for the default: the CPU cut on the job threads (w188: re-resolved per hit 53 % -> 32 %,
table_stamp 55.8 -> 43.4 ms/frame summed), in line with the goal of getting the frame GPU-bound.
