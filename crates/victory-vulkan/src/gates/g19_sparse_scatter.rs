//! G19: what a `CS_Primary_GatherCopy`-shaped byte scatter costs when its UAV is **tiles of the sparse
//! window** (`VICTORY_VRAM_TILES`), against a dedicated VRAM buffer and a host import.
//!
//! w131 (`docs/status/w131-tiles-vs-host-2026-12-19.md`) read `eed314ce` at 6.8 ms/bind plain and 27.5 ms/bind with
//! the hole probe and asked whether 64 KiB sparse tiles are slower than the memory the gates G14/G16 measured
//! (dedicated `DEVICE_LOCAL`: 0.007 ms host-vs-VRAM). Every earlier gate used plain buffers; none timed a kernel
//! over the sparse window. This one does, with the kernel of G16 (`u8x6`: six 1-byte stores per lane, 6-byte records)
//! and the same 6 MiB UAV, source always in VRAM:
//!
//! - `host`            imported host memory (what a title buffer is before it is promoted),
//! - `vram`            one dedicated allocation,
//! - `tiles-contig`    96 tiles of one 8 MiB slab bound consecutively into the window (best case for a tile pool),
//! - `tiles-scatter`   the same 96 tiles, one per slab of 97 slabs (776 MiB of slabs: a long run's pool),
//! - `tiles-far`       scattered tiles bound 256 GiB into the 512 GiB window (page-table depth / VA spread),
//! - `tiles-skew`      scattered tiles, the view starting `0xdf00` into its first page (the live view's offset).
//! - `<dst><-hostsrc`  tiles / vram / host destination with the **source in host memory** (G16 always read from VRAM; the
//!   live GatherCopy reads one 6 MiB UAV that is a host buffer in every w131 side, and PCIe reads are not posted).
//!
//! Each case runs twice, in opposite orders (clock drift shows as a difference between the two columns). The
//! verdict line says whether the slowest tile case is within 1.5x of `vram`: if it is, placement in tiles is not
//! what made a kernel slower and the cost is elsewhere (host views of the same dispatch, workload, clocks).
//!
//! Run (opt-in, one GPU job, only through `scripts/gpu`):
//! `scripts/gpu env VICTORY_GATES=G19 cargo nextest run -p victory-vulkan g19_sparse_scatter --no-capture`
//! `VICTORY_G19_GROUPS` scales the dispatch (default 11168, the live one); `VICTORY_G19_SLABS` (default 97, the tiles of the view) the pool.

use ash::vk;

use super::g14_host_vram::{Buf, copy_buf, time_dispatch};
use super::g16_byte_stores::{BYTES, GROUPS, REC, kernel, noise, written};
use super::{glsl, opted_in, say};
use crate::device::Device;
use crate::pipeline::{Bound, Layout, Pipeline, write_compute_parameters};
use crate::sparse_window::slabs::{SLAB_SIZE, TILE_SIZE, TILES_PER_SLAB, pick_strict_device_local};

/// The window the tiles are bound into (clamped to what the device allows).
const WINDOW: u64 = 512 << 30;
/// The live GatherCopy view's offset inside its first 64 KiB page.
const SKEW: u64 = 0xdf00;

/// How the tiles of a view sit in slab memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Scatter {
    /// Tile `i` is slot `i % 128` of slab `i / 128`: consecutive in memory.
    Contiguous,
    /// Tile `i` is slot `1 + i / slabs` of slab `i % slabs`: every tile in a slab of its own.
    PerSlab(u32),
}

/// `(slab, slot)` of each of `n` tiles. Every pair is distinct and `slot < TILES_PER_SLAB`.
pub(super) fn plan_tiles(n: usize, scatter: Scatter) -> Vec<(u32, u32)> {
    (0..n as u32)
        .map(|i| match scatter {
            Scatter::Contiguous => (i / TILES_PER_SLAB as u32, i % TILES_PER_SLAB as u32),
            Scatter::PerSlab(s) => (i % s, 1 + (i / s) % (TILES_PER_SLAB as u32 - 1)),
        })
        .collect()
}

/// Slabs a plan touches.
pub(super) fn slabs_of(plan: &[(u32, u32)]) -> u32 {
    plan.iter().map(|p| p.0 + 1).max().unwrap_or(0)
}

/// The sparse window with `len` bytes of tiles bound at window offset `at` (skew added to the address).
struct Window {
    device: ash::Device,
    buffer: vk::Buffer,
    base: u64,
    start: u64,
    mems: Vec<vk::DeviceMemory>,
}

impl Window {
    fn make(dev: &Device, len: u64, at: u64, skew: u64, scatter: Scatter) -> Result<Self, String> {
        let d = dev.device();
        let size = dev.sparse_caps().clamped_window_bytes(WINDOW);
        let info = vk::BufferCreateInfo::default().size(size).flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY).usage(
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
        );
        let buffer = unsafe { d.create_buffer(&info, None) }.map_err(|e| format!("sparse window: {e}"))?;
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        if req.alignment != TILE_SIZE { return Err(format!("sparse alignment {} is not 64 KiB", req.alignment)); }
        let types = unsafe { dev.instance().get_physical_device_memory_properties(dev.physical()) };
        let ty = pick_strict_device_local(&types.memory_types[..types.memory_type_count as usize], req.memory_type_bits).ok_or("no strict DEVICE_LOCAL type in the window's bits")? as u32;
        let tiles = (skew + len).div_ceil(TILE_SIZE) as usize;
        let plan = plan_tiles(tiles, scatter);
        let mems = (0..slabs_of(&plan))
            .map(|_| unsafe { d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(SLAB_SIZE).memory_type_index(ty), None) }.map_err(|e| format!("slab: {e}")))
            .collect::<Result<Vec<_>, _>>()?;
        let binds: Vec<_> = plan.iter().enumerate().map(|(i, &(slab, slot))| {
            vk::SparseMemoryBind::default().resource_offset(at + i as u64 * TILE_SIZE).size(TILE_SIZE).memory(mems[slab as usize]).memory_offset(u64::from(slot) * TILE_SIZE)
        }).collect();
        let buffer_binds = [vk::SparseBufferMemoryBindInfo::default().buffer(buffer).binds(&binds)];
        let bind = [vk::BindSparseInfo::default().buffer_binds(&buffer_binds)];
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(|e| e.to_string())?;
        {
            let _q = dev.queue_access();
            unsafe { d.queue_bind_sparse(dev.queue(), &bind, fence) }.map_err(|e| format!("vkQueueBindSparse: {e}"))?;
        }
        unsafe { d.wait_for_fences(&[fence], true, 10_000_000_000) }.map_err(|e| e.to_string())?;
        unsafe { d.destroy_fence(fence, None) };
        let base = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        Ok(Self { device: d.clone(), buffer, base, start: at + skew, mems })
    }
    fn addr(&self) -> u64 { self.base + self.start }
}

impl Drop for Window {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_buffer(self.buffer, None);
            for m in &self.mems { self.device.free_memory(*m, None); }
        }
    }
}

fn copy_range(dev: &Device, src: vk::Buffer, so: u64, dst: vk::Buffer, dof: u64, n: u64) -> Result<(), String> {
    let (pool, fence) = (dev.pool()?, unsafe { dev.device().create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(|e| e.to_string())?);
    let mut cb = pool.buffer()?;
    cb.begin()?;
    unsafe { dev.device().cmd_copy_buffer(cb.raw(), src, dst, &[vk::BufferCopy { src_offset: so, dst_offset: dof, size: n }]) };
    cb.end()?;
    dev.submit(&cb, &[], &[], fence)?;
    unsafe { dev.device().wait_for_fences(&[fence], true, 10_000_000_000) }.map_err(|e| e.to_string())?;
    unsafe { dev.device().destroy_fence(fence, None) };
    Ok(())
}

/// A destination of the scatter.
enum Dst { Plain { buf: Buf, host: bool }, Tiles(Window) }

impl Dst {
    fn addr(&self) -> u64 { match self { Dst::Plain { buf, .. } => buf.addr, Dst::Tiles(w) => w.addr() } }
    fn put(&self, dev: &Device, stage: &Buf, bytes: &[u8]) -> Result<(), String> {
        match self {
            Dst::Plain { buf, host: true } => { unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.host_ptr, bytes.len()) }; Ok(()) }
            Dst::Plain { buf, .. } => { unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), stage.host_ptr, bytes.len()) }; copy_buf(dev, stage.buffer, buf.buffer, bytes.len() as u64) }
            Dst::Tiles(w) => { unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), stage.host_ptr, bytes.len()) }; copy_range(dev, stage.buffer, 0, w.buffer, w.start, bytes.len() as u64) }
        }
    }
    fn get(&self, dev: &Device, stage: &Buf, len: usize) -> Result<Vec<u8>, String> {
        let mut out = vec![0u8; len];
        match self {
            Dst::Plain { buf, host: true } => unsafe { std::ptr::copy_nonoverlapping(buf.host_ptr, out.as_mut_ptr(), len) },
            Dst::Plain { buf, .. } => { copy_buf(dev, buf.buffer, stage.buffer, len as u64)?; unsafe { std::ptr::copy_nonoverlapping(stage.host_ptr, out.as_mut_ptr(), len) } }
            Dst::Tiles(w) => { copy_range(dev, w.buffer, w.start, stage.buffer, 0, len as u64)?; unsafe { std::ptr::copy_nonoverlapping(stage.host_ptr, out.as_mut_ptr(), len) } }
        }
        Ok(out)
    }
}

/// `(name, source in host memory)`; the destination is the part of the name before `<-`.
pub(super) const CASES: [&str; 9] = ["host", "vram", "tiles-contig", "tiles-scatter", "tiles-far", "tiles-skew", "tiles<-hostsrc", "vram<-hostsrc", "host<-hostsrc"];

fn make_case(dev: &Device, name: &str, align: u64, slabs: u32) -> Result<Dst, String> {
    let name = name.split("<-").next().unwrap_or(name);
    let name = if name == "tiles" { "tiles-scatter" } else { name };
    let far = (dev.sparse_caps().clamped_window_bytes(WINDOW) / 2) / TILE_SIZE * TILE_SIZE;
    Ok(match name {
        "host" => Dst::Plain { buf: Buf::alloc(dev, BYTES, align, true, false)?, host: true },
        "vram" => Dst::Plain { buf: Buf::alloc(dev, BYTES, align, false, false)?, host: false },
        "tiles-contig" => Dst::Tiles(Window::make(dev, BYTES, 16 * TILE_SIZE, 0, Scatter::Contiguous)?),
        "tiles-scatter" => Dst::Tiles(Window::make(dev, BYTES, 16 * TILE_SIZE, 0, Scatter::PerSlab(slabs))?),
        "tiles-far" => Dst::Tiles(Window::make(dev, BYTES, far, 0, Scatter::PerSlab(slabs))?),
        "tiles-skew" => Dst::Tiles(Window::make(dev, BYTES, 16 * TILE_SIZE, SKEW, Scatter::PerSlab(slabs))?),
        other => return Err(format!("unknown case {other}")),
    })
}

#[test]
fn g19_sparse_scatter() {
    if !opted_in("G19") { return say("G19", "SKIP", "opt-in: VICTORY_GATES=G19"); }
    let dev = match crate::device::create(c"g19_sparse_scatter", &[]) { Ok(Some(d)) => d, Ok(None) => return say("G19", "SKIP", "no Vulkan device"), Err(e) => panic!("device: {e}") };
    let caps = dev.sparse_caps();
    if !(caps.binding && caps.residency_buffer && caps.residency_non_resident_strict) { return say("G19", "SKIP", "sparse binding / residencyNonResidentStrict unavailable"); }
    let env = |k: &str, d: u32| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d);
    let (groups, slabs) = (env("VICTORY_G19_GROUPS", GROUPS), env("VICTORY_G19_SLABS", 97).max(((BYTES + SKEW) / TILE_SIZE + 1) as u32));
    let Some(words) = glsl(&kernel("u8x6"), "comp") else { return say("G19", "SKIP", "no glslangValidator or it refused the kernel") };
    let module = dev.shader_module(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>()).expect("module");
    let (mut host_p, mut p2) = (vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default(), vk::PhysicalDeviceProperties2::default());
    p2.p_next = std::ptr::from_mut(&mut host_p).cast();
    unsafe { dev.instance().get_physical_device_properties2(dev.physical(), &mut p2) };
    let (align, period) = (host_p.min_imported_host_pointer_alignment.max(4096), f64::from(p2.properties.limits.timestamp_period));
    let (layout, stage) = (Layout::new(&dev).expect("layout"), Buf::alloc(&dev, BYTES, 4096, false, true).expect("staging"));
    let bound = Bound::new(&dev, &layout).expect("bound");
    let pipe = Pipeline::compute(&dev, &layout, &module, vk::PipelineCache::null()).expect("pipeline");
    let src_bytes = noise(BYTES as usize);
    let src = Buf::alloc(&dev, BYTES, align, false, false).expect("src");
    let src_host = Buf::alloc(&dev, BYTES, align, true, false).expect("host src");
    unsafe { std::ptr::copy_nonoverlapping(src_bytes.as_ptr(), src_host.host_ptr, src_bytes.len()) };
    unsafe { std::ptr::copy_nonoverlapping(src_bytes.as_ptr(), stage.host_ptr, src_bytes.len()) };
    copy_buf(&dev, stage.buffer, src.buffer, BYTES).expect("src upload");
    let recs = written(groups);
    let used = recs.iter().map(|&r| (u64::from(r) + 1) * REC).max().unwrap_or(0).min(BYTES) as usize;
    let (mut rows, mut bad): (Vec<(&str, usize, f64)>, Vec<String>) = (Vec::new(), Vec::new());
    for (pass, order) in [CASES.to_vec(), CASES.iter().rev().copied().collect()].into_iter().enumerate() {
        for name in order {
            let dst = match make_case(&dev, name, align, slabs) { Ok(d) => d, Err(e) => { bad.push(format!("{name}: {e}")); continue } };
            dst.put(&dev, &stage, &vec![0u8; BYTES as usize]).expect("clear");
            let from = if name.ends_with("<-hostsrc") { src_host.addr } else { src.addr };
            let off = write_compute_parameters(&[(0, from), (1, dst.addr())]);
            let ms = time_dispatch(&dev, &layout, &bound, &pipe, off, groups, period).expect("dispatch");
            let now = dst.get(&dev, &stage, used).expect("readback");
            let wrong = recs.iter().filter(|&&r| { let a = r as usize * REC as usize; now[a..a + 6] != src_bytes[a..a + 6] }).count();
            if wrong != 0 { bad.push(format!("{name}: {wrong} of {} records differ", recs.len())); }
            rows.push((name, pass, ms));
        }
    }
    let ms = |n: &str, p: usize| rows.iter().find(|r| r.0 == n && r.1 == p).map_or(f64::NAN, |r| r.2);
    eprintln!("G19 sparse-window scatter  groups={groups} records={} slabs={slabs} window={} GiB\n  {:<15} {:>9} {:>9} {:>9} {:>10}", recs.len(), caps.clamped_window_bytes(WINDOW) >> 30, "case", "pass 1 ms", "pass 2 ms", "best ms", "vs vram");
    let best = |n: &str| ms(n, 0).min(ms(n, 1));
    for n in CASES { eprintln!("  {n:<15} {:>9.3} {:>9.3} {:>9.3} {:>9.2}x", ms(n, 0), ms(n, 1), best(n), best(n) / best("vram")); }
    let worst = CASES.iter().filter(|n| n.starts_with("tiles-")).map(|n| best(n) / best("vram")).fold(0.0, f64::max);
    let summary = CASES.map(|n| format!("{n} {:.3}", best(n))).join(" | ");
    let verdict = if worst < 1.5 { "tiles are within 1.5x of a dedicated allocation: the cost of a promoted kernel is not the sparse binding" } else { "tiles are slower than a dedicated allocation: a hot GPU-written buffer should get its own VRAM allocation" };
    if bad.is_empty() { say("G19", "PASS", &format!("[{summary}] worst tile case {worst:.2}x vram: {verdict}")); } else { say("G19", "FAIL", &format!("[{summary}] {}", bad.join("; "))); }
    assert!(bad.is_empty(), "{bad:?}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_contiguous_plan_fills_slabs_in_order() {
        let plan = plan_tiles(200, Scatter::Contiguous);
        assert_eq!(plan[0], (0, 0));
        assert_eq!(plan[127], (0, 127));
        assert_eq!(plan[128], (1, 0));
        assert_eq!(slabs_of(&plan), 2);
    }

    #[test]
    fn a_scattered_plan_gives_each_tile_its_own_slab_and_never_repeats_a_slot() {
        let plan = plan_tiles(97, Scatter::PerSlab(97));
        let mut seen = plan.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), 97);
        assert_eq!(slabs_of(&plan), 97);
        assert!(plan.iter().all(|&(_, slot)| (slot as usize) < TILES_PER_SLAB));
        // More tiles than slabs wrap onto later slots of the same slabs, still distinct.
        let wrap = plan_tiles(300, Scatter::PerSlab(100));
        let mut w = wrap.clone();
        w.sort_unstable();
        w.dedup();
        assert_eq!(w.len(), 300);
    }

    #[test]
    fn the_skewed_view_needs_one_tile_more_than_the_aligned_one() {
        let aligned = (BYTES).div_ceil(TILE_SIZE);
        let skewed = (SKEW + BYTES).div_ceil(TILE_SIZE);
        assert_eq!((aligned, skewed), (96, 97));
    }
}
