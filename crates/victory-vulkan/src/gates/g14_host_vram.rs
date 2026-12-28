//! G14: isolate **Host-RAM/PCIe placement** from **SPIR-V guard/translation overhead** on GTA VI's
//! hottest compute shaders (`fa264909039d99a6` `CS_ComputeDerivedLightClusters`, `eed314cee7b7ecba`
//! `CS_Primary_GatherCopy`). Runs native 40-op BDA, guarded `.spv` (`VICTORY_G14_SPV_GUARDED`), and
//! unguarded `.spv` (`VICTORY_G14_SPV_UNGUARDED`) on **Host-RAM** (`mmap` + `VK_EXT_external_memory_host`,
//! `pool=false`) vs strict **`DEVICE_LOCAL` (`!HOST_VISIBLE`, 0 BAR1)**.
//!
//! `scripts/gpu env VICTORY_GATES=G14 cargo nextest run -p victory-vulkan g14_host_vs_vram --no-capture`
//!
//! These are GLSL stand-ins. The same placement question for the *translated* SPIR-V of the two kernels, with
//! each view placed separately, is `g14_real` (`g14_real_module_placement`).

use ash::vk;

use super::{glsl, opted_in, say};
use crate::command::CommandBuffer;
use crate::descriptor::bound::CommandBindState;
use crate::device::Device;
use crate::pipeline::{
    Bound, Layout, PARAMETERS_BINDING, PARAMETERS_SET, PARAMETERS_SLICE_BYTES, POINTER_CHECK_SLOT,
    Pipeline, SAMPLED_SET, TYPED_FORMAT_HIGH_SHIFT, TYPED_FORMAT_LOW_SHIFT, write_compute_parameters,
};
use crate::sanitize::{COUNT_AT, HOT_AT, ImportTable, MAX_ENTRIES, TABLE_BYTES};
use crate::sanitize_publish::{COUNTER_AT, FLAG_AT, HEADER_BYTES, HEAP_BYTES, SLOTS_AT};

pub(super) const VIEW_TAG: u32 = 0x4549_5676; // "vVIE" LE
const DATA_BYTES: u64 = 8 << 20;
pub(super) const TABLE_BUF_BYTES: u64 = 64 << 10;
pub(super) const IMPORT_RANGES: usize = 238;
const HOST_HANDLE: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::from_raw(0x80);
pub(super) const BUF_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw() | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw() | vk::BufferUsageFlags::TRANSFER_SRC.as_raw() | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind { LightClusters, GatherCopy }

impl Kind {
    pub(super) fn from_env() -> Self {
        match std::env::var("VICTORY_G14_KIND").as_deref() {
            Ok("gathercopy" | "eed314ce") => Self::GatherCopy,
            _ => Self::LightClusters,
        }
    }
    pub(super) fn info(self) -> (&'static str, &'static str, u32, u32) {
        match self {
            Self::LightClusters => ("lightclusters(fa264909)", "fa264909039d99a6", 23_400, 5_990_400),
            Self::GatherCopy => ("gathercopy(eed314ce)", "eed314cee7b7ecba", 11_192, 6_291_456),
        }
    }
    pub(super) fn groups(self) -> u32 {
        std::env::var("VICTORY_G14_GROUPS").ok().and_then(|s| s.parse().ok()).unwrap_or(self.info().2)
    }
    fn word24(self, slot: u32) -> u32 {
        match self {
            Self::LightClusters => 4,
            Self::GatherCopy if slot == 9 => 2,
            Self::GatherCopy => 1 | ((48 & 15) << TYPED_FORMAT_LOW_SHIFT) | ((48 >> 4) << TYPED_FORMAT_HIGH_SHIFT),
        }
    }
}

fn baseline_glsl(guarded: bool, reps: u32) -> String {
    // The offsets are the host table's own (`sanitize::{COUNT_AT, HOT_AT, MAX_ENTRIES}`): this
    // shader once hard-coded the 256-entry layout (count at 4096, hot pairs at 4104), read a zero
    // count and zero hot ranges from the real 1024-entry table, and refused every access.
    let check = if guarded {
        format!("bool admits(uint64_t hdr, uint64_t a, uint len) {{
          uint64_t tbl = U64(hdr).u[0], e = a + uint64_t(len); U64 h = U64(tbl + {HOT_AT}ul);
          if ((a >= h.u[0] && e <= h.u[1]) || (a >= h.u[2] && e <= h.u[3])) return true;
          uint n = min(U32(tbl + {COUNT_AT}ul).w[0], {MAX_ENTRIES}u); U64 ent = U64(tbl);
          for (uint i = 0u; i < n; i++) {{ uint64_t b = ent.u[i * 2u], s = ent.u[i * 2u + 1u]; if (a >= b && e <= b + s) return true; }}
          U32(hdr + 12ul).w[0] = 1u; return false;
        }}")
    } else { "bool admits(uint64_t hdr, uint64_t a, uint len) { return a >= 0x10000ul; }".to_owned() };
    format!(
        "#version 460
        #extension GL_EXT_buffer_reference : require
        #extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
        layout(local_size_x = 32) in;
        layout(set = 0, binding = 0) readonly buffer Params {{ uint64_t slots[]; }} params;
        layout(buffer_reference, std430, buffer_reference_align = 4) buffer U32 {{ uint w[]; }};
        layout(buffer_reference, std430, buffer_reference_align = 8) buffer U64 {{ uint64_t u[]; }};
        uint hash40(uint x) {{ x ^= 0x9E3779B9u; for (int i = 0; i < 20; i++) {{ x = x * 1664525u + 1013904223u; x ^= (x >> 13); }} return x | 1u; }}
        {check}
        void main() {{
          uint idx = gl_GlobalInvocationID.x;
          uint64_t hdr = params.slots[62], t0 = params.slots[0], t1 = params.slots[1];
          uint64_t s = (uint64_t(U32(t0).w[5]) << 32) | uint64_t(U32(t0).w[4]);
          uint64_t d = (uint64_t(U32(t1).w[77]) << 32) | uint64_t(U32(t1).w[76]);
          uint n = max(min(U32(t0).w[3], U32(t1).w[75]) >> 2u, 2u);
          for (uint r = 0u; r < {reps}u; r++) {{
            uint off = ((idx * {reps}u + r) * 2u) % (n - 1u);
            uint64_t ra = s + uint64_t(off) * 4ul, wa = d + uint64_t(off) * 4ul;
            uvec2 v = admits(hdr, ra, 8u) ? uvec2(U32(ra).w[0], U32(ra).w[1]) : uvec2(0u);
            v = uvec2(hash40(v.x), hash40(v.y));
            if (admits(hdr, wa, 8u)) {{ U32(wa).w[0] = v.x; U32(wa).w[1] = v.y; }}
          }}
        }}"
    )
}

pub(super) struct Buf { device: ash::Device, pub(super) buffer: vk::Buffer, memory: vk::DeviceMemory, pub(super) addr: u64, pub(super) size: u64, pub(super) host_ptr: *mut u8, mmap_raw: *mut u8, mmap_len: usize }

impl Buf {
    pub(super) fn alloc(dev: &Device, size: u64, align: u64, host_import: bool, host_vis: bool) -> Result<Self, String> {
        let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default().handle_types(HOST_HANDLE);
        let mut binfo = vk::BufferCreateInfo::default().size(size).usage(BUF_USAGE);
        if host_import { binfo.p_next = std::ptr::from_mut(&mut ext_buf).cast(); }
        let buffer = unsafe { dev.device().create_buffer(&binfo, None) }.map_err(|e| e.to_string())?;
        let req = unsafe { dev.device().get_buffer_memory_requirements(buffer) };
        let mprops = unsafe { dev.instance().get_physical_device_memory_properties(dev.physical()) };
        let (mut ptr, mut mmap_raw, mut mmap_len, mut alloc_sz, mut bits) = (std::ptr::null_mut(), std::ptr::null_mut(), 0usize, req.size, req.memory_type_bits);
        if host_import {
            let len = (size as usize).next_multiple_of(align as usize);
            mmap_len = len + align as usize;
            let raw = unsafe { libc::mmap(std::ptr::null_mut(), mmap_len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
            if raw == libc::MAP_FAILED { return Err("mmap failed".into()); }
            mmap_raw = raw.cast();
            ptr = (raw as usize).next_multiple_of(align as usize) as *mut u8;
            for p in (0..len).step_by(4096) { unsafe { ptr.add(p).write_volatile(0) }; }
            let host = ash::ext::external_memory_host::Device::load(dev.instance(), dev.device());
            let mut hprops = vk::MemoryHostPointerPropertiesEXT::default();
            unsafe { (host.fp().get_memory_host_pointer_properties_ext)(dev.device().handle(), HOST_HANDLE, ptr.cast(), &mut hprops) }
                .result().map_err(|e| format!("host props: {e}"))?;
            bits = hprops.memory_type_bits;
            alloc_sz = len as u64;
        }
        let (want, forbid_host) = if host_import || host_vis { (vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT, false) } else { (vk::MemoryPropertyFlags::DEVICE_LOCAL, true) };
        let ty = (0..mprops.memory_type_count)
            .filter(|i| bits & (1 << i) != 0)
            .filter(|i| { let f = mprops.memory_types[*i as usize].property_flags; f.contains(want) && (!forbid_host || !f.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)) })
            .max_by_key(|i| mprops.memory_heaps[mprops.memory_types[*i as usize].heap_index as usize].size)
            .ok_or_else(|| "no matching memory type".to_owned())?;
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut imp = vk::ImportMemoryHostPointerInfoEXT { handle_type: HOST_HANDLE, p_host_pointer: ptr.cast(), ..Default::default() };
        imp.p_next = std::ptr::from_mut(&mut flags).cast();
        let mut alloc = vk::MemoryAllocateInfo::default().allocation_size(alloc_sz).memory_type_index(ty);
        alloc.p_next = if host_import { std::ptr::from_ref(&imp).cast() } else { std::ptr::from_mut(&mut flags).cast() };
        let memory = unsafe { dev.device().allocate_memory(&alloc, None) }.map_err(|e| format!("alloc: {e}"))?;
        unsafe { dev.device().bind_buffer_memory(buffer, memory, 0) }.map_err(|e| e.to_string())?;
        let addr = unsafe { dev.device().get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        if !host_import && host_vis { ptr = unsafe { dev.device().map_memory(memory, 0, size, vk::MemoryMapFlags::empty()) }.map_err(|e| e.to_string())?.cast(); }
        Ok(Self { device: dev.device().clone(), buffer, memory, addr, size, host_ptr: ptr, mmap_raw, mmap_len })
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        unsafe {
            if self.mmap_len == 0 && !self.host_ptr.is_null() { self.device.unmap_memory(self.memory); }
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.memory, None);
            if self.mmap_len > 0 { libc::munmap(self.mmap_raw.cast(), self.mmap_len); }
        }
    }
}

pub(super) fn copy_buf(dev: &Device, src: vk::Buffer, dst: vk::Buffer, size: u64) -> Result<(), String> {
    copy_buf_to(dev, src, dst, 0, size)
}

/// [`copy_buf`] to byte `at` of `dst`.
pub(super) fn copy_buf_to(dev: &Device, src: vk::Buffer, dst: vk::Buffer, at: u64, size: u64) -> Result<(), String> {
    let pool = dev.pool()?;
    let mut cb = pool.buffer()?;
    cb.begin()?;
    unsafe { dev.device().cmd_copy_buffer(cb.raw(), src, dst, &[vk::BufferCopy::default().dst_offset(at).size(size)]) };
    cb.end()?;
    let fence = unsafe { dev.device().create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(|e| e.to_string())?;
    dev.submit(&cb, &[], &[], fence)?;
    unsafe { dev.device().wait_for_fences(&[fence], true, 10_000_000_000) }.map_err(|e| e.to_string())?;
    unsafe { dev.device().destroy_fence(fence, None) };
    Ok(())
}

struct Fixture { data: Vec<Buf>, tables: Vec<Buf>, guard: Buf, staging: Option<Buf>, kind: Kind }
impl Fixture {
    fn new(dev: &Device, kind: Kind, host: bool, align: u64) -> Result<Self, String> {
        let mk = |sz| Buf::alloc(dev, sz, align, host, false);
        let data = (0..4).map(|_| mk(DATA_BYTES)).collect::<Result<Vec<_>, _>>()?;
        let tables = (0..3).map(|_| mk(TABLE_BUF_BYTES)).collect::<Result<Vec<_>, _>>()?;
        let guard = mk(HEAP_BYTES as u64)?;
        let staging = (!host).then(|| Buf::alloc(dev, DATA_BYTES, align, false, true)).transpose()?;
        let f = Self { data, tables, guard, staging, kind };
        f.init(dev)?;
        Ok(f)
    }
    fn write_bytes(&self, dev: &Device, dst: &Buf, bytes: &[u8]) -> Result<(), String> {
        if let Some(st) = &self.staging {
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), st.host_ptr, bytes.len()) };
            return copy_buf(dev, st.buffer, dst.buffer, bytes.len() as u64);
        }
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.host_ptr, bytes.len()) };
        Ok(())
    }
    fn read_bytes(&self, dev: &Device, src: &Buf, dst: &mut [u8]) -> Result<(), String> {
        if let Some(st) = &self.staging {
            copy_buf(dev, src.buffer, st.buffer, dst.len() as u64)?;
            unsafe { std::ptr::copy_nonoverlapping(st.host_ptr, dst.as_mut_ptr(), dst.len()) };
        } else { unsafe { std::ptr::copy_nonoverlapping(src.host_ptr, dst.as_mut_ptr(), dst.len()) }; }
        Ok(())
    }
    fn zero_outputs(&self, dev: &Device) -> Result<(), String> {
        let zeros = vec![0u8; DATA_BYTES as usize];
        self.write_bytes(dev, &self.data[2], &zeros)?;
        self.write_bytes(dev, &self.data[3], &zeros)
    }
    fn init(&self, dev: &Device) -> Result<(), String> {
        let seed: Vec<u32> = (0..DATA_BYTES as usize / 4).map(|i| 0x3F80_0001u32.wrapping_add((i as u32) & 0xFF)).collect();
        self.write_bytes(dev, &self.data[0], bytemuck::cast_slice(&seed))?;
        self.write_bytes(dev, &self.data[1], bytemuck::cast_slice(&seed))?;
        self.zero_outputs(dev)?;
        let view_bytes = self.kind.info().3;
        for (ti, tbuf) in self.tables.iter().enumerate() {
            let mut tbl = vec![0u32; TABLE_BUF_BYTES as usize / 4];
            for slot in 0..256u32 {
                let d_idx = match (ti, slot % 2) {
                    (0, s) => s as usize,
                    (1, 0) => 0,
                    (1, _) => if slot == 9 || slot % 4 == 1 { 2 } else { 3 },
                    (_, 0) => 1,
                    (_, _) => 3,
                };
                let (b, a) = ((slot as usize) * 8, self.data[d_idx].addr);
                tbl[b..b + 7].copy_from_slice(&[VIEW_TAG, slot, 1, view_bytes, a as u32, (a >> 32) as u32, self.kind.word24(slot)]);
            }
            self.write_bytes(dev, tbuf, bytemuck::cast_slice(&tbl))?;
        }
        let mut ranges: Vec<(u64, u64)> = self.data.iter().chain(&self.tables).map(|b| (b.addr, b.size)).collect();
        for i in 0..(IMPORT_RANGES + 16) {
            if ImportTable::of(ranges.iter().copied()).len() >= IMPORT_RANGES { break; }
            let dummy = 0x7000_0000_0000_0000u64 + (i as u64) * 0x0200_0000;
            if !ranges.iter().any(|&(a, s)| dummy < a + s && dummy + 4096 > a) { ranges.push((dummy, 4096)); }
        }
        let table = ImportTable::of(ranges);
        assert!(table.len() <= MAX_ENTRIES && table.dropped() == 0);
        let mut gbytes = vec![0u8; HEAP_BYTES];
        crate::sanitize_publish::put_flat(&mut gbytes, &table.pairs());
        gbytes[0..8].copy_from_slice(&(self.guard.addr + SLOTS_AT as u64).to_le_bytes());
        gbytes[SLOTS_AT..SLOTS_AT + TABLE_BYTES].copy_from_slice(bytemuck::cast_slice(&table.words()));
        self.write_bytes(dev, &self.guard, &gbytes)
    }
    fn reset_and_verify(&self, dev: &Device, reset_only: bool) -> Result<(u32, bool), String> {
        if reset_only {
            let mut hdr = [0u8; 16];
            hdr[0..8].copy_from_slice(&(self.guard.addr + SLOTS_AT as u64).to_le_bytes());
            self.write_bytes(dev, &self.guard, &hdr)?;
            self.zero_outputs(dev)?;
            return Ok((0, false));
        }
        let mut hdr = [0u8; HEADER_BYTES];
        self.read_bytes(dev, &self.guard, &mut hdr)?;
        let cnt = u32::from_le_bytes(hdr[COUNTER_AT..COUNTER_AT + 4].try_into().unwrap());
        let flg = u32::from_le_bytes(hdr[FLAG_AT..FLAG_AT + 4].try_into().unwrap());
        let mut out = vec![0u8; 262_144];
        for buf in [&self.data[2], &self.data[3]] {
            self.read_bytes(dev, buf, &mut out)?;
            if out.iter().any(|&b| b != 0) { return Ok((cnt | flg, true)); }
        }
        Ok((cnt | flg, false))
    }
}

pub(super) fn bind_compute(cb: &CommandBuffer<'_>, bound: &Bound, layout: &Layout, param_off: u32) {
    if bound.uses_descriptor_buffer() {
        assert!(CommandBindState::default().try_record_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout.handle(), &[], &[param_off]));
    } else if bound.uses_push_descriptor() {
        cb.push_descriptor_buffer(vk::PipelineBindPoint::COMPUTE, layout.handle(), PARAMETERS_SET, PARAMETERS_BINDING, bound.parameters_buffer(), u64::from(param_off), PARAMETERS_SLICE_BYTES);
        cb.bind_descriptor_sets(vk::PipelineBindPoint::COMPUTE, layout.handle(), SAMPLED_SET, &[bound.sampled_set().unwrap(), bound.storage_set().unwrap()], &[]);
    } else { cb.bind_descriptor_sets(vk::PipelineBindPoint::COMPUTE, layout.handle(), PARAMETERS_SET, bound.all(), &[param_off]); }
}

/// Dispatches `groups x 1 x 1` of `pipe` seven times with the parameter slice at `param_off`
/// (GPU timestamps around the dispatch only) and returns the median of the last five, in ms.
pub(super) fn time_dispatch(dev: &Device, layout: &Layout, bound: &Bound, pipe: &Pipeline, param_off: u32, groups: u32, period_ns: f64) -> Result<f64, String> {
    let qp = unsafe { dev.device().create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None) }.map_err(|e| e.to_string())?;
    let (pool, fence) = (dev.pool()?, unsafe { dev.device().create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(|e| e.to_string())?);
    let mut times_ms = Vec::with_capacity(5);
    for run in 0..7 {
        let mut cb = pool.buffer()?;
        cb.begin()?;
        unsafe { dev.device().cmd_reset_query_pool(cb.raw(), qp, 0, 2) };
        cb.bind_compute_pipeline(pipe.handle(), layout.handle());
        bind_compute(&cb, bound, layout, param_off);
        unsafe { dev.device().cmd_write_timestamp(cb.raw(), vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0); dev.device().cmd_dispatch(cb.raw(), groups, 1, 1); dev.device().cmd_write_timestamp(cb.raw(), vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1); }
        cb.end()?;
        dev.submit(&cb, &[], &[], fence)?;
        unsafe { dev.device().wait_for_fences(&[fence], true, 10_000_000_000).map_err(|e| e.to_string())?; dev.device().reset_fences(&[fence]).map_err(|e| e.to_string())?; }
        if run >= 2 {
            let mut t = [0u64; 2];
            unsafe { dev.device().get_query_pool_results(qp, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.map_err(|e| e.to_string())?;
            times_ms.push((t[1].saturating_sub(t[0]) as f64 * period_ns) * 1e-6);
        }
    }
    unsafe { dev.device().destroy_fence(fence, None); dev.device().destroy_query_pool(qp, None); }
    times_ms.sort_by(f64::total_cmp);
    Ok(times_ms[2])
}

#[allow(clippy::too_many_arguments)]
fn run_case(dev: &Device, layout: &Layout, bound: &Bound, pipe: &Pipeline, fix: &Fixture, groups: u32, bytes: u64, period_ns: f64) -> Result<(f64, f64, u32, bool), String> {
    let mut words: Vec<(u32, u64)> = (0..16u32).map(|i| (i, fix.tables[(i as usize).min(2)].addr)).collect();
    words.push((POINTER_CHECK_SLOT, fix.guard.addr));
    for (i, p) in [groups * 32, groups, 1, 1, 1920, 1080, fix.kind.info().3, 1].as_chunks::<2>().0.iter().enumerate() {
        words.push((64 + i as u32, u64::from(p[0]) | (u64::from(p[1]) << 32)));
    }
    let param_off = write_compute_parameters(&words);
    fix.reset_and_verify(dev, true)?;
    let med_ms = time_dispatch(dev, layout, bound, pipe, param_off, groups, period_ns)?;
    let (refused, nz) = fix.reset_and_verify(dev, false)?;
    Ok((med_ms, (bytes as f64) / (med_ms * 1e6), refused, nz))
}
fn load_spv(dev: &Device, env: &str, hash: &str, kind: &str, fallback: &str) -> Result<Option<(crate::device::ShaderModule, String)>, String> {
    let cands = [std::env::var(env).ok(), Some(format!("target/loop/g14/{hash}.{kind}.spv")), Some(format!("target/g14/{hash}.{kind}.spv"))];
    if let Some(p) = cands.into_iter().flatten().find(|p| std::path::Path::new(p).is_file()) {
        return Ok(Some((dev.shader_module(&std::fs::read(&p).map_err(|e| format!("{p}: {e}"))?)?, format!("file:{p}"))));
    }
    let Some(words) = glsl(fallback, "comp") else { return Ok(None); };
    Ok(Some((dev.shader_module(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())?, "fallback:glsl".into())))
}
#[test]
fn g14_host_vs_vram_shader_roofline() {
    if !opted_in("G14") { return say("G14", "SKIP", "opt-in: VICTORY_GATES=G14"); }
    let dev = match crate::device::create(c"g14_host_vram", &[]) { Ok(Some(d)) => d, Ok(None) => return say("G14", "SKIP", "no Vulkan device"), Err(e) => panic!("device: {e}") };
    let kind = Kind::from_env();
    let (kname, hash, _, view_bytes) = kind.info();
    let groups = kind.groups();
    let reps = if u64::from(view_bytes) <= u64::from(groups) * 32 * 8 { 1 } else { 2 };
    let Some((m_base, s_base)) = load_spv(&dev, "VICTORY_G14_SPV_NONE", hash, "none", &baseline_glsl(false, reps)).expect("base") else { return say("G14", "SKIP", "no glslangValidator"); };
    let (m_guard, s_guard) = load_spv(&dev, "VICTORY_G14_SPV_GUARDED", hash, "guarded", &baseline_glsl(true, reps)).expect("guarded").expect("glsl");
    let (m_ung, s_ung) = load_spv(&dev, "VICTORY_G14_SPV_UNGUARDED", hash, "unguarded", &baseline_glsl(false, reps)).expect("unguarded").expect("glsl");
    let mut host_p = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
    let mut p2 = vk::PhysicalDeviceProperties2 {
        p_next: std::ptr::from_mut(&mut host_p).cast(),
        ..Default::default()
    };
    unsafe { dev.instance().get_physical_device_properties2(dev.physical(), &mut p2) };
    let (align, period) = (host_p.min_imported_host_pointer_alignment.max(4096), f64::from(p2.properties.limits.timestamp_period));
    let (layout, pipe) = (Layout::new(&dev).expect("layout"), |l: &Layout, m: &_| Pipeline::compute(&dev, l, m, vk::PipelineCache::null()).expect("pipeline"));
    let bound = Bound::new(&dev, &layout).expect("bound");
    let (p_base, p_guard, p_ung) = (pipe(&layout, &m_base), pipe(&layout, &m_guard), pipe(&layout, &m_ung));
    let (host_fix, vram_fix) = (Fixture::new(&dev, kind, true, align).expect("host"), Fixture::new(&dev, kind, false, align).expect("vram"));
    let bytes = 2 * u64::from(view_bytes);
    let (mut rows, mut bad) = (Vec::new(), Vec::new());
    for (label, p, src) in [("baseline", &p_base, &s_base), ("guarded", &p_guard, &s_guard), ("unguarded", &p_ung, &s_ung)] {
        for (place, fix) in [("Host-RAM", &host_fix), ("VRAM-DL", &vram_fix)] {
            let (ms, gbps, refused, nz) = run_case(&dev, &layout, &bound, p, fix, groups, bytes, period).expect("run_case");
            if refused != 0 || !nz { bad.push(format!("{label}/{place}: refused={refused} nonzero={nz}")); }
            rows.push((label, place, ms, gbps, refused, nz, src.as_str()));
        }
    }
    eprintln!("G14 table  kind={kname} groups={groups} bytes={bytes}B\n  {:<10} {:<9} {:>9} {:>8} {:>8} {:>3}  src", "shader", "place", "ms", "GB/s", "refused", "nz");
    for (l, p, ms, g, r, nz, src) in &rows { eprintln!("  {l:<10} {p:<9} {ms:>9.3} {g:>8.1} {r:>8} {:>3}  {src}", u8::from(*nz)); }
    let ratio = |l: &str| { let t = |p: &str| rows.iter().find(|r| r.0 == l && r.1 == p).map_or(f64::NAN, |r| r.2); t("Host-RAM") / t("VRAM-DL") };
    let summary = format!("[kind={kname} groups={groups} host/vram x{:.1} baseline, x{:.1} guarded, x{:.1} unguarded]", ratio("baseline"), ratio("guarded"), ratio("unguarded"));
    if bad.is_empty() { say("G14", "PASS", &summary); } else { say("G14", "FAIL", &format!("{summary} {}", bad.join("; "))); }
    assert!(bad.is_empty(), "guarded/zero-output cases: {bad:?}");
}
#[test]
fn g14_table_and_descriptor_layout() {
    let mut ranges = vec![(0x1_0000_0000u64, DATA_BYTES), (0x1_0100_0000, DATA_BYTES)];
    for i in 0..236u64 { ranges.push((0x7000_0000_0000_0000 + i * 0x0200_0000, 4096)); }
    let t = ImportTable::of(ranges);
    assert_eq!((t.len(), t.dropped()), (238, 0));
    assert!(t.contains(0x1_0000_0000, DATA_BYTES));
    assert_eq!((Kind::GatherCopy.word24(8), Kind::LightClusters.word24(0)), (0x0300_0001, 4));
}

/// What the guarded GLSL does with the table, line for line, over the words `ImportTable` publishes.
#[cfg(test)]
fn glsl_admits(words: &[u32], a: u64, len: u64) -> bool {
    let q = |at: usize| u64::from(words[at / 4]) | (u64::from(words[at / 4 + 1]) << 32);
    let e = a + len;
    if (a >= q(HOT_AT) && e <= q(HOT_AT + 8)) || (a >= q(HOT_AT + 16) && e <= q(HOT_AT + 24)) { return true; }
    (0..(words[COUNT_AT / 4] as usize).min(MAX_ENTRIES)).any(|i| { let (b, s) = (q(i * 16), q(i * 16 + 8)); a >= b && e <= b + s })
}

/// The guarded stand-in once refused everything (it read the count at 4096 and the hot ranges at 4104 of a table
/// that keeps them at `COUNT_AT` / `HOT_AT`): host-RAM views at host-like addresses must be admitted, a straddle
/// across two imports and an address in a gap refused.
#[test]
fn g14_guarded_glsl_admits_the_fixtures_ranges() {
    let (a, b) = (0x7f12_3456_7000u64, 0x7f12_3556_7000u64);
    let mut ranges = vec![(a, DATA_BYTES), (b, DATA_BYTES), (0x7f12_0000_0000, TABLE_BUF_BYTES)];
    for i in 0..235u64 { ranges.push((0x7000_0000_0000_0000 + i * 0x0200_0000, 4096)); }
    let t = ImportTable::of(ranges);
    let w = t.words();
    assert_eq!(w[COUNT_AT / 4] as usize, t.len());
    assert!(glsl_admits(&w, a + 4, 8) && glsl_admits(&w, b + DATA_BYTES - 8, 8) && glsl_admits(&w, 0x7f12_0000_0000 + 64, 8), "widest two (hot) and a scanned range");
    assert!(glsl_admits(&w, 0x7000_0000_0000_0000 + 0x0200_0000 * 3 + 8, 8), "a scanned range past the first 256 entries' worth of layout");
    assert!(!glsl_admits(&w, a + DATA_BYTES - 4, 8) && !glsl_admits(&w, a + DATA_BYTES + 4096, 8), "straddle and gap");
    let src = baseline_glsl(true, 1);
    for want in [format!("tbl + {COUNT_AT}ul"), format!("tbl + {HOT_AT}ul"), format!("{MAX_ENTRIES}u")] { assert!(src.contains(&want), "{want}"); }
    // With glslangValidator on PATH both flavours must compile (the gate would otherwise run a different shader).
    if std::process::Command::new("glslangValidator").arg("--version").output().is_ok() {
        assert!(glsl(&src, "comp").is_some() && glsl(&baseline_glsl(false, 2), "comp").is_some(), "stand-ins compile");
    }
}
