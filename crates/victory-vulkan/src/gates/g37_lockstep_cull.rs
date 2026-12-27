//! G37: lockstep culling across 14 views vs the title's per-view serial order.
//!
//! Each view runs `clear (43dfbbb9) -> init_args (11be6dc9) -> cull (5c2aea34 +
//! e72257ea, no barrier between them) -> alloc (947e0722) -> meshlets (682e3ecc,
//! indirect) -> reinit_args (11be6dc9) -> pack (93f41452)` with the exact
//! `PipelineStageFlags2` barriers recorded by `command::record::enhanced`
//! (`ALL_SHADING` / `DRAW_INDIRECT` / `COMPUTE_SHADER`).
//!
//! Serial order emits 8 barriers per view (112 total for 14 views). Lockstep
//! runs step `k` of all views back-to-back with one barrier per step (8 total).
//! Grouped lockstep (e.g. w301's 9+3+2) emits one set of 8 barriers per run.
//!
//! `scripts/gpu env VICTORY_GATES=G37 cargo nextest run -p victory-vulkan g37_lockstep --no-capture`
//! CPU validation (no device, no `VICTORY_GATES`):
//! `cargo nextest run -p victory-vulkan g37_cpu`

use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};

use super::g13_dispatch_cost::timed;
use super::{Gate, glsl, say};

const VIEWS: usize = 14;
const ROUNDS: usize = 5;
const SYS_BYTES: u64 = 16 * 1024;
const VRAM_BYTES: u64 = 2 * 1024 * 1024;
const SHARED_COUNTER_WORD: u32 = 64;
const SHARED_ALLOC_WORD: u32 = 128;
const PACK_FLAGS_BASE: u32 = 192;
const CLEAR_BASE: u32 = 512;
const MESH_OUT_BASE: u32 = 0;
const MESH_OUT_MASK: u32 = (256 * 1024) - 1;
const PACK_OUT_BASE: u32 = 256 * 1024;

/// w301 V00..V13 direct dispatch group counts (`clear`/`alloc`, `prop`, `tree`, `pack`).
const CLEAR_GROUPS: [u32; VIEWS] = [20, 2, 2, 4, 4, 4, 5, 5, 12, 2, 7, 7, 10, 3];
const PROP_GROUPS: [u32; VIEWS] = [150, 6, 4, 31, 20, 26, 37, 55, 56, 25, 83, 84, 91, 25];
const TREE_GROUPS: [u32; VIEWS] = [80, 6, 8, 12, 23, 27, 29, 22, 74, 4, 37, 39, 55, 15];
const PACK_GROUPS: [u32; VIEWS] = [4, 1, 1, 1, 1, 1, 1, 1, 3, 1, 2, 2, 2, 1];

/// Dead threshold in ms/frame: below this saving the cross-submission reorder is not worth the risk.
pub(crate) const DEAD_THRESHOLD_MS: f64 = 0.15;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Clear,
    InitArgs,
    Cull,
    Alloc,
    Meshlets,
    ReinitArgs,
    Pack,
}

const STAGES: [Stage; 7] = [
    Stage::Clear,
    Stage::InitArgs,
    Stage::Cull,
    Stage::Alloc,
    Stage::Meshlets,
    Stage::ReinitArgs,
    Stage::Pack,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kernel {
    Clear,
    InitArgs,
    CullProp,
    CullTree,
    Alloc,
    Meshlets,
    Pack,
}

const KERNELS: [Kernel; 7] = [
    Kernel::Clear,
    Kernel::InitArgs,
    Kernel::CullProp,
    Kernel::CullTree,
    Kernel::Alloc,
    Kernel::Meshlets,
    Kernel::Pack,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BarrierSpec {
    src_stage: S,
    dst_stage: S,
    src_access: A,
    dst_access: A,
}

const ALL_SHADING: S = S::from_raw(
    S::VERTEX_ATTRIBUTE_INPUT.as_raw()
        | S::PRE_RASTERIZATION_SHADERS.as_raw()
        | S::FRAGMENT_SHADER.as_raw()
        | S::COMPUTE_SHADER.as_raw(),
);

/// Exact barrier masks emitted by `command::record::enhanced` for w301's culling chain.
fn entry_barrier() -> BarrierSpec {
    // B 0x6000000882 0x6000000882
    BarrierSpec {
        src_stage: ALL_SHADING | S::DRAW_INDIRECT,
        dst_stage: ALL_SHADING | S::DRAW_INDIRECT,
        src_access: A::SHADER_WRITE,
        dst_access: A::SHADER_READ | A::SHADER_WRITE | A::INDIRECT_COMMAND_READ,
    }
}

fn barrier_after(stage: Stage) -> BarrierSpec {
    match stage {
        // B 0x6000000880 0x802 (before 682e3ecc indirect dispatch)
        Stage::Alloc => BarrierSpec {
            src_stage: ALL_SHADING,
            dst_stage: S::COMPUTE_SHADER | S::DRAW_INDIRECT,
            src_access: A::SHADER_WRITE,
            dst_access: A::SHADER_READ | A::SHADER_WRITE | A::INDIRECT_COMMAND_READ,
        },
        // B 0x2 0x6000000880 (after 682e3ecc indirect dispatch)
        Stage::Meshlets => BarrierSpec {
            src_stage: S::DRAW_INDIRECT,
            dst_stage: ALL_SHADING,
            src_access: A::NONE,
            dst_access: A::SHADER_READ | A::SHADER_WRITE,
        },
        // B 0x6000000880 0x6000000882 (all other step barriers)
        Stage::Clear | Stage::InitArgs | Stage::Cull | Stage::ReinitArgs | Stage::Pack => BarrierSpec {
            src_stage: ALL_SHADING,
            dst_stage: ALL_SHADING | S::DRAW_INDIRECT,
            src_access: A::SHADER_WRITE,
            dst_access: A::SHADER_READ | A::SHADER_WRITE | A::INDIRECT_COMMAND_READ,
        },
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Barrier(BarrierSpec),
    Dispatch { kernel: Kernel, view: usize, groups: u32 },
    DispatchIndirect { kernel: Kernel, view: usize },
}

fn emit_stage_view(out: &mut Vec<Op>, stage: Stage, view: usize) {
    match stage {
        Stage::Clear => out.push(Op::Dispatch { kernel: Kernel::Clear, view, groups: CLEAR_GROUPS[view] }),
        Stage::InitArgs | Stage::ReinitArgs => out.push(Op::Dispatch { kernel: Kernel::InitArgs, view, groups: 1 }),
        Stage::Cull => {
            out.push(Op::Dispatch { kernel: Kernel::CullProp, view, groups: PROP_GROUPS[view] });
            out.push(Op::Dispatch { kernel: Kernel::CullTree, view, groups: TREE_GROUPS[view] });
        }
        Stage::Alloc => out.push(Op::Dispatch { kernel: Kernel::Alloc, view, groups: CLEAR_GROUPS[view] }),
        Stage::Meshlets => out.push(Op::DispatchIndirect { kernel: Kernel::Meshlets, view }),
        Stage::Pack => out.push(Op::Dispatch { kernel: Kernel::Pack, view, groups: PACK_GROUPS[view] }),
    }
}

/// Title's per-view serial order: each view runs all 7 steps with its own 8 barriers.
fn serial_plan(views: usize) -> Vec<Op> {
    let mut out = Vec::with_capacity(views * 16);
    for v in 0..views {
        out.push(Op::Barrier(entry_barrier()));
        for stage in STAGES {
            emit_stage_view(&mut out, stage, v);
            out.push(Op::Barrier(barrier_after(stage)));
        }
    }
    out
}

/// Lockstep order across contiguous runs (e.g. `&[14]` or w301's `&[9, 3, 2]`).
fn grouped_plan(runs: &[usize]) -> Vec<Op> {
    let mut out = Vec::new();
    let mut base = 0;
    for &len in runs {
        out.push(Op::Barrier(entry_barrier()));
        for stage in STAGES {
            for v in base..base + len {
                emit_stage_view(&mut out, stage, v);
            }
            out.push(Op::Barrier(barrier_after(stage)));
        }
        base += len;
    }
    out
}

fn kernel_source(k: Kernel) -> String {
    let header = format!(
        "#version 460\n\
         #extension GL_EXT_buffer_reference : require\n\
         #extension GL_EXT_shader_explicit_arithmetic_types_int64 : require\n\
         layout(local_size_x = 64) in;\n\
         layout(buffer_reference, std430, buffer_reference_align = 4) buffer Words {{ uint w[]; }};\n\
         layout(push_constant) uniform P {{ Words sys; Words vram; uint view; uint salt; }} p;\n"
    );
    let body = match k {
        // ~20 insns, ~24 regs: zeroes per-view clear offsets.
        Kernel::Clear => format!(
            "void main() {{\n\
             uint wg = gl_WorkGroupID.x, lid = gl_LocalInvocationIndex;\n\
             if (lid == 0u) p.sys.w[{CLEAR_BASE}u + p.view * 64u + (wg & 63u)] = 0u;\n\
             }}\n"
        ),
        // ~20 insns, ~24 regs: initializes indirect args [0, 1, 1, 0] in system memory.
        Kernel::InitArgs => "void main() {\n\
             if (gl_LocalInvocationIndex == 0u) {\n\
               uint b = p.view * 4u;\n\
               p.sys.w[b] = 0u; p.sys.w[b + 1u] = 1u; p.sys.w[b + 2u] = 1u; p.sys.w[b + 3u] = 0u;\n\
             }\n}\n".to_owned(),
        // ~350-500 insns, ~96-128 regs: live state across runtime-bounded loop + contended system atomics.
        Kernel::CullProp => format!(
            "void main() {{\n\
             uint g = gl_WorkGroupID.x, lid = gl_LocalInvocationIndex;\n\
             uint x = g ^ lid ^ p.salt ^ p.sys.w[{CLEAR_BASE}u + p.view * 64u + (g & 63u)];\n\
             uint s0=x+1u,s1=x+3u,s2=x+5u,s3=x+7u,s4=x+9u,s5=x+11u,s6=x+13u,s7=x+15u;\n\
             uint s8=x+17u,s9=x+19u,s10=x+21u,s11=x+23u;\n\
             uint trips = 4u + (p.salt & 3u);\n\
             for (uint i = 0u; i < trips; ++i) {{\n\
               s0 = (s0 ^ s11) * 1664525u + 1013904223u; s1 += s0 ^ (s2 << 3);\n\
               s2 = (s2 ^ s1) * 2246822519u + i; s3 += s2 ^ (s4 >> 2);\n\
               s4 = (s4 ^ s3) * 3266489917u + s5; s5 += s4 ^ (s6 << 5);\n\
               s6 = (s6 ^ s5) * 668265263u + s7; s7 += s6 ^ (s8 >> 3);\n\
               s8 = (s8 ^ s7) * 374761393u + s9; s9 += s8 ^ (s10 << 1);\n\
               s10 = (s10 ^ s9) * 1664525u + s11; s11 += s10 ^ (s0 >> 4);\n\
             }}\n\
             uint acc = s0^s1^s2^s3^s4^s5^s6^s7^s8^s9^s10^s11;\n\
             if (lid == 0u) {{\n\
               atomicAdd(p.sys.w[p.view * 4u], 1u);\n\
               atomicAdd(p.sys.w[{SHARED_COUNTER_WORD}u], 1u);\n\
               p.vram.w[({MESH_OUT_BASE}u + (p.view * 256u + g)) & {MESH_OUT_MASK}u] = acc;\n\
             }}\n\
             }}\n"
        ),
        // ~450-600 insns, ~112-168 regs: slightly wider live state than CullProp.
        Kernel::CullTree => format!(
            "void main() {{\n\
             uint g = gl_WorkGroupID.x, lid = gl_LocalInvocationIndex;\n\
             uint x = g ^ lid ^ p.salt ^ p.sys.w[{CLEAR_BASE}u + p.view * 64u + (g & 63u)];\n\
             uint s0=x+1u,s1=x+2u,s2=x+4u,s3=x+6u,s4=x+8u,s5=x+10u,s6=x+12u,s7=x+14u;\n\
             uint s8=x+16u,s9=x+18u,s10=x+20u,s11=x+22u,s12=x+24u,s13=x+26u,s14=x+28u,s15=x+30u;\n\
             uint trips = 5u + (p.salt & 3u);\n\
             for (uint i = 0u; i < trips; ++i) {{\n\
               s0 = (s0 ^ s15) * 1664525u + s1; s1 = (s1 + s0) ^ (s2 << 3);\n\
               s2 = (s2 ^ s1) * 2246822519u + s3; s3 = (s3 + s2) ^ (s4 >> 2);\n\
               s4 = (s4 ^ s3) * 3266489917u + s5; s5 = (s5 + s4) ^ (s6 << 5);\n\
               s6 = (s6 ^ s5) * 668265263u + s7; s7 = (s7 + s6) ^ (s8 >> 3);\n\
               s8 = (s8 ^ s7) * 374761393u + s9; s9 = (s9 + s8) ^ (s10 << 1);\n\
               s10 = (s10 ^ s9) * 1664525u + s11; s11 = (s11 + s10) ^ (s12 >> 4);\n\
               s12 = (s12 ^ s11) * 2246822519u + s13; s13 = (s13 + s12) ^ (s14 << 2);\n\
               s14 = (s14 ^ s13) * 3266489917u + s15; s15 = (s15 + s14) ^ (s0 >> 1) + i;\n\
             }}\n\
             uint acc = s0^s1^s2^s3^s4^s5^s6^s7^s8^s9^s10^s11^s12^s13^s14^s15;\n\
             if (lid == 0u) {{\n\
               atomicAdd(p.sys.w[p.view * 4u], 1u);\n\
               atomicAdd(p.sys.w[{SHARED_COUNTER_WORD}u], 1u);\n\
               p.vram.w[({MESH_OUT_BASE}u + (p.view * 256u + g)) & {MESH_OUT_MASK}u] = acc;\n\
             }}\n\
             }}\n"
        ),
        // ~40-80 insns, ~32-48 regs: contended 4B allocator + writes bounded indirect args.
        Kernel::Alloc => format!(
            "void main() {{\n\
             uint g = gl_WorkGroupID.x, lid = gl_LocalInvocationIndex;\n\
             if (lid == 0u) {{\n\
               uint off = atomicAdd(p.sys.w[{SHARED_ALLOC_WORD}u], 1u);\n\
               p.sys.w[{CLEAR_BASE}u + p.view * 64u + (g & 63u)] = off;\n\
               if (g == 0u) {{\n\
                 uint raw = p.sys.w[p.view * 4u];\n\
                 uint gx = clamp((raw + 31u) / 32u, 1u, 8u);\n\
                 p.sys.w[p.view * 4u] = gx;\n\
                 p.sys.w[p.view * 4u + 1u] = 1u;\n\
                 p.sys.w[p.view * 4u + 2u] = 1u;\n\
               }}\n\
             }}\n\
             }}\n"
        ),
        // ~180-300 insns, ~56-88 regs: indirect meshlet cull + 2 sub-dword RMW atomics.
        Kernel::Meshlets => format!(
            "void main() {{\n\
             uint g = gl_WorkGroupID.x, lid = gl_LocalInvocationIndex;\n\
             uint base = p.sys.w[{CLEAR_BASE}u + p.view * 64u];\n\
             uint x = base ^ g ^ lid ^ p.salt;\n\
             uint a=x+1u,b=x+7u,c=x+13u,d=x+19u,e=x+29u,f=x+37u;\n\
             uint trips = 3u + (p.salt & 3u);\n\
             for (uint i = 0u; i < trips; ++i) {{\n\
               a = a * 1664525u + b; b ^= (a >> 3) + c; c = c * 2246822519u + d;\n\
               d ^= (c << 2) + e; e = e * 3266489917u + f; f ^= (e >> 4) + a + i;\n\
             }}\n\
             uint acc = a ^ b ^ c ^ d ^ e ^ f;\n\
             if (lid == 0u) {{\n\
               p.vram.w[({MESH_OUT_BASE}u + ((base + p.view * 128u + g) & {MESH_OUT_MASK}u))] = acc;\n\
               uint fi = {PACK_FLAGS_BASE}u + p.view * 16u + 15u;\n\
               atomicAnd(p.sys.w[fi], 0xffff00ffu);\n\
               atomicOr(p.sys.w[fi], (acc & 0xffu) << 8u);\n\
             }}\n\
             }}\n"
        ),
        // ~60-140 insns, ~32-56 regs: packs output + 2 RMW atomics in system memory.
        Kernel::Pack => format!(
            "void main() {{\n\
             uint g = gl_WorkGroupID.x, lid = gl_LocalInvocationIndex;\n\
             uint v = p.vram.w[({MESH_OUT_BASE}u + (p.view * 256u + g)) & {MESH_OUT_MASK}u];\n\
             uint x = v ^ lid ^ p.salt;\n\
             for (uint i = 0u; i < 2u; ++i) x = x * 1664525u + 1013904223u;\n\
             if (lid == 0u) {{\n\
               p.vram.w[{PACK_OUT_BASE}u + p.view * 16u + (g & 15u)] = x;\n\
               uint idx = {PACK_FLAGS_BASE}u + p.view * 16u + (g & 15u);\n\
               atomicAnd(p.sys.w[idx], 0xffffff00u);\n\
               atomicOr(p.sys.w[idx], x & 0xffu);\n\
             }}\n\
             }}\n"
        ),
    };
    format!("{header}{body}")
}

/// Checks whether two adjacent views can be merged in lockstep (CPU preconditions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MergeCheck {
    pub(crate) has_intervening_barrier_hazard: bool,
    pub(crate) indirect_args_disjoint: bool,
    pub(crate) no_value_wait_between: bool,
    pub(crate) pool_subranges_disjoint: bool,
    pub(crate) shared_alloc_cannot_overflow: bool,
}

impl MergeCheck {
    pub(crate) fn can_merge(self) -> bool {
        !self.has_intervening_barrier_hazard
            && self.indirect_args_disjoint
            && self.no_value_wait_between
            && self.pool_subranges_disjoint
            && self.shared_alloc_cannot_overflow
    }
}

fn saving_per_frame_ms(serial_us: f64, lockstep_us: f64) -> f64 {
    (serial_us - lockstep_us) / 1000.0
}

#[test]
fn g37_lockstep_cull() {
    let Some(g) = Gate::open("G37", &[]) else { return };
    let Some(words) = KERNELS.iter().map(|&k| glsl(&kernel_source(k), "comp")).collect::<Option<Vec<_>>>() else {
        return say("G37", "SKIP", "no glslangValidator");
    };
    // SAFETY: a plain properties query on the gate's adapter.
    let period = f64::from(unsafe { g.instance.get_physical_device_properties(g.physical) }.limits.timestamp_period);
    let pipes: Vec<_> = words.iter().map(|w| g.compute(w, 24, &[], None)).collect();
    let sys_usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::INDIRECT_BUFFER
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let sys_props = vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT
        | vk::MemoryPropertyFlags::HOST_CACHED;
    let (sys_buf, sys_mem) = g.buffer_with_memory(SYS_BYTES, sys_usage, sys_props);
    let (vram_buf, vram_mem) = g.buffer_with_memory(
        VRAM_BYTES,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    );
    // SAFETY: fresh host-visible allocation of `SYS_BYTES`; stays mapped until cleanup.
    let sys_ptr = unsafe {
        let p = g.device.map_memory(sys_mem, 0, SYS_BYTES, vk::MemoryMapFlags::empty()).expect("map").cast::<u32>();
        p.cast::<u8>().write_bytes(0, SYS_BYTES as usize);
        p
    };
    let (sys_addr, vram_addr) = (g.address(sys_buf), g.address(vram_buf));
    let expected_cull: u32 = PROP_GROUPS.iter().chain(&TREE_GROUPS).sum();
    let expected_alloc: u32 = CLEAR_GROUPS.iter().sum();

    let emit_ops = |cb: vk::CommandBuffer, ops: &[Op]| {
        let mut bound: Option<usize> = None;
        for &op in ops {
            match op {
                Op::Barrier(b) => {
                    let mb = [vk::MemoryBarrier2::default()
                        .src_stage_mask(b.src_stage)
                        .dst_stage_mask(b.dst_stage)
                        .src_access_mask(b.src_access)
                        .dst_access_mask(b.dst_access)];
                    let dep = vk::DependencyInfo::default().memory_barriers(&mb);
                    // SAFETY: live command buffer outside a render pass; `mb` outlives the call.
                    unsafe { g.device.cmd_pipeline_barrier2(cb, &dep) };
                }
                Op::Dispatch { kernel, view, groups } => {
                    let k = kernel as usize;
                    let (pipe, layout) = pipes[k];
                    let mut push = [0u8; 24];
                    push[0..8].copy_from_slice(&sys_addr.to_ne_bytes());
                    push[8..16].copy_from_slice(&vram_addr.to_ne_bytes());
                    push[16..20].copy_from_slice(&(view as u32).to_ne_bytes());
                    push[20..24].copy_from_slice(&0x1357u32.to_ne_bytes());
                    // SAFETY: live pipeline/layout with 24-byte compute push range.
                    unsafe {
                        if bound != Some(k) {
                            g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                            bound = Some(k);
                        }
                        g.device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                        g.device.cmd_dispatch(cb, groups, 1, 1);
                    }
                }
                Op::DispatchIndirect { kernel, view } => {
                    let k = kernel as usize;
                    let (pipe, layout) = pipes[k];
                    let mut push = [0u8; 24];
                    push[0..8].copy_from_slice(&sys_addr.to_ne_bytes());
                    push[8..16].copy_from_slice(&vram_addr.to_ne_bytes());
                    push[16..20].copy_from_slice(&(view as u32).to_ne_bytes());
                    push[20..24].copy_from_slice(&0x1357u32.to_ne_bytes());
                    // SAFETY: `sys_buf` has `INDIRECT_BUFFER` and holds valid `[1..=8, 1, 1]` written by `Alloc`.
                    unsafe {
                        if bound != Some(k) {
                            g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                            bound = Some(k);
                        }
                        g.device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                        g.device.cmd_dispatch_indirect(cb, sys_buf, (view * 16) as u64);
                    }
                }
            }
        }
    };

    let serial = serial_plan(VIEWS);
    let lockstep = grouped_plan(&[VIEWS]);
    let w301_grouped = grouped_plan(&[9, 3, 2]);
    let none = timed(&g, period, &|_| {});

    let measure = |label: &str, ops: &[Op]| -> (f64, u32, u32) {
        // SAFETY: host-visible mapped buffer; submissions below are waited for before reading.
        let before_cull = unsafe { sys_ptr.add(SHARED_COUNTER_WORD as usize).read_volatile() };
        let before_alloc = unsafe { sys_ptr.add(SHARED_ALLOC_WORD as usize).read_volatile() };
        let mut samples = Vec::with_capacity(ROUNDS);
        for _ in 0..ROUNDS {
            let ns = timed(&g, period, &|cb| emit_ops(cb, ops));
            samples.push((ns - none).max(0.0) / 1000.0);
        }
        samples.sort_by(f64::total_cmp);
        let after_cull = unsafe { sys_ptr.add(SHARED_COUNTER_WORD as usize).read_volatile() };
        let after_alloc = unsafe { sys_ptr.add(SHARED_ALLOC_WORD as usize).read_volatile() };
        let dc = after_cull.wrapping_sub(before_cull);
        let da = after_alloc.wrapping_sub(before_alloc);
        let med = samples[ROUNDS / 2];
        let bars = ops.iter().filter(|o| matches!(o, Op::Barrier(_))).count();
        say(
            "G37",
            "INFO",
            &format!("{label:<14} {med:7.1} us [{:.1}..{:.1}]  barriers={bars:>3}  cull={dc} alloc={da}", samples[0], samples[ROUNDS - 1]),
        );
        (med, dc, da)
    };

    // Warmup both plans once before timing.
    let _ = g.submit_wait(|cb| emit_ops(cb, &serial));
    let _ = g.submit_wait(|cb| emit_ops(cb, &lockstep));

    let (serial_us, sc, sa) = measure("serial-14", &serial);
    let (lockstep_us, lc, la) = measure("lockstep-14", &lockstep);
    let (grouped_us, gc, ga) = measure("grouped-9+3+2", &w301_grouped);

    let ok = sc > 0
        && sc % expected_cull == 0
        && sa > 0
        && sa % expected_alloc == 0
        && lc > 0
        && lc % expected_cull == 0
        && la > 0
        && la % expected_alloc == 0
        && gc > 0
        && gc % expected_cull == 0
        && ga > 0
        && ga % expected_alloc == 0;

    // SAFETY: every submission using these objects has completed.
    unsafe {
        g.device.unmap_memory(sys_mem);
        g.device.destroy_buffer(sys_buf, None);
        g.device.free_memory(sys_mem, None);
        g.device.destroy_buffer(vram_buf, None);
        g.device.free_memory(vram_mem, None);
        for (p, l) in pipes {
            g.device.destroy_pipeline(p, None);
            g.device.destroy_pipeline_layout(l, None);
        }
    }

    let save_ms = saving_per_frame_ms(serial_us, lockstep_us);
    let grouped_save_ms = saving_per_frame_ms(serial_us, grouped_us);
    say(
        "G37",
        if ok { "PASS" } else { "FAIL" },
        &format!(
            "serial={serial_us:.1}us lockstep={lockstep_us:.1}us saving={save_ms:+.3}ms/frame (grouped-9+3+2={grouped_us:.1}us {grouped_save_ms:+.3}ms/frame dead<{DEAD_THRESHOLD_MS:.2}ms)"
        ),
    );
}

#[test]
fn g37_cpu_plans_and_preconditions() {
    let serial = serial_plan(VIEWS);
    let lockstep = grouped_plan(&[VIEWS]);
    let w301 = grouped_plan(&[9, 3, 2]);
    let count = |ops: &[Op], pred: fn(&Op) -> bool| ops.iter().filter(|o| pred(o)).count();
    let is_bar = |o: &Op| matches!(o, Op::Barrier(_));
    let is_disp = |o: &Op| matches!(o, Op::Dispatch { .. } | Op::DispatchIndirect { .. });

    assert_eq!(count(&serial, is_bar), VIEWS * 8);
    assert_eq!(count(&lockstep, is_bar), 8);
    assert_eq!(count(&w301, is_bar), 24);
    assert_eq!(count(&serial, is_disp), VIEWS * 8);
    assert_eq!(count(&lockstep, is_disp), VIEWS * 8);
    assert_eq!(count(&w301, is_disp), VIEWS * 8);

    // Every view must preserve strict step order and contain one indirect meshlet dispatch.
    for ops in [&serial, &lockstep, &w301] {
        let mut step_seen = vec![0usize; VIEWS];
        let mut indirect = 0usize;
        for op in ops {
            match *op {
                Op::Dispatch { kernel, view, .. } => {
                    let s = match kernel {
                        Kernel::Clear => 0,
                        Kernel::InitArgs if step_seen[view] < 4 => 1,
                        Kernel::CullProp | Kernel::CullTree => 2,
                        Kernel::Alloc => 3,
                        Kernel::InitArgs => 5,
                        Kernel::Pack => 6,
                        Kernel::Meshlets => panic!("meshlets must be indirect"),
                    };
                    assert!(s >= step_seen[view], "out-of-order step {s} after {}", step_seen[view]);
                    step_seen[view] = s;
                }
                Op::DispatchIndirect { kernel, view } => {
                    assert_eq!(kernel, Kernel::Meshlets);
                    assert_eq!(step_seen[view], 3);
                    step_seen[view] = 4;
                    indirect += 1;
                }
                Op::Barrier(_) => {}
            }
        }
        assert_eq!(indirect, VIEWS);
        assert!(step_seen.iter().all(|&s| s == 6));
    }

    // Exact barrier shapes match w301 (`ALL_SHADING` / `DRAW_INDIRECT` / `COMPUTE_SHADER`).
    assert_eq!(barrier_after(Stage::Alloc).dst_stage, S::COMPUTE_SHADER | S::DRAW_INDIRECT);
    assert_eq!(barrier_after(Stage::Meshlets).src_stage, S::DRAW_INDIRECT);
    assert_eq!(barrier_after(Stage::Meshlets).src_access, A::NONE);
    assert!(barrier_after(Stage::Cull).dst_stage.contains(ALL_SHADING | S::DRAW_INDIRECT));

    // Preconditions: w301 fails without pool proof and without allocator overflow proof.
    let base = MergeCheck {
        has_intervening_barrier_hazard: false,
        indirect_args_disjoint: true,
        no_value_wait_between: true,
        pool_subranges_disjoint: true,
        shared_alloc_cannot_overflow: true,
    };
    assert!(base.can_merge());
    assert!(!MergeCheck { pool_subranges_disjoint: false, ..base }.can_merge());
    assert!(!MergeCheck { shared_alloc_cannot_overflow: false, ..base }.can_merge());
    assert!(!MergeCheck { indirect_args_disjoint: false, ..base }.can_merge());
    assert!(!MergeCheck { no_value_wait_between: false, ..base }.can_merge());
    assert!(!MergeCheck { has_intervening_barrier_hazard: true, ..base }.can_merge());
    assert!((saving_per_frame_ms(1200.0, 750.0) - 0.45).abs() < 1e-9);
}

#[test]
fn g37_cpu_spirv_val() {
    use std::process::Command;
    for &k in &KERNELS {
        let Some(words) = glsl(&kernel_source(k), "comp") else {
            return say("G37-cpu", "SKIP", "no glslangValidator");
        };
        let path = std::env::temp_dir().join(format!("victory-g37-{}-{k:?}.spv", std::process::id()));
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&path, bytes).expect("write spv");
        let out = Command::new("spirv-val").args(["--target-env", "vulkan1.4"]).arg(&path).output();
        let _ = std::fs::remove_file(&path);
        match out {
            Ok(done) => assert!(
                done.status.success(),
                "spirv-val rejected {k:?}:\n{}\n{}",
                String::from_utf8_lossy(&done.stdout),
                String::from_utf8_lossy(&done.stderr)
            ),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return say("G37-cpu", "SKIP", "no spirv-val");
            }
            Err(e) => panic!("spirv-val failed to launch: {e}"),
        }
    }
}
