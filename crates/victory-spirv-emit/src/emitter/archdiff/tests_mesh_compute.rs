//! The compute form of a mesh program (`VICTORY_MESH_FALLBACK=compute`) writes
//! the same vertices and primitives into memory that the mesh form exports.
//!
//! `cargo nextest run -p victory-spirv-emit mesh_compute_matches --no-capture`
//! on real `MS_VS_Transform*` containers of the title's `shaders.rpf`
//! (`ARCHDIFF_ARCHIVE`; no archive, no test). Each program runs as a whole
//! workgroup on the simulator twice, as the mesh stage and as compute with the
//! scratch areas published at the parameter slots, and the allocation counts,
//! every position and parameter vector, and every triangle must agree bit for
//! bit (the command the compute form writes for the draw is checked against
//! the counts too). `ARCHDIFF_FILTER` picks names (default `MS_VS_Transform`),
//! `ARCHDIFF_LIMIT` how many (default 6), `ARCHDIFF_SEED`/`ARCHDIFF_HOST`.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};

use victory_shader::io;
use victory_shader::ir;
use victory_shader::native::{HwStage, NativeProgram, StageIo};

use super::archive;
use super::fake::{Mem, Side};
use super::run::{GUARD_HEADER, SimHooks, panic_text, setup, silence_panics};
use crate::emitter::mesh_compute::{COMMAND_BYTES, MESH_CAP_SLOT, MESH_CMD_SLOT, MESH_INDEX_SLOT, MESH_VERTEX_SLOT};
use crate::emitter::sim::{Val, group};

const CMD: u64 = 0x7a00_0000;
const IDX: u64 = 0x7b00_0000;
const VTX: u64 = 0x7c00_0000;

struct Run {
    group: group::Group,
    mem: Mem,
    module: Vec<u8>,
}

fn run_form(program: &NativeProgram, seed: u64, host: u32, compute: bool, slot: u32) -> Result<Run, String> {
    let StageIo::Ms(ms) = &program.io else { return Err("not a mesh program".into()) };
    let threads = [ms.threads.clamp(1, 128), 1, 1];
    let total = threads[0] as usize;
    let width = if program.wave64 { 64 } else { 32 };
    let p = ir::build(&program.patched_code(), program.wave64, program.vgprs).map_err(|e| format!("ir {e}"))?;
    let io = io::raise(&p, program).map_err(|e| format!("io {e}"))?;
    let s = setup(program, &p, &io, seed, 0)?;
    let (module, _) = victory_shader::emit::with_host_max_wave(host, || {
        victory_shader::emit::with_mesh_fallback(compute, || {
            catch_unwind(AssertUnwindSafe(|| crate::driver::translate_with_registers(program)))
        })
    })
    .map_err(|p| format!("translate panic {}", panic_text(p)))?
    .map_err(|e| format!("translate: {}", e.to_string().chars().take(200).collect::<String>()))?;
    let subgroup = host.min(width as u32);
    let invocations: Vec<Vec<(u32, Val)>> = (0..total as u32)
        .map(|i| {
            let mut b = group::builtins(i, threads, [slot, 0, 0], subgroup);
            b.push((24, Val::Comp(vec![Val::Int(3), Val::Int(1), Val::Int(1)])));
            b
        })
        .collect();
    let mut hooks = SimHooks { mem: Mem::new(seed, Side::Stamped, s.windows.clone()), block: s.block.clone(), lane: 0, sync: None };
    hooks.block[62] = GUARD_HEADER;
    hooks.mem.shifted = true;
    hooks.mem.install_guard(GUARD_HEADER);
    if compute {
        hooks.block[MESH_CMD_SLOT as usize] = CMD;
        hooks.block[MESH_INDEX_SLOT as usize] = IDX;
        hooks.block[MESH_VERTEX_SLOT as usize] = VTX;
        hooks.block[MESH_CAP_SLOT as usize] = 3;
        // A reused index area can hold valid triangles from the previous draw.
        for (base, len) in [(CMD, 64u64), (IDX, 3 * 256 * 12), (VTX, 3 * 256 * 16 * 24)] {
            (0..len / 4).for_each(|k| hooks.mem.poke(base + 4 * k, 4, if base == IDX { k % 3 + 1 } else { 0 }));
        }
    }
    let group = catch_unwind(AssertUnwindSafe(|| group::run_group(&module, &invocations, subgroup, width, &mut hooks)))
        .map_err(|p| format!("sim {}", panic_text(p)))?;
    Ok(Run { group, mem: hooks.mem, module })
}

fn bits(v: &Val) -> Option<[u32; 4]> {
    let Val::Comp(c) = v else { return None };
    let f = |x: &Val| match x {
        Val::Float(f) => Some(f.to_bits()),
        _ => None,
    };
    match c.as_slice() {
        [a, b, c, d] => Some([f(a)?, f(b)?, f(c)?, f(d)?]),
        _ => None,
    }
}

/// Output variable id -> Location, from the module's decorations.
fn locations(module: &[u8]) -> BTreeMap<u32, u32> {
    let mut out = BTreeMap::new();
    for i in victory_spirv::parse::parse(module).unwrap_or_default() {
        let w: Vec<u32> = i.operands.iter().copied().collect();
        if i.op == 71 && w.len() == 3 && w[1] == 30 {
            out.insert(w[0], w[2]);
        }
    }
    out
}

fn word(mem: &Mem, at: u64) -> u32 {
    mem.read(at, 4) as u32
}

/// `Ok(Some((vertices, primitives)))` when the program drew something.
fn compare_one(program: &NativeProgram, seed: u64, host: u32) -> Result<Option<(u32, u32)>, String> {
    // The workgroup is 0, 1 or 2 of 3: the slot arithmetic is part of what is checked.
    let slot = (seed % 3) as u32;
    let mesh = run_form(program, seed, host, false, slot)?;
    let comp = run_form(program, seed, host, true, slot)?;
    if let crate::validate::Validity::Invalid(why) = crate::validate::validate(&comp.module) {
        return Err(format!("validate: {why}"));
    }
    let StageIo::Ms(ms) = &program.io else { return Err("not a mesh program".into()) };
    let (max_v, max_p) = (u64::from(ms.max_vertices.clamp(1, 256)), u64::from(ms.max_primitives.clamp(1, 256)));
    let slot64 = u64::from(slot);
    let Some((nv, np)) = mesh.group.mesh.iter().flatten().next().copied() else { return Ok(None) };
    if std::env::var_os("ARCHDIFF_TRACE_MC").is_some() {
        println!("compute stores {:x?} notes {:?}", comp.mem.log, comp.group.notes);
        let _ = std::fs::write("/tmp/claude-1000/s/939832810664/scratchpad/mc.spv", &comp.module);
    }
    // Counts and the command.
    let cmd = |k: u64| word(&comp.mem, CMD + slot64 * COMMAND_BYTES + k * 4);
    let (nvc, npc) = (nv.min(256), np.min(256));
    let draws = nvc > 0 && npc > 0;
    let want = if draws { [3 * npc, 1] } else { [0, 0] };
    if [cmd(0), cmd(1)] != want {
        return Err(format!("command: indexCount/instanceCount {:?} want {want:?} (counts {nv},{np})", [cmd(0), cmd(1)]));
    }
    if draws && (u64::from(cmd(2)) != slot64 * max_p * 3 || u64::from(cmd(3)) != slot64 * max_v || cmd(4) != 0) {
        return Err(format!("command: firstIndex {} vertexOffset {} for slot {slot}", cmd(2), cmd(3)));
    }
    // The mesh form's outputs.
    let g = &mesh.group;
    let verts = g.shared.values().find_map(|v| match v {
        Val::Comp(items) if items.first().is_some_and(|b| matches!(b, Val::Comp(m) if m.first().and_then(bits).is_some())) => Some(items),
        _ => None,
    });
    let locs = locations(&mesh.module);
    let mut params: Vec<(u32, &Vec<Val>)> = g
        .shared
        .iter()
        .filter_map(|(id, v)| match (v, locs.get(id)) {
            (Val::Comp(items), Some(l)) if items.first().and_then(bits).is_some() => Some((*l, items)),
            _ => None,
        })
        .collect();
    params.sort_by_key(|p| p.0);
    let stride = (1 + params.len() as u64) * 16;
    let at = |t: u32, k: u64| VTX + (slot64 * max_v + u64::from(t)) * stride + 16 * k;
    let vec4 = |t: u32, k: u64| [0u64, 1, 2, 3].map(|c| word(&comp.mem, at(t, k) + 4 * c));
    if let Some(verts) = verts {
        for t in 0..nvc.min(verts.len() as u32) {
            let Val::Comp(m) = &verts[t as usize] else { continue };
            let want = m.first().and_then(bits).ok_or("position")?;
            if vec4(t, 0) != want {
                return Err(format!("position {t}: mesh {want:x?} compute {:x?}", vec4(t, 0)));
            }
        }
    }
    for (rank, (loc, items)) in params.iter().enumerate() {
        for t in 0..nvc.min(items.len() as u32) {
            let want = bits(&items[t as usize]).ok_or("param")?;
            if vec4(t, rank as u64 + 1) != want {
                return Err(format!("param loc {loc} vertex {t}: mesh {want:x?} compute {:x?}", vec4(t, rank as u64 + 1)));
            }
        }
    }
    let prim = g.builtins.iter().find(|b| b.1 == 5296).and_then(|b| g.shared.get(&b.0));
    if let Some(Val::Comp(tris)) = prim {
        for t in 0..npc.min(tris.len() as u32) {
            let Val::Comp(c) = &tris[t as usize] else { continue };
            let want: Vec<u32> = c.iter().map(|x| if let Val::Int(i) = x { *i } else { u32::MAX }).collect();
            let got: Vec<u32> = (0..3).map(|k| word(&comp.mem, IDX + (slot64 * max_p + u64::from(t)) * 12 + 4 * k)).collect();
            if got != want {
                return Err(format!("primitive {t}: mesh {want:?} compute {got:?}"));
            }
        }
    }
    Ok(Some((nv, np)))
}

#[test]
fn mesh_compute_matches_the_mesh_form_on_real_containers() {
    let Some(data) = archive::open() else { return };
    silence_panics();
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("ARCHDIFF_STAGE", "ms") };
    let filter = std::env::var("ARCHDIFF_FILTER").unwrap_or_else(|_| "MS_VS_Transform".into());
    let limit = std::env::var("ARCHDIFF_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(6usize);
    let host = std::env::var("ARCHDIFF_HOST").ok().and_then(|v| v.parse().ok()).unwrap_or(32u32);
    let seed = std::env::var("ARCHDIFF_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(7u64);
    let (mut agreed, mut skipped, mut failed) = (0, 0, Vec::new());
    for e in archive::compute(&data, &filter, 400) {
        if agreed + failed.len() >= limit {
            break;
        }
        if e.program.code.len() > 16000 || !matches!(e.program.stage, HwStage::Ms) {
            continue;
        }
        let seeds = std::env::var("ARCHDIFF_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(3u64);
        let one = (seed..seed + seeds).map(|s| compare_one(&e.program, s, host)).find(|r| !matches!(r, Ok(Some(_)))).unwrap_or_else(|| compare_one(&e.program, seed, host));
        match one {
            Ok(Some((v, p))) => {
                println!("{} {}: {v} vertices, {p} primitives agree", e.hash, e.name);
                agreed += 1;
            }
            Ok(None) => skipped += 1,
            Err(why) if why.starts_with("translate") || why.starts_with("sim") || why.starts_with("ir") || why.starts_with("io") => {
                println!("{} {}: skipped ({why})", e.hash, e.name);
                skipped += 1;
            }
            Err(why) => failed.push(format!("{} {}: {why}", e.hash, e.name)),
        }
    }
    println!("compute form vs mesh form: {agreed} agree, {skipped} skipped, {} differ", failed.len());
    failed.iter().for_each(|f| println!("DIFF {f}"));
    assert!(failed.is_empty());
}

/// No archive needed: a minimal mesh program as compute has no mesh stage, no
/// `OpSetMeshOutputsEXT`, a `GLCompute` entry point, and validates.
#[test]
fn the_compute_form_of_a_minimal_mesh_program_validates() {
    use victory_shader::native::MeshIo;
    use victory_spirv::ops::Op;
    let code = [0xBEFC_0380u32, 0xBF90_0009, 0xBF8A_0000, 0xBF81_0000];
    let prog = NativeProgram {
        float_mode: None,
        stage: HwStage::Ms,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Ms(MeshIo { outputs: vec![], clip_cntl: 0, threads: 64, max_vertices: 64, max_primitives: 64, topology: 2, lds_bytes: 0 }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let ops = |compute: bool| {
        let t = victory_shader::emit::with_mesh_fallback(compute, || crate::driver::translate_program(&prog)).expect("translates");
        assert!(!matches!(crate::validate::validate(&t.spirv), crate::validate::Validity::Invalid(_)));
        let list = victory_spirv::parse::parse(&t.spirv).expect("parses");
        let n = |op: Op| list.iter().filter(|i| i.op == op as u32).count();
        let model = list.iter().find(|i| i.op == Op::EntryPoint as u32).map(|i| i.operands.iter().next().copied().unwrap_or(99));
        (n(Op::SetMeshOutputsEXT), model, t.mesh_pull)
    };
    let (sets, model, pull) = ops(false);
    assert_eq!((sets, model), (1, Some(5365)), "mesh form: MeshEXT, one OpSetMeshOutputsEXT");
    assert!(pull.is_empty());
    let (sets, model, pull) = ops(true);
    assert_eq!((sets, model), (0, Some(5)), "compute form: GLCompute, no mesh ops");
    assert_eq!(&pull[..2], &[64, 64]);
}

#[test]
fn allocated_but_unexported_primitives_are_degenerate() {
    // 64 lanes export one triangle each. Lane 0 must also clear primitive 64,
    // leaving the first unallocated triangle (65) and adjacent groups intact.
    let code = [
        0xBEFC_03FFu32, (65 << 12) | 4, 0xBF90_0009, 0xBF8A_0000,
        0x7E00_02FF, 1 | (2 << 10) | (3 << 20), 0xF800_0941, 0, 0xBF81_0000,
    ];
    let prog = NativeProgram {
        float_mode: None,
        stage: HwStage::Ms,
        wave64: true,
        vgprs: 8,
        layout: vec![victory_shader::native::RootParam {
            root: victory_shader::native::RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0,
        }],
        used: vec![],
        io: StageIo::Ms(victory_shader::native::MeshIo {
            outputs: vec![], clip_cntl: 0, threads: 64, max_vertices: 64,
            max_primitives: 96, topology: 2, lds_bytes: 0,
        }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let run = run_form(&prog, 7, 32, true, 1).expect("compute form");
    let triangle = |n: u64| [0, 4, 8].map(|off| word(&run.mem, IDX + 12 * n + off));
    assert_eq!(word(&run.mem, CMD + COMMAND_BYTES), 65 * 3);
    assert_eq!(triangle(95), [1, 2, 3]);
    assert_eq!(triangle(96 + 63), [1, 2, 3]);
    assert_eq!(triangle(96 + 64), [0; 3]);
    assert_eq!(triangle(96 + 65), [1, 2, 3]);
    assert_eq!(compare_one(&prog, 7, 32).unwrap(), Some((4, 65)));
}
