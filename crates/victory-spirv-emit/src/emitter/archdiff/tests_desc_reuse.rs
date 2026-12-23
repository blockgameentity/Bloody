//! Sibling descriptor reuse, measured on the archive's skinning programs (CPU only, no device):
//! `d296ec86f929151f` (`ped_skinning_cs:CS_PedStandardSkinning_0`), `fbbc5d5f246a65de`
//! (`bvh_skinning:CSComputeSkinningPedVelocity`) and `b5cb7235fd7c0d20` (`...RigidVelocity`).
//!
//! Each program is translated three ways on the NVIDIA host the runtime states (wave 32, float
//! controls 0x788, all SPIR-V features, robustness2):
//!
//! * `default`: `VICTORY_COMPUTE_OPT` off;
//! * `opt`: on, without [`compute_opt_calls`]: the LCA hoist, the SSA pass (what the switch did until now);
//! * `opt+calls`: on, as shipped.
//!
//! and the three are compared on (1) `spirv-val`, (2) `desc_census` (calls, repeats, how a repeat
//! relates to the earlier call, the dynamic excess along one path), (3) that the helpers' own
//! code is untouched (the guard's semantics live there; the passes edit the entry function only),
//! and (4) the whole-workgroup simulator (`wg_ab`): `opt` and `opt+calls` against `default` store
//! the same bytes and write the same texels over seeded memory, and the calls and instructions each
//! one executes are counted. Run, from the repository root:
//!
//! `scripts/shell cargo nextest run -p victory-spirv-emit desc_reuse --no-capture`
//!
//! `ARCHDIFF_HASH=<hex,...>` names other programs, `ARCHDIFF_SEEDS=<n>` the seeds (default 10),
//! `ARCHDIFF_SMALL_COUNTS=1` bounded data words as `wg_ab::saved_modules_match` has them.
//! Skips without `shaders.rpf` or `spirv-val`.

use std::collections::BTreeMap;

use victory_shader::native::NativeProgram;

use super::archive;
use super::desc_census::{Census, census};
use super::wg::WgVerdict;
use super::wg_ab::{compare_sides, run_stats};
use crate::emitter::tests::validate;
use crate::emitter::{compute_opt, compute_opt_calls, guard_coalesce};

const SKINNING: &str = "d296ec86f929151f,fbbc5d5f246a65de,b5cb7235fd7c0d20";

/// One translation: `opt` = `VICTORY_COMPUTE_OPT`, `calls` = the `compute_opt_calls` pass within it.
fn translate(program: &NativeProgram, hash: &str, opt: bool, calls: bool) -> Vec<u8> {
    use victory_shader::{emit, float_mode, spv_features};
    compute_opt::force(Some(opt));
    compute_opt_calls::force(Some(calls));
    let features = spv_features::support::NVIDIA_4090;
    let controls = float_mode::support::STATED | 0x788;
    let made = emit::with_host_max_wave(32, || {
        spv_features::with_features(features, || {
            float_mode::with_float_controls(controls, || {
                emit::with_program(hash, || crate::driver::translate_with_registers(program))
            })
        })
    });
    compute_opt::force(None);
    compute_opt_calls::force(None);
    made.unwrap_or_else(|e| panic!("{hash} opt {opt} calls {calls}: {e}")).0
}

/// What `opt+calls` may change relative to `opt`: only the entry function. The helpers' words
/// (guard scans, resolves, reach) must be as many and the same.
fn helper_words_equal(a: &Census, b: &Census) -> bool {
    a.helper_words == b.helper_words
}

struct Row {
    hash: String,
    name: String,
    modules: [Vec<u8>; 3],
    censuses: [Census; 3],
    /// `default` without `VICTORY_GUARD_COALESCE`: what the first `gvn` left.
    gvn: Census,
}

fn rows() -> Option<Vec<Row>> {
    let data = archive::open()?;
    // SAFETY: nextest runs each test in its own process.
    if std::env::var_os("ARCHDIFF_HASH").is_none() {
        unsafe { std::env::set_var("ARCHDIFF_HASH", SKINNING) };
    }
    victory_shader::emit::set_robustness(true, true);
    let mut out = Vec::new();
    for e in archive::compute(&data, "", 16) {
        let modules = [translate(&e.program, &e.hash, false, false), translate(&e.program, &e.hash, true, false), translate(&e.program, &e.hash, true, true)];
        let censuses = [0, 1, 2].map(|k| census(&modules[k]).unwrap_or_else(|| panic!("{}: census", e.hash)));
        guard_coalesce::force(Some(false));
        let gvn = census(&translate(&e.program, &e.hash, false, false)).expect("census");
        guard_coalesce::force(None);
        out.push(Row { hash: e.hash, name: e.name, modules, censuses, gvn });
    }
    Some(out)
}

const LABELS: [&str; 3] = ["default   ", "opt       ", "opt+calls "];

#[test]
fn skinning_descriptor_reuse_census() {
    let Some(rows) = rows() else { return };
    assert!(!rows.is_empty(), "no skinning program in shaders.rpf");
    for r in &rows {
        println!("{} {}", r.hash, r.name);
        for k in 0..3 {
            println!("  {} {}", LABELS[k], r.censuses[k].line());
            if let Some(why) = validate(&r.modules[k]) {
                panic!("{} {}: spirv-val: {why}", r.hash, LABELS[k].trim());
            }
        }
        let [_, o, c] = &r.censuses;
        // Regression gates. The shipped pass leaves no repeat a dominating call could serve, never
        // grows the module or the calls, and does not touch the helpers (guard semantics).
        assert_eq!(c.dominated, 0, "{}: a dominated repeat is left after opt+calls", r.hash);
        assert!(c.bytes <= o.bytes, "{}: opt+calls grew the module", r.hash);
        assert!(c.sites <= o.sites && c.keys <= o.keys, "{}: more calls than opt", r.hash);
        assert!(helper_words_equal(o, c), "{}: opt+calls changed a helper function ({} vs {} words)", r.hash, o.helper_words, c.helper_words);
        assert!(c.worst_path <= o.worst_path, "{}: a path got more helper calls", r.hash);
        // The first `gvn` leaves no dominated repeat. `guard_coalesce` later joins blocks, after which
        // some repeats of sibling arms do dominate each other (the calls are the same ones, no more).
        assert_eq!(r.gvn.dominated, 0, "{}: the first gvn left a dominated repeat", r.hash);
        assert!(r.censuses[0].sites <= r.gvn.sites, "{}: coalescing added calls", r.hash);
    }
}

/// Per variant, what the seeds executed in all: simulator steps, the busiest invocation, helper calls by name.
#[derive(Default)]
struct Executed {
    steps: u64,
    busiest: u64,
    calls: BTreeMap<String, u64>,
}

/// `opt` and `opt+calls` store what `default` stores, over seeded memory: the whole workgroup, every
/// invocation, memory and image writes compared (registers are SSA values after the passes). A seed
/// whose data stops the program before its first store proves nothing, so every program must store on
/// at least one seed (seeds 7 and 8 do not for two of the three; 9 and up do). Counts what each runs.
#[test]
fn skinning_descriptor_reuse_equivalence_and_dynamic_cost() {
    let Some(rows) = rows() else { return };
    let data = archive::open().expect("archive");
    let seeds: u64 = std::env::var("ARCHDIFF_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(10);
    for e in archive::compute(&data, "", 16) {
        let r = rows.iter().find(|r| r.hash == e.hash).expect("row");
        let names = helper_names(&r.modules[2]);
        let mut total: [Executed; 3] = Default::default();
        let (mut stored_seeds, mut ran) = (0, 0);
        for seed in 7..7 + seeds {
            for k in [1, 2] {
                let v = compare_sides(&e.program, seed, 32, &|_| {}, [Some(&r.modules[0]), Some(&r.modules[k])]);
                match v {
                    WgVerdict::Match { stores, .. } => stored_seeds += usize::from(stores > 0 && k == 2),
                    WgVerdict::Skip(_) => {}
                    other => panic!("{} seed {seed} {} vs default: {other:?}", r.hash, LABELS[k].trim()),
                }
            }
            let runs: Vec<_> = (0..3).map(|k| run_stats(&e.program, seed, 32, &r.modules[k])).collect();
            if runs.iter().any(Result::is_err) {
                continue;
            }
            ran += 1;
            for (k, run) in runs.into_iter().enumerate() {
                let (sum, busiest, calls) = run.expect("checked");
                total[k].steps += sum;
                total[k].busiest = total[k].busiest.max(busiest);
                for (f, n) in calls {
                    *total[k].calls.entry(names.get(&f).cloned().unwrap_or_default()).or_default() += n;
                }
            }
        }
        println!("{} {}: {ran} seeds run, {stored_seeds} with stores, every store and texel equal to default", r.hash, r.name);
        for k in 0..3 {
            let calls: u64 = total[k].calls.values().sum();
            let by: Vec<String> = total[k].calls.iter().map(|(n, c)| format!("{n} {c}")).collect();
            println!("  {} steps {:>9} (busiest {:>6}) calls {calls:>5} [{}]", LABELS[k], total[k].steps, total[k].busiest, by.join(", "));
        }
        assert!(stored_seeds > 0, "{}: no seed reached a store; widen ARCHDIFF_SEEDS", r.hash);
        let calls = |k: usize| total[k].calls.values().sum::<u64>();
        assert!(calls(2) <= calls(1) && total[2].steps <= total[1].steps, "{}: opt+calls executes more than opt", r.hash);
    }
}

/// `OpName` of each function id of `module`.
fn helper_names(module: &[u8]) -> BTreeMap<u32, String> {
    use victory_spirv::ops::Op;
    let all = victory_spirv::parse::parse(module).expect("parses");
    all.iter()
        .filter(|i| i.op == Op::Name as u32)
        .filter_map(|i| Some((i.operands()[0], victory_spirv::parse::read_string(&i.operands()[1..])?)))
        .collect()
}
