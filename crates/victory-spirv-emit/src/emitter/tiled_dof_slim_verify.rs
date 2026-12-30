//! Ignored verification sweep + whole-workgroup CPU `archdiff` (seeds 1..3,
//! `upper=0/1`) covering the Wave 12 W12-14 target shaders for `tiled_dof_slim`
//! (and `hair_v2` -> `tiled_dof_slim` combined).

use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use super::super::archdiff::{archive, wg::WgVerdict, wg_ab};
use super::super::guard_spv::to_words;
use super::super::hair_v2;
use super::super::rt_shadow_slim::max_peak_dwords;
use super::run;

static SEQ: AtomicU64 = AtomicU64::new(0);

const BASE_CACHE: &str =
    "/home/desu/.cache/victory/cache/spirv-base-e694c0785422e660-60a2c2e54dc681bb-w32-fc788-sf7f-il";

const W12_TARGETS: &[(&str, &str)] = &[
    ("4105abc0ddf4ac32", "smh_sim_3:CS_SolvePerVertConstraint"),
    ("8465baaa9627f51f", "DepthOfField:CS_MainBlur"),
    ("6b42c63d13429648", "weathering:CS_ResetTiles"),
    ("aae719f5892b1ff9", "smh_sim_0:CS_CachePrevPosition"),
    ("993228c80de75c41", "tiled_lighting:CS_ClusterLightsWorldSpace"),
    ("4411bf2b1c8762c9", "smh_sim_3:CS_WavePerSplineConstraint_32"),
    ("d62ea878bc786e1c", "smh_sim_2:CS_WavePerSplineConstraint_32"),
    ("737053ae05efd0be", "smh_sim_2:CS_SolvePerVertConstraint"),
    ("5e360aedac008997", "smh_sim_1:CS_SolvePerVertConstraint"),
    ("edb332aa23271cbc", "deferred_tiled:CS_ResetTilesMask"),
];

fn spirv_val() -> String {
    std::env::var("VICTORY_SPIRV_VAL").unwrap_or_else(|_| "spirv-val".into())
}

fn validate(bytes: &[u8], tag: &str) {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("w12_14_{}_{n}.spv", std::process::id()));
    std::fs::write(&p, bytes).unwrap();
    let out = Command::new(spirv_val())
        .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
        .arg(&p)
        .output()
        .expect("spirv-val");
    let _ = std::fs::remove_file(&p);
    assert!(out.status.success(), "spirv-val failed ({tag}):\n{}", String::from_utf8_lossy(&out.stderr));
}

fn extract_spv(data: &[u8]) -> Option<Vec<u8>> {
    let pos = data.windows(4).position(|w| w == 0x0723_0203u32.to_le_bytes())?;
    let d = &data[pos..];
    let nw = d.len() / 4;
    let w = |i: usize| u32::from_le_bytes(d[i * 4..i * 4 + 4].try_into().unwrap());
    let (mut at, mut in_fn, mut seen_end, mut end) = (5usize, false, false, 5usize);
    while at < nw {
        let (wc, op) = ((w(at) >> 16) as usize, w(at) & 0xffff);
        if wc == 0 || at + wc > nw {
            break;
        }
        if op == 54 {
            in_fn = true;
        } else if op == 56 {
            in_fn = false;
            seen_end = true;
            end = at + wc;
        } else if seen_end && !in_fn {
            break;
        }
        at += wc;
    }
    (seen_end && end >= 5).then(|| d[..end * 4].to_vec())
}

fn load_spv(cache: &str, hash: &str) -> Option<Vec<u8>> {
    let p = format!("{cache}/{}/{hash}.zst", &hash[..2]);
    let o = Command::new("zstd").args(["-d", "-c", &p]).output().ok()?;
    o.status.success().then(|| extract_spv(&o.stdout)).flatten()
}

fn body_ops(bytes: &[u8]) -> usize {
    let (_, insts) = to_words(bytes).unwrap();
    let mut in_fn = false;
    insts
        .iter()
        .filter(|i| {
            if i.op == 54 {
                in_fn = true;
            }
            in_fn && !matches!(i.op, 54 | 55 | 56 | 248)
        })
        .count()
}

#[test]
#[ignore = "reads cached shaders and shaders.rpf"]
fn w12_14_full_verify_and_archdiff() {
    let cache = std::env::var("VICTORY_SPIRV_CACHE_DIR").unwrap_or_else(|_| BASE_CACHE.into());
    let data = archive::open().expect("shaders.rpf not found");
    // SAFETY: ignored test runs single-threaded.
    unsafe { std::env::set_var("ARCHDIFF_STAGE", "cs") };
    let entries = archive::compute(&data, "", usize::MAX);
    let set = |on: bool| {
        // SAFETY: ignored test runs single-threaded.
        unsafe {
            std::env::set_var("VICTORY_HAIR_V2", if on { "1" } else { "0" });
            std::env::set_var("VICTORY_TILED_DOF_SLIM", if on { "1" } else { "0" });
        }
    };
    for &(hash, name) in W12_TARGETS {
        let Some(before) = load_spv(&cache, hash) else {
            eprintln!("SKIP {hash} ({name}): missing in {cache}");
            continue;
        };
        let b_ops = body_ops(&before);
        let b_pk = max_peak_dwords(&before).unwrap();
        let (mid, h_ok) = match hair_v2::run(&before) {
            Some((v, _)) => (v, true),
            None => (before.clone(), false),
        };
        let (after, t_ok) = match run(&mid) {
            Some((v, _)) => (v, true),
            None => (mid, false),
        };
        let a_ops = body_ops(&after);
        let a_pk = max_peak_dwords(&after).unwrap();
        assert!(a_pk <= b_pk, "{hash}: peak grew {b_pk}->{a_pk}");
        validate(&after, hash);
        let e = entries.iter().find(|e| e.hash.starts_with(hash)).expect("hash in archive");
        let mut verdicts = String::new();
        if h_ok || t_ok {
            for upper in ["0", "1"] {
                // SAFETY: ignored test runs single-threaded.
                unsafe { std::env::set_var("ARCHDIFF_UPPER_FIRST", upper) };
                for seed in 1u64..=3 {
                    let v = wg_ab::compare_sides(
                        &e.program,
                        seed,
                        32,
                        &set,
                        [Some(before.as_slice()), Some(after.as_slice())],
                    );
                    match v {
                        WgVerdict::Match { .. } => verdicts.push('M'),
                        WgVerdict::Skip(_) => verdicts.push('S'),
                        WgVerdict::Mismatch(m) => {
                            panic!("archdiff {hash} upper={upper} seed={seed}: MISMATCH {m:?}");
                        }
                    }
                }
            }
        }
        eprintln!(
            "W12-14 {hash} ({name}): ops {b_ops}->{a_ops} ({:+}) | peak {b_pk}->{a_pk} | h={h_ok} t={t_ok} | archdiff={verdicts}",
            a_ops as isize - b_ops as isize,
        );
    }
    // SAFETY: restore env.
    unsafe {
        std::env::remove_var("ARCHDIFF_UPPER_FIRST");
        std::env::remove_var("VICTORY_HAIR_V2");
        std::env::remove_var("VICTORY_TILED_DOF_SLIM");
    }
}
