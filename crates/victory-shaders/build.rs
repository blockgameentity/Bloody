//! Fingerprint of the translator (`victory-shader`, `victory-spirv`, and `victory-spirv-emit`)
//! for the SPIR-V cache, split into:
//! - `VICTORY_CORE_TRANSLATOR_HASH` (full 32-hex `xxh3_128`) and `VICTORY_CORE_TRANSLATOR_HASH16`:
//!   all core translator files, excluding registered post-emit optimization passes.
//! - `VICTORY_POST_PASS_HASHES`: per-pass `xxh3_128` hashes, env vars, default flags,
//!   base-prefix flags, and stage masks (`Compute=1, Pixel=2, Vertex=4, Mesh=8`).
//! - `VICTORY_TRANSLATOR_HASH` (16-hex `xxh3_128` prefix): `core` + default-ON passes only, so
//!   adding or editing a default-OFF post-emit pass never changes the default cache folder key.

use std::path::{Path, PathBuf};

const STAGE_COMPUTE: u8 = 1;
const STAGE_PIXEL: u8 = 2;
const STAGE_VERTEX: u8 = 4;
const STAGE_MESH: u8 = 8;
const STAGE_ALL: u8 = STAGE_COMPUTE | STAGE_PIXEL | STAGE_VERTEX | STAGE_MESH;

struct PassSpec {
    id: &'static str,
    env_var: &'static str,
    default_on: bool,
    /// `true` if the pass runs in `post_licm.rs` before `POST_PASS_BOUNDARY` (so when enabled it
    /// also keys `spirv-base-*`); `false` if it runs inside `apply_post_passes`.
    in_base_prefix: bool,
    stage_mask: u8,
}

/// Single explicit registry of excluded post-emit passes under `victory-spirv-emit/src/emitter/`.
/// Files matching `<id>.rs` or `<id>_*.rs` are hashed separately from `CORE_TRANSLATOR_HASH`.
const POST_PASSES: &[PassSpec] = &[
    // Runs inside `post_licm::apply_post_passes` (pure `Stage, &mut Vec<u8>` tail):
    PassSpec { id: "compute_slim_v2", env_var: "VICTORY_COMPUTE_SLIM_V2", default_on: false, in_base_prefix: false, stage_mask: STAGE_ALL },
    PassSpec { id: "pbr_slim", env_var: "VICTORY_PBR_SLIM", default_on: false, in_base_prefix: false, stage_mask: STAGE_ALL },
    PassSpec { id: "rt_shadow_slim", env_var: "VICTORY_RT_SHADOW_SLIM", default_on: false, in_base_prefix: false, stage_mask: STAGE_ALL },
    PassSpec { id: "shadowmask_loop_opt", env_var: "VICTORY_SHADOWMASK_LOOP_OPT", default_on: false, in_base_prefix: false, stage_mask: STAGE_COMPUTE },
    PassSpec { id: "rt_gi_slim", env_var: "VICTORY_RT_GI_SLIM", default_on: false, in_base_prefix: false, stage_mask: STAGE_ALL },
    PassSpec { id: "rtgi_loop_slim", env_var: "VICTORY_RTGI_LOOP_SLIM", default_on: false, in_base_prefix: false, stage_mask: STAGE_ALL },
    PassSpec { id: "scattering_slim", env_var: "VICTORY_SCATTERING_SLIM", default_on: false, in_base_prefix: false, stage_mask: STAGE_COMPUTE },
    PassSpec { id: "tiled_taa_slim", env_var: "VICTORY_TILED_TAA_SLIM", default_on: false, in_base_prefix: false, stage_mask: STAGE_COMPUTE | STAGE_PIXEL },
    PassSpec { id: "pixel_4k_slim", env_var: "VICTORY_PIXEL_4K_SLIM", default_on: false, in_base_prefix: false, stage_mask: STAGE_PIXEL },
    PassSpec { id: "mesh_gbuf_4k_slim", env_var: "VICTORY_MESH_GBUF_4K_SLIM", default_on: false, in_base_prefix: false, stage_mask: STAGE_ALL },
    PassSpec { id: "bvh_skin_slim", env_var: "VICTORY_BVH_SKIN_SLIM", default_on: false, in_base_prefix: false, stage_mask: STAGE_ALL },
    PassSpec { id: "skinning_slim", env_var: "VICTORY_SKINNING_SLIM", default_on: false, in_base_prefix: false, stage_mask: STAGE_COMPUTE },
    PassSpec { id: "hair_sim_slim", env_var: "VICTORY_HAIR_SIM_SLIM", default_on: false, in_base_prefix: false, stage_mask: STAGE_COMPUTE },
    PassSpec { id: "screenprobes_slim", env_var: "VICTORY_SCREENPROBES_SLIM", default_on: false, in_base_prefix: false, stage_mask: STAGE_COMPUTE },
    PassSpec { id: "probes_slim", env_var: "VICTORY_PROBES_SLIM", default_on: false, in_base_prefix: false, stage_mask: STAGE_COMPUTE },
    PassSpec { id: "volumetrics_v2", env_var: "VICTORY_VOLUMETRICS_V2", default_on: false, in_base_prefix: false, stage_mask: STAGE_COMPUTE },
    PassSpec { id: "hair_v2", env_var: "VICTORY_HAIR_V2", default_on: false, in_base_prefix: false, stage_mask: STAGE_COMPUTE },
    PassSpec { id: "rt_resolve_slim", env_var: "VICTORY_RT_RESOLVE_SLIM", default_on: false, in_base_prefix: false, stage_mask: STAGE_COMPUTE },
    PassSpec { id: "pixel_pbr_v2", env_var: "VICTORY_PIXEL_PBR_V2", default_on: false, in_base_prefix: false, stage_mask: STAGE_PIXEL },
    PassSpec { id: "tail_slim", env_var: "VICTORY_TAIL_SLIM", default_on: false, in_base_prefix: false, stage_mask: STAGE_COMPUTE | STAGE_PIXEL | STAGE_MESH },
    PassSpec { id: "tiled_dof_slim", env_var: "VICTORY_TILED_DOF_SLIM", default_on: false, in_base_prefix: false, stage_mask: STAGE_COMPUTE },
    PassSpec { id: "reg_sink_mesh", env_var: "VICTORY_REG_SINK_MESH", default_on: false, in_base_prefix: false, stage_mask: STAGE_MESH },
    PassSpec { id: "reg_sink_compute", env_var: "VICTORY_REG_SINK_COMPUTE", default_on: false, in_base_prefix: false, stage_mask: STAGE_COMPUTE },
    PassSpec { id: "ftz_slim", env_var: "VICTORY_FTZ_SLIM", default_on: false, in_base_prefix: false, stage_mask: STAGE_COMPUTE | STAGE_PIXEL },
    // Runs in `post_licm.rs` before `POST_PASS_BOUNDARY` (excluded from core when off; keys base when active):
    PassSpec { id: "wave_split_slim", env_var: "VICTORY_WAVE_SPLIT_SLIM", default_on: false, in_base_prefix: true, stage_mask: STAGE_COMPUTE },
    PassSpec { id: "wave_split_v3", env_var: "VICTORY_WAVE_SPLIT_V3", default_on: false, in_base_prefix: true, stage_mask: STAGE_COMPUTE },
    PassSpec { id: "guard_coalesce_v2", env_var: "VICTORY_GUARD_COALESCE_V2", default_on: false, in_base_prefix: true, stage_mask: STAGE_ALL },
    PassSpec { id: "guard_slim_v3", env_var: "VICTORY_GUARD_SLIM_V3", default_on: false, in_base_prefix: true, stage_mask: STAGE_ALL },
    PassSpec { id: "mesh_opt_v2", env_var: "VICTORY_MESH_OPT_V2", default_on: true, in_base_prefix: true, stage_mask: STAGE_ALL },
];

fn test_file(p: &Path) -> bool {
    let name = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    name.starts_with("tests") || name.ends_with("_tests") || name.ends_with("_test")
}

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") && !test_file(&p) {
            out.push(p);
        }
    }
}

include!("build_test_only.rs");

fn classify_post_pass(rel: &str) -> Option<usize> {
    let name = rel.strip_prefix("victory-spirv-emit/src/emitter/")?;
    if name.contains('/') {
        return None;
    }
    let stem = name.strip_suffix(".rs")?;
    POST_PASSES.iter().position(|spec| {
        stem == spec.id || stem.strip_prefix(spec.id).is_some_and(|rest| rest.starts_with('_'))
    })
}

/// Verifies every registered pass appears in `post_licm.rs` on the declared side of
/// `POST_PASS_BOUNDARY` so an excluded pass can never silently become an unhashed core pass.
fn verify_post_licm_boundary(crates: &Path, matched: &[usize]) {
    let post_licm_path = crates.join("victory-spirv-emit/src/emitter/post_licm.rs");
    let text = std::fs::read_to_string(&post_licm_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", post_licm_path.display()));
    let marker = "POST_PASS_BOUNDARY";
    let (before, after) = text
        .split_once(marker)
        .unwrap_or_else(|| panic!("missing `{marker}` in {}", post_licm_path.display()));
    for (i, spec) in POST_PASSES.iter().enumerate() {
        assert!(matched[i] > 0, "POST_PASSES entry `{}` matched no .rs files", spec.id);
        let needle = format!("super::{}::apply(", spec.id);
        if spec.in_base_prefix {
            assert!(
                before.contains(&needle) && !after.contains(&needle),
                "POST_PASSES entry `{}` declared in_base_prefix=true must appear only before {marker}",
                spec.id
            );
        } else {
            assert!(
                after.contains(&needle) && !before.contains(&needle),
                "POST_PASSES entry `{}` declared in_base_prefix=false must appear only after {marker}",
                spec.id
            );
        }
    }
}

fn hash_entries(entries: &[(String, Vec<u8>)]) -> u128 {
    let mut buf = Vec::new();
    for (rel, data) in entries {
        buf.extend_from_slice(&(rel.len() as u64).to_le_bytes());
        buf.extend_from_slice(rel.as_bytes());
        buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
        buf.extend_from_slice(data);
    }
    xxh3_128(&buf)
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let here = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets it"));
    println!("cargo:rustc-env=VICTORY_TRANSLATOR_FROM={}", here.display());
    let crates = here.join("..");
    let mut core_entries: Vec<(String, Vec<u8>)> = Vec::new();
    let mut pass_entries: Vec<Vec<(String, Vec<u8>)>> = vec![Vec::new(); POST_PASSES.len()];
    for name in ["victory-shader", "victory-spirv", "victory-spirv-emit"] {
        let crate_dir = crates.join(name);
        let manifest = crate_dir.join("Cargo.toml");
        let src = crate_dir.join("src");
        println!("cargo:rerun-if-changed={}", src.display());
        let mut list = vec![manifest];
        files(&src, &mut list);
        let mut skip = Vec::new();
        for p in &list {
            if p.extension().is_some_and(|x| x == "rs") {
                test_only(p, &mut skip);
            }
        }
        list.retain(|p| !skip.iter().any(|s| p.starts_with(s)));
        list.sort();
        for p in &list {
            println!("cargo:rerun-if-changed={}", p.display());
            let rel = p.strip_prefix(&crates).unwrap_or(p).to_string_lossy().replace('\\', "/");
            let bytes = std::fs::read(p).unwrap_or_default();
            if let Some(idx) = classify_post_pass(&rel) {
                pass_entries[idx].push((rel, bytes));
            } else {
                core_entries.push((rel, bytes));
            }
        }
    }
    for rel in [
        "victory-devmem/src/bitmap.rs",
        "victory-blood/src/spirv_dce.rs",
        "../blood/kernels/spirv_dce.blood",
        "victory-blood/src/spirv_scan.rs",
        "../blood/kernels/spirv_scan.blood",
    ] {
        let p = crates.join(rel);
        println!("cargo:rerun-if-changed={}", p.display());
        core_entries.push((rel.to_owned(), std::fs::read(&p).unwrap_or_default()));
    }
    let matched: Vec<usize> = pass_entries.iter().map(Vec::len).collect();
    verify_post_licm_boundary(&crates, &matched);
    let core_hash = format!("{:032x}", hash_entries(&core_entries));
    let core_hash16 = &core_hash[..16];
    let mut table = Vec::with_capacity(POST_PASSES.len());
    let mut default_buf = Vec::new();
    default_buf.extend_from_slice(core_hash.as_bytes());
    default_buf.push(0);
    for (spec, entries) in POST_PASSES.iter().zip(&pass_entries) {
        let h = format!("{:032x}", hash_entries(entries));
        if spec.default_on {
            default_buf.extend_from_slice(spec.id.as_bytes());
            default_buf.push(b'=');
            default_buf.extend_from_slice(h.as_bytes());
            default_buf.push(0);
        }
        table.push(format!(
            "{}|{}|{}|{}|{:x}|{}",
            spec.id,
            spec.env_var,
            u8::from(spec.default_on),
            u8::from(spec.in_base_prefix),
            spec.stage_mask,
            h
        ));
    }
    let default_hash = format!("{:032x}", xxh3_128(&default_buf));
    let default_hash16 = &default_hash[..16];
    println!("cargo:rustc-env=VICTORY_CORE_TRANSLATOR_HASH={core_hash}");
    println!("cargo:rustc-env=VICTORY_CORE_TRANSLATOR_HASH16={core_hash16}");
    println!("cargo:rustc-env=VICTORY_POST_PASS_HASHES={}", table.join(";"));
    println!("cargo:rustc-env=VICTORY_TRANSLATOR_HASH={default_hash16}");
}

// --- Pure-Rust scalar XXH3-128 (matches `xxhash_rust::xxh3::xxh3_128`, seed = 0) ---

const PRIME32_1: u64 = 0x9E37_79B1;
const PRIME32_2: u64 = 0x85EB_CA77;
const PRIME32_3: u64 = 0xC2B2_AE3D;
const PRIME64_1: u64 = 0x9E37_79B1_85EB_CA87;
const PRIME64_2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const PRIME64_3: u64 = 0x1656_67B1_9E37_79F9;
const PRIME64_4: u64 = 0x85EB_CA77_C2B2_AE63;
const PRIME64_5: u64 = 0x27D4_EB2F_1656_67C5;
const PRIME_MX1: u64 = 0x1656_6791_9E37_79F9;
const PRIME_MX2: u64 = 0x9FB2_1C65_1E98_DF25;

const SECRET: [u8; 192] = [
    0xb8, 0xfe, 0x6c, 0x39, 0x23, 0xa4, 0x4b, 0xbe, 0x7c, 0x01, 0x81, 0x2c, 0xf7, 0x21, 0xad, 0x1c,
    0xde, 0xd4, 0x6d, 0xe9, 0x83, 0x90, 0x97, 0xdb, 0x72, 0x40, 0xa4, 0xa4, 0xb7, 0xb3, 0x67, 0x1f,
    0xcb, 0x79, 0xe6, 0x4e, 0xcc, 0xc0, 0xe5, 0x78, 0x82, 0x5a, 0xd0, 0x7d, 0xcc, 0xff, 0x72, 0x21,
    0xb8, 0x08, 0x46, 0x74, 0xf7, 0x43, 0x24, 0x8e, 0xe0, 0x35, 0x90, 0xe6, 0x81, 0x3a, 0x26, 0x4c,
    0x3c, 0x28, 0x52, 0xbb, 0x91, 0xc3, 0x00, 0xcb, 0x88, 0xd0, 0x65, 0x8b, 0x1b, 0x53, 0x2e, 0xa3,
    0x71, 0x64, 0x48, 0x97, 0xa2, 0x0d, 0xf9, 0x4e, 0x38, 0x19, 0xef, 0x46, 0xa9, 0xde, 0xac, 0xd8,
    0xa8, 0xfa, 0x76, 0x3f, 0xe3, 0x9c, 0x34, 0x3f, 0xf9, 0xdc, 0xbb, 0xc7, 0xc7, 0x0b, 0x4f, 0x1d,
    0x8a, 0x51, 0xe0, 0x4b, 0xcd, 0xb4, 0x59, 0x31, 0xc8, 0x9f, 0x7e, 0xc9, 0xd9, 0x78, 0x73, 0x64,
    0xea, 0xc5, 0xac, 0x83, 0x34, 0xd3, 0xeb, 0xc3, 0xc5, 0x81, 0xa0, 0xff, 0xfa, 0x13, 0x63, 0xeb,
    0x17, 0x0d, 0xdd, 0x51, 0xb7, 0xf0, 0xda, 0x49, 0xd3, 0x16, 0x55, 0x26, 0x29, 0xd4, 0x68, 0x9e,
    0x2b, 0x16, 0xbe, 0x58, 0x7d, 0x47, 0xa1, 0xfc, 0x8f, 0xf8, 0xb8, 0xd1, 0x7a, 0xd0, 0x31, 0xce,
    0x45, 0xcb, 0x3a, 0x8f, 0x95, 0x16, 0x04, 0x28, 0xaf, 0xd7, 0xfb, 0xca, 0xbb, 0x4b, 0x40, 0x7e,
];

#[inline] fn r32(s: &[u8], i: usize) -> u32 { u32::from_le_bytes([s[i], s[i + 1], s[i + 2], s[i + 3]]) }
#[inline] fn r64(s: &[u8], i: usize) -> u64 { u64::from_le_bytes([s[i], s[i + 1], s[i + 2], s[i + 3], s[i + 4], s[i + 5], s[i + 6], s[i + 7]]) }
#[inline] fn mul128_fold64(lhs: u64, rhs: u64) -> u64 { let p = (lhs as u128).wrapping_mul(rhs as u128); (p as u64) ^ ((p >> 64) as u64) }
#[inline] fn mix16b(input: &[u8], i: usize, s: usize) -> u64 { mul128_fold64(r64(input, i) ^ r64(&SECRET, s), r64(input, i + 8) ^ r64(&SECRET, s + 8)) }
#[inline] fn av_xxh64(mut h: u64) -> u64 { h ^= h >> 33; h = h.wrapping_mul(PRIME64_2); h ^= h >> 29; h = h.wrapping_mul(PRIME64_3); h ^ (h >> 32) }
#[inline] fn av_xxh3(mut h: u64) -> u64 { h ^= h >> 37; h = h.wrapping_mul(PRIME_MX1); h ^ (h >> 32) }
#[inline] fn mix32b(mut acc: (u64, u64), i1: &[u8], o1: usize, i2: &[u8], o2: usize, s: usize) -> (u64, u64) {
    acc.0 = acc.0.wrapping_add(mix16b(i1, o1, s));
    acc.0 ^= r64(i2, o2).wrapping_add(r64(i2, o2 + 8));
    acc.1 = acc.1.wrapping_add(mix16b(i2, o2, s + 16));
    acc.1 ^= r64(i1, o1).wrapping_add(r64(i1, o1 + 8));
    acc
}
#[inline] fn merge_accs(acc: &[u64; 8], s: usize, start: u64) -> u64 {
    let mut r = start;
    for i in 0..4 {
        r = r.wrapping_add(mul128_fold64(acc[2 * i] ^ r64(&SECRET, s + 16 * i), acc[2 * i + 1] ^ r64(&SECRET, s + 16 * i + 8)));
    }
    av_xxh3(r)
}
#[inline] fn accumulate_512(acc: &mut [u64; 8], input: &[u8], off: usize, s: usize) {
    for i in 0..8 {
        let d = r64(input, off + i * 8);
        let k = d ^ r64(&SECRET, s + i * 8);
        acc[i ^ 1] = acc[i ^ 1].wrapping_add(d);
        acc[i] = acc[i].wrapping_add((k & 0xffff_ffff).wrapping_mul(k >> 32));
    }
}
#[inline] fn scramble_acc(acc: &mut [u64; 8], s: usize) {
    for (i, a) in acc.iter_mut().enumerate() {
        let mut x = *a;
        x ^= x >> 47;
        x ^= r64(&SECRET, s + i * 8);
        x = x.wrapping_mul(PRIME32_1);
        *a = x;
    }
}

fn xxh3_128(input: &[u8]) -> u128 {
    let len = input.len();
    let (low, high) = if len == 0 {
        (av_xxh64(r64(&SECRET, 64) ^ r64(&SECRET, 72)), av_xxh64(r64(&SECRET, 80) ^ r64(&SECRET, 88)))
    } else if len <= 3 {
        let (c1, c2, c3) = (input[0] as u32, input[len >> 1] as u32, input[len - 1] as u32);
        let comb_lo = (c1 << 16) | (c2 << 24) | c3 | ((len as u32) << 8);
        let comb_hi = comb_lo.swap_bytes().rotate_left(13);
        let bit_lo = (r32(&SECRET, 0) ^ r32(&SECRET, 4)) as u64;
        let bit_hi = (r32(&SECRET, 8) ^ r32(&SECRET, 12)) as u64;
        (av_xxh64((comb_lo as u64) ^ bit_lo), av_xxh64((comb_hi as u64) ^ bit_hi))
    } else if len <= 8 {
        let lo = r32(input, 0) as u64;
        let hi = r32(input, len - 4) as u64;
        let in64 = lo.wrapping_add(hi << 32);
        let keyed = in64 ^ (r64(&SECRET, 16) ^ r64(&SECRET, 24));
        let p = (keyed as u128).wrapping_mul(PRIME64_1.wrapping_add((len as u64) << 2) as u128);
        let mut mlo = p as u64;
        let mut mhi = (p >> 64) as u64;
        mhi = mhi.wrapping_add(mlo << 1);
        mlo ^= mhi >> 3;
        mlo ^= mlo >> 35;
        mlo = mlo.wrapping_mul(PRIME_MX2);
        mlo ^= mlo >> 28;
        mhi = av_xxh3(mhi);
        (mlo, mhi)
    } else if len <= 16 {
        let bf_lo = r64(&SECRET, 32) ^ r64(&SECRET, 40);
        let bf_hi = r64(&SECRET, 48) ^ r64(&SECRET, 56);
        let lo = r64(input, 0);
        let mut hi = r64(input, len - 8);
        let p = ((lo ^ hi ^ bf_lo) as u128).wrapping_mul(PRIME64_1 as u128);
        let mut mlo = (p as u64).wrapping_add((len as u64).wrapping_sub(1) << 54);
        hi ^= bf_hi;
        let mut mhi = ((p >> 64) as u64).wrapping_add(hi.wrapping_add((hi as u32 as u64).wrapping_mul(PRIME32_2 - 1)));
        mlo ^= mhi.swap_bytes();
        let p2 = (mlo as u128).wrapping_mul(PRIME64_2 as u128);
        mlo = p2 as u64;
        mhi = ((p2 >> 64) as u64).wrapping_add(mhi.wrapping_mul(PRIME64_2));
        (av_xxh3(mlo), av_xxh3(mhi))
    } else if len <= 128 {
        let mut acc = ((len as u64).wrapping_mul(PRIME64_1), 0u64);
        if len > 32 {
            if len > 64 {
                if len > 96 {
                    acc = mix32b(acc, input, 48, input, len - 64, 96);
                }
                acc = mix32b(acc, input, 32, input, len - 48, 64);
            }
            acc = mix32b(acc, input, 16, input, len - 32, 32);
        }
        acc = mix32b(acc, input, 0, input, len - 16, 0);
        let lo = acc.0.wrapping_add(acc.1);
        let hi = acc.0.wrapping_mul(PRIME64_1).wrapping_add(acc.1.wrapping_mul(PRIME64_4)).wrapping_add((len as u64).wrapping_mul(PRIME64_2));
        (av_xxh3(lo), 0u64.wrapping_sub(av_xxh3(hi)))
    } else if len <= 240 {
        let mut acc = ((len as u64).wrapping_mul(PRIME64_1), 0u64);
        let nb = len / 32;
        for i in 0..4 { acc = mix32b(acc, input, i * 32, input, i * 32 + 16, i * 32); }
        acc.0 = av_xxh3(acc.0);
        acc.1 = av_xxh3(acc.1);
        for i in 4..nb { acc = mix32b(acc, input, i * 32, input, i * 32 + 16, (i - 4) * 32 + 3); }
        acc = mix32b(acc, input, len - 16, input, len - 32, 103);
        let lo = acc.0.wrapping_add(acc.1);
        let hi = acc.0.wrapping_mul(PRIME64_1).wrapping_add(acc.1.wrapping_mul(PRIME64_4)).wrapping_add((len as u64).wrapping_mul(PRIME64_2));
        (av_xxh3(lo), 0u64.wrapping_sub(av_xxh3(hi)))
    } else {
        let mut acc = [PRIME32_3, PRIME64_1, PRIME64_2, PRIME64_3, PRIME64_4, PRIME32_2, PRIME64_5, PRIME32_1];
        let nb_stripes = (SECRET.len() - 64) / 8;
        let block_len = 64 * nb_stripes;
        let nb_blocks = (len - 1) / block_len;
        for n in 0..nb_blocks {
            for s in 0..nb_stripes { accumulate_512(&mut acc, input, n * block_len + s * 64, s * 8); }
            scramble_acc(&mut acc, SECRET.len() - 64);
        }
        let nb_last = ((len - 1) - (block_len * nb_blocks)) / 64;
        for s in 0..nb_last { accumulate_512(&mut acc, input, nb_blocks * block_len + s * 64, s * 8); }
        accumulate_512(&mut acc, input, len - 64, SECRET.len() - 64 - 7);
        let lo = merge_accs(&acc, 11, (len as u64).wrapping_mul(PRIME64_1));
        let hi = merge_accs(&acc, SECRET.len() - 64 - 11, !(len as u64).wrapping_mul(PRIME64_2));
        (lo, hi)
    };
    (low as u128) | ((high as u128) << 64)
}
