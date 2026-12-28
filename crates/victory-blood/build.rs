//! Builds `blood/kernels` into a static library. Needs the Blood toolchain
//! (`$BLOOD`, else `~/.blood/bin/blood`) and Clang from the dev shell.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo::rerun-if-env-changed=BLOOD");
    println!("cargo::rerun-if-env-changed=BLOOD_BIN");
    println!("cargo::rerun-if-env-changed=BLOOD_CC");
    println!("cargo::rerun-if-env-changed=BLOOD_LD");
    println!("cargo::rerun-if-env-changed=BLOOD_CPU");
    println!("cargo::rerun-if-env-changed=BLOOD_TOOLCHAIN");
    println!("cargo::rerun-if-env-changed=BLOOD_STATICLIB_BITCODE");
    let package = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../blood/kernels");
    for file in [
        "package.blood",
        "detile.blood",
        "detile_swizzle.blood",
        "tuned.blood",
        "raw.blood",
        "win64.blood",
        "win64.c",
        "view_memo.blood",
        "table_hash.blood",
        "stamp_memo.blood",
        "stamp_hot.blood",
        "stamp_v3.blood",
        "stamp_v4.blood",
        "range_scan.blood",
        "table_shared.blood",
        "table_shared_ops.blood",
        "low_stamp.blood",
        "walk_memo.blood",
        "taint_tail.blood",
        "taint_scan.blood",
        "heap_scan.blood",
        "bitmap_scan.blood",
        "root_scan.blood",
        "bcn_decode.blood",
        "probe_reduce.blood",
        "span_flips.blood",
        "bc6h_decode.blood",
        "gfx10_decode.blood",
        "content_hash.blood",
        "rgba_scan.blood",
        "bc7_decode.blood",
        "tile_fast.blood",
        "pixel_conv.blood",
        "spirv_cost.blood",
        "vk_sanitize.blood",
        "bcpack.blood",
        "bcpack_blocks.blood",
        "spirv_dce.blood",
        "spirv_opt.blood",
        "spirv_opt_v2.blood",
        "spirv_opt_v3.blood",
        "spirv_opt_v4.blood",
        "core_fast.blood",
        "spirv_scan.blood",
        "mapped_diff.blood",
        "dirty_fold.blood",
        "devmem_ops.blood",
        "xma_imdct.blood",
        "hazard_scan.blood",
        "barrier_plan.blood",
        "indirect_plan.blood",
        "cmd_replay.blood",
        "root_args.blood",
        "hooks_fast.blood",
        "record_fast.blood",
    ] {
        println!("cargo::rerun-if-changed={}", package.join(file).display());
    }
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let dev_blood = manifest_dir.join("../../target/blood-dev/blood");
    let home = std::env::var("HOME").unwrap();
    let patched = format!("{home}/.blood/toolchains/v0.0.25-bloody/blood");
    let (blood, use_local) = match std::env::var("BLOOD_BIN").or_else(|_| std::env::var("BLOOD")) {
        Ok(b) => {
            let sibling_store = PathBuf::from(&b).parent().map(|d| d.join("std-store")).is_some_and(|p| p.exists());
            let local = std::env::var("BLOOD_TOOLCHAIN").is_err() && (patched == b || sibling_store);
            (b, local)
        }
        Err(_) if dev_blood.exists() => (dev_blood.to_string_lossy().into_owned(), true),
        Err(_) if std::path::Path::new(&patched).exists() => (patched, true),
        Err(_) => (format!("{home}/.blood/bin/blood"), false),
    };
    let mut cmd = Command::new(&blood);
    cmd.current_dir(&package);
    if use_local {
        cmd.env("BLOOD_TOOLCHAIN", "local");
    }
    if std::env::var_os("BLOOD_CC").is_none() {
        let clang23 = "/nix/store/795crp5dkq1p6bjrafw289mmrjqww363-clang-wrapper-23.1.7/bin/clang";
        let lld23_bin = "/nix/store/1g02802lpaj3xi1ndr8krmn309cwrzin-lld-23.1.7/bin";
        if std::path::Path::new(clang23).exists() && std::path::Path::new(lld23_bin).exists() {
            cmd.env("BLOOD_CC", clang23);
            let path = std::env::var_os("PATH").unwrap_or_default();
            let mut paths = std::env::split_paths(&path).collect::<Vec<_>>();
            paths.insert(0, PathBuf::from(lld23_bin));
            if let Ok(joined) = std::env::join_paths(paths) {
                cmd.env("PATH", joined);
            }
        }
    }
    let status = cmd
        .args(["build", "kernels", "--release", "--opt", "3", "--lto", "thin", "--emit", "staticlib", "-o"])
        .arg(out.join("libvictory_blood_kernels.a"))
        .status()
        .unwrap_or_else(|e| panic!("{blood}: {e} (install patched Blood or set BLOOD)"));
    assert!(status.success(), "blood build failed: {status}");
    println!("cargo::rustc-link-search=native={}", out.display());
    println!("cargo::rustc-link-lib=static=victory_blood_kernels");
}
