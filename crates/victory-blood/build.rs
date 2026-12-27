//! Builds `blood/kernels` into a static library. Needs the Blood toolchain
//! (`$BLOOD`, else `~/.blood/bin/blood`) and Clang from the dev shell.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo::rerun-if-env-changed=BLOOD");
    println!("cargo::rerun-if-env-changed=BLOOD_CPU");
    let package = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../blood/kernels");
    for file in [
        "package.blood",
        "detile.blood",
        "tuned.blood",
        "raw.blood",
        "win64.blood",
        "win64.c",
        "view_memo.blood",
        "table_hash.blood",
        "stamp_memo.blood",
        "range_scan.blood",
        "table_shared.blood",
        "walk_memo.blood",
        "taint_tail.blood",
        "heap_scan.blood",
        "bitmap_scan.blood",
    ] {
        println!("cargo::rerun-if-changed={}", package.join(file).display());
    }
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let blood = std::env::var("BLOOD")
        .unwrap_or_else(|_| format!("{}/.blood/bin/blood", std::env::var("HOME").unwrap()));
    let status = Command::new(&blood)
        .current_dir(&package)
        .args(["build", "kernels", "--release", "--opt", "3", "--lto", "thin", "--emit", "staticlib", "-o"])
        .arg(out.join("libvictory_blood_kernels.a"))
        .status()
        .unwrap_or_else(|e| panic!("{blood}: {e} (install Blood 0.0.25: `blood toolchain install 0.0.25`, then `blood toolchain default 0.0.25`, or set BLOOD)"));
    assert!(status.success(), "blood build failed: {status}");
    println!("cargo::rustc-link-search=native={}", out.display());
    println!("cargo::rustc-link-lib=static=victory_blood_kernels");
}
