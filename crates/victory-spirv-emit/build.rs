//! Finds where SPIRV-Tools' shared library lives, so `validate` can load it
//! in-process (`validate_ffi.rs`). Nothing is linked: the library is opened at
//! run time with `libloading`, and a machine without it (or a Windows build)
//! falls back to the `spirv-val` subprocess. This script only bakes in a
//! default directory, because a Nix store path is on no loader search path.

use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    println!("cargo:rerun-if-env-changed=VICTORY_SPIRV_TOOLS_LIBDIR");
    if let Ok(dir) = std::env::var("VICTORY_SPIRV_TOOLS_LIBDIR") {
        println!("cargo:rustc-env=VICTORY_SPIRV_TOOLS_LIBDIR={dir}");
        return;
    }
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        return;
    }
    let found = Command::new("pkg-config")
        .args(["--variable=libdir", "SPIRV-Tools-shared"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    if let Some(dir) = found {
        println!("cargo:rustc-env=VICTORY_SPIRV_TOOLS_LIBDIR={dir}");
    }
}
