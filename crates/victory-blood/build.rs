//! Builds `blood/kernels` into a static library. Needs the Blood toolchain
//! (`$BLOOD_BIN` / `$BLOOD`, else `target/blood-dev/blood`, else
//! `~/.blood/toolchains/v0.0.25-bloody/blood`, else `~/.blood/bin/blood`)
//! and Clang.
//!
//! On Windows MSVC, `blood/fork` does not yet implement `--emit staticlib`
//! (`link_apple.blood`), so we run `blood build kernels --emit cdylib --emit-ir`,
//! compile the emitted `.ll` shards and `native-src` C files with Clang, and
//! archive them into `victory_blood_kernels.lib`.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const KERNEL_FILES: &[&str] = &[
    "package.blood",
    "detile.blood",
    "detile_swizzle.blood",
    "detile_v2.blood",
    "detile_v3.blood",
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
    "stamp_v5.blood",
    "stamp_v6.blood",
    "stamp_v7.blood",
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
    "spirv_opt_v5.blood",
    "spirv_opt_v6.blood",
    "spirv_opt_v7.blood",
    "spirv_opt_v8.blood",
    "spirv_opt_v9.blood",
    "spirv_opt_v10.blood",
    "core_fast.blood",
    "spirv_scan.blood",
    "mapped_diff.blood",
    "mapped_diff_v2.blood",
    "mapped_diff_v3.blood",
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
    "taint_fast.blood",
    "stream_dsp.blood",
    "roots_flush_v2.blood",
    "vk_replay_v2.blood",
    "barrier_v2.blood",
    "placed_fast.blood",
    "table_scan_v2.blood",
    "table_scan_v3.blood",
    "dxr_fast.blood",
    "target_layout_v2.blood",
    "stream_opt_v2.blood",
    "heap_scan_v2.blood",
    "xxh3_fast.blood",
    "table_shared_v2.blood",
    "barrier_fast_v3.blood",
    "devmem_v2.blood",
    "dstorage_fast.blood",
    "bcn_decode_v2.blood",
    "bcn_decode_v3.blood",
    "table_store_v2.blood",
    "vk_replay_v3.blood",
    "spirv_opt_v11.blood",
    "pixel_pack_v2.blood",
    "indirect_fast_v2.blood",
    "audio_dsp_v2.blood",
    "audio_dsp_v3.blood",
    "taint_fast_v2.blood",
    "dxr_fast_v2.blood",
    "heap_scan_v3.blood",
    "spirv_opt_v12.blood",
    "root_args_v2.blood",
    "rgba_scan_v2.blood",
];

fn main() {
    for var in [
        "BLOOD",
        "BLOOD_BIN",
        "BLOOD_CC",
        "BLOOD_LD",
        "BLOOD_LLVM_BIN",
        "BLOOD_CPU",
        "BLOOD_TOOLCHAIN",
        "BLOOD_STATICLIB_BITCODE",
        "HOME",
        "USERPROFILE",
    ] {
        println!("cargo::rerun-if-env-changed={var}");
    }
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let package = manifest_dir.join("../../blood/kernels");
    for file in KERNEL_FILES {
        println!("cargo::rerun-if-changed={}", package.join(file).display());
    }
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let (blood, use_local) = resolve_blood(&manifest_dir);

    if target_env == "msvc" {
        build_msvc_staticlib(&blood, use_local, &package, &out);
    } else {
        build_unix_staticlib(&blood, use_local, &package, &out);
    }

    println!("cargo::rustc-link-search=native={}", out.display());
    println!("cargo::rustc-link-lib=static=victory_blood_kernels");
    if target_os == "windows" && target_env == "msvc" {
        // Blood's Windows runtime (`std/rt/win32.blood`) calls WaitOnAddress / WakeByAddressAll,
        // and its runtime panic reporter references legacy UCRT `printf`.
        println!("cargo::rustc-link-lib=synchronization");
        println!("cargo::rustc-link-lib=legacy_stdio_definitions");
    }
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()))
        .map(PathBuf::from)
}

fn resolve_blood(manifest_dir: &Path) -> (PathBuf, bool) {
    let exe = if cfg!(windows) { "blood.exe" } else { "blood" };
    let dev_blood = manifest_dir.join("../../target/blood-dev").join(exe);
    let home = home_dir();
    let patched = home
        .as_ref()
        .map(|h| h.join(".blood").join("toolchains").join("v0.0.25-bloody").join(exe));
    let default_bin = home.as_ref().map(|h| h.join(".blood").join("bin").join(exe));

    match std::env::var("BLOOD_BIN").or_else(|_| std::env::var("BLOOD")) {
        Ok(b) => {
            let path = PathBuf::from(b);
            let sibling_store = path.parent().is_some_and(|d| d.join("std-store").exists());
            let is_patched = patched.as_ref().is_some_and(|p| p == &path);
            let local = std::env::var("BLOOD_TOOLCHAIN").is_err() && (is_patched || sibling_store);
            (path, local)
        }
        Err(_) if dev_blood.exists() => (dev_blood, true),
        Err(_) if patched.as_ref().is_some_and(|p| p.exists()) => (patched.unwrap(), true),
        Err(_) if default_bin.as_ref().is_some_and(|p| p.exists()) => (default_bin.unwrap(), false),
        Err(_) => (default_bin.unwrap_or_else(|| PathBuf::from(exe)), false),
    }
}

fn apply_blood_env(cmd: &mut Command, use_local: bool) {
    if use_local {
        cmd.env("BLOOD_TOOLCHAIN", "local");
    }
    if std::env::var_os("BLOOD_CC").is_none() {
        let clang23 = "/nix/store/795crp5dkq1p6bjrafw289mmrjqww363-clang-wrapper-23.1.7/bin/clang";
        let lld23_bin = "/nix/store/1g02802lpaj3xi1ndr8krmn309cwrzin-lld-23.1.7/bin";
        if Path::new(clang23).exists() && Path::new(lld23_bin).exists() {
            cmd.env("BLOOD_CC", clang23);
            let path = std::env::var_os("PATH").unwrap_or_default();
            let mut paths = std::env::split_paths(&path).collect::<Vec<_>>();
            paths.insert(0, PathBuf::from(lld23_bin));
            if let Ok(joined) = std::env::join_paths(paths) {
                cmd.env("PATH", joined);
            }
        }
    }
}

fn build_unix_staticlib(blood: &Path, use_local: bool, package: &Path, out: &Path) {
    let mut cmd = Command::new(blood);
    cmd.current_dir(package);
    apply_blood_env(&mut cmd, use_local);
    let status = cmd
        .args(["build", "kernels", "--release", "--opt", "3", "--lto", "thin", "--emit", "staticlib", "-o"])
        .arg(out.join("libvictory_blood_kernels.a"))
        .status()
        .unwrap_or_else(|e| panic!("{}: {e} (install patched Blood or set BLOOD_BIN)", blood.display()));
    assert!(status.success(), "blood build failed: {status}");
}

struct CompileJob {
    src: PathBuf,
    obj: PathBuf,
    flags: Vec<String>,
}

fn build_msvc_staticlib(blood: &Path, use_local: bool, package: &Path, out: &Path) {
    let ir_dir = out.join("kernels-win-ir");
    let obj_dir = out.join("kernels-win-obj");
    if ir_dir.exists() {
        std::fs::remove_dir_all(&ir_dir).unwrap();
    }
    if obj_dir.exists() {
        std::fs::remove_dir_all(&obj_dir).unwrap();
    }
    std::fs::create_dir_all(&obj_dir).unwrap();

    let mut cmd = Command::new(blood);
    cmd.current_dir(package);
    apply_blood_env(&mut cmd, use_local);
    cmd.args(["build", "kernels", "--emit", "cdylib", "--emit-ir"]);
    let target = std::env::var("TARGET").unwrap_or_default();
    let host = std::env::var("HOST").unwrap_or_default();
    if !target.is_empty() && target != host {
        cmd.args(["--target", &target]);
    }
    let status = cmd
        .arg("-o")
        .arg(&ir_dir)
        .status()
        .unwrap_or_else(|e| panic!("{}: {e} (install patched Blood or set BLOOD_BIN)", blood.display()));
    assert!(status.success(), "blood --emit-ir failed: {status}");

    let manifest = std::fs::read_to_string(ir_dir.join("MANIFEST.txt"))
        .expect("blood --emit-ir did not write MANIFEST.txt");
    let crt_static = std::env::var("CARGO_CFG_TARGET_FEATURE")
        .unwrap_or_default()
        .split(',')
        .any(|f| f == "crt-static");
    let jobs = parse_manifest_jobs(&manifest, &ir_dir, &obj_dir, &target, crt_static);
    assert!(!jobs.is_empty(), "MANIFEST.txt listed no .ll shards");

    let cc = resolve_clang();
    compile_jobs(&cc, &jobs);

    let objs = jobs.iter().map(|j| j.obj.as_path()).collect::<Vec<_>>();
    let lib_path = out.join("victory_blood_kernels.lib");
    archive_msvc_lib(&cc, &obj_dir, &objs, &lib_path);
}

fn adjust_crt_flag(flags: &mut [String], crt_static: bool) {
    if !crt_static {
        return;
    }
    for flag in flags {
        if flag == "-fms-runtime-lib=dll" {
            *flag = "-fms-runtime-lib=static".to_owned();
        }
    }
}

fn resolve_include_flags(raw: Vec<String>, ir_dir: &Path) -> Vec<String> {
    let mut out = Vec::with_capacity(raw.len());
    let mut iter = raw.into_iter();
    while let Some(tok) = iter.next() {
        if tok == "-I" {
            out.push(tok);
            if let Some(inc) = iter.next() {
                let p = Path::new(&inc);
                let resolved = if p.is_absolute() { p.to_path_buf() } else { ir_dir.join(p) };
                out.push(resolved.to_string_lossy().into_owned());
            }
        } else if let Some(inc) = tok.strip_prefix("-I") {
            let p = Path::new(inc);
            let resolved = if p.is_absolute() { p.to_path_buf() } else { ir_dir.join(p) };
            out.push(format!("-I{}", resolved.display()));
        } else {
            out.push(tok);
        }
    }
    out
}

fn parse_manifest_jobs(
    manifest: &str,
    ir_dir: &Path,
    obj_dir: &Path,
    target: &str,
    crt_static: bool,
) -> Vec<CompileJob> {
    let mut cflags: Vec<String> = Vec::new();
    let mut native_cflags: Vec<String> = Vec::new();
    let mut ll_entries: Vec<String> = Vec::new();
    let mut native_entries: Vec<String> = Vec::new();

    for line in manifest.lines() {
        if let Some(rest) = line.strip_prefix("cflags: ") {
            cflags = rest.split_whitespace().map(str::to_owned).collect();
        } else if let Some(rest) = line.strip_prefix("native-cflags: ") {
            native_cflags = rest.split_whitespace().map(str::to_owned).collect();
        } else if let Some(rest) = line.strip_prefix("native-src: ") {
            if let Some(rel) = rest.split_whitespace().next() {
                native_entries.push(rel.to_owned());
            }
        } else if line.len() > 8
            && line.as_bytes()[..4].iter().all(u8::is_ascii_digit)
            && line.as_bytes()[4] == b'-'
            && let Some(file) = line.split_whitespace().next()
            && file.ends_with(".ll")
        {
            ll_entries.push(file.to_owned());
        }
    }

    adjust_crt_flag(&mut cflags, crt_static);
    if native_cflags.is_empty() {
        native_cflags = vec![
            "-O2".to_owned(),
            "-fms-runtime-lib=dll".to_owned(),
            format!("--target={target}"),
        ];
    }
    native_cflags = resolve_include_flags(native_cflags, ir_dir);
    adjust_crt_flag(&mut native_cflags, crt_static);

    let mut jobs = Vec::with_capacity(ll_entries.len() + native_entries.len());
    for file in ll_entries {
        let stem = Path::new(&file).file_stem().unwrap().to_string_lossy();
        jobs.push(CompileJob {
            src: ir_dir.join(&file),
            obj: obj_dir.join(format!("{stem}.obj")),
            flags: cflags.clone(),
        });
    }
    for (idx, rel) in native_entries.into_iter().enumerate() {
        let sanitized = rel.replace(['/', '\\', ':'], "_");
        jobs.push(CompileJob {
            src: ir_dir.join(rel.replace('/', std::path::MAIN_SEPARATOR_STR)),
            obj: obj_dir.join(format!("native-{idx:04}-{sanitized}.obj")),
            flags: native_cflags.clone(),
        });
    }
    jobs
}

fn find_on_path(names: &[&str], extra_dirs: &[PathBuf]) -> Option<PathBuf> {
    let mut dirs = extra_dirs.to_vec();
    if let Some(path) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&path));
    }
    for dir in dirs {
        for name in names {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

fn resolve_clang() -> PathBuf {
    if let Some(cc) = std::env::var_os("BLOOD_CC").filter(|v| !v.is_empty()) {
        return PathBuf::from(cc);
    }
    let mut extra = Vec::new();
    if let Some(llvm_bin) = std::env::var_os("BLOOD_LLVM_BIN").filter(|v| !v.is_empty()) {
        extra.push(PathBuf::from(llvm_bin));
    }
    if cfg!(windows) {
        extra.push(PathBuf::from(r"C:\Program Files\LLVM\bin"));
    }
    let names: &[&str] = if cfg!(windows) { &["clang.exe", "clang"] } else { &["clang"] };
    find_on_path(names, &extra).expect("clang not found (set BLOOD_CC or install LLVM)")
}

fn compile_jobs(cc: &Path, jobs: &[CompileJob]) {
    let workers = std::thread::available_parallelism().map_or(4, |n| n.get().clamp(1, 8));
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            handles.push(s.spawn(|| {
                while !failed.load(Ordering::Relaxed) {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(idx) else {
                        break;
                    };
                    let status = Command::new(cc)
                        .arg("-c")
                        .args(&job.flags)
                        .arg(&job.src)
                        .arg("-o")
                        .arg(&job.obj)
                        .status();
                    match status {
                        Ok(st) if st.success() => {}
                        Ok(st) => {
                            eprintln!("clang failed on {} ({st})", job.src.display());
                            failed.store(true, Ordering::Relaxed);
                        }
                        Err(e) => {
                            eprintln!("failed to spawn {}: {e}", cc.display());
                            failed.store(true, Ordering::Relaxed);
                        }
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });
    assert!(!failed.load(Ordering::Relaxed), "failed compiling Blood kernel LLVM IR shards");
}

fn archive_msvc_lib(cc: &Path, obj_dir: &Path, objs: &[&Path], lib_path: &Path) {
    let rsp_path = obj_dir.join("lib.rsp");
    let mut rsp = String::new();
    for obj in objs {
        let escaped = obj.to_string_lossy().replace('\\', "/").replace('"', "\\\"");
        rsp.push('"');
        rsp.push_str(&escaped);
        rsp.push_str("\"\n");
    }
    std::fs::write(&rsp_path, rsp).unwrap();
    let rsp_arg = format!("@{}", rsp_path.display());

    let mut extra = Vec::new();
    if let Some(dir) = cc.parent() {
        extra.push(dir.to_path_buf());
    }
    if let Some(llvm_bin) = std::env::var_os("BLOOD_LLVM_BIN").filter(|v| !v.is_empty()) {
        extra.push(PathBuf::from(llvm_bin));
    }

    let lib_names: &[&str] = if cfg!(windows) {
        &["llvm-lib.exe", "llvm-lib", "lib.exe"]
    } else {
        &["llvm-lib"]
    };
    let status = if let Some(lib_tool) = find_on_path(lib_names, &extra) {
        Command::new(&lib_tool)
            .args(["/NOLOGO"])
            .arg(format!("/OUT:{}", lib_path.display()))
            .arg(&rsp_arg)
            .status()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", lib_tool.display()))
    } else {
        let ar_names: &[&str] = if cfg!(windows) { &["llvm-ar.exe", "llvm-ar"] } else { &["llvm-ar"] };
        let ar_tool = find_on_path(ar_names, &extra)
            .expect("neither llvm-lib, lib.exe, nor llvm-ar found for MSVC static archive");
        Command::new(&ar_tool)
            .arg("rcs")
            .arg(lib_path)
            .arg(&rsp_arg)
            .status()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", ar_tool.display()))
    };
    assert!(status.success(), "archiving {} failed: {status}", lib_path.display());
}
