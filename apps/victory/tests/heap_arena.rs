//! The real `victory` binary with the window env: its mimalloc heap must be inside the arena
//! below 512 GiB (the `.init_array` constructor ran before any Rust allocation).

#![cfg(target_os = "linux")]

use std::process::Command;

fn run(env: &[(&str, &str)]) -> String {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_victory"));
    cmd.arg("config").env("NO_COLOR", "1").env("VICTORY_HEADLESS", "1").env_remove("VICTORY_SPARSE_DIRECT").env_remove("VICTORY_TITLE_HEAP_BELOW_GIB");
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("victory runs");
    format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

fn field(log: &str, name: &str) -> String {
    let line = log.lines().find(|l| l.contains("the Rust heap arena")).unwrap_or_else(|| panic!("no arena line in:\n{log}"));
    let rest = line.split(&format!("{name}=")).nth(1).unwrap_or_else(|| panic!("no {name} in {line}"));
    rest.split_whitespace().next().unwrap().trim_matches('"').to_string()
}

fn hex(s: &str) -> usize {
    usize::from_str_radix(s.trim_start_matches("0x"), 16).unwrap()
}

#[test]
fn the_release_or_debug_binary_heap_is_below_512_gib_with_the_window_env() {
    let log = run(&[("VICTORY_TITLE_HEAP_BELOW_GIB", "512")]);
    assert_eq!(field(&log, "status"), "4", "{log}");
    let (start, gib) = (hex(&field(&log, "start")), field(&log, "gib").parse::<usize>().unwrap());
    assert!(start + (gib << 30) <= 512 << 30, "{log}");
    let probe = hex(&field(&log, "probe"));
    assert!(probe >= start && probe < start + (gib << 30), "probe {probe:#x} not inside the arena {start:#x}: {log}");
}

#[test]
fn without_the_env_nothing_changes() {
    let log = run(&[]);
    assert_eq!(field(&log, "status"), "1", "{log}");
}
