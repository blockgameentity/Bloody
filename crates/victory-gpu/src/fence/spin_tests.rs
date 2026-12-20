//! A fence's writers announce their writes to the critical-path recorder (`VICTORY_CRIT_PATH`), so a title thread that
//! spins on the value with `Sleep(0)` (`game_scarlett_master.exe+0x4fb0ad0`) can be matched to what ended it.

use super::*;
use crate::object::slot;
use victory_core::critpath::{self, event::{Kind, value_flags}, file};

/// The title's `[vtable+0x60]` call returns the address of the counter it then reads; a queue `Signal` (the CPU's `set`), a
/// publication of the GPU path and a list's bottom-of-pipe write at that address each leave one `ValueWrite` there.
#[test]
fn a_signal_a_publication_and_a_list_write_leave_value_writes_at_the_address_the_title_polls() {
    let _serial = crate::test_serial::lock();
    let path = std::env::temp_dir().join(format!("fence-spin-{}.bin", std::process::id()));
    // SAFETY: the only test of this process (nextest), before any other thread reads the environment.
    unsafe { std::env::set_var("VICTORY_CRIT_PATH", &path) };
    assert!(critpath::on());
    type Signal = extern "win64" fn(This, u64) -> HRESULT;
    let mut f = std::ptr::null();
    assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f), S_OK);
    let at = slot::<extern "win64" fn(This) -> u64>(f, 0x60)(f);
    slot::<Signal>(f, 0x50)(f, 3);
    critpath::fence_publication(|| {
        slot::<Signal>(f, 0x50)(f, 5);
    });
    crate::queue::Written::Value(7).write(at as *mut u8, 8);
    critpath::flush();
    let trace = file::parse(&std::fs::read(&path).unwrap()).unwrap();
    let _ = std::fs::remove_file(&path);
    let writes: Vec<(u64, u64, u64, u8)> = trace.threads.iter().flat_map(|t| &t.events).filter(|e| e.kind() == Some(Kind::ValueWrite)).map(|e| (e.a, e.b, e.c, e.flags)).collect();
    assert_eq!(
        writes,
        vec![(at, 3, 8, value_flags::FENCE), (at, 5, 8, value_flags::FENCE | value_flags::GPU), (at, 7, 8, 0)]
    );
    assert_eq!(completed(f), 7);
}
