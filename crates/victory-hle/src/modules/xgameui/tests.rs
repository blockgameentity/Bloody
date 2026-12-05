use super::*;
use crate::modules::xgameruntime::method;

fn block() -> AsyncBlock {
    AsyncBlock {
        queue: std::ptr::null(),
        context: std::ptr::null_mut(),
        callback: None,
        internal: [0; 4],
    }
}

#[test]
fn dialogs_end_with_what_was_typed() {
    let this: This = &OBJECT;
    let mut b = block();
    type Card = extern "win64" fn(This, *mut AsyncBlock, *const c_void, u64) -> HRESULT;
    type Done = extern "win64" fn(This, *mut AsyncBlock) -> HRESULT;
    assert_eq!(
        method::<Card>(&OBJECT, 0x38)(this, &mut b, std::ptr::null(), 1),
        S_OK
    );
    assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
    assert_eq!(method::<Done>(&OBJECT, 0x40)(this, &mut b), S_OK);

    type Entry = extern "win64" fn(
        This,
        *mut AsyncBlock,
        *const c_char,
        *const c_char,
        *const c_char,
        u32,
        u32,
    ) -> HRESULT;
    type Size = extern "win64" fn(This, *mut AsyncBlock, *mut u32) -> HRESULT;
    type Result_ = extern "win64" fn(This, *mut AsyncBlock, u32, *mut c_char, *mut u32) -> HRESULT;
    let null = std::ptr::null();
    let entry = method::<Entry>(&OBJECT, 0x88);
    // Dismissed: cancelled.
    let mut b = block();
    assert_eq!(
        entry(this, &mut b, c"Name".as_ptr(), null, null, 0, 16),
        S_OK
    );
    assert_eq!(xasync::XAsyncGetStatus(&mut b, true), E_ABORT);
    let mut size = 0;
    assert_eq!(
        method::<Size>(&OBJECT, 0x90)(this, &mut b, &mut size),
        E_ABORT
    );
    // Typed: the text, cut to the limit, with its NUL.
    let mut b = block();
    let default = c"abc".as_ptr();
    assert_eq!(
        entry(this, &mut b, c"Type".as_ptr(), null, default, 0, 6),
        S_OK
    );
    assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
    assert_eq!(method::<Size>(&OBJECT, 0x90)(this, &mut b, &mut size), S_OK);
    assert_eq!(size, 7);
    let mut out = [0 as c_char; 7];
    let mut used = 0;
    let result = method::<Result_>(&OBJECT, 0x98);
    assert_eq!(result(this, &mut b, 7, out.as_mut_ptr(), &mut used), S_OK);
    assert_eq!((text(out.as_ptr()).as_deref(), used), (Some("abctyp"), 7));
    assert_eq!(limit("\u{e9}t\u{e9}s", 3), "\u{e9}t\u{e9}");
}

/// 0 and limits over 1024 mean 1024; a password ignores the title's.
#[test]
fn text_entry_limits_follow_the_console() {
    assert_eq!(max_length_for(0, 0), 1024);
    assert_eq!(max_length_for(0, 5000), 1024);
    assert_eq!(max_length_for(0, 16), 16);
    assert_eq!(max_length_for(PASSWORD, 8), 1024);

    type Entry = extern "win64" fn(
        This,
        *mut AsyncBlock,
        *const c_char,
        *const c_char,
        *const c_char,
        u32,
        u32,
    ) -> HRESULT;
    type Size = extern "win64" fn(This, *mut AsyncBlock, *mut u32) -> HRESULT;
    type Result_ = extern "win64" fn(This, *mut AsyncBlock, u32, *mut c_char, *mut u32) -> HRESULT;
    let this: This = &OBJECT;
    let entry = method::<Entry>(&OBJECT, 0x88);
    let null = std::ptr::null();
    let long = std::ffi::CString::new("a".repeat(2000)).unwrap();
    for (scope, max, default, expect) in [
        (0, 0, long.as_ptr(), 1025),
        (PASSWORD, 8, c"abc".as_ptr(), 9),
    ] {
        let mut b = block();
        let title = c"Type".as_ptr();
        assert_eq!(entry(this, &mut b, title, null, default, scope, max), S_OK);
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
        let mut size = 0;
        assert_eq!(method::<Size>(&OBJECT, 0x90)(this, &mut b, &mut size), S_OK);
        assert_eq!(size, expect, "scope {scope}, max {max}");
        let mut out = vec![0 as c_char; size as usize];
        let result = method::<Result_>(&OBJECT, 0x98);
        let used = std::ptr::null_mut();
        assert_eq!(result(this, &mut b, size, out.as_mut_ptr(), used), S_OK);
    }
}
