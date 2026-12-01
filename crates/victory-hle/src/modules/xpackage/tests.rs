use super::*;
use crate::modules::xgameruntime::method;

#[test]
fn completed_installation_unregisters_progress_immediately() {
    type Register =
        extern "win64" fn(This, *const c_void, *mut c_void, *const c_void, *mut u64) -> HRESULT;
    type Unregister = extern "win64" fn(This, *const c_void, u64, bool) -> bool;
    extern "win64" fn callback(_: *mut c_void, _: *const c_void) {}

    let this: This = &OBJECT;
    let register = method::<Register>(&OBJECT, 0x48);
    assert_eq!(VTABLE.0[0x50 / 8], unregister_progress as *const ());
    let unregister = method::<Unregister>(&OBJECT, 0x50);
    for wait in [false, true] {
        let mut token = 0;
        assert_eq!(
            register(
                this,
                monitor(),
                std::ptr::null_mut(),
                callback as *const c_void,
                &mut token
            ),
            S_OK
        );
        assert_ne!(token, 0);
        assert!(unregister(this, monitor(), token, wait));
    }
}

#[test]
fn the_installation_is_complete_and_alone() {
    let this: This = &OBJECT;
    type Id = extern "win64" fn(This, usize, *mut u8) -> HRESULT;
    let mut id = [0u8; 33];
    assert_eq!(method::<Id>(&OBJECT, 0x18)(this, 33, id.as_mut_ptr()), S_OK);
    let len = id.iter().position(|&b| b == 0).unwrap();
    assert_eq!(std::str::from_utf8(&id[..len]).unwrap(), identifier());
    assert!(method::<extern "win64" fn(This) -> bool>(&OBJECT, 0x20)(
        this
    ));

    type Find =
        extern "win64" fn(This, *const c_char, u32, *const c_void, *mut u32) -> HRESULT;
    let mut availability = 9;
    let ours = format!("{}\0", identifier());
    let find = method::<Find>(&OBJECT, 0x60);
    let none = std::ptr::null();
    assert_eq!(
        find(this, ours.as_ptr().cast(), 0, none, &mut availability),
        S_OK
    );
    assert_eq!(availability, 0, "ready");
    assert_eq!(
        find(this, c"dlc".as_ptr(), 0, none, &mut availability),
        NO_PACKAGE
    );

    type Progress_ = extern "win64" fn(This, *const c_void, *mut Progress);
    let mut p = Progress {
        total_bytes: 1,
        installed_bytes: 0,
        launch_bytes: 0,
        launchable: false,
        completed: false,
    };
    method::<Progress_>(&OBJECT, 0x38)(this, monitor(), &mut p);
    assert!(p.completed && p.launchable && p.installed_bytes == p.total_bytes);

    type Mount = extern "win64" fn(This, *const c_char, *mut AsyncBlock) -> HRESULT;
    let mut block = AsyncBlock {
        queue: std::ptr::null(),
        context: std::ptr::null_mut(),
        callback: None,
        internal: [0; 4],
    };
    assert_eq!(
        method::<Mount>(&OBJECT, 0x128)(this, c"dlc".as_ptr(), &mut block),
        S_OK
    );
    assert_eq!(xasync::XAsyncGetStatus(&mut block, true), NO_PACKAGE);
}
