use super::*;
use crate::modules::xasync::E_NOT_SUFFICIENT_BUFFER;
use crate::modules::xgameruntime::method as slot;

#[test]
fn a_gamertag_without_a_suffix_has_an_empty_modern_suffix() {
    type Gamertag =
        extern "win64" fn(This, Handle, u32, usize, *mut u8, *mut usize) -> HRESULT;
    let this: This = &OBJECT;
    let user = std::ptr::null();
    // Classic, modern, modern suffix, unique modern; through both slots.
    let expected: [&[u8]; 4] = [b"Player\0", b"Player\0", b"\0", b"Player\0"];
    for (object, at) in [(&GAMERTAG_OBJECT, 0x18), (&OBJECT, 0x78)] {
        let get = slot::<Gamertag>(object, at);
        for (component, expected) in (0..).zip(expected) {
            let (mut name, mut used) = ([0xff_u8; 16], 0);
            let hr = get(this, user, component, 16, name.as_mut_ptr(), &mut used);
            assert_eq!(hr, S_OK);
            assert_eq!(&name[..used], expected, "component {component}");
        }
    }
}

#[test]
fn startup_adds_the_user_and_reads_its_id() {
    type Add = extern "win64" fn(This, u32, *mut AsyncBlock) -> HRESULT;
    type AddResult = extern "win64" fn(This, *mut AsyncBlock, *mut Handle) -> HRESULT;
    type GetId = extern "win64" fn(This, Handle, *mut u64) -> HRESULT;
    type Gamertag =
        extern "win64" fn(This, Handle, u32, usize, *mut u8, *mut usize) -> HRESULT;
    let this: This = &OBJECT;
    let mut block = AsyncBlock {
        queue: std::ptr::null(),
        context: std::ptr::null_mut(),
        callback: None,
        internal: [0; 4],
    };
    assert_eq!(slot::<Add>(&OBJECT, 0x38)(this, 1, &mut block), S_OK);
    assert_eq!(xasync::XAsyncGetStatus(&mut block, true), S_OK);
    let mut handle = std::ptr::null();
    assert_eq!(
        slot::<AddResult>(&OBJECT, 0x40)(this, &mut block, &mut handle),
        S_OK
    );
    assert!(!handle.is_null());
    let mut xuid = 0;
    assert_eq!(slot::<GetId>(&OBJECT, 0x58)(this, handle, &mut xuid), S_OK);
    assert_eq!(xuid, XUID);

    let mut name = [0u8; 16];
    let mut used = 0;
    let get = slot::<Gamertag>(&GAMERTAG_OBJECT, 0x18);
    assert_eq!(get(this, handle, 0, 16, name.as_mut_ptr(), &mut used), S_OK);
    assert_eq!(&name[..used], b"Player\0");
    assert_eq!(
        get(this, handle, 0, 2, name.as_mut_ptr(), &mut used),
        E_NOT_SUFFICIENT_BUFFER
    );

    type Age = extern "win64" fn(This, Handle, *mut u32) -> HRESULT;
    let mut age = 0;
    assert_eq!(slot::<Age>(&OBJECT, 0x98)(this, handle, &mut age), S_OK);
    assert_eq!(age, 3, "adult");
    type Token = extern "win64" fn(
        This,
        Handle,
        u32,
        *const c_char,
        *const c_char,
        usize,
        *const c_void,
        usize,
        *const c_void,
        *mut AsyncBlock,
    ) -> HRESULT;
    let (null, url) = (std::ptr::null(), c"https://example.invalid/");
    let token = slot::<Token>(&OBJECT, 0xb8);
    assert_eq!(
        token(
            this,
            handle,
            0,
            c"GET".as_ptr(),
            url.as_ptr(),
            0,
            null,
            0,
            null,
            &mut block
        ),
        S_OK
    );
    assert_eq!(
        xasync::XAsyncGetStatus(&mut block, true),
        FAILED_TO_GET_TOKEN
    );
}

/// The user owns every input device `gameinput` hands out, and no other.
#[test]
fn the_user_owns_the_input_devices() {
    type Find = extern "win64" fn(This, *const [u8; 32], *mut Handle) -> HRESULT;
    let this: This = &DEVICE_OBJECT;
    let find = slot::<Find>(&DEVICE_OBJECT, 0x18);
    let mut owner = std::ptr::null();
    let id = crate::modules::gameinput::a_device_id();
    assert_eq!(find(this, &id, &mut owner), S_OK);
    assert_eq!(owner, user());
    let mut none = std::ptr::null();
    assert_eq!(find(this, &[0xab; 32], &mut none), USER_NOT_FOUND);
    assert!(none.is_null());
}
