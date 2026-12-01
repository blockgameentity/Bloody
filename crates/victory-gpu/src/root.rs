//! Root signatures.
//!
//! Serializing goes to the host's `D3D12SerializeRootSignature` (or its
//! versioned form): the description is laid out as on PC, and the blob it
//! returns works as the console's, whose two methods sit in the same slots.
//! The console's own flags (bit 24 and up) are dropped first.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, c_void};
use std::sync::OnceLock;

use crate::object::{
    self, E_INVALIDARG, E_NOTIMPL, HRESULT, Iid, Object, ROOT_SIGNATURE, Table, This, guid,
};
use crate::resource::PAGEABLE_IIDS;

const ROOT_SIGNATURE_IIDS: [Iid; 3] = [
    guid(
        0xc54a6b66,
        0x72df,
        0x4ee8,
        [0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const CONSOLE_FLAGS: u32 = 0xff00_0000;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Desc {
    pub(crate) parameter_count: u32,
    pub(crate) parameters: *const c_void,
    pub(crate) sampler_count: u32,
    pub(crate) samplers: *const c_void,
    pub(crate) flags: u32,
}

/// Every version's description starts with the fields of [`Desc`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VersionedDesc {
    pub(crate) version: u32,
    pub(crate) desc: Desc,
}

type Serialize =
    unsafe extern "win64" fn(*const Desc, u32, *mut *mut c_void, *mut *mut c_void) -> HRESULT;
type SerializeVersioned =
    unsafe extern "win64" fn(*const VersionedDesc, *mut *mut c_void, *mut *mut c_void) -> HRESULT;

/// An export of the host's `d3d12.dll` in System32, looked up once.
fn host_export(cache: &OnceLock<Option<usize>>, name: &CStr) -> Option<usize> {
    *cache.get_or_init(|| {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::LibraryLoader::{
                GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
            };
            let dll: Vec<u16> = "d3d12.dll".encode_utf16().chain([0]).collect();
            // SAFETY: a NUL-terminated name; System32 only.
            let module = unsafe {
                LoadLibraryExW(
                    dll.as_ptr(),
                    std::ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_SYSTEM32,
                )
            };
            if module.is_null() {
                return None;
            }
            // SAFETY: a loaded module and a NUL-terminated name.
            unsafe { GetProcAddress(module, name.as_ptr().cast()) }.map(|f| f as usize)
        }
        #[cfg(not(windows))]
        None
    })
}

fn without_console_flags(desc: Desc) -> Desc {
    if desc.flags & CONSOLE_FLAGS != 0 {
        tracing::debug!(
            flags = format_args!("{:#x}", desc.flags),
            "console root signature flags dropped"
        );
    }
    Desc {
        flags: desc.flags & !CONSOLE_FLAGS,
        ..desc
    }
}

/// `d3d12_xs!D3D12SerializeRootSignature`.
pub extern "win64" fn serialize(
    desc: *const Desc,
    version: u32,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
    let Some(address) = host_export(&FUNCTION, c"D3D12SerializeRootSignature") else {
        return crate::root_portable::serialize(&without_console_flags(desc), version, blob, error);
    };
    // SAFETY: the export has this signature; it takes what the title passed.
    unsafe {
        std::mem::transmute::<usize, Serialize>(address)(
            &without_console_flags(desc),
            version,
            blob,
            error,
        )
    }
}

/// `d3d12_xs!D3D12SerializeVersionedRootSignature`.
pub extern "win64" fn serialize_versioned(
    desc: *const VersionedDesc,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
    let desc = VersionedDesc {
        desc: without_console_flags(desc.desc),
        ..desc
    };
    let Some(address) = host_export(&FUNCTION, c"D3D12SerializeVersionedRootSignature") else {
        return crate::root_portable::serialize_versioned(&desc, blob, error);
    };
    // SAFETY: the export has this signature; it takes what the title passed.
    unsafe { std::mem::transmute::<usize, SerializeVersioned>(address)(&desc, blob, error) }
}

type Deserialize =
    unsafe extern "win64" fn(*const u8, usize, *const Iid, *mut *mut c_void) -> HRESULT;

/// `d3d12_xs!D3D12CreateRootSignatureDeserializer`: our blobs are the
/// host's serialization, so the host's deserializer reads them, and its
/// object (IUnknown, then the description getter) is laid out as the
/// console's. The title's upscaler asks with the PC interface id.
pub extern "win64" fn create_deserializer(
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut *mut c_void,
) -> HRESULT {
    // The host dereferences the interface id without checking it, so a null
    // one is answered here instead of crashing there; an empty blob is
    // malformed and rejected the same way.
    if blob.is_null() || size == 0 || iid.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
    let Some(address) = host_export(&FUNCTION, c"D3D12CreateRootSignatureDeserializer") else {
        return crate::root_portable::create_deserializer(blob, size, iid, out);
    };
    // SAFETY: the export has this signature; it takes what the title passed.
    unsafe { std::mem::transmute::<usize, Deserialize>(address)(blob, size, iid, out) }
}

#[repr(C)]
struct RootSignature {
    object: Object,
    /// The serialized form, kept for translating pipelines later.
    blob: Vec<u8>,
}

/// The console's serialized root signature, read as far as a Vulkan pipeline
/// layout needs it.
///
/// The blob's header is two dwords — a version and a parameter count — and
/// each parameter is four dwords: a kind and three arguments the kind
/// decides. That is the same layout D3D12's own
/// `D3D12_ROOT_SIGNATURE_DESC` serializes to, and the console kept it, which
/// is why a title's signature can be read here rather than asked for again.
///
/// What the arguments mean depends on the kind:
///
/// - **0, descriptor table.** The offset of the table in the signature's own
///   table list. A table is several ranges, which this backend lowers to
///   several bindings; the offset is what names them.
/// - **1, 32-bit constants.** The count in dwords, and the shader register.
/// - **2, 3, 4: CBV, SRV, UAV.** The shader register the view is bound to,
///   and the register space.
///
/// A blob shorter than its header claims is refused by
/// [`RootSignature::parameters`] rather than parsed past the end, because a
/// truncated signature is a title whose own structure is wrong and the
/// number is what names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParameterKind {
    /// A descriptor table: ranges of views at an offset in the table list.
    Table {
        /// The offset the table's ranges start at.
        offset: u32,
    },
    /// Inline 32-bit constants, which become a push-constant range.
    Constants {
        /// How many dwords, and the register they start at.
        dwords: u32,
        register: u32,
    },
    /// A constant buffer view, sampled view or unordered access view: one
    /// descriptor, named by its shader register.
    View {
        /// The console's kind number: 2 constant buffer, 3 sampled, 4
        /// unordered access.
        kind: u32,
        register: u32,
        space: u32,
    },
}

impl ParameterKind {
    /// The parameter one four-dword entry describes.
    ///
    /// A kind number this backend does not know is `None` rather than an
    /// error: a title may declare a parameter for a feature this backend
    /// does not implement, and the caller that lowers the signature decides
    /// whether that is fatal.
    pub fn of(words: [u32; 4]) -> Option<ParameterKind> {
        match words[0] {
            0 => Some(ParameterKind::Table { offset: words[1] }),
            1 => Some(ParameterKind::Constants {
                dwords: words[1],
                register: words[2],
            }),
            2..=4 => Some(ParameterKind::View {
                kind: words[0],
                register: words[1],
                space: words[2],
            }),
            _ => None,
        }
    }

    /// The descriptor kind this parameter becomes, as the backend's own.
    pub fn descriptor(&self) -> Option<victory_vulkan::descriptor::Kind> {
        use victory_vulkan::descriptor::Kind;
        match self {
            ParameterKind::Table { .. } => None,
            ParameterKind::Constants { .. } => Some(Kind::InlineUniform),
            ParameterKind::View { kind: 2, .. } => Some(Kind::UniformBuffer),
            ParameterKind::View { kind: 3, .. } => Some(Kind::SampledImage),
            ParameterKind::View { kind: 4, .. } => Some(Kind::StorageBuffer),
            ParameterKind::View { .. } => None,
        }
    }
}

impl RootSignature {
    /// The blob's version dword, or `None` for a blob too short to have one.
    pub fn version(&self) -> Option<u32> {
        self.blob
            .get(..4)
            .map(|b| u32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// The parameters, in the order the title declared them.
    ///
    /// `Err` names the byte the blob ran out at, which is the whole
    /// diagnosis: a signature that claims six parameters and carries two is a
    /// title bug, and the count is what says so.
    pub fn parameters(&self) -> Result<Vec<ParameterKind>, String> {
        let header = self.blob.get(..8).ok_or_else(|| {
            format!(
                "a root signature needs an 8-byte header, and this one is {} bytes",
                self.blob.len()
            )
        })?;
        let count = u32::from_ne_bytes([header[4], header[5], header[6], header[7]]);
        let mut parameters = Vec::with_capacity(count as usize);
        for index in 0..count {
            let start = 8 + index as usize * 16;
            let Some(entry) = self.blob.get(start..start + 16) else {
                return Err(format!(
                    "parameter {index} starts at byte {start}, past the signature's {} bytes",
                    self.blob.len()
                ));
            };
            let mut words = [0u32; 4];
            for (word, at) in words.iter_mut().zip(entry.chunks_exact(4)) {
                *word = u32::from_ne_bytes([at[0], at[1], at[2], at[3]]);
            }
            // A kind this backend does not know is skipped, not refused: the
            // signature is still readable and the caller that lowers it says
            // what it could not express.
            if let Some(kind) = ParameterKind::of(words) {
                parameters.push(kind);
            }
        }
        Ok(parameters)
    }

    /// The backend's signature for this one, ready to lower to a pipeline
    /// layout ([`victory_vulkan::signature::Signature::lower`]).
    ///
    /// The parameter's *index* is the entry and the binding number, and its
    /// shader register is not: a console shader reads a parameter by its
    /// position, which is what makes the two agree without renumbering an
    /// emitted module.
    pub fn signature(&self) -> Result<victory_vulkan::signature::Signature, String> {
        use victory_vulkan::signature::Parameter;
        let parameters = self.parameters()?;
        Ok(victory_vulkan::signature::Signature::new(
            parameters
                .iter()
                .enumerate()
                .map(|(index, kind)| {
                    let entry = index as u32;
                    match *kind {
                        ParameterKind::Constants { dwords, .. } => Parameter::Constants { dwords },
                        ParameterKind::View { kind: 2, .. } => Parameter::Constant {
                            entry,
                            offset: 0,
                            // A constant buffer's size is a bind-time fact on
                            // the console, so the view is declared as the
                            // whole entry and the offset narrows it.
                            size: 0,
                        },
                        ParameterKind::View { kind: 3, .. } => Parameter::Sampled {
                            entry,
                            sampler: None,
                        },
                        ParameterKind::View { kind: 4, .. } => Parameter::Buffer {
                            entry,
                            offset: 0,
                            size: 0,
                        },
                        // A table and an unknown view are the caller's to
                        // express; a table of ranges is several bindings, and
                        // this backend's `Signature` has one per parameter.
                        ParameterKind::Table { .. } | ParameterKind::View { .. } => {
                            Parameter::Buffer {
                                entry,
                                offset: 0,
                                size: 0,
                            }
                        }
                    }
                })
                .collect(),
        ))
    }
}

/// Device method.
pub(crate) extern "win64" fn create(
    _: This,
    _nodes: u32,
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if blob.is_null() || size == 0 {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes `size` bytes.
    let blob = unsafe { std::slice::from_raw_parts(blob, size) }.to_vec();
    tracing::debug!(size, "root signature");
    let root = Box::new(RootSignature {
        object: Object::new(&FUNCTIONS),
        blob,
    });
    object::hand_out(ROOT_SIGNATURE, root, iid, &ROOT_SIGNATURE_IIDS, out)
}

extern "win64" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ROOT_SIGNATURE_IIDS).then_some(this);
    object::answer(ROOT_SIGNATURE, iid, found, out)
}
extern "win64" fn release(this: This) -> u32 {
    object::release_boxed::<RootSignature>(this)
}

/// IUnknown 3, object 4, device child 1.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ROOT_SIGNATURE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{E_NOINTERFACE, E_POINTER, S_FALSE, S_OK, slot};

    /// An interface we do not implement.
    const OTHER_IID: Iid = guid(0x5a5a_5a5a, 0x5a5a, 0x5a5a, [0x5a; 8]);

    /// The shim hands the blob to the host unchanged; `create` keeps it, so
    /// any bytes serve.
    const BLOB: [u8; 4] = [0x01, 0x02, 0x03, 0x04];

    /// A serialized signature: version, then `count`, then four dwords a
    /// parameter.
    fn blob(version: u32, parameters: &[[u32; 4]]) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&version.to_ne_bytes());
        bytes.extend_from_slice(&(parameters.len() as u32).to_ne_bytes());
        for parameter in parameters {
            for word in parameter {
                bytes.extend_from_slice(&word.to_ne_bytes());
            }
        }
        bytes
    }

    fn signature_from(blob: Vec<u8>) -> RootSignature {
        RootSignature {
            object: Object::new(&FUNCTIONS),
            blob,
        }
    }

    /// The parameters of a signature read as a title declared them, and the
    /// inline constants come out as such rather than as a view.
    #[test]
    fn a_serialized_signature_is_read_parameter_by_parameter() {
        use victory_vulkan::signature::Parameter;
        let root = signature_from(blob(
            2,
            &[
                // A constant buffer at register 0, space 0.
                [2, 0, 0, 0],
                // Four dwords of inline constants at register 0.
                [1, 4, 0, 0],
                // A sampled view at register 1.
                [3, 1, 0, 0],
            ],
        ));
        assert_eq!(root.version(), Some(2));
        let parameters = root.parameters().expect("three parameters");
        assert_eq!(
            parameters,
            vec![
                ParameterKind::View {
                    kind: 2,
                    register: 0,
                    space: 0
                },
                ParameterKind::Constants {
                    dwords: 4,
                    register: 0
                },
                ParameterKind::View {
                    kind: 3,
                    register: 1,
                    space: 0
                },
            ]
        );
        let signature = root.signature().expect("lowerable");
        assert_eq!(signature.len(), 3);
        assert!(matches!(signature.parameters()[1], Parameter::Constants { dwords: 4 }));
        // The binding number is the parameter's index, not its register: a
        // console shader reads a parameter by position.
        assert_eq!(signature.parameters()[2].entry(), Some(2));
        let lowered = signature.lower(false).expect("a direct layout");
        assert_eq!(lowered.push_constants, 16);
        assert_eq!(lowered.bindings.len(), 2, "the constants are not a binding");
    }

    /// A blob that claims more parameters than it carries is refused, and
    /// the message names the byte — a truncated signature is a title bug and
    /// this is the only way to see which one.
    #[test]
    fn a_truncated_signature_names_the_byte_it_ran_out_at() {
        let root = signature_from(blob(2, &[[2, 0, 0, 0]]));
        assert_eq!(root.parameters().unwrap().len(), 1);

        let mut truncated = blob(2, &[[2, 0, 0, 0], [3, 1, 0, 0]]);
        truncated.truncate(8 + 16 + 8);
        let error = signature_from(truncated)
            .parameters()
            .expect_err("the second parameter is half there");
        assert!(error.contains("24"), "{error}");

        let short = signature_from(vec![1, 0, 0]);
        assert!(short.parameters().is_err(), "no header at all");
        assert_eq!(short.version(), None);
    }

    /// A kind this backend does not know is skipped rather than refusing the
    /// whole signature: a title may declare a parameter for a feature this
    /// backend does not implement.
    #[test]
    fn an_unknown_parameter_kind_is_skipped() {
        let root = signature_from(blob(2, &[[9, 0, 0, 0], [2, 0, 0, 0]]));
        let parameters = root.parameters().expect("the known one is read");
        assert_eq!(parameters.len(), 1);
        assert!(matches!(
            parameters[0],
            ParameterKind::View { kind: 2, .. }
        ));
        assert_eq!(ParameterKind::of([9, 0, 0, 0]), None);
        assert_eq!(
            ParameterKind::View { kind: 2, register: 0, space: 0 }.descriptor(),
            Some(victory_vulkan::descriptor::Kind::UniformBuffer)
        );
        assert_eq!(ParameterKind::Table { offset: 0 }.descriptor(), None);
    }

    fn created(iid: &Iid) -> This {
        let mut out = std::ptr::null();
        let hr = create(
            std::ptr::null(),
            0,
            BLOB.as_ptr(),
            BLOB.len(),
            iid,
            &mut out,
        );
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        out
    }

    /// The host's structures, field for field (64-bit layout).
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn descriptions_keep_the_pc_layout() {
        assert_eq!(std::mem::size_of::<Desc>(), 40);
        assert_eq!(std::mem::offset_of!(Desc, parameter_count), 0);
        assert_eq!(std::mem::offset_of!(Desc, parameters), 8);
        assert_eq!(std::mem::offset_of!(Desc, sampler_count), 16);
        assert_eq!(std::mem::offset_of!(Desc, samplers), 24);
        assert_eq!(std::mem::offset_of!(Desc, flags), 32);
        assert_eq!(std::mem::size_of::<VersionedDesc>(), 48);
        assert_eq!(std::mem::offset_of!(VersionedDesc, version), 0);
        assert_eq!(std::mem::offset_of!(VersionedDesc, desc), 8);
    }

    #[test]
    fn console_flags_are_dropped_and_the_rest_kept() {
        assert_eq!(CONSOLE_FLAGS, 0xff00_0000);
        let desc = Desc {
            parameter_count: 2,
            parameters: BLOB.as_ptr().cast(),
            sampler_count: 1,
            samplers: BLOB.as_ptr().cast(),
            flags: 0xffff_ffff,
        };
        let plain = without_console_flags(desc);
        assert_eq!(plain.flags, 0x00ff_ffff);
        assert_eq!((plain.parameter_count, plain.sampler_count), (2, 1));
        assert!(std::ptr::eq(plain.parameters, desc.parameters));
        assert!(std::ptr::eq(plain.samplers, desc.samplers));

        let low = Desc {
            flags: 0x00ab_cdef,
            ..desc
        };
        assert_eq!(without_console_flags(low).flags, 0x00ab_cdef);
        let none = Desc { flags: 0, ..desc };
        assert_eq!(without_console_flags(none).flags, 0);
    }

    #[test]
    fn serializers_reject_a_null_description() {
        let mut blob = std::ptr::null_mut();
        let mut error = std::ptr::null_mut();
        assert_eq!(
            serialize(std::ptr::null(), 1, &mut blob, &mut error),
            E_INVALIDARG
        );
        assert_eq!(
            serialize_versioned(std::ptr::null(), &mut blob, &mut error),
            E_INVALIDARG
        );
        assert!(blob.is_null() && error.is_null());
    }

    /// A null `riid` used to be forwarded to the host, which dereferences it
    /// (an access violation in `d3d12.dll`); an empty blob is malformed.
    #[test]
    fn deserializer_creation_rejects_missing_arguments() {
        let iid = ROOT_SIGNATURE_IIDS[0];
        let mut out = std::ptr::null_mut();
        assert_eq!(
            create_deserializer(std::ptr::null(), BLOB.len(), &iid, &mut out),
            E_INVALIDARG
        );
        assert_eq!(
            create_deserializer(BLOB.as_ptr(), BLOB.len(), std::ptr::null(), &mut out),
            E_INVALIDARG
        );
        assert_eq!(
            create_deserializer(BLOB.as_ptr(), 0, &iid, &mut out),
            E_INVALIDARG
        );
        assert_eq!(
            create_deserializer(BLOB.as_ptr(), BLOB.len(), &iid, std::ptr::null_mut()),
            E_INVALIDARG
        );
        assert!(out.is_null());
    }

    #[test]
    fn creating_a_root_signature_checks_its_arguments() {
        let iid = ROOT_SIGNATURE_IIDS[0];
        let mut out = std::ptr::null();
        assert_eq!(
            create(
                std::ptr::null(),
                0,
                std::ptr::null(),
                BLOB.len(),
                &iid,
                &mut out
            ),
            E_INVALIDARG
        );
        assert_eq!(
            create(std::ptr::null(), 0, BLOB.as_ptr(), 0, &iid, &mut out),
            E_INVALIDARG
        );
        assert!(out.is_null());

        // An unknown interface is dropped, and the answer is null.
        assert_eq!(
            create(
                std::ptr::null(),
                0,
                BLOB.as_ptr(),
                BLOB.len(),
                &OTHER_IID,
                &mut out
            ),
            E_NOINTERFACE
        );
        assert!(out.is_null());
        assert_eq!(
            create(
                std::ptr::null(),
                0,
                BLOB.as_ptr(),
                BLOB.len(),
                std::ptr::null(),
                &mut out
            ),
            E_NOINTERFACE
        );
        assert!(out.is_null());

        // Nowhere to write means the title only asked whether creation works.
        assert_eq!(
            create(
                std::ptr::null(),
                0,
                BLOB.as_ptr(),
                BLOB.len(),
                &iid,
                std::ptr::null_mut()
            ),
            S_FALSE
        );
    }

    #[test]
    fn every_known_interface_creates_a_working_object() {
        let root = created(&ROOT_SIGNATURE_IIDS[0]);
        let query = slot::<extern "win64" fn(This, *const Iid, *mut This) -> HRESULT>(root, 0);
        for iid in &ROOT_SIGNATURE_IIDS {
            let mut out = std::ptr::null();
            assert_eq!(query(root, iid, &mut out), S_OK);
            assert!(std::ptr::eq(out, root));
            assert_eq!(object::release(out), 1, "the original reference remains");
        }
        let mut out = std::ptr::null();
        assert_eq!(query(root, &OTHER_IID, &mut out), E_NOINTERFACE);
        assert!(out.is_null());
        assert_eq!(query(root, std::ptr::null(), &mut out), E_NOINTERFACE);
        assert_eq!(
            query(root, &ROOT_SIGNATURE_IIDS[0], std::ptr::null_mut()),
            E_POINTER
        );
        assert_eq!(object::release(root), 0);
    }

    #[test]
    fn the_table_has_the_object_and_device_child_slots() {
        let root = created(&ROOT_SIGNATURE_IIDS[1]);
        // SetPrivateDataInterface is the one object method left out.
        assert_eq!(
            slot::<extern "win64" fn() -> HRESULT>(root, 0x28)(),
            E_NOTIMPL
        );
        assert_eq!(
            slot::<extern "win64" fn(This, *const u16) -> HRESULT>(root, 0x30)(
                root,
                std::ptr::null()
            ),
            S_OK
        );
        // GetDevice: an unknown interface is answered, not dereferenced.
        let mut device = std::ptr::null();
        let get_device =
            slot::<extern "win64" fn(This, *const Iid, *mut This) -> HRESULT>(root, 0x38);
        assert_eq!(
            get_device(root, std::ptr::null(), &mut device),
            E_NOINTERFACE
        );
        assert!(device.is_null());
        assert_eq!(object::release(root), 0);
    }

    /// One 32-bit constant at b0, serialized by the host, then created.
    #[cfg(windows)]
    #[test]
    fn host_serialized_blobs_create_root_signatures() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_ROOT_CONSTANTS, D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_0,
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, D3D12_SHADER_VISIBILITY_ALL,
        };
        let parameter = D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 1,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let desc = Desc {
            parameter_count: 1,
            parameters: (&raw const parameter).cast(),
            sampler_count: 0,
            samplers: std::ptr::null(),
            flags: 0x0100_0001,
        };
        let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(serialize(&desc, 1, &mut blob, &mut error), S_OK);
        let blob = blob.cast_const().cast::<Object>();
        let data = slot::<extern "win64" fn(This) -> *const u8>(blob, 0x18)(blob);
        let size = slot::<extern "win64" fn(This) -> usize>(blob, 0x20)(blob);
        assert!(size > 0);
        let null = std::ptr::null();
        let mut root = null;
        assert_eq!(
            create(null, 0, data, size, &ROOT_SIGNATURE_IIDS[0], &mut root),
            S_OK
        );
        assert_eq!(slot::<extern "win64" fn(This) -> u32>(root, 0x10)(root), 0);
        slot::<extern "win64" fn(This) -> u32>(blob, 0x10)(blob);
    }

    /// The host's deserializer reads our blobs back (the upscaler's call).
    #[cfg(windows)]
    #[test]
    fn our_blobs_deserialize_on_the_host() {
        use windows::Win32::Graphics::Direct3D12::ID3D12RootSignatureDeserializer;
        use windows::core::Interface;
        let desc = VersionedDesc {
            version: 1,
            desc: Desc {
                parameter_count: 0,
                parameters: std::ptr::null(),
                sampler_count: 0,
                samplers: std::ptr::null(),
                flags: 1,
            },
        };
        let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(serialize_versioned(&desc, &mut blob, &mut error), S_OK);
        let blob = blob.cast_const().cast::<Object>();
        let data = slot::<extern "win64" fn(This) -> *const u8>(blob, 0x18)(blob);
        let size = slot::<extern "win64" fn(This) -> usize>(blob, 0x20)(blob);
        let iid: Iid = ID3D12RootSignatureDeserializer::IID.to_u128().to_be_bytes();
        let iid = guid(
            u32::from_be_bytes(iid[0..4].try_into().unwrap()),
            u16::from_be_bytes(iid[4..6].try_into().unwrap()),
            u16::from_be_bytes(iid[6..8].try_into().unwrap()),
            iid[8..16].try_into().unwrap(),
        );
        let mut out = std::ptr::null_mut();
        assert_eq!(create_deserializer(data, size, &iid, &mut out), S_OK);
        // SAFETY: the host handed out this interface.
        let deserializer = unsafe { ID3D12RootSignatureDeserializer::from_raw(out) };
        // SAFETY: valid while the deserializer lives.
        let read = unsafe { &*deserializer.GetRootSignatureDesc() };
        assert_eq!((read.NumParameters, read.Flags.0), (0, 1));
        slot::<extern "win64" fn(This) -> u32>(blob, 0x10)(blob);
    }

    /// Version 1.0 through the versioned entry point, with a console flag.
    #[cfg(windows)]
    #[test]
    fn versioned_descriptions_serialize_on_the_host() {
        let desc = VersionedDesc {
            version: 1,
            desc: Desc {
                parameter_count: 0,
                parameters: std::ptr::null(),
                sampler_count: 0,
                samplers: std::ptr::null(),
                flags: 0x0200_0001,
            },
        };
        let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(serialize_versioned(&desc, &mut blob, &mut error), S_OK);
        let blob = blob.cast_const().cast::<Object>();
        assert!(slot::<extern "win64" fn(This) -> usize>(blob, 0x20)(blob) > 0);
        slot::<extern "win64" fn(This) -> u32>(blob, 0x10)(blob);
        assert_eq!(
            serialize_versioned(std::ptr::null(), &mut blob.cast_mut().cast(), &mut error),
            E_INVALIDARG
        );
    }

    /// Truncated and nonsense blobs reach the host, which rejects them
    /// without writing an object.
    #[cfg(windows)]
    #[test]
    fn malformed_blobs_are_rejected_by_the_host() {
        use windows::Win32::Graphics::Direct3D12::ID3D12RootSignatureDeserializer;
        use windows::core::Interface;
        let desc = VersionedDesc {
            version: 1,
            desc: Desc {
                parameter_count: 0,
                parameters: std::ptr::null(),
                sampler_count: 0,
                samplers: std::ptr::null(),
                flags: 1,
            },
        };
        let (mut blob, mut error) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(serialize_versioned(&desc, &mut blob, &mut error), S_OK);
        let blob = blob.cast_const().cast::<Object>();
        let data = slot::<extern "win64" fn(This) -> *const u8>(blob, 0x18)(blob);
        let size = slot::<extern "win64" fn(This) -> usize>(blob, 0x20)(blob);
        let iid: Iid = ID3D12RootSignatureDeserializer::IID.to_u128().to_be_bytes();
        let iid = guid(
            u32::from_be_bytes(iid[0..4].try_into().unwrap()),
            u16::from_be_bytes(iid[4..6].try_into().unwrap()),
            u16::from_be_bytes(iid[6..8].try_into().unwrap()),
            iid[8..16].try_into().unwrap(),
        );
        let mut out = std::ptr::null_mut();
        assert_eq!(
            create_deserializer(data, size - 1, &iid, &mut out),
            E_INVALIDARG
        );
        assert!(out.is_null());
        let garbage = [0xffu8; 64];
        assert_eq!(
            create_deserializer(garbage.as_ptr(), garbage.len(), &iid, &mut out),
            E_INVALIDARG
        );
        assert!(out.is_null());
        slot::<extern "win64" fn(This) -> u32>(blob, 0x10)(blob);
    }
}
