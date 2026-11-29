//! The portable half of Streamline: the mode table, and nothing that calls
//! NVIDIA's library.
//!
//! `streamline` is a Windows module because it loads `sl.interposer.dll` and
//! proxies D3D12 objects. What a title's renderer patch needs from it is
//! smaller than that: which render scale a DLSS mode asks for, the
//! FidelityFX quality number of the same ratio, and the `sl::DLSSMode`
//! constant. Those are arithmetic and a handful of integers, so they are
//! compiled everywhere — a host that will never load the library can still
//! name a mode, which is what `apps/victory`'s 1440p patch does.

#[path = "abi.rs"]
pub(crate) mod abi;
#[path = "plan.rs"]
pub mod plan;

pub use plan::Mode;
