//! Descriptor heaps, and the buffer a shader reads them through.
//!
//! [`table`] is the heap's *layout*: what an entry means, how wide it is and
//! where it sits relative to the heap's address. It is plain data, so it is
//! tested with no driver. [`buffer`] owns the `VkBuffer` and the device
//! address that layout describes.

pub mod bound;
pub mod buffer;
pub mod plan;
mod table;

pub use buffer::{Buffer, GpuHeap, Sizes, Target, descriptor_type, loader, sizes, supported};
pub use table::{Entry, Heap, Kind, STRIDE, address_of, binding, format_word, index_of};
