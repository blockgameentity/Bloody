//! Texture copies and read-backs: the copy location titles pass, and what
//! a `CopyTextureRegion` into a buffer costs on the host.

use super::This;
/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    pub(super) resource: This,
    pub(super) kind: u32,
    pub(super) footprint: crate::resource::PlacedFootprint,
}

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission. Texture to buffer (read back) is not done
/// yet.
pub(crate) extern "win64" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_RECORD_COPY);
    if super::defer::enabled() && !super::defer::replaying() && !this.is_null() {
        // SAFETY: the title passes both locations (null is tolerated), and a box when copying a subrect.
        let (dst, src, source_box) = unsafe { (dst.as_ref().copied(), src.as_ref().copied(), source_box.as_ref().copied()) };
        let (Some(dst), Some(src)) = (dst, src) else {
            return;
        };
        if dst.kind == 0 && src.kind == 1 {
            match super::copy_vulkan::capture_buf_to_tex(&dst, (x, y, z), &src, source_box.as_ref()) {
                Ok(snap) => {
                    super::defer::take(this, || super::defer::Op::CopyBufToTex(snap));
                }
                Err(why) => {
                    super::copy_vulkan::report_error(&dst, (x, y, z), &src, source_box.as_ref(), why);
                }
            }
        } else {
            let op = Box::new(super::copy_vulkan::CopyTexOp { dst, at: (x, y, z), src, source_box });
            super::defer::take(this, || super::defer::Op::CopyTextureRegion(op));
        }
        return;
    }
    super::copy_vulkan::copy_texture_region(this, dst, x, y, z, src, source_box);
}


#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "win64" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

#[inline(never)] // One address: `free_hooks` tests the tables by it.
pub(crate) extern "win64" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    let _ = (this, dst, dst_sub, src, src_sub, format);
}
