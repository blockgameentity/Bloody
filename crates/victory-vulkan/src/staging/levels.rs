//! A texture's whole mip chain and array in one staged copy: every level's
//! rows in one staging range, one command buffer, one barrier pair.
//!
//! [`Uploads::upload`] fills mip 0 of layer 0 only. An image made with a mip
//! chain whose other levels are never written shows, at those levels,
//! whatever its memory held before (another texture's blocks in a reused
//! image block): the sampler picks a lower mip for anything at a distance.

use std::sync::atomic::Ordering::Relaxed;

use ash::vk;

use super::plan::{self, Plan, Rect};
use super::{BYTES, Job, UPLOADS, Uploads};
use crate::device::Device;
use crate::image::Image;

/// The planned levels of an upload and the staging bytes they take: each
/// level's offset from the range's start, aligned to its plan's alignment.
pub(super) fn layout(
    format: vk::Format,
    (width, height): (u32, u32),
    levels: &[((u32, u32), &[u8])],
    limits: plan::Limits,
) -> Result<(Vec<(Plan, u64)>, u64), String> {
    let mut plans = Vec::with_capacity(levels.len());
    let mut total = 0u64;
    for &((mip, _), src) in levels {
        let (w, h) = plan::level_extent(width, height, mip);
        let plan = plan::plan(format, w, h, Rect::whole(w, h), limits)
            .ok_or_else(|| format!("{format:?} has no known byte size"))?;
        let need = plan.src_pitch * plan.rows;
        if (src.len() as u64) < need {
            return Err(format!("{} bytes for mip {mip}, which needs {need}", src.len()));
        }
        let at = total.next_multiple_of(plan.align.max(1));
        total = at + plan.size;
        plans.push((plan, at));
    }
    Ok((plans, total))
}

impl Uploads {
    /// Mip 0 of `image` from `bytes`, ending in `to_layout`.
    pub fn upload_with_layout(
        &self,
        device: &Device,
        image: &Image,
        bytes: &[u8],
        to_layout: vk::ImageLayout,
    ) -> Result<(), String> {
        let d = image.description();
        let plan = plan::plan(
            d.format,
            d.width,
            d.height,
            Rect::whole(d.width, d.height),
            self.limits,
        )
        .ok_or_else(|| format!("{:?} has no known byte size", d.format))?;
        let need = plan.src_pitch * plan.rows;
        if (bytes.len() as u64) < need {
            return Err(format!(
                "{} bytes for an image that needs {need}",
                bytes.len()
            ));
        }
        self.copy(
            device,
            Job {
                image,
                from: vk::ImageLayout::UNDEFINED,
                to: to_layout,
                sub: (0, 0),
                plan,
                src: bytes,
            },
        )?;
        UPLOADS.fetch_add(1, Relaxed);
        Ok(())
    }

    /// `levels` (`((mip, layer), tight rows of the whole level)`) into an
    /// image whose contents are not wanted: the image ends in
    /// `SHADER_READ_ONLY_OPTIMAL`. One submission for all of them.
    pub fn upload_levels(
        &self,
        device: &Device,
        image: &Image,
        levels: &[((u32, u32), &[u8])],
    ) -> Result<(), String> {
        self.upload_levels_with_layout(
            device,
            image,
            levels,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
    }

    /// Like [`upload_levels`](Self::upload_levels), ending in `to_layout`.
    pub fn upload_levels_with_layout(
        &self,
        device: &Device,
        image: &Image,
        levels: &[((u32, u32), &[u8])],
        to_layout: vk::ImageLayout,
    ) -> Result<(), String> {
        let d = image.description();
        if let Some(&((mip, layer), _)) = levels.iter().find(|((m, l), _)| *m >= d.mips || *l >= d.layers) {
            return Err(format!("mip {mip} layer {layer} is outside the image"));
        }
        let (plans, total) = layout(d.format, (d.width, d.height), levels, self.limits)?;
        let Some(&(first, _)) = plans.first() else {
            return Ok(());
        };
        if plans.len() == 1 {
            let job = Job {
                image,
                from: vk::ImageLayout::UNDEFINED,
                to: to_layout,
                sub: levels[0].0,
                plan: first,
                src: levels[0].1,
            };
            self.copy(device, job)?;
            UPLOADS.fetch_add(1, Relaxed);
            return Ok(());
        }
        let whole = Plan { size: total, ..first };
        let staged = self.reserve(device, &whole)?;
        let written = (|| {
            for (&(plan, at), &(_, src)) in plans.iter().zip(levels) {
                // SAFETY: the ring hands this range to this call alone, and
                // the GPU reads it only after the submission below.
                let dst = unsafe { staged.buffer.bytes_mut(staged.offset + at, plan.size) }
                    .ok_or_else(|| "the staging range is outside its buffer".to_owned())?;
                plan::copy_rows(&plan, src, dst).ok_or_else(|| "the source is shorter than its rows".to_owned())?;
            }
            Ok::<(), String>(())
        })();
        // Avoid heap allocation for typical mip chains (<= 16 levels).
        const STACK_REGIONS: usize = 16;
        let sent = written.and_then(|()| {
            if plans.len() <= STACK_REGIONS {
                let mut stack = [vk::BufferImageCopy::default(); STACK_REGIONS];
                for (i, (&(plan, at), &(sub, _))) in plans.iter().zip(levels).enumerate() {
                    stack[i] = plan::region(&plan, staged.offset + at, d.format, sub);
                }
                self.submit_regions(
                    device,
                    image,
                    vk::ImageLayout::UNDEFINED,
                    to_layout,
                    &stack[..plans.len()],
                    &staged,
                )
            } else {
                let region: Vec<vk::BufferImageCopy> = plans
                    .iter()
                    .zip(levels)
                    .map(|(&(plan, at), &(sub, _))| {
                        plan::region(&plan, staged.offset + at, d.format, sub)
                    })
                    .collect();
                self.submit_regions(
                    device,
                    image,
                    vk::ImageLayout::UNDEFINED,
                    to_layout,
                    &region,
                    &staged,
                )
            }
        });
        match sent {
            Ok(value) => {
                self.seal(&staged.home, value);
                BYTES.fetch_add(total, Relaxed);
                UPLOADS.fetch_add(1, Relaxed);
                Ok(())
            }
            Err(e) => {
                self.seal(&staged.home, 0);
                Err(e)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: plan::Limits = plan::Limits { row_pitch: 1, offset: 4 };

    /// Each level is measured at its own size and starts aligned: 64x64 BC7
    /// is 16x16 blocks (4096 B), mip 1 8x8 (1024 B), mip 6 (1x1) one block.
    #[test]
    fn levels_follow_each_other_aligned() {
        let bc7 = vk::Format::BC7_UNORM_BLOCK;
        let rows = vec![0u8; 4096];
        let levels: Vec<((u32, u32), &[u8])> = (0..7).map(|m| ((m, 0), &rows[..])).collect();
        let (plans, total) = layout(bc7, (64, 64), &levels, LIMITS).expect("planned");
        let sizes: Vec<u64> = plans.iter().map(|(p, _)| p.size).collect();
        assert_eq!(sizes, [4096, 1024, 256, 64, 16, 16, 16]);
        let offsets: Vec<u64> = plans.iter().map(|&(_, at)| at).collect();
        assert_eq!(offsets, [0, 4096, 5120, 5376, 5440, 5456, 5472]);
        assert_eq!(total, 5488);
        for (p, at) in &plans {
            assert_eq!(at % p.align, 0);
        }
    }

    /// A level whose rows are short is refused before anything is staged.
    #[test]
    fn a_short_level_is_refused() {
        let rgba = vk::Format::R8G8B8A8_UNORM;
        let mip0 = vec![0u8; 16 * 16 * 4];
        let short = vec![0u8; 8 * 8 * 4 - 1];
        let levels = [((0, 0), &mip0[..]), ((1, 0), &short[..])];
        assert!(layout(rgba, (16, 16), &levels, LIMITS).is_err());
    }
}
