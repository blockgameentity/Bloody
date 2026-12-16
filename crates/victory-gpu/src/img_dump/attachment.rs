//! Draw-local RT0 readback. The last color set globally may be on another list.
use super::{Command, Entry, MAX_IMAGE_BYTES, This, handles, texels};

/// Outside the range of table slots. Only an explicit rt0 asks for this copy.
pub(super) const RT0: u64 = u64::MAX;

fn current(commands: &[Command]) -> Option<(u64, u32, u32)> {
    for command in commands.iter().rev() {
        match command {
            Command::EndRendering => return None,
            Command::BeginTarget { color, extent, .. } => {
                let (image, _, _) = color.first()?;
                return Some((handles::image_raw(*image), extent.width, extent.height));
            }
            _ => {}
        }
    }
    None
}

pub(super) fn first_color(this: This) -> Option<Entry> {
    // Drop the list guard before looking up the resource or appending copies.
    let (raw, width, height) = current(crate::list::vulkan(this)?.stream().commands())?;
    let key = crate::target::key_of_image(raw)?;
    let info = crate::target::info_of_key(key)?;
    // The copy command below addresses mip 0 and layer 0. Never infer a
    // subresource from the viewport or accidentally copy a replacement image.
    if info.raw != raw || info.layers != 1 || info.mips != 1 || (info.width, info.height) != (width, height) {
        return None;
    }
    let fmt = texels::classify(info.bits)?;
    let bytes = u64::from(width).checked_mul(u64::from(height))?.checked_mul(fmt.bytes() as u64)?;
    if bytes == 0 || bytes > MAX_IMAGE_BYTES {
        return None;
    }
    Some(Entry {
        name: "rt0".into(),
        width,
        height,
        fmt,
        image: (raw, info.bits),
        offset: 0,
        bytes,
        desc: format!("RT0 key={key:#x} vk_image={raw:#x} vkfmt={}", info.bits),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_current_lists_open_color_is_copied() {
        let begin = |image| Command::BeginTarget {
            color: vec![(handles::image(image), handles::image_view(1), handles::format(97))],
            depth: None,
            extent: handles::extent(2560, 1440),
            clear: [0.0; 4],
        };
        let mut commands = vec![begin(7), Command::EndRendering];
        assert_eq!(current(&commands), None);
        commands.push(begin(8));
        assert_eq!(current(&commands), Some((8, 2560, 1440)));
        commands.push(Command::BeginTarget {
            color: Default::default(),
            depth: None,
            extent: handles::extent(1, 1),
            clear: [0.0; 4],
        });
        assert_eq!(current(&commands), None);
    }
}
