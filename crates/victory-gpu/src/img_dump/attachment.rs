//! Draw-local RT0 readback. The last color set globally may be on another list.
use super::{Command, Entry, MAX_IMAGE_BYTES, This, handles, texels};

/// Outside the range of table slots. Only an explicit rt0 asks for this copy.
pub(super) const RT0: u64 = u64::MAX;
pub(super) const PAIR: u64 = RT0 - 1;

pub(super) fn is_draw(command: &Command) -> bool {
    matches!(command,
        Command::Draw { .. } | Command::DrawIndexed { .. }
        | Command::DrawIndirect { .. } | Command::DrawIndexedIndirect { .. }
        | Command::DrawIndirectCount { .. } | Command::DrawIndexedIndirectCount { .. }
        | Command::DrawMeshTasks { .. } | Command::DrawMeshTasksIndirect { .. }
        | Command::DrawMeshTasksIndirectCount { .. }
    )
}

pub(super) fn ends_in_draw(stream: &super::Stream) -> bool {
    stream.commands().last().is_some_and(is_draw)
}

/// Only the final draw moves. The title records a list on one thread.
pub(super) fn before_draw(stream: &mut super::Stream, copy: Command) {
    debug_assert!(ends_in_draw(stream));
    let mut commands = std::mem::take(stream).into_commands();
    commands.insert(commands.len() - 1, copy);
    *stream = super::Stream::from_commands(commands);
}

/// Changed pixels only. Equal writes are invisible. Bounds are half-open, in
/// target coordinates. A cleared pixel has every byte zero, including alpha.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Changes {
    pub total: usize,
    pub widest: usize,
    pub bounds: Option<[usize; 4]>,
    pub all_zero: usize,
}

pub(super) fn changes(after: &[u8], before: &[u8], width: usize, stride: usize) -> Changes {
    let mut result = Changes::default();
    for (y, (a, b)) in after.chunks_exact(width * stride).zip(before.chunks_exact(width * stride)).enumerate() {
        if a == b {
            continue;
        }
        let start = result.total;
        for (x, (new, old)) in a.chunks_exact(stride).zip(b.chunks_exact(stride)).enumerate() {
            if new == old {
                continue;
            }
            result.total += 1;
            result.all_zero += usize::from(new.iter().all(|&b| b == 0));
            let bounds = result.bounds.get_or_insert([x, y, x + 1, y + 1]);
            bounds[0] = bounds[0].min(x);
            bounds[2] = bounds[2].max(x + 1);
            bounds[3] = y + 1;
        }
        result.widest = result.widest.max(result.total - start);
    }
    result
}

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
        depth: 1,
        levels: 1,
        stencil: false,
        fmt: Some(fmt),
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
    fn pair_counts_each_changed_pixel_once_within_its_row() {
        let a = [0; 8];
        let b = [1, 1, 0, 0, 1, 0, 0, 1];
        assert_eq!(changes(&a, &b, 2, 2), Changes { total: 3, widest: 2, bounds: Some([0, 0, 2, 2]), all_zero: 3 });
        assert_eq!(changes(&a, &a, 2, 2), Changes::default());
        let mut face = [0; 48];
        face[23] = 29; // Black with a material id, distinct from an unwritten pixel.
        assert_eq!(changes(&face, &[0; 48], 4, 4), Changes { total: 1, widest: 1, bounds: Some([1, 1, 2, 2]), all_zero: 0 });
    }

    #[test]
    fn pair_precedes_only_the_last_draw() {
        let mut stream = super::super::Stream::new();
        assert!(!ends_in_draw(&stream));
        stream.push(Command::DrawMeshTasks { x: 1, y: 1, z: 1 });
        stream.push(Command::DrawMeshTasks { x: 2, y: 1, z: 1 });
        before_draw(&mut stream, Command::EndRendering);
        assert!(matches!(stream.commands(), [
            Command::DrawMeshTasks { x: 1, .. }, Command::EndRendering, Command::DrawMeshTasks { x: 2, .. }
        ]));
    }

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
