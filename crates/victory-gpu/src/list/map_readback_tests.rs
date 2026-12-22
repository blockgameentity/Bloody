use victory_vulkan::stream::{Command, Stream, handles};

use super::{Candidate, Shape, eligible, plan};

const R32G32B32A32_FLOAT: u32 = 2;
const BC7_UNORM: u32 = 98;

fn one_by_one() -> Shape {
    Shape { dimension: 3, width: 1, height: 1, layers: 1, mips: 1, samples: 1, format: R32G32B32A32_FLOAT }
}

#[test]
fn only_a_single_uncompressed_texel_is_copied_back() {
    assert_eq!(eligible(one_by_one()), Some(16));
    for shape in [
        Shape { width: 2, ..one_by_one() },
        Shape { height: 2, ..one_by_one() },
        Shape { mips: 2, ..one_by_one() },
        Shape { layers: 2, ..one_by_one() },
        Shape { samples: 4, ..one_by_one() },
        Shape { dimension: 1, ..one_by_one() },
        Shape { format: BC7_UNORM, ..one_by_one() },
        Shape { format: 0, ..one_by_one() },
    ] {
        assert_eq!(eligible(shape), None, "{shape:?}");
    }
}

/// A stream that draws into `image`.
fn draws_into(image: u64) -> Stream {
    let mut stream = Stream::default();
    stream.push(Command::BeginTarget {
        color: vec![(handles::image(image), ash::vk::ImageView::null(), ash::vk::Format::R32G32B32A32_SFLOAT)],
        depth: None,
        extent: ash::vk::Extent2D { width: 1, height: 1 },
        clear: [0.0; 4],
    });
    stream.push(Command::EndRendering);
    stream
}

fn candidate(key: usize, image: u64) -> Candidate {
    let format = ash::vk::Format::R32G32B32A32_SFLOAT.as_raw();
    Candidate { key, image, format, address: 0x1000 * key as u64, bytes: 16 }
}

fn copies(stream: &Stream) -> Vec<(u64, u64)> {
    stream
        .commands()
        .iter()
        .filter_map(|c| match c {
            Command::CopyImageToBuffer(r) => {
                assert_eq!((r.extent, r.offset, r.sub), ((1, 1), (0, 0), (0, 0)));
                Some((ash::vk::Handle::as_raw(r.image), r.buffer_offset))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn only_a_texture_this_submission_renders_into_is_copied() {
    let mut streams = [draws_into(0x11), Stream::default()];
    let copied = plan(&mut streams, &[candidate(1, 0x11), candidate(2, 0x22)], true, |address, bytes| {
        assert_eq!(bytes, 16);
        Some((0x900, address + 4))
    });
    assert_eq!(copied, [1]);
    // The copy is the last command of the submission, after every pass.
    assert!(copies(&streams[0]).is_empty());
    assert_eq!(copies(&streams[1]), [(0x11, 0x1004)]);
}

#[test]
fn nothing_is_recorded_when_off_or_without_a_place() {
    let mut streams = [draws_into(0x11)];
    let before = streams[0].commands().len();
    assert!(plan(&mut streams, &[candidate(1, 0x11)], false, |_, _| Some((1, 0))).is_empty());
    assert!(plan(&mut streams, &[candidate(1, 0x11)], true, |_, _| None).is_empty());
    assert_eq!(streams[0].commands().len(), before);
}
