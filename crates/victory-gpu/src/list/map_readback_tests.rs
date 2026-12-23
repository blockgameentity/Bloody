use ash::vk;
use victory_vulkan::copy_region::ImageRegion;
use victory_vulkan::stream::{ClearValue, Command, Stream, handles};

use super::{
    Candidate, CopySpec, MAX_LINEAR_BYTES, MOST, Shape, WriteMask, eligible, eligible_linear, plan,
    remember, written_kinds,
};

const R32G32B32A32_FLOAT: u32 = 2;
const R8_UNORM: u32 = 61;
const BC7_UNORM: u32 = 98;

fn one_by_one() -> Shape {
    Shape { dimension: 3, width: 1, height: 1, layers: 1, mips: 1, samples: 1, format: R32G32B32A32_FLOAT }
}

fn shape_2d(width: u64, height: u32, format: u32) -> Shape {
    Shape { dimension: 3, width, height, layers: 1, mips: 1, samples: 1, format }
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

#[test]
fn small_linear_and_pitched_textures_compute_exact_copy_spec() {
    // 5x1 RGBA32F exposure texture, tightly packed (80 bytes).
    let exposure = shape_2d(5, 1, R32G32B32A32_FLOAT);
    assert_eq!(
        eligible_linear(exposure, 80, 0, true),
        Some(CopySpec { extent: (5, 1), row_length: 0, src_offset: 0, bytes: 80, is_one_by_one: false })
    );
    // 32x32 R8_UNORM trail map with 256-byte row pitch (D3D12 pitched alignment).
    // Last byte needed: (32 - 1) * 256 + 32 = 7968 bytes.
    let trail = shape_2d(32, 32, R8_UNORM);
    assert_eq!(
        eligible_linear(trail, 256, 64, true),
        Some(CopySpec { extent: (32, 32), row_length: 256, src_offset: 64, bytes: 7968, is_one_by_one: false })
    );
    // 1D linear 1k block (256 x R32F or 1024 x R8_UNORM).
    let block_1k = Shape { dimension: 2, width: 1024, height: 1, layers: 1, mips: 1, samples: 1, format: R8_UNORM };
    assert_eq!(
        eligible_linear(block_1k, 0, 0, true),
        Some(CopySpec { extent: (1024, 1), row_length: 0, src_offset: 0, bytes: 1024, is_one_by_one: false })
    );
    // Rejected cases: tiled, compressed, multi-mip/layer/MSAA, bad pitch, oversized (glyph atlas).
    assert_eq!(eligible_linear(trail, 256, 0, false), None, "tiled");
    assert_eq!(eligible_linear(shape_2d(4, 4, BC7_UNORM), 16, 0, true), None, "compressed");
    assert_eq!(eligible_linear(Shape { mips: 2, ..trail }, 256, 0, true), None, "multi-mip");
    assert_eq!(eligible_linear(Shape { layers: 2, ..trail }, 256, 0, true), None, "array");
    assert_eq!(eligible_linear(Shape { samples: 2, ..trail }, 256, 0, true), None, "msaa");
    assert_eq!(eligible_linear(trail, 16, 0, true), None, "pitch narrower than width");
    assert_eq!(eligible_linear(shape_2d(8, 2, R32G32B32A32_FLOAT), 130, 0, true), None, "unaligned pitch");
    assert_eq!(eligible_linear(shape_2d(2048, 2048, R8_UNORM), 2048, 0, true), None, "glyph atlas exceeds cap");
    assert_eq!(eligible_linear(shape_2d(MAX_LINEAR_BYTES + 1, 1, R8_UNORM), 0, 0, true), None, "over cap");
}

/// A stream that draws into `image`.
fn draws_into(image: u64) -> Stream {
    let mut stream = Stream::default();
    stream.push(Command::BeginTarget {
        color: vec![(handles::image(image), vk::ImageView::null(), vk::Format::R32G32B32A32_SFLOAT)],
        depth: None,
        extent: vk::Extent2D { width: 1, height: 1 },
        clear: [0.0; 4],
    });
    stream.push(Command::EndRendering);
    stream
}

fn candidate(key: usize, image: u64) -> Candidate {
    let format = vk::Format::R32G32B32A32_SFLOAT.as_raw();
    Candidate {
        key,
        image,
        format,
        address: 0x1000 * key as u64,
        src_offset: 0,
        extent: (1, 1),
        row_length: 0,
        bytes: 16,
        uav_written: false,
    }
}

fn copies(stream: &Stream) -> Vec<(u64, u64, (u32, u32), u32)> {
    stream
        .commands()
        .iter()
        .filter_map(|c| match c {
            Command::CopyImageToBuffer(r) => {
                assert_eq!((r.offset, r.sub), ((0, 0), (0, 0)));
                Some((vk::Handle::as_raw(r.image), r.buffer_offset, r.extent, r.row_length))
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
    assert_eq!(copies(&streams[1]), [(0x11, 0x1004, (1, 1), 0)]);
}

#[test]
fn clears_copies_and_compute_uav_writes_trigger_a_single_readback() {
    let mut stream = Stream::default();
    stream.push(Command::ClearColorImage {
        image: handles::image(0x11),
        layout: vk::ImageLayout::GENERAL,
        color: [0.0; 4],
    });
    stream.push(Command::ClearTarget {
        image: handles::image(0x12),
        format: vk::Format::R32G32B32A32_SFLOAT,
        value: ClearValue::Color([1.0; 4]),
        area: None,
    });
    stream.push(Command::CopyBufferToImage {
        src: handles::buffer(0x500),
        src_offset: 0,
        image: handles::image(0x13),
        extent: vk::Extent2D { width: 5, height: 1 },
    });
    stream.push(Command::CopyImage {
        from: handles::image(0x99),
        to: handles::image(0x14),
        extent: vk::Extent2D { width: 1, height: 1 },
    });
    stream.push(Command::CopyImageRegion(ImageRegion {
        from: handles::image(0x98),
        to: handles::image(0x15),
        from_format: vk::Format::R8_UNORM,
        to_format: vk::Format::R8_UNORM,
        from_sub: (0, 0),
        to_sub: (0, 0),
        from_offset: (0, 0),
        to_offset: (0, 0),
        extent: (32, 32),
    }));
    // Dispatch triggers readback for UAV-bound candidate 0x16, not non-UAV 0x17.
    stream.push(Command::Dispatch { x: 1, y: 1, z: 1 });
    // Candidate 0x11 also drawn in a render pass: must still be copied only once.
    stream.push(Command::BeginTarget {
        color: vec![(handles::image(0x11), vk::ImageView::null(), vk::Format::R32G32B32A32_SFLOAT)],
        depth: None,
        extent: vk::Extent2D { width: 1, height: 1 },
        clear: [0.0; 4],
    });
    stream.push(Command::EndRendering);

    let c_uav = Candidate { uav_written: true, ..candidate(6, 0x16) };
    let c_idle = candidate(7, 0x17);
    let c_pitched = Candidate {
        src_offset: 64,
        extent: (32, 32),
        row_length: 256,
        bytes: 7968,
        format: vk::Format::R8_UNORM.as_raw(),
        ..candidate(5, 0x15)
    };
    let candidates = [
        candidate(1, 0x11),
        candidate(2, 0x12),
        candidate(3, 0x13),
        candidate(4, 0x14),
        c_pitched,
        c_uav,
        c_idle,
    ];

    let kinds = written_kinds(std::slice::from_ref(&stream), &candidates);
    assert!(kinds[0].contains(WriteMask::CLEAR) && kinds[0].contains(WriteMask::RT));
    assert!(kinds[1].contains(WriteMask::CLEAR));
    assert!(kinds[2].contains(WriteMask::COPY));
    assert!(kinds[3].contains(WriteMask::COPY));
    assert!(kinds[4].contains(WriteMask::COPY));
    assert!(kinds[5].contains(WriteMask::UAV));
    assert!(!kinds[6].any());

    let mut streams = [stream];
    let copied = plan(&mut streams, &candidates, true, |addr, bytes| Some((0x900, addr + bytes)));
    assert_eq!(copied, [1, 2, 3, 4, 5, 6]);
    let emitted = copies(&streams[0]);
    assert_eq!(emitted.len(), 6);
    // Pitched candidate preserves its mip-0 offset and Vulkan buffer_row_length.
    assert_eq!(emitted[4], (0x15, 0x5000 + 64 + 7968, (32, 32), 256));
}

#[test]
fn depth_stencil_candidates_are_skipped_by_plan() {
    let mut streams = [draws_into(0x11)];
    let depth = Candidate { format: vk::Format::D24_UNORM_S8_UINT.as_raw(), ..candidate(1, 0x11) };
    assert!(plan(&mut streams, &[depth], true, |addr, _| Some((0x900, addr))).is_empty());
    assert!(copies(&streams[0]).is_empty());
}

#[test]
fn small_linear_textures_never_evict_one_by_one_targets() {
    let mut list = Vec::new();
    assert!(remember(&mut list, 0x100, true));
    assert!(remember(&mut list, 0x200, true));
    assert!(!remember(&mut list, 0x100, true), "duplicate ignored");
    for i in 0..MOST + 10 {
        remember(&mut list, 0x1000 + i, false);
    }
    assert_eq!(list.len(), MOST);
    assert!(list.contains(&(0x100, true)));
    assert!(list.contains(&(0x200, true)));
}

#[test]
fn nothing_is_recorded_when_off_or_without_a_place_or_empty_streams() {
    let mut streams = [draws_into(0x11)];
    let before = streams[0].commands().len();
    assert!(plan(&mut streams, &[candidate(1, 0x11)], false, |_, _| Some((1, 0))).is_empty());
    assert!(plan(&mut streams, &[candidate(1, 0x11)], true, |_, _| None).is_empty());
    assert_eq!(streams[0].commands().len(), before);
    let mut empty: [Stream; 0] = [];
    assert!(plan(&mut empty, &[candidate(1, 0x11)], true, |_, _| Some((1, 0))).is_empty());
}
