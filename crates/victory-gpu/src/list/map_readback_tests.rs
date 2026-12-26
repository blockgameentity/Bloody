use ash::vk;
use victory_vulkan::copy_region::ImageRegion;
use victory_vulkan::stream::{ClearValue, Command, Stream, handles};

use super::{
    Buffer, Candidate, CopySpec, Entry, MAX_LINEAR_BYTES, MOST, Shape, WriteMask, answer, delivered, eligible,
    eligible_linear, plan, remember, same_texel, title_writes, written_kinds,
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
        eligible_linear(exposure, 80, true),
        Some(CopySpec { extent: (5, 1), row_length: 0, bytes: 80, texel: 16, is_one_by_one: false })
    );
    // 32x32 R8_UNORM trail map with 256-byte row pitch (D3D12 pitched alignment).
    // Last byte needed: (32 - 1) * 256 + 32 = 7968 bytes.
    let trail = shape_2d(32, 32, R8_UNORM);
    assert_eq!(
        eligible_linear(trail, 256, true),
        Some(CopySpec { extent: (32, 32), row_length: 256, bytes: 7968, texel: 1, is_one_by_one: false })
    );
    // 1D linear 1k block (256 x R32F or 1024 x R8_UNORM).
    let block_1k = Shape { dimension: 2, width: 1024, height: 1, layers: 1, mips: 1, samples: 1, format: R8_UNORM };
    assert_eq!(
        eligible_linear(block_1k, 0, true),
        Some(CopySpec { extent: (1024, 1), row_length: 0, bytes: 1024, texel: 1, is_one_by_one: false })
    );
    // Rejected cases: tiled, compressed, multi-mip/layer/MSAA, bad pitch, oversized (glyph atlas).
    assert_eq!(eligible_linear(trail, 256, false), None, "tiled");
    assert_eq!(eligible_linear(shape_2d(4, 4, BC7_UNORM), 16, true), None, "compressed");
    assert_eq!(eligible_linear(Shape { mips: 2, ..trail }, 256, true), None, "multi-mip");
    assert_eq!(eligible_linear(Shape { layers: 2, ..trail }, 256, true), None, "array");
    assert_eq!(eligible_linear(Shape { samples: 2, ..trail }, 256, true), None, "msaa");
    assert_eq!(eligible_linear(trail, 16, true), None, "pitch narrower than width");
    assert_eq!(eligible_linear(shape_2d(8, 2, R32G32B32A32_FLOAT), 130, true), None, "unaligned pitch");
    assert_eq!(eligible_linear(shape_2d(4096, 2048, R8_UNORM), 4096, true), None, "over cap");
    assert_eq!(eligible_linear(shape_2d(MAX_LINEAR_BYTES + 1, 1, R8_UNORM), 0, true), None, "over cap");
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

const TEXEL: CopySpec = CopySpec { extent: (1, 1), row_length: 0, bytes: 16, texel: 16, is_one_by_one: true };

/// Texture `key` with image `image`, copied into buffer `0x900 + key`.
fn candidate(key: usize, image: u64) -> Candidate {
    Candidate {
        key,
        image,
        format: vk::Format::R32G32B32A32_SFLOAT.as_raw(),
        spec: TEXEL,
        buffer: Some(0x900 + key as u64),
        owed: false,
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
                assert_eq!(r.buffer_offset, 0);
                Some((vk::Handle::as_raw(r.image), vk::Handle::as_raw(r.buffer), r.extent, r.row_length))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn only_a_texture_this_submission_renders_into_is_copied() {
    let mut streams = [draws_into(0x11), Stream::default()];
    let copied = plan(&mut streams, &[candidate(1, 0x11), candidate(2, 0x22)]);
    assert_eq!(copied, [1]);
    // The copy is the last command of the submission, after every pass.
    assert!(copies(&streams[0]).is_empty());
    assert_eq!(copies(&streams[1]), [(0x11, 0x901, (1, 1), 0)]);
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
        spec: CopySpec { extent: (32, 32), row_length: 256, bytes: 7968, texel: 1, is_one_by_one: false },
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
    let copied = plan(&mut streams, &candidates);
    assert_eq!(copied, [1, 2, 3, 4, 5, 6]);
    let emitted = copies(&streams[0]);
    assert_eq!(emitted.len(), 6);
    // Pitched candidate preserves the console's row pitch.
    assert_eq!(emitted[4], (0x15, 0x905, (32, 32), 256));
}

#[test]
fn depth_stencil_candidates_are_skipped_by_plan() {
    let mut streams = [draws_into(0x11)];
    let depth = Candidate { format: vk::Format::D24_UNORM_S8_UINT.as_raw(), ..candidate(1, 0x11) };
    assert!(plan(&mut streams, &[depth]).is_empty());
    assert!(copies(&streams[0]).is_empty());
}

fn entry(key: usize, fresh: bool) -> Entry {
    let buffer = Buffer { raw: 0x900 + key as u64, at: 0x5000 + key, _keep: None };
    Entry { key, spec: TEXEL, buffer: Some(buffer), fresh, owed: fresh }
}

#[test]
fn a_texture_written_before_its_first_read_is_copied_behind_the_next_submission() {
    let owed = Candidate { owed: true, ..candidate(2, 0x22) };
    let mut streams = [draws_into(0x11)];
    assert_eq!(plan(&mut streams, &[owed]), [2]);
    assert_eq!(copies(&streams[0]), [(0x22, 0x902, (1, 1), 0)]);
}

#[test]
fn a_read_gets_the_buffer_only_while_the_card_wrote_last() {
    let mut held = Vec::new();
    assert!(remember(&mut held, entry(1, false)));
    assert!(remember(&mut held, entry(2, true)));
    assert_eq!(answer(&held, 1), None, "the card has not written it");
    assert_eq!(answer(&held, 2), Some(0x5002), "written before the first read");
    assert_eq!(answer(&held, 3), None);
    delivered(&mut held, &[1]);
    assert_eq!(answer(&held, 1), Some(0x5001));
    title_writes(&mut held, 1);
    assert_eq!(answer(&held, 1), None, "the title wrote last");
    assert!(!held[0].owed);
    delivered(&mut held, &[1]);
    assert_eq!(answer(&held, 1), Some(0x5001));
    held[0].buffer = None;
    assert_eq!(answer(&held, 1), None, "switch off");
}

#[test]
fn a_full_table_refuses_and_never_drops_a_buffer_the_title_may_hold() {
    let mut held = Vec::new();
    for key in 1..=MOST {
        assert!(remember(&mut held, entry(key, true)));
    }
    assert!(!remember(&mut held, entry(MOST + 1, true)));
    assert!(remember(&mut held, entry(1, false)), "already there");
    assert_eq!((held.len(), answer(&held, 1)), (MOST, Some(0x5001)));
}

#[test]
fn an_image_with_wider_texels_than_the_console_is_not_copied() {
    assert!(same_texel(vk::Format::R32G32B32A32_SFLOAT, TEXEL));
    assert!(!same_texel(vk::Format::R8G8B8A8_UNORM, TEXEL));
}

#[test]
fn nothing_is_recorded_when_off_or_with_no_streams() {
    let mut streams = [draws_into(0x11)];
    let before = streams[0].commands().len();
    assert!(plan(&mut streams, &[Candidate { buffer: None, ..candidate(1, 0x11) }]).is_empty());
    assert_eq!(streams[0].commands().len(), before);
    assert!(plan(&mut [], &[candidate(1, 0x11)]).is_empty());
}

#[test]
fn the_index_finds_the_writes_a_walk_finds() {
    let color = |image: u64| (handles::image(image), handles::image_view(1), vk::Format::R32G32B32A32_SFLOAT);
    let candidate = |image: u64, uav_written: bool| Candidate {
        key: image as usize,
        image,
        format: vk::Format::R32G32B32A32_SFLOAT.as_raw(),
        spec: CopySpec { extent: (1, 1), row_length: 0, bytes: 16, texel: 16, is_one_by_one: true },
        buffer: None,
        owed: false,
        uav_written,
    };
    let extent = handles::extent(1, 1);
    let commands = [
        Command::Dispatch { x: 1, y: 1, z: 1 },
        Command::BeginTarget { color: vec![color(9), color(1)], depth: Some(color(2)), extent, clear: [0.0; 4] },
        Command::EndRendering,
        Command::ClearColorImage { image: handles::image(3), layout: vk::ImageLayout::GENERAL, color: [0.0; 4] },
        Command::CopyImage { from: handles::image(5), to: handles::image(4), extent },
        Command::DispatchIndirect { buffer: handles::buffer(1), offset: 0 },
        Command::CopyBufferToImage { src: handles::buffer(1), src_offset: 0, image: handles::image(1), extent },
        Command::SetStencilReference(0),
    ];
    let candidates: Vec<Candidate> = (1..=6).map(|i| candidate(i, i % 3 == 0)).collect();
    // Every subset of the commands, spread over two streams.
    for chosen in 0u32..1 << commands.len() {
        let mut indexed = [Stream::new(), Stream::new()];
        for (i, c) in commands.iter().enumerate().filter(|(i, _)| chosen >> i & 1 != 0) {
            indexed[i % 2].push(c.clone());
        }
        let walked = indexed.clone().map(|s| Stream::from_commands(s.into_commands()));
        assert!(indexed.iter().all(|s| s.index().is_some()) && walked.iter().all(|s| s.index().is_none()));
        assert_eq!(written_kinds(&indexed, &candidates), written_kinds(&walked, &candidates));
    }
}

#[test]
#[ignore = "a bench"]
fn readback_walk_cost() {
    use crate::submit_walk_cost::{frame, time, unindexed};
    let spec = CopySpec { extent: (1, 1), row_length: 0, bytes: 16, texel: 16, is_one_by_one: true };
    let candidates = [1, 2].map(|i| Candidate { key: i, image: i as u64, format: 109, spec, buffer: None, owed: false, uav_written: false });
    let indexed = frame();
    let plain = unindexed(&indexed);
    for _ in 0..2 {
        for (name, frame) in [("map readback, every command", &plain), ("map readback, by index", &indexed)] {
            time(name, || frame.iter().for_each(|s| drop(std::hint::black_box(written_kinds(s, &candidates)))));
        }
    }
}
