use std::io::Cursor;

use ash::vk::{self, Handle};

use super::*;
use crate::command::Barrier;
use crate::stream::{ClearValue, Command};

fn commands() -> Vec<Command> {
    let img = vk::Image::from_raw(0x10);
    vec![
        Command::Barrier(vec![
            Barrier::Image {
                image: img,
                aspect: vk::ImageAspectFlags::COLOR,
                from: vk::ImageLayout::UNDEFINED,
                to: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                src: vk::PipelineStageFlags2::ALL_COMMANDS,
                dst: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                src_access: vk::AccessFlags2::NONE,
                dst_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            },
            Barrier::Memory { src_access: vk::AccessFlags2::MEMORY_WRITE, dst_access: vk::AccessFlags2::MEMORY_READ },
        ]),
        Command::BeginTarget {
            color: vec![(img, vk::ImageView::from_raw(0x11), vk::Format::R8G8B8A8_UNORM)],
            depth: None,
            extent: vk::Extent2D { width: 64, height: 32 },
            clear: [0.1, 0.2, 0.3, 1.0],
        },
        Command::BindPipeline {
            point: vk::PipelineBindPoint::GRAPHICS,
            pipeline: vk::Pipeline::from_raw(0x20),
            layout: vk::PipelineLayout::from_raw(0x30),
        },
        Command::Dynamic(crate::dynamic::DynamicState::StencilOp {
            faces: vk::StencilFaceFlags::FRONT_AND_BACK,
            fail: vk::StencilOp::KEEP,
            pass: vk::StencilOp::REPLACE,
            depth_fail: vk::StencilOp::ZERO,
            compare: vk::CompareOp::LESS,
        }),
        Command::Dynamic(crate::dynamic::DynamicState::VertexInput {
            bindings: vec![crate::dynamic::VertexBinding { binding: 0, stride: 20, per_instance: false, divisor: 1 }],
            attributes: vec![crate::dynamic::VertexAttribute {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 4,
            }],
        }),
        Command::SetViewport(vec![vk::Viewport { x: 0.0, y: 32.0, width: 64.0, height: -32.0, min_depth: 0.0, max_depth: 1.0 }]),
        Command::SetScissor(vec![vk::Rect2D {
            offset: vk::Offset2D { x: 1, y: 2 },
            extent: vk::Extent2D { width: 3, height: 4 },
        }]),
        Command::BindVertexBuffers {
            first: 0,
            buffers: vec![(vk::Buffer::from_raw(0x40), 16u64)].into(),
        },
        Command::DrawIndexed { index_count: 6, instance_count: 1, first_index: 0, vertex_offset: -2, first_instance: 0 },
        Command::DrawIndirectCount {
            buffer: vk::Buffer::from_raw(0x40),
            offset: 8,
            count_buffer: vk::Buffer::from_raw(0x40),
            count_offset: 0,
            max_count: 3,
        },
        Command::ClearTarget {
            image: img,
            format: vk::Format::D32_SFLOAT,
            value: ClearValue::DepthStencil { depth: Some(1.0), stencil: None },
            area: None,
        },
        Command::EndRendering,
        Command::DispatchHint(crate::indirect_clamp::precise::DispatchHint {
            writes: crate::indirect_clamp::precise::WriteSet::Known(vec![(0x1000, 64), (0x9000, 8)].into()),
            args: Some((0x2000, 12)),
            access: None, args_in_uav: false,
        }),
        Command::DispatchHint(crate::indirect_clamp::precise::DispatchHint {
            writes: crate::indirect_clamp::precise::WriteSet::Heap(vec![(0x5000, 16)].into()),
            args: Some((0x2000, 12)),
            access: None, args_in_uav: true,
        }),
        Command::DispatchHint(crate::indirect_clamp::precise::DispatchHint {
            writes: crate::indirect_clamp::precise::WriteSet::Unknown,
            args: None,
            access: None, args_in_uav: true,
        }),
        Command::Dispatch { x: 4, y: 1, z: 1 },
    ]
}

fn table() -> Meta {
    use model::*;
    Meta {
        complete: true,
        images: vec![ImageRec { handle: 0x10, width: 64, height: 32, mips: 1, layers: 1, ..Default::default() }],
        views: vec![ViewRec { handle: 0x11, image: 0x10, mips: 1, layers: 1, ..Default::default() }],
        buffers: vec![BufferRec { handle: 0x40, size: 4096, kind: "ring".into(), ..Default::default() }],
        pipelines: vec![PipelineRec {
            handle: 0x20,
            label: "vertex:a+pixel:b".into(),
            stages: vec![StageRec { stage: "vertex".into(), hash: "ab".into(), spirv: spirv_section("ab") }],
            ..Default::default()
        }],
        ..Default::default()
    }
}

#[test]
fn every_command_round_trips_through_its_record() {
    for c in commands() {
        let rec = encode::encode(&c).unwrap();
        let back = decode::decode(&rec, &decode::Identity).unwrap();
        assert_eq!(encode::encode(&back).unwrap(), rec, "{}", rec.name());
        let json = serde_json::to_string(&rec).unwrap();
        assert_eq!(serde_json::from_str::<CmdRec>(&json).unwrap(), rec);
    }
}

#[test]
fn a_command_with_no_record_form_is_named() {
    let c = Command::EndRendering;
    assert!(encode::encode(&c).is_ok());
    let q = Command::BeginQuery { pool: vk::QueryPool::null(), index: 0, precise: false };
    assert_eq!(encode::encode(&q), Err(encode::Unsupported("begin_query")));
}

#[test]
fn a_decoded_stream_counts_like_the_original() {
    let original = crate::stream::Stream::from_commands(commands());
    let recs: Vec<_> = original.commands().iter().map(|c| encode::encode(c).unwrap()).collect();
    let back: Vec<_> = recs.iter().map(|r| decode::decode(r, &decode::Identity).unwrap()).collect();
    assert_eq!(crate::stream::Stream::from_commands(back).counts(), original.counts());
}

fn written(meta: Meta) -> Vec<u8> {
    let recs: Vec<_> = commands().iter().map(|c| encode::encode(c).unwrap()).collect();
    let mut cap = Capture { meta, submissions: vec![recs], blobs: Default::default() };
    cap.blobs.insert(model::spirv_section("ab"), vec![3, 2, 35, 7]);
    let mut out = Cursor::new(Vec::new());
    cap.write(&mut out, DEFAULT_LIMIT).unwrap();
    out.into_inner()
}

#[test]
fn a_capture_writes_and_reads_back() {
    let bytes = written(table());
    let mut open = Opened::open(Cursor::new(bytes)).unwrap();
    assert_eq!(open.meta.format_version, container::VERSION);
    assert_eq!(open.meta.images.len(), 1);
    assert_eq!(open.submissions.len(), 1);
    assert_eq!(open.submissions[0].len(), commands().len());
    assert_eq!(open.blob(&model::spirv_section("ab")).unwrap(), vec![3, 2, 35, 7]);
    assert!(open.meta.raw_bytes > 0);
}

#[test]
fn a_capture_over_its_bound_is_refused() {
    let mut cap = Capture { meta: table(), ..Default::default() };
    cap.blobs.insert("mem/x".into(), vec![0; 10_000]);
    let r = cap.write(Cursor::new(Vec::new()), 1_000);
    assert!(matches!(r, Err(Error::TooLarge { .. })), "{r:?}");
}

#[test]
fn validation_accepts_a_whole_capture_and_names_each_gap() {
    let bytes = written(table());
    let open = Opened::open(Cursor::new(bytes)).unwrap();
    let has = |n: &str| open.has_blob(n);
    let report = validate::validate(&open.meta, &open.submissions, &has);
    assert!(report.ok(), "{:?}", report.problems);
    assert_eq!(report.counts["draw_indexed"], 1);

    let mut broken = open.meta.clone();
    broken.images.clear();
    broken.complete = false;
    broken.not_captured.push("host-written data".into());
    broken.unsupported_commands.insert("copy_memory".into(), 3);
    let report = validate::validate(&broken, &open.submissions, &has);
    let text = report.problems.join("\n");
    assert!(text.contains("incomplete") && text.contains("host-written data"), "{text}");
    assert!(text.contains("3 x copy_memory"), "{text}");
    assert!(text.contains("no image for captured handle 0x10"), "{text}");
    assert!(text.contains("not in the file"), "{text}");
}

#[test]
fn a_bind_takes_the_formats_of_the_pass_that_follows_or_holds_it() {
    use cmd::CmdRec as C;
    let begin = |fmt| C::BeginTarget { color: vec![(1, 2, fmt)], depth: Some((3, 4, 126)), extent: [8, 8], clear: [0.0; 4] };
    let bind = |p| C::BindPipeline { compute: false, pipeline: p, layout: 9 };
    let sub = vec![
        bind(10),                                   // before its pass: the next one
        begin(37),
        bind(11),                                   // inside
        C::EndRendering,
        bind(12),                                   // after the last pass: none
        C::BindPipeline { compute: true, pipeline: 13, layout: 9 },
        C::BindPipeline { compute: false, pipeline: 0, layout: 0 },
    ];
    let f = build::bind_formats(&sub);
    assert_eq!(f[0], Some((vec![37], Some(126))));
    assert_eq!(f[2], Some((vec![37], Some(126))));
    assert_eq!((f[4].clone(), f[5].clone(), f[6].clone()), (None, None, None));
}

#[test]
fn the_two_copies_that_had_no_record_form_round_trip() {
    use crate::copy_memory::ImageToBuffer;
    use crate::depth_copy::{DepthCopy, DepthCopyMode};
    let read_back = Command::CopyImageToBuffer(
        ImageToBuffer::rect(vk::Image::from_raw(0x10), vk::Format::BC7_UNORM_BLOCK, (16, 16), vk::Buffer::from_raw(0x40), 512)
            .sub(2, 1)
            .at(4, 8)
            .row_length(64),
    );
    let depth = |mode| {
        Command::CopyDepthFromImage(DepthCopy {
            src_image: vk::Image::from_raw(0x10),
            src_view: vk::ImageView::from_raw(0x11),
            src_format: vk::Format::D32_SFLOAT_S8_UINT,
            dst_image: vk::Image::from_raw(0x12),
            dst_view: vk::ImageView::from_raw(0x13),
            dst_format: vk::Format::D32_SFLOAT,
            src_offset: (1, 2),
            dst_offset: (3, 4),
            extent: (640, 360),
            mode,
        })
    };
    for c in [read_back, depth(DepthCopyMode::Float), depth(DepthCopyMode::Steps16)] {
        let rec = encode::encode(&c).unwrap();
        let back = decode::decode(&rec, &decode::Identity).unwrap();
        assert_eq!(crate::stream::name_of(&back), crate::stream::name_of(&c));
        assert_eq!(encode::encode(&back).unwrap(), rec);
        let json = serde_json::to_string(&rec).unwrap();
        assert_eq!(serde_json::from_str::<CmdRec>(&json).unwrap(), rec);
    }
}

#[test]
fn a_chunk_buffer_with_many_windows_validates_and_an_empty_one_does_not() {
    use model::*;
    let mut meta = table();
    meta.buffers.push(BufferRec { handle: 0x50, size: 0x10_0000, kind: "import".into(), ..Default::default() });
    let win = |offset: u64, len: u64| MemRec {
        base: 0x7000_0000 + offset,
        len,
        section: format!("mem/{offset:x}"),
        device_address: Some(0x9000_0000 + offset),
        buffer: 0x50,
        buffer_offset: offset,
    };
    meta.memory = vec![win(0x1000, 0x2000), win(0x8000, 0x1000), win(0x20000, 0x4000)];
    let has = |_: &str| true;
    let report = validate::validate(&meta, &[], &has);
    assert!(report.ok(), "{:?}", report.problems);
    meta.memory.push(win(0x2000, 0x1000)); // an aliased view of the same pages: fine
    assert!(validate::validate(&meta, &[], &has).ok());
    meta.memory.clear();
    let text = validate::validate(&meta, &[], &has).problems.join("\n");
    assert!(text.contains("no captured range"), "{text}");
}

#[test]
fn an_older_image_record_without_kind_or_depth_is_a_2d_image() {
    let json = r#"{"handle":5,"format":37,"width":4,"height":4,"mips":1,"layers":1,"usage":0,"layout":0,"phase":"","label":"","content":null}"#;
    let rec: model::ImageRec = serde_json::from_str(json).unwrap();
    assert_eq!((rec.kind.as_str(), rec.depth), ("", 0));
}

#[test]
fn a_depth_bias_travels_as_bits_and_an_older_capture_opens_its_passes_without_one() {
    use crate::dynamic::DynamicState;
    struct Same;
    impl decode::RawMap for Same {
        fn image(&self, raw: u64) -> Option<u64> { Some(raw) }
        fn view(&self, raw: u64) -> Option<u64> { Some(raw) }
        fn buffer(&self, raw: u64) -> Option<u64> { Some(raw) }
        fn pipeline(&self, raw: u64) -> Option<u64> { Some(raw) }
        fn layout(&self, raw: u64) -> Option<u64> { Some(raw) }
        fn set(&self, raw: u64) -> Option<u64> { Some(raw) }
    }
    let bias = Command::Dynamic(DynamicState::DepthBias { constant: 1.0, clamp: f32::NAN, slope: 1.8125 });
    let rec = encode::encode(&bias).unwrap();
    let json = serde_json::to_string(&rec).unwrap();
    let back: CmdRec = serde_json::from_str(&json).unwrap();
    assert_eq!(back, rec);
    assert_eq!(encode::encode(&decode::decode(&back, &decode::Identity).unwrap()).unwrap(), rec);

    let old: Vec<CmdRec> = commands().iter().map(|c| encode::encode(c).unwrap()).collect();
    assert!(old.iter().all(|c| !matches!(c, CmdRec::Dynamic(cmd::DynRec::DepthBiasEnable(_)))));
    let passes = old.iter().filter(|c| matches!(c, CmdRec::BeginTarget { .. })).count();
    assert!(passes > 0);
    let stream = decode::stream_of(&old, &Same).unwrap().into_commands();
    assert_eq!(stream.len(), old.len() + passes * 4);
    for (at, c) in stream.iter().enumerate() {
        if matches!(c, Command::BeginTarget { .. }) {
            assert!(matches!(stream[at + 1], Command::Dynamic(DynamicState::DepthBiasEnable(false))));
            assert!(matches!(stream[at + 2], Command::Dynamic(DynamicState::DepthClip(None))));
            assert!(matches!(stream[at + 3], Command::Dynamic(DynamicState::DepthBoundsTest(false))));
            assert!(matches!(
                stream[at + 4],
                Command::Dynamic(DynamicState::DepthBounds { min, max }) if min == 0.0 && max == 1.0
            ));
        }
    }
    // A capture that states bias, clip, and depth bounds anywhere is replayed command for command.
    let clip = Command::Dynamic(DynamicState::DepthClip(Some(false)));
    let clip_rec = encode::encode(&clip).unwrap();
    assert_eq!(serde_json::from_str::<CmdRec>(&serde_json::to_string(&clip_rec).unwrap()).unwrap(), clip_rec);
    assert_eq!(encode::encode(&decode::decode(&clip_rec, &decode::Identity).unwrap()).unwrap(), clip_rec);
    let bounds = Command::Dynamic(DynamicState::DepthBounds { min: 0.25, max: 0.75 });
    let bounds_rec = encode::encode(&bounds).unwrap();
    assert_eq!(serde_json::from_str::<CmdRec>(&serde_json::to_string(&bounds_rec).unwrap()).unwrap(), bounds_rec);
    assert_eq!(encode::encode(&decode::decode(&bounds_rec, &decode::Identity).unwrap()).unwrap(), bounds_rec);
    let bounds_test_rec = encode::encode(&Command::Dynamic(DynamicState::DepthBoundsTest(false))).unwrap();
    let mut new = old.clone();
    new.push(rec);
    new.push(clip_rec);
    new.push(bounds_test_rec);
    new.push(bounds_rec);
    assert_eq!(decode::stream_of(&new, &Same).unwrap().into_commands().len(), new.len());
}
