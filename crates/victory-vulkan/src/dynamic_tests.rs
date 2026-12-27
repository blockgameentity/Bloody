//! Dynamic-state commands: the pure ones need no driver, the recording one
//! skips cleanly on a machine with no Vulkan.

use ash::vk;

use crate::dynamic::*;
use crate::stream::{Command, Stream};

fn every_state() -> Vec<DynamicState> {
    let equation = BlendEquation {
        src_color: vk::BlendFactor::SRC_ALPHA,
        dst_color: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        color_op: vk::BlendOp::ADD,
        src_alpha: vk::BlendFactor::ONE,
        dst_alpha: vk::BlendFactor::ZERO,
        alpha_op: vk::BlendOp::ADD,
    };
    vec![
        DynamicState::CullMode(vk::CullModeFlags::BACK),
        DynamicState::FrontFace(vk::FrontFace::CLOCKWISE),
        DynamicState::PrimitiveTopology(vk::PrimitiveTopology::TRIANGLE_LIST),
        DynamicState::PrimitiveRestart(false),
        DynamicState::DepthTest(true),
        DynamicState::DepthWrite(true),
        DynamicState::DepthCompare(vk::CompareOp::LESS_OR_EQUAL),
        DynamicState::DepthBoundsTest(false),
        DynamicState::DepthBounds { min: 0.0, max: 1.0 },
        DynamicState::DepthBiasEnable(false),
        DynamicState::DepthBias { constant: 1.0, clamp: 0.00225, slope: 1.8125 },
        DynamicState::DepthClip(Some(false)),
        DynamicState::StencilTest(true),
        DynamicState::StencilOp {
            faces: vk::StencilFaceFlags::FRONT_AND_BACK,
            fail: vk::StencilOp::KEEP,
            pass: vk::StencilOp::REPLACE,
            depth_fail: vk::StencilOp::KEEP,
            compare: vk::CompareOp::ALWAYS,
        },
        DynamicState::StencilCompareMask(0xff),
        DynamicState::StencilWriteMask(0xff),
        DynamicState::BlendConstants([0.25, 0.5, 0.75, 1.0]),
        DynamicState::ColorBlendEnable {
            first: 0,
            enable: vec![true, false],
        },
        DynamicState::ColorBlendEquation {
            first: 0,
            equations: vec![equation],
        },
        DynamicState::ColorWriteMask {
            first: 0,
            masks: vec![vk::ColorComponentFlags::RGBA],
        },
        DynamicState::PolygonMode(vk::PolygonMode::FILL),
        DynamicState::LogicOpEnable(false),
        DynamicState::VertexInput {
            bindings: vec![VertexBinding {
                binding: 0,
                stride: 16,
                per_instance: false,
                divisor: 1,
            }],
            attributes: vec![VertexAttribute {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 0,
            }],
        },
        DynamicState::BindVertexBuffers2 {
            first: 0,
            buffers: vec![],
        },
    ]
}

#[test]
fn every_dynamic_state_is_a_named_command_in_a_stream() {
    let states = every_state();
    let mut names: Vec<_> = states.iter().map(|s| s.name()).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), states.len(), "each variant has its own name");

    let mut stream = Stream::new();
    for state in &states {
        stream.push(Command::Dynamic(state.clone()));
    }
    let counts = stream.counts();
    for state in &states {
        assert_eq!(counts.get(state.name()), Some(&1), "{}", state.name());
        assert!(!Command::Dynamic(state.clone()).is_work());
    }
}

/// Every command records on a device that has the features, and refuses
/// (rather than calling an undefined entry point) where it does not.
#[test]
fn dynamic_state_records_where_the_device_has_it_or_refuses() {
    static SERIAL: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    let _serial = SERIAL.lock();
    let Ok(Some(device)) = crate::device::create(c"victory dynamic state test", &[]) else {
        return; // no loader or no adapter here
    };
    let pool = device
        .pool()
        .expect("a device that exists must give a pool");
    let mut buffer = pool.buffer().expect("a live pool must allocate");
    buffer.begin().expect("recording opens");
    let e = &device.extensions;
    for state in every_state() {
        let result = Command::Dynamic(state.clone()).record(&buffer);
        let enabled = match state {
            DynamicState::CullMode(_)
            | DynamicState::FrontFace(_)
            | DynamicState::PrimitiveTopology(_)
            | DynamicState::DepthTest(_)
            | DynamicState::DepthWrite(_)
            | DynamicState::DepthCompare(_)
            | DynamicState::DepthBoundsTest(_)
            | DynamicState::StencilTest(_)
            | DynamicState::StencilOp { .. }
            | DynamicState::BindVertexBuffers2 { .. } => e.extended_dynamic_state,
            DynamicState::PrimitiveRestart(_)
            | DynamicState::DepthBiasEnable(_)
            | DynamicState::DepthBias { .. } => {
                e.extended_dynamic_state2
            }
            DynamicState::ColorBlendEnable { .. } => e.eds3.color_blend_enable,
            DynamicState::ColorBlendEquation { .. } => e.eds3.color_blend_equation,
            DynamicState::ColorWriteMask { .. } => e.eds3.color_write_mask,
            DynamicState::PolygonMode(_) => e.eds3.polygon_mode,
            DynamicState::LogicOpEnable(_) => e.eds3.logic_op_enable,
            DynamicState::VertexInput { .. } => e.vertex_input_dynamic_state,
            _ => true,
        };
        assert_eq!(result.is_ok(), enabled, "{}: {result:?}", state.name());
    }
    // Strides are all or none: a mix is refused before any call.
    let null = vk::Buffer::null();
    let mixed = DynamicState::BindVertexBuffers2 {
        first: 0,
        buffers: vec![
            VertexBuffer {
                buffer: null,
                offset: 0,
                size: None,
                stride: Some(16),
            },
            VertexBuffer {
                buffer: null,
                offset: 0,
                size: None,
                stride: None,
            },
        ],
    };
    assert!(mixed.record(&buffer).is_err());
    buffer.end().expect("recording closes");
}

/// The title's transmission blend (`PS_Textured_Eight`, glass, ptfx into the lit HDR target,
/// `bs3` capture): `CB_BLEND0_CONTROL` colour `ONE + dst * SRC1_COLOR`, alpha
/// `ONE + dst * SRC1_ALPHA` -- the Vulkan equation `[1, 15, 0, 1, 17, 0]` the capture printed.
#[test]
fn the_transmission_blend_reads_the_second_output() {
    let control = 1 | 15 << 8 | 1 << 16 | 17 << 24 | 1 << 29 | 1 << 30;
    let eq = crate::translate::gfx10_blend(control).expect("enabled").equation();
    let raw = |f: vk::BlendFactor| f.as_raw();
    assert_eq!(
        [raw(eq.src_color), raw(eq.dst_color), eq.color_op.as_raw(), raw(eq.src_alpha), raw(eq.dst_alpha), eq.alpha_op.as_raw()],
        [1, 15, 0, 1, 17, 0]
    );
    assert!(eq.reads_src1());
    let fallback = eq.without_src1();
    assert!(!fallback.reads_src1());
    assert_eq!((fallback.dst_color, fallback.dst_alpha), (vk::BlendFactor::SRC_COLOR, vk::BlendFactor::SRC_ALPHA));
    assert_eq!(fallback.src_color, vk::BlendFactor::ONE);
    // Scaleform's alpha blend and an opaque target read no second output.
    assert!(!crate::translate::gfx10_blend(0xe501_0504).expect("enabled").equation().reads_src1());
    assert!(!BlendEquation::opaque().reads_src1());
    assert_eq!(BlendEquation::opaque().without_src1(), BlendEquation::opaque());
    for f in [
        vk::BlendFactor::SRC1_COLOR,
        vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
        vk::BlendFactor::SRC1_ALPHA,
        vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
    ] {
        assert!(is_src1(f));
        let only_src = BlendEquation { src_color: f, ..BlendEquation::opaque() };
        assert!(only_src.reads_src1() && !only_src.without_src1().reads_src1());
    }
}
