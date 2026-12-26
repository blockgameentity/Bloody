use super::*;
use crate::object::{S_OK, slot};

fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
    pipeline(p)
        .shaders
        .iter()
        .map(|s| (s.stage, s.container.to_vec()))
        .collect()
}

#[test]
fn pipelines_keep_their_shaders() {
    let _serial = crate::test_serial::lock();
    let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
    let none = || Bytecode {
        code: std::ptr::null(),
        size: 0,
    };
    let desc = GraphicsHead {
        root: std::ptr::null(),
        stages: [
            Bytecode {
                code: vs.as_ptr(),
                size: vs.len(),
            },
            Bytecode {
                code: ps.as_ptr(),
                size: ps.len(),
            },
            none(),
            none(),
            none(),
        ],
    };
    let mut p = std::ptr::null();
    assert_eq!(
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
        S_OK
    );
    assert_eq!(
        shaders(p),
        [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
    );
    // A second pipeline with the same pixel shader shares its container.
    let mut q = std::ptr::null();
    create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
    assert!(Arc::ptr_eq(
        &pipeline(p).shaders[1],
        &pipeline(q).shaders[1]
    ));
    assert_eq!(slot::<extern "win64" fn(This) -> u32>(p, 0x10)(p), 0);
}

/// The stream layout the title builds (title+0x86f090): root
/// signature, five shader slots (the first a mesh shader), blend, sample
/// mask, rasterizer, depth-stencil 1, sample description, input layout,
/// topology, render target and depth formats: 0x2b0 bytes.
#[test]
fn streams_yield_their_shaders() {
    let _serial = crate::test_serial::lock();
    let (ms, ps) = ([9u8; 7], [4u8; 5]);
    let mut stream = vec![0u8; 0x2b0];
    let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
    for (at, kind) in [
        (0x10, 24),
        (0x28, 2),
        (0x40, 3),
        (0x58, 4),
        (0x70, 5),
        (0x88, 8),
        (0x1d8, 9),
        (0x1e0, 10),
        (0x210, 21),
        (0x250, 17),
        (0x260, 12),
        (0x278, 14),
        (0x280, 15),
        (0x2a8, 16),
    ] {
        put(at, kind);
    }
    put(0x18, ms.as_ptr() as u64);
    put(0x20, ms.len() as u64);
    put(0x30, ps.as_ptr() as u64);
    put(0x38, ps.len() as u64);
    // Topology type 3 (triangles), one render target of format 28.
    put(0x278, 14 | 3 << 32);
    put(0x280, 15 | 28 << 32);
    put(0x2a0, 1 << 32);
    let desc = StreamDesc {
        size: stream.len(),
        stream: stream.as_ptr(),
    };
    let mut p = std::ptr::null();
    let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
    assert_eq!(hr, S_OK);
    assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
}

#[test]
fn pipelines_canonicalize_only_reversed_mesh_or_vertex_pixel_pairs() {
    let _serial = crate::test_serial::lock();
    let (ms, vs, ps, amp) = ([1u8; 4], [2u8; 4], [3u8; 4], [4u8; 4]);
    let mut p = std::ptr::null();
    assert_eq!(
        hand_out(vec![shader("pixel", &ps), shader("mesh", &ms)], &PIPELINE_IIDS[0], &mut p),
        S_OK
    );
    assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);

    let mut v = std::ptr::null();
    assert_eq!(
        hand_out(vec![shader("pixel", &ps), shader("vertex", &vs)], &PIPELINE_IIDS[0], &mut v),
        S_OK
    );
    assert_eq!(shaders(v), [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]);

    let mut three = std::ptr::null();
    assert_eq!(
        hand_out(
            vec![shader("pixel", &ps), shader("mesh", &ms), shader("amplification", &amp)],
            &PIPELINE_IIDS[0],
            &mut three
        ),
        S_OK
    );
    assert_eq!(
        shaders(three),
        [("pixel", ps.to_vec()), ("mesh", ms.to_vec()), ("amplification", amp.to_vec())]
    );
}
