use super::*;
use crate::object::Object;

pub(crate) fn compute_pipeline(bytes: &[u8]) -> Box<Pipeline> {
    Box::new(Pipeline {
        object: Object::new(&super::super::FUNCTIONS),
        packet: [0; 8],
        shaders: vec![super::super::shader("compute", bytes)].into(),
        bound: std::sync::atomic::AtomicBool::new(false),
        input_elements: Arc::default(),
        blend: None,
        blend_rest: Arc::default(),
        writes: [0xf; 8].into(),
        depth: None,
        raster: None,
        depth_bias: None,
        depth_clip: None,
        facts: OnceLock::new(),
    })
}

#[test]
fn the_facts_name_the_hash_the_old_binds_copied() {
    let p = compute_pipeline(&[9, 8, 7, 6, 5]);
    let Some(Facts::Compute(f)) = build(&p) else {
        panic!("a compute pipeline has compute facts");
    };
    let cs = p.shaders.iter().find(|s| s.stage == "compute").unwrap();
    assert_eq!(&*f.hash, cs.hash());
    assert!(Arc::ptr_eq(&f.shader, cs));
}

#[test]
fn a_pipeline_with_a_pixel_or_mesh_stage_has_no_compute_facts() {
    let mut p = compute_pipeline(&[1, 2, 3]);
    let mut shaders: Vec<_> = p.shaders.iter().cloned().collect();
    shaders.push(super::super::shader("pixel", &[4, 4, 4]));
    p.shaders = shaders.into();
    assert!(build(&p).is_none());
}

#[test]
fn the_skip_answer_is_the_functions_it_stands_for_under_each_gate() {
    let _serial = crate::test_serial::lock();
    let p = compute_pipeline(&[3, 1, 4, 1, 5, 9]);
    let this = (&*p as *const Pipeline).cast();
    let Some(Facts::Compute(f)) = build(&p) else {
        panic!("expected compute facts");
    };
    let was = super::super::pc_graphics::raytracing_enabled();
    for on in [true, false, true] {
        super::super::pc_graphics::set_raytracing_enabled(on);
        let want = super::super::is_skipped(this);
        let why = if want { super::super::skip_reason(this) } else { None };
        assert_eq!(f.skipped(this), (want, why), "ray tracing {on}");
    }
    super::super::pc_graphics::set_raytracing_enabled(was);
}

/// `dispatch_hint` filed through the facts answers every dispatch of the list as a plain bind does.
#[test]
fn a_hint_from_facts_is_the_hint_of_a_plain_bind() {
    let _serial = crate::test_serial::lock();
    let container = [2u8, 7, 1, 8, 2, 8];
    let hash: Arc<str> = "b1d0facc5eed0003".into();
    crate::dispatch_hint::set_pipeline(0xb1d0_2000, &hash, &container);
    if let Some(parts) = crate::dispatch_hint::bind_parts(&hash, &container) {
        crate::dispatch_hint::set_bound(0xb1d0_2001, &parts);
    }
    for args in [None, Some(0x4000u64)] {
        let shape = |list| match crate::dispatch_hint::hint(list, args) {
            Some(victory_vulkan::stream::Command::DispatchHint(h)) => Some(format!("{h:?}")),
            Some(_) => panic!("a hint that is not a dispatch hint"),
            None => None,
        };
        assert_eq!(shape(0xb1d0_2000), shape(0xb1d0_2001));
    }
}

/// A graphics pipeline of the stages named, each with a container of its own made from `seed`.
pub(crate) fn graphics_pipeline(stages: &[&'static str], seed: u8) -> Box<Pipeline> {
    let mut p = compute_pipeline(&[seed]);
    p.shaders = stages
        .iter()
        .enumerate()
        .map(|(at, &stage)| {
            let mut bytes = [seed; 64];
            bytes[0] = at as u8;
            super::super::shader(stage, &bytes)
        })
        .collect::<Vec<_>>()
        .into();
    p
}

#[test]
fn graphics_facts_match_uncached_pipeline_accessors() {
    let _serial = crate::test_serial::lock();
    let mut p = graphics_pipeline(&["mesh", "pixel"], 42);
    // DXGI 42 = R32_UINT (integer), DXGI 2 = R32G32B32A32_FLOAT (float).
    p.input_elements = vec![(2, 0, 0), (42, 16, 0)].into();
    p.blend = Some(0x1234_5678);
    p.blend_rest = vec![0x11, 0x22].into();
    p.writes = [0x3, 0xf, 0x7, 0xf, 0x1, 0xf, 0xf, 0x0].into();
    p.depth = Some([1, 2, 3]);
    p.raster = Some(0x20_1a42);
    p.depth_bias = Some([1, 2, 3]);
    p.depth_clip = Some(false);
    let this = (&*p as *const Pipeline).cast();

    let Some(Facts::Graphics(g)) = build(&p) else {
        panic!("expected graphics facts");
    };
    let (shaders, bits) = g.shaders_and_screen_bits();
    assert_eq!(shaders.len(), p.shaders.len());
    assert!(Arc::ptr_eq(shaders, &super::super::shaders_of(this)));
    assert_eq!(bits, screen_bits_of(&super::super::shaders_of(this)));
    assert!(Arc::ptr_eq(&g.elements, &super::super::input_elements_of(this)));
    assert_eq!(g.blend, super::super::blend_of(this));
    assert!(Arc::ptr_eq(&g.blend_rest, &super::super::blend_rest_of(this)));
    assert_eq!(g.depth_stencil, super::super::depth_of(this));
    assert_eq!(g.raster, super::super::raster_of(this));
    assert_eq!(g.depth_bias, Some([1, 2, 3]));
    assert_eq!(g.depth_bias, super::super::depth_bias_of(this));
    assert_eq!(g.depth_clip, Some(false));
    assert_eq!(g.depth_clip, super::super::depth_clip_of(this));
    assert_eq!(g.int_inputs, super::super::vertex_layout::integer_inputs(&super::super::input_elements_of(this)));
    assert_ne!(g.int_inputs, 0, "integer element bit must be set");
    let w1 = g.writes(this);
    let w2 = g.writes(this);
    assert_eq!(&*w1, &super::super::writes_of(this));
    assert!(Arc::ptr_eq(&w1, &w2), "writes Arc must be cached and reused across binds");
    let mesh = p.shaders.iter().find(|s| s.stage == "mesh").unwrap();
    assert_eq!(g.mesh_hash.as_deref(), Some(mesh.hash()));
}

#[test]
fn graphics_facts_all_f_writes_share_one_allocation() {
    let p1 = graphics_pipeline(&["vertex", "pixel"], 10);
    let p2 = graphics_pipeline(&["vertex", "pixel"], 11);
    let t1 = (&*p1 as *const Pipeline).cast();
    let t2 = (&*p2 as *const Pipeline).cast();
    let (Some(Facts::Graphics(g1)), Some(Facts::Graphics(g2))) = (build(&p1), build(&p2)) else {
        panic!("expected graphics facts");
    };
    assert!(Arc::ptr_eq(&g1.writes(t1), &g2.writes(t2)), "all-0xf masks share one Arc");
}

#[test]
fn graphics_facts_skip_tracks_movie_and_ignores_raytracing() {
    let _serial = crate::test_serial::lock();
    let p = graphics_pipeline(&["vertex", "pixel"], 77);
    let this = (&*p as *const Pipeline).cast();
    let Some(Facts::Graphics(g)) = build(&p) else {
        panic!("expected graphics facts");
    };
    let was_movie = crate::settled_movie::skip_all_movies();
    let was_rt = super::super::pc_graphics::raytracing_enabled();
    for movie in [false, true, false] {
        crate::settled_movie::set_skip_all_movies(movie);
        for rt in [true, false] {
            super::super::pc_graphics::set_raytracing_enabled(rt);
            let want = super::super::is_skipped(this);
            let why = if want { super::super::skip_reason(this) } else { None };
            assert_eq!(g.skipped(this), (want, why), "movie={movie} rt={rt}");
        }
    }
    super::super::pc_graphics::set_raytracing_enabled(was_rt);
    crate::settled_movie::set_skip_all_movies(was_movie);
}

#[test]
fn graphics_facts_respect_vignette_toggle_and_force_off() {
    let _serial = crate::test_serial::lock();
    let vig_ps = super::super::test_shader_with_hash("pixel", "f3ac2a75307788f5");
    let vs = super::super::test_shader_with_hash("vertex", "0123456789abcdef");
    let mut p = graphics_pipeline(&["vertex", "pixel"], 1);
    p.shaders = vec![vs, vig_ps].into();
    let this = (&*p as *const Pipeline).cast();

    let was_vig = super::super::pc_graphics::vignette_enabled();
    let Some(Facts::Graphics(g)) = build(&p) else {
        panic!("expected graphics facts");
    };
    for on in [true, false, true] {
        super::super::pc_graphics::set_vignette_enabled(on);
        let want = super::super::pc_graphics::effective_shaders(&super::super::shaders_of(this));
        let (got, got_bits) = g.shaders_and_screen_bits();
        assert_eq!(
            got.iter().map(|s| s.hash()).collect::<Vec<_>>(),
            want.iter().map(|s| s.hash()).collect::<Vec<_>>(),
            "vignette={on}"
        );
        assert_eq!(got_bits, screen_bits_of(&want), "screen_bits vignette={on}");
    }
    super::super::pc_graphics::set_vignette_enabled(was_vig);

    // FORCE = 2 models VICTORY_BIND_FACTS=0.
    let was_force = FORCE.swap(2, std::sync::atomic::Ordering::Relaxed);
    assert!(get(this).is_none());
    assert!(graphics(this).is_none());
    let cp = compute_pipeline(&[5, 6, 7]);
    assert!(compute((&*cp as *const Pipeline).cast()).is_none());
    FORCE.store(was_force, std::sync::atomic::Ordering::Relaxed);

    // Empty pipelines return None.
    let mut empty = graphics_pipeline(&["vertex"], 2);
    empty.shaders = Vec::new().into();
    assert!(build(&empty).is_none());
}
