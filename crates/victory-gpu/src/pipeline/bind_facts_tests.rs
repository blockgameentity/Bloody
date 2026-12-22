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
        facts: OnceLock::new(),
    })
}

#[test]
fn the_facts_name_the_hash_the_old_binds_copied() {
    let p = compute_pipeline(&[9, 8, 7, 6, 5]);
    let f = build(&p).expect("a compute pipeline has facts");
    let cs = p.shaders.iter().find(|s| s.stage == "compute").unwrap();
    assert_eq!(&*f.hash, cs.hash());
    assert!(Arc::ptr_eq(&f.shader, cs));
}

#[test]
fn a_pipeline_with_a_pixel_or_mesh_stage_has_none() {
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
    let f = build(&p).unwrap();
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
