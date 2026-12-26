use super::*;

/// A module whose interface is `vars`: `(storage class, location, component, channels, per primitive)`, floats;
/// a mesh program's outputs are arrays over 64 vertices. `salt` makes it another module with that interface.
pub(crate) fn module(mesh: bool, vars: &[(u32, u32, u32, u32, bool)], salt: u32) -> CachedSpirv {
    let mut w: Vec<u32> = vec![0x0723_0203, 0x0001_0600, 0, 1000, 0];
    let mut op = |code: u32, operands: &[u32]| {
        w.push((operands.len() as u32 + 1) << 16 | code);
        w.extend_from_slice(operands);
    };
    for (i, &(_, location, component, _, primitive)) in vars.iter().enumerate() {
        let id = 100 + i as u32;
        op(71, &[id, LOCATION, location]);
        if component != 0 {
            op(71, &[id, COMPONENT, component]);
        }
        if primitive {
            op(71, &[id, PER_PRIMITIVE]);
        }
    }
    op(22, &[1, 32]);
    op(21, &[2, 32, 0]);
    op(43, &[2, 3, 64]);
    op(43, &[2, 4, salt]);
    for (i, &(class, _, _, channels, _)) in vars.iter().enumerate() {
        let i = i as u32;
        let mut ty = 1;
        if channels > 1 {
            ty = 200 + i;
            op(23, &[ty, 1, channels]);
        }
        if mesh && class == OUTPUT {
            op(28, &[300 + i, ty, 3]);
            ty = 300 + i;
        }
        op(32, &[400 + i, class, ty]);
        op(59, &[400 + i, 100 + i, class]);
    }
    CachedSpirv {
        spirv: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
        vertex_inputs: Vec::new(),
        vertex_outputs: Vec::new(),
        mesh_pull: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
    }
}

fn pair<'a>(before: &'a CachedSpirv, pixel: &'a CachedSpirv) -> [Stage<'a>; 2] {
    [Stage { stage: "mesh", hash: "aaaa", module: before }, Stage { stage: "pixel", hash: "bbbb", module: pixel }]
}

const COLOUR: (u32, u32, u32, u32, bool) = (OUTPUT, 0, 0, 4, false);

#[test]
fn a_swap_that_keeps_the_interface_fits() {
    let mesh = module(true, &[(OUTPUT, 0, 0, 4, false), (OUTPUT, 1, 0, 4, false)], 0);
    let pixel = module(false, &[(INPUT, 0, 0, 4, false), (INPUT, 1, 0, 2, false), COLOUR], 0);
    // Fewer channels read than written, more written than read, an input gone: all fine.
    let more = module(true, &[(OUTPUT, 0, 0, 4, false), (OUTPUT, 1, 0, 4, false), (OUTPUT, 2, 0, 1, false)], 1);
    let fewer = module(false, &[(INPUT, 0, 0, 4, false), COLOUR], 1);
    for (m, p) in [(&more, &pixel), (&mesh, &fewer), (&more, &fewer)] {
        fits(&pair(&mesh, &pixel), &pair(m, p)).unwrap();
    }
}

#[test]
fn a_moved_location_is_refused_by_name_unless_both_stages_moved() {
    let mesh = module(true, &[(OUTPUT, 0, 0, 4, false)], 0);
    let pixel = module(false, &[(INPUT, 0, 0, 4, false), COLOUR], 0);
    let mesh_moved = module(true, &[(OUTPUT, 5, 0, 4, false)], 0);
    let pixel_moved = module(false, &[(INPUT, 5, 0, 4, false), COLOUR], 0);
    let base = pair(&mesh, &pixel);
    let why = fits(&base, &pair(&mesh, &pixel_moved)).unwrap_err();
    assert!(why.contains("mesh aaaa + pixel bbbb") && why.contains("location 5 channel 0 (f32)"), "{why}");
    assert!(fits(&base, &pair(&mesh_moved, &pixel)).is_err());
    fits(&base, &pair(&mesh_moved, &pixel_moved)).unwrap();
    let primitive = module(false, &[(INPUT, 0, 0, 4, true), COLOUR], 0);
    assert!(fits(&base, &pair(&mesh, &primitive)).unwrap_err().contains("per primitive"));
}

#[test]
fn an_input_the_base_leaves_unwritten_is_no_reason_and_other_outputs_or_attributes_are() {
    let mesh = module(true, &[(OUTPUT, 0, 0, 4, false)], 0);
    let pixel = module(false, &[(INPUT, 0, 0, 4, false), (INPUT, 3, 1, 1, false), COLOUR], 0);
    let same = module(false, &[(INPUT, 0, 0, 4, false), (INPUT, 3, 1, 1, false), COLOUR], 9);
    fits(&pair(&mesh, &pixel), &pair(&mesh, &same)).unwrap();
    let two = module(false, &[(INPUT, 0, 0, 4, false), COLOUR, (OUTPUT, 1, 0, 4, false)], 0);
    assert!(fits(&pair(&mesh, &pixel), &pair(&mesh, &two)).unwrap_err().contains("colour outputs"));
    let mut attributes = module(true, &[(OUTPUT, 0, 0, 4, false)], 0);
    attributes.vertex_inputs = vec![(2, 4)];
    assert!(fits(&pair(&mesh, &pixel), &pair(&attributes, &pixel)).unwrap_err().contains("vertex attributes"));
}
