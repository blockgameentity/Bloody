use super::*;

fn h(n: u32) -> String {
    format!("{n:016x}")
}

fn names(of: &[(u32, &str)]) -> HashMap<String, String> {
    of.iter().map(|(n, name)| (h(*n), format!("{name}_{n:08x}_Wrapped"))).collect()
}

fn graphics(shaders: &[(&str, u32)], dual: bool) -> Entry {
    let shaders = shaders.iter().map(|(s, n)| ((*s).to_owned(), h(*n))).collect();
    Entry::Graphics { color: vec![97], depth: None, topology: 17, elements: vec![(6, 0, 0)], shaders, dual }
}

fn no_gains() -> HashMap<String, u32> {
    HashMap::new()
}

#[test]
fn ptfx_comes_first_whole_then_siblings_of_bound_programs_then_the_rest() {
    let names = names(&[
        (1, "PS_PedSkin"),
        (2, "PS_PedSkin"),
        (4, "PS_VehicleNever"),
        (5, "ptfx_PS_mv"),
        (6, "ptfx_CS_sort"),
        (7, "ptfx_PS_shadow"),
        (8, "PS_GlassTrace"),
        (9, "PS_ImGui"),
    ]);
    let book = [graphics(&[("vertex", 90), ("pixel", 1)], false), graphics(&[("vertex", 90), ("pixel", 7)], true)];
    let jobs = plan(&names, &book, &no_gains(), |n| n.contains("Trace"));
    let order: Vec<_> = jobs.iter().map(|j| (j.hash.clone(), j.group)).collect();
    assert_eq!(order, [(h(5), 0), (h(6), 0), (h(2), 1), (h(4), 2)], "bound, skipped and debug programs are not in it");
    assert!(jobs[0].bound.dual && !jobs[0].bound.plain, "asked for as another ptfx_PS was");
}

#[test]
fn a_family_that_keeps_growing_goes_before_one_that_does_not() {
    let names = names(&[(1, "PS_A"), (2, "PS_A"), (3, "PS_B"), (4, "PS_B"), (5, "PS_B"), (6, "PS_C"), (7, "PS_C")]);
    let run = |of: &[u32]| of.iter().map(|n| h(*n)).collect::<HashSet<_>>();
    let gains = gains(&[run(&[1, 3, 6]), run(&[1, 3, 4]), run(&[4, 99])], &names);
    assert_eq!(gains, HashMap::from([("PS_B".to_owned(), 1)]), "the first load and a repeat gain nothing");
    let book = [1, 3, 4, 6].map(|n| graphics(&[("vertex", 90), ("pixel", n)], false));
    let order: Vec<_> = plan(&names, &book, &gains, |_| false).into_iter().map(|j| j.hash).collect();
    assert_eq!(order, [5, 2, 7].map(h));
}

#[test]
fn a_quad_twin_of_the_book_counts_as_its_program() {
    let names = names(&[(1, "PS_PedSkin"), (2, "PS_PedSkin")]);
    let twin = Entry::Graphics {
        color: vec![],
        depth: None,
        topology: 4,
        elements: vec![],
        shaders: vec![("vertex".into(), h(9)), ("pixel".into(), format!("{}@q3", h(1)))],
        dual: false,
    };
    let jobs = plan(&names, &[twin], &no_gains(), |_| false);
    assert_eq!((jobs.len(), jobs[0].hash.clone(), jobs[0].group), (1, h(2), 1));
}

#[test]
fn only_what_a_bind_can_ask_for_is_made() {
    let names = names(&[(1, "VS_PedA"), (2, "VS_PedA"), (3, "MS_VS_PedDepth"), (4, "MS_VS_PedDepth"), (5, "PS_PedNew")]);
    let book = [graphics(&[("vertex", 1), ("pixel", 8)], false), graphics(&[("mesh", 3)], false)];
    let jobs = plan(&names, &book, &no_gains(), |_| false);
    let bound = |n: u32| jobs.iter().find(|j| j.hash == h(n)).unwrap().bound.clone();
    assert_eq!(make_of(Some(0), &bound(2)), Make::Vertex(vec![(vec![(6, 0, 0)], 17)]), "the layout its sibling had");
    assert_eq!(make_of(Some(5365), &bound(4)), Make::Nothing, "alone in its pipelines: no part is linked");
    assert_eq!(make_of(Some(5365), &bound(5)), Make::Mesh);
    assert_eq!(make_of(Some(4), &bound(5)), Make::Pixel(true, false));
    assert_eq!(make_of(Some(5), &bound(5)), Make::Compute);
    assert_eq!(make_of(Some(1), &bound(5)), Make::Nothing, "tessellation stages have no part");
}

#[test]
fn the_plan_is_the_same_every_time() {
    let many: Vec<(u32, &str)> = (0..200).map(|n| (n, if n % 2 == 0 { "PS_PedA" } else { "ptfx_PS" })).collect();
    let names = names(&many);
    assert_eq!(plan(&names, &[], &no_gains(), |_| false), plan(&names.clone(), &[], &no_gains(), |_| false));
}

/// `WARM_PARTS_CACHE=<cache dir>` prints the plan of a real name table and book; nothing is made.
#[test]
fn the_plan_of_a_real_cache() {
    let Some(dir) = std::env::var_os("WARM_PARTS_CACHE").map(std::path::PathBuf::from) else { return };
    let table = std::fs::read_to_string(dir.join("shader-names/shaders.names")).unwrap();
    let names: HashMap<String, String> = table.lines().skip(1).filter_map(|l| l.split_once(' ')).map(|(h, n)| (h.to_owned(), n.to_owned())).collect();
    let book = crate::pipeline::hot_pipelines::parse_text(&std::fs::read_to_string(dir.join("hot-pipelines.txt")).unwrap());
    let jobs = plan(&names, &book, &no_gains(), crate::pipeline::pc_graphics::is_skipped_when_rt_off);
    for (g, name) in GROUPS.iter().enumerate() {
        println!("plan {name}: {}", jobs.iter().filter(|j| j.group == g).count());
    }
}
