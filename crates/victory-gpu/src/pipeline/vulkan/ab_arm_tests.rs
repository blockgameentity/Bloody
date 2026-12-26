//! The arms of a graphics pipeline on the CPU: which modules an arm is made of, what falls back, and that
//! nothing of the base moves.

use super::*;
use crate::ab::interface::tests::module;
use crate::pipeline::{hot_pipelines::Entry, linked, test_shader_with_hash, topology};

const MS: &str = "af41f5f825a9a42f";
const PS: &str = "3e15e6530c6fa914";
const INPUT: u32 = 1;
const OUTPUT: u32 = 3;

fn shaders() -> Vec<Arc<Shader>> {
    vec![test_shader_with_hash("mesh", MS), test_shader_with_hash("pixel", PS)]
}

fn mesh(location: u32, salt: u32) -> CachedSpirv {
    module(true, &[(OUTPUT, location, 0, 4, false)], salt)
}

fn pixel(location: u32, salt: u32) -> CachedSpirv {
    module(false, &[(INPUT, location, 0, 4, false), (OUTPUT, 0, 0, 4, false)], salt)
}

fn base(s: &Shader) -> Result<CachedSpirv, String> {
    Ok(if s.stage == "mesh" { mesh(0, 0) } else { pixel(0, 0) })
}

/// Arm 1 of `list` with the listed hashes starting with one of `listed`.
fn arm(list: &[Arc<Shader>], listed: &[&str], variant: impl Fn(&str) -> Option<CachedSpirv>) -> Result<Vec<Arc<Shader>>, Outcome<Made>> {
    arm_shaders(list, 1, |h| listed.iter().any(|l| h.starts_with(l)), base, variant)
}

fn key(list: &[Arc<Shader>], dual: bool) -> u128 {
    graphics_key(list, &[97], Some(126), topology::DEFAULT, 0, 0, dual)
}

#[test]
fn only_the_listed_stage_is_swapped_and_no_key_of_the_base_moves() {
    let _serial = crate::test_serial::lock();
    let list = shaders();
    let shape = crate::pipeline::topology::of(topology::DEFAULT);
    let parts = |l: &[Arc<Shader>], dual| linked::shader_part_keys(l, &shape, &[], dual).unwrap();
    let book = |l: &[Arc<Shader>]| Entry::graphics(l, &[97], Some(126), topology::DEFAULT, &[], false).format();
    let before = (key(&list, false), key(&list, true), parts(&list, false), book(&list));
    let salted = |h: &str| Some(if h == MS { mesh(0, 7) } else { pixel(0, 7) });
    let one = arm(&list, &[&MS[..8]], salted).ok().unwrap();
    assert!(Arc::ptr_eq(&one[1], &list[1]), "the pixel program is not listed: it stays the base's");
    assert_eq!(one[0].translated().unwrap().0.spirv, mesh(0, 7).spirv);
    assert_eq!((one[0].source_hash() == MS, one[0].hash().len()), (false, 16));
    let both = arm(&list, &[MS, PS], salted).ok().unwrap();
    assert_eq!(both[0].hash(), one[0].hash(), "one arm of one program is one GPL part");
    assert_eq!((parts(&one, false).1, parts(&both, false).0), (parts(&list, false).1, parts(&one, false).0));
    let mut keys = vec![before.0, before.1];
    keys.extend([key(&one, false), key(&one, true), key(&both, false), key(&both, true)]);
    keys.sort_unstable();
    keys.dedup();
    assert_eq!(keys.len(), 6, "each arm, dual-source or not, is a pipeline of its own");
    assert_eq!((key(&list, false), key(&list, true), parts(&list, false), book(&list)), before);
}

#[test]
fn the_arm_of_a_masked_twin_keeps_the_mask() {
    let _serial = crate::test_serial::lock();
    let list = shaders();
    let twin = vec![list[0].clone(), quad_mask::twin_of(&list[1], 0b0101)];
    let plain = arm(&list, &[PS], |_| Some(pixel(0, 7))).ok().unwrap();
    let masked = arm(&twin, &[PS], |h| (h == PS).then(|| pixel(0, 7))).ok().unwrap();
    assert_eq!((masked[1].quad_pixels(), plain[1].quad_pixels()), (Some(0b0101), None));
    assert_eq!(masked[1].translated().unwrap().0.spirv, pixel(0, 7).spirv, "the arm's module, not a translation");
    assert!(![plain[1].hash(), twin[1].hash(), PS].contains(&masked[1].hash()));
}

#[test]
fn an_arm_that_cannot_be_compared_says_why() {
    let _serial = crate::test_serial::lock();
    let list = shaders();
    assert!(matches!(arm(&list, &[MS, PS], |h| (h == MS).then(|| mesh(0, 7))), Err(Outcome::Missing)));
    let same = |h: &str| Some(if h == MS { mesh(0, 0) } else { pixel(0, 0) });
    assert!(matches!(arm(&list, &[MS, PS], same), Err(Outcome::Identical)));
    // A switch that moves a location: one program alone is refused, the pair is not.
    let moved = |h: &str| Some(if h == MS { mesh(4, 0) } else { pixel(4, 0) });
    let Err(Outcome::Refused(why)) = arm(&list, &[PS], moved) else { panic!("a pixel input nothing writes") };
    assert!(why.contains(PS) && why.contains("location 4"), "{why}");
    assert!(arm(&list, &[MS, PS], moved).is_ok());
    // One stage the switch does not touch: the other one is still an arm.
    let half = arm(&list, &[MS, PS], |h| Some(if h == MS { mesh(0, 0) } else { pixel(0, 7) })).ok().unwrap();
    assert!(Arc::ptr_eq(&half[0], &list[0]) && !Arc::ptr_eq(&half[1], &list[1]));
}

#[test]
fn a_draw_of_an_arm_that_is_not_made_takes_the_base_and_is_counted() {
    let _serial = crate::test_serial::lock();
    let plan = Plan::new(Ok(vec![vec![("VICTORY_RESOLVE_BATCH".to_owned(), "1".to_owned())]; 2]), MS, 1).unwrap();
    let recipe = Recipe { shaders: shaders(), color: vec![97], depth: Some(126), topology: topology::DEFAULT, elements: Arc::default(), dual: false };
    let pair = Pair::new(&plan, recipe, 0x1234_5678);
    plan.add(Arc::clone(&pair.arms));
    assert_eq!(&*pair.arms.hash, format!("{MS}+{PS}@12345678"));
    assert!(pair.arms.name.starts_with("mesh ") && pair.arms.name.ends_with("[c97 d126]"), "{}", pair.arms.name);
    assert!(pick(&pair.arms, 0, false).is_none(), "the base arm");
    assert!(pick(&pair.arms, 1, false).is_none(), "still being made");
    pair.arms.decide(1, Outcome::Refused("because".to_owned()));
    assert!(pick(&pair.arms, 2, false).is_none());
    // Said to be made, but with nothing to bind (as while its relink is behind the base's): the base too.
    pair.arms.decide(0, Outcome::Ready(Made::default()));
    assert!(pick(&pair.arms, 1, true).is_none() && pick(&pair.arms, 1, false).is_none());
    let mut d = victory_core::ab::file::RunData::default();
    plan.fill(&mut d);
    let key = |arm| (pair.arms.hash.to_string(), arm);
    assert_eq!((d.fallbacks[&key(1)].pending, d.fallbacks[&key(2)].refused), (3, 1));
    assert_eq!(d.refusals[&key(2)], "because");
}

#[test]
fn a_handle_the_driver_gives_out_again_is_not_the_old_arm() {
    let _serial = crate::test_serial::lock();
    let plan = Plan::new(Ok(vec![vec![("VICTORY_QUAD_KILL".to_owned(), "1".to_owned())]]), PS, 1).unwrap();
    let key: Arc<str> = "a+b@1".into();
    plan.tag(77, &key, 1);
    assert!(plan.tagged(77, &key, 1) && !plan.tagged(77, &key, 0));
    plan.untag(77);
    assert!(!plan.tagged(77, &key, 1));
}
