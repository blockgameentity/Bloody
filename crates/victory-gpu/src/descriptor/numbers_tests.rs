use super::super::table::{Shape, Views};
use super::super::{GENERATIONS, View};
use super::*;

fn rand(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// The same views written, dropped with their resource and written again: both indexes give the same words.
#[test]
fn both_indexes_name_every_view_alike_through_a_random_run() {
    for seed in 1..=12u64 {
        let mut s = seed * 0x1234_5678_9abc;
        let mut sides = [Views::with_index(false), Views::with_index(true)];
        for step in 0..4000u32 {
            let r = rand(&mut s);
            let n = (r >> 8) as u32 % 90;
            let resource = 0x1000 + (r >> 40) as usize % 12;
            let view = match r % 8 {
                0..3 => View::Shader(resource, Some([n % 9; 10])),
                3 => View::Unordered(resource, 0x1000 + (r >> 50) as usize % 12, None),
                4 => View::Sampler([n; 13]),
                5 => View::Constant(u64::from(n) << 8, 64),
                _ => View::Placed(n % 2 == 0, [n; 14], [n; 16]),
            };
            let got = sides.each_mut().map(|v| match r >> 4 & 15 {
                0 => {
                    v.drop_resource(resource);
                    [0; 2]
                }
                1..6 => {
                    let shape: Shape = (n % 2 == 0, [n; 14], [n / 3; 14]);
                    [v.shape(shape).unwrap(), v.shape_number(&shape).unwrap()]
                }
                _ => v.entry_kept(view.clone(), 20),
            });
            assert_eq!(got[0], got[1], "seed {seed} step {step} {view:?}");
            assert_eq!(sides[0].entry_of(&view), sides[1].entry_of(&view), "seed {seed} step {step} {view:?}");
        }
        let [map, slim] = &sides;
        assert_eq!((map.index.len(), &map.list, &map.free), (slim.index.len(), &slim.list, &slim.free));
        assert!(map.list.iter().any(|(_, g)| *g > 1 && *g < GENERATIONS), "entries were reused");
    }
}

/// Two values of one 32-bit hash are still two values.
#[test]
fn equal_hashes_are_told_apart_by_the_list() {
    #[derive(PartialEq, Eq, Clone)]
    struct Same(u32);
    impl Hash for Same {
        fn hash<H: Hasher>(&self, h: &mut H) {
            h.write_u32(7);
        }
    }
    let list: Vec<Same> = (0..300).map(Same).collect();
    let mut t = Numbers::new(true);
    for (n, v) in list.iter().enumerate() {
        assert_eq!(t.get(v, |i| &list[i as usize]), None);
        t.insert(v, n as u32);
    }
    assert!(t.remove(&list[5], 5));
    assert!(!t.remove(&list[5], 5), "gone already");
    for (n, v) in list.iter().enumerate() {
        assert_eq!(t.get(v, |i| &list[i as usize]), (n != 5).then_some(n as u32));
    }
}

/// What the cut is for: bytes an index of placed shapes holds.
#[test]
fn the_slim_index_of_shapes_is_a_thirteenth_of_the_map() {
    let mut sides = [Views::with_index(false), Views::with_index(true)];
    for n in 0..200_000u32 {
        for v in &mut sides {
            v.shape((false, [n; 14], [1; 14]));
        }
    }
    let [map, slim] = sides.map(|v| v.shape_index.bytes());
    assert_eq!((map, slim), (262_144 * 121, 262_144 * 9));
}
