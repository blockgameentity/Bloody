//! Changed edge bytes (`edge.rs`): the pure pieces and the reference model with `edge_adopt` on.

use super::coherence::Cause;
use super::edge::{Change, MAX_RUNS, Policy, changed_runs, parse_policy, patches};
use super::model::{BASE, N, World};
use super::plan::Plan;

const S: u64 = BASE + 0x1500;
const LEN: u64 = 0x10000;

fn world() -> World {
    let mut w = World::new();
    w.edge_adopt = true;
    assert!(w.create(S, LEN, false));
    w
}

#[test]
fn runs_are_exact_and_never_bridge_an_unchanged_byte() {
    assert_eq!(changed_runs(&[1, 2, 3, 4, 5], &[1, 2, 3, 4, 5]), Some(vec![]));
    assert_eq!(changed_runs(&[1, 2, 3, 4, 5], &[9, 2, 3, 8, 8]), Some(vec![(0, 1), (3, 2)]));
    assert_eq!(changed_runs(&[0; 4], &[1; 4]), Some(vec![(0, 4)]));
    assert_eq!(changed_runs(&[1, 2], &[1, 2, 3]), None, "different lengths are not a comparison");
}

#[test]
fn a_rewrite_of_the_whole_edge_is_not_a_store() {
    // 65 separate changed bytes: more than MAX_RUNS runs, so no adoption (the shadow goes home).
    let base = vec![0xe0u8; 2 * (MAX_RUNS + 1)];
    let mut now = base.clone();
    for i in 0..=MAX_RUNS {
        now[2 * i] = 1;
    }
    let c = Change { off: 0, base: base.clone(), now };
    assert!(patches(&[c]).is_none());
    let mut now = base.clone();
    for i in 0..MAX_RUNS {
        now[2 * i] = 1;
    }
    let p = patches(&[Change { off: 0x100, base, now }]).unwrap();
    assert_eq!(p.len(), MAX_RUNS);
    assert_eq!(p[0], (0x100, vec![1]));
    assert_eq!(p[1].0, 0x102);
}

#[test]
fn the_policy_switch_reads_adopt_as_the_default_and_home_or_zero_as_the_old_rule() {
    assert_eq!(parse_policy(None), Policy::Adopt);
    assert_eq!(parse_policy(Some("adopt")), Policy::Adopt);
    assert_eq!(parse_policy(Some("1")), Policy::Adopt);
    assert_eq!(parse_policy(Some("0")), Policy::Home);
    assert_eq!(parse_policy(Some("home")), Policy::Home);
}

#[test]
fn fa264909s_medium_uav_has_whole_pages_to_trap_and_two_edges() {
    // `0x734e623a10 + 187200`: above the small maximum (32 KiB), below `_MIN_KIB` (256): the dead zone of w137.
    let p = Plan::of(0x734e623a10, 187_200, 187_200, 64 << 20, 4).unwrap();
    assert!(!p.is_small());
    assert_eq!(p.edges().len(), 2);
    assert!(p.edges().iter().all(|&(_, l)| l < 4096));
    assert!((p.hi - p.lo) / 4096 >= 44);
    // The same range under the large minimum is what the old code did with it.
    assert!(Plan::of(0x734e623a10, 187_200, 256 << 10, 64 << 20, 4).is_err());
}

#[test]
fn a_cpu_store_into_an_edge_keeps_the_shadow_live_and_the_gpu_reads_the_cpus_byte() {
    let mut w = world();
    w.gpu_write(S + 0x10, &[5, 5, 5, 5]); // GPU result on the head edge
    w.gpu_write(S + 0x5000, &[6; 4]);
    w.execute_all();
    w.cpu_write(S + 0x80, &[0xee]);
    w.tick();
    assert!(w.live(), "adopted, not sent home");
    assert!(w.demotions.is_empty());
    assert_eq!(w.adopted, 1);
    assert_eq!(w.gpu_read(S + 0x80, 1), vec![0xee], "the shadow has the CPU's byte");
    assert_eq!(w.gpu_read(S + 0x10, 4), vec![5; 4], "the GPU's other edge bytes are untouched (the poison was not copied in)");
    assert_eq!(w.gpu_read(S + 0x5000, 4), vec![6; 4]);
    w.assert_coherent("scenario");
}

#[test]
fn the_tail_edge_is_adopted_as_well_and_the_range_is_not_banned() {
    let mut w = world();
    let tail = S + LEN - 0x40;
    w.gpu_write(tail, &[9; 8]);
    w.execute_all();
    w.cpu_write(tail + 0x20, &[0x31, 0x32]);
    w.tick();
    assert!(w.live() && w.demotions.is_empty());
    assert_eq!(w.gpu_read(tail, 8), vec![9; 8]);
    assert_eq!(w.gpu_read(tail + 0x20, 2), vec![0x31, 0x32]);
    // A CPU touch of the interior later still sends it home (the interior is trapped).
    w.cpu_read(S + 0x4000, 1);
    assert!(!w.live());
    w.assert_coherent("scenario");
}

#[test]
fn a_second_different_store_to_the_same_byte_is_adopted_again() {
    let mut w = world();
    for v in [0x11u8, 0x22, 0x33] {
        w.cpu_write(S + 0x90, &[v]);
        w.tick();
        assert_eq!(w.gpu_read(S + 0x90, 1), vec![v]);
    }
    assert_eq!(w.adopted, 3);
    assert!(w.live());
    w.assert_coherent("scenario");
}

/// The price of keeping the CPU's own byte readable (no new poison): a store of the value the host already
/// holds is invisible, so the shadow keeps what the GPU wrote there since. The small shadows document the same hole.
#[test]
fn the_documented_hole_a_store_of_the_adopted_value_after_a_gpu_write_is_not_seen() {
    let mut w = world();
    w.cpu_write(S + 0x90, &[0x44]);
    w.tick();
    w.gpu_write(S + 0x90, &[0x77]);
    w.execute_all();
    w.cpu_write(S + 0x90, &[0x44]); // same value as the baseline
    w.tick();
    assert_eq!(w.adopted, 1, "nothing to adopt: the host byte equals its baseline");
    assert_ne!(w.gpu_read(S + 0x90, 1), w.truth[(S + 0x90 - BASE) as usize..][..1], "the shadow still has the GPU's 0x77");
}

#[test]
fn the_old_policy_is_untouched_when_adopt_is_off() {
    let mut w = World::new();
    assert!(w.create(S, LEN, false));
    w.cpu_write(S + 0x80, &[0xee]);
    w.tick();
    assert_eq!(w.demotions, vec![Cause::EdgeWrite]);
    assert_eq!(w.adopted, 0);
    assert_eq!(w.cpu_read(S + 0x80, 1), vec![0xee]);
    w.assert_coherent("scenario");
}

#[test]
fn a_store_that_rewrites_most_of_an_edge_goes_home_even_when_adopting() {
    let mut w = world();
    // Alternate bytes over 200 bytes of the head edge: 100 runs.
    for i in 0..100u64 {
        w.cpu_write(S + 0x20 + 2 * i, &[0x41]);
    }
    w.tick();
    assert_eq!(w.demotions, vec![Cause::EdgeWrite], "past MAX_RUNS the edge was rewritten, not stored into");
    w.assert_coherent("scenario");
}

#[test]
fn a_small_shadow_adopts_a_cpu_store_into_its_range() {
    let s = BASE + 0xf150;
    let mut w = World::new();
    w.edge_adopt = true;
    assert!(w.create_small(s, 3072));
    w.gpu_write(s + 0x10, &[5; 4]);
    w.execute_all();
    w.cpu_write(s + 0x80, &[0xee]);
    w.tick();
    assert!(w.live() && w.demotions.is_empty());
    assert_eq!(w.gpu_read(s + 0x80, 1), vec![0xee]);
    assert_eq!(w.gpu_read(s + 0x10, 4), vec![5; 4], "the GPU's bytes the CPU did not change stay (unchanged host bytes are never copied in)");
    w.refresh();
    w.assert_coherent("scenario");
}

/// The random program of `tests_model`, with adoption on: every read returns the truth and host plus shadow agree,
/// except the one documented hole (a CPU store of the value the baseline already holds), which the generator avoids.
#[test]
fn random_programs_with_adoption_never_show_two_values() {
    let mut adopted = 0;
    for seed in 1..=300u64 {
        let mut rng = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut next = move |m: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % m
        };
        let mut w = World::new();
        w.edge_adopt = true;
        for step in 0..120 {
            let near = |n: u64| match n % 5 {
                0 => S - 64 + n % 128,
                1 => S + LEN - 64 + n % 128,
                2 => S + 0x1000 + n % 0x800,
                _ => S + n % LEN,
            };
            let len = 1 + next(40) as usize;
            let a = near(next(1 << 20)).min(BASE + N as u64 - 64);
            let bytes: Vec<u8> = (0..len).map(|_| next(200) as u8).collect();
            match next(10) {
                0 | 1 => w.gpu_write(a, &bytes),
                2 => assert_eq!(w.gpu_read(a, len), w.truth[(a - BASE) as usize..][..len], "seed {seed} step {step}: gpu read"),
                3 => {
                    // Not the hole: a store never repeats the byte the host holds (a poison or an adopted value).
                    let at = (a - BASE) as usize;
                    let bytes: Vec<u8> = bytes.iter().enumerate().map(|(i, &b)| if w.host[at + i] == b { b ^ 1 } else { b }).collect();
                    w.cpu_write(a, &bytes);
                    w.tick();
                }
                4 if !w.reads_edge(a, len) => assert_eq!(w.cpu_read(a, len), w.truth[(a - BASE) as usize..][..len], "seed {seed} step {step}: cpu read"),
                4 => {}
                5 => w.backing_write(a, &bytes),
                6 => {
                    w.execute_all();
                    w.create(S, LEN, false);
                }
                7 => w.tick(),
                8 if next(8) == 0 => w.remap(),
                _ => w.execute_all(),
            }
            w.assert_coherent(&format!("seed {seed} step {step}"));
        }
        adopted += w.adopted;
    }
    assert!(adopted > 20, "the programs exercised adoption ({adopted})");
}

#[test]
fn interleaved_words_use_one_read_and_compare_only_changed_bytes() {
    let mut calls = Vec::new();
    let change = Change {
        off: 500,
        base: vec![0; 7],
        now: vec![0, 7, 0, 5, 6, 0, 0],
    };
    let d = super::edge::diff(&[change], |off, buf| {
        calls.push((off, buf.len()));
        buf.copy_from_slice(&[7, 0, 1, 6]);
        true
    });
    assert_eq!(calls, [(501, 4)]);
    assert_eq!((d.runs, d.bytes, d.equal), (2, 3, 2));
    assert_eq!(d.first, Some((501, "07".into(), "07".into())));
}

#[test]
fn a_rejected_counter_rewrite_still_reports_the_changed_bytes() {
    let change = Change {
        off: 0,
        base: vec![0; 480],
        now: [1, 2, 0, 0].repeat(120),
    };
    let d = super::edge::diff(&[change], |_, _| panic!("over cap"));
    assert_eq!((d.runs, d.bytes, d.equal), (120, 240, 0));
    assert_eq!(d.first, Some((0, "0102".into(), "unread".into())));
}

// ---- scratch ranges (`scratch.rs`): the caps of a range only a named GPU kernel writes ----

/// `n` changed single bytes two apart in the head edge (`n` runs), one tick.
fn scatter(w: &mut World, n: u64, value: u8) {
    for i in 0..n {
        w.cpu_write(S + 0x20 + 2 * i, &[value]);
    }
    w.tick();
}

#[test]
fn w222_b_a_183_run_rewrite_goes_home_under_the_default_runs_and_is_adopted_under_the_scratch_runs() {
    // `0x734e06d210`, 01:57:03.68: 183 runs, 232 bytes of the head edge.
    let mut w = world();
    scatter(&mut w, 183, 0x4d);
    assert_eq!(w.demotions, vec![Cause::EdgeWrite]);
    w.assert_coherent("default");

    let mut w = world();
    w.edge_limits = (super::scratch::EDGE_MAX as u32, super::scratch::RUNS_MAX);
    scatter(&mut w, 183, 0x4d);
    assert!(w.live() && w.demotions.is_empty());
    assert_eq!(w.adopted, 1);
    assert_eq!(w.gpu_read(S + 0x20, 1), vec![0x4d]);
    assert_eq!(w.gpu_read(S + 0x20 + 2 * 182, 1), vec![0x4d]);
    assert_eq!(w.gpu_read(S + 0x21, 1), w.truth[(S + 0x21 - BASE) as usize..][..1], "a byte that did not change keeps the shadow's truth");
    w.assert_coherent("scratch");
}

#[test]
fn w222_a_the_ninth_change_goes_home_at_the_default_cap_and_not_at_the_scratch_cap() {
    // `0x734dab6a10`, 01:57:08.26: `adopted_before=8`.
    let run = |limits: (u32, usize), changes: u8| {
        let mut w = world();
        w.edge_limits = limits;
        for v in 0..changes {
            w.cpu_write(S + 0x90, &[0x10 + v]);
            w.tick();
        }
        w
    };
    let w = run((8, MAX_RUNS), 9);
    assert_eq!(w.adopted, 8);
    assert_eq!(w.demotions, vec![Cause::EdgeWrite]);
    let mut w = run((super::scratch::EDGE_MAX as u32, super::scratch::RUNS_MAX), 100);
    assert!(w.live() && w.demotions.is_empty());
    assert_eq!(w.adopted, 100);
    assert_eq!(w.gpu_read(S + 0x90, 1), vec![0x10 + 99]);
    w.assert_coherent("scratch");
}

#[test]
fn a_scratch_shadow_still_goes_home_on_a_cpu_touch_of_its_interior_and_past_its_caps() {
    let mut w = world();
    w.edge_limits = (3, 4);
    scatter(&mut w, 4, 1);
    assert!(w.live(), "4 runs are under the 4-run limit");
    scatter(&mut w, 5, 2);
    assert_eq!(w.demotions, vec![Cause::EdgeWrite], "5 runs are over it");

    let mut w = world();
    w.edge_limits = (super::scratch::EDGE_MAX as u32, super::scratch::RUNS_MAX);
    w.cpu_read(S + 0x4000, 1);
    assert!(!w.live(), "the trapped interior is untouched by the preset");
    w.assert_coherent("interior");
}

/// `993228c8`'s signature: one dword every 32 bytes over the 2,736 and 1,360 edge bytes of `0x734e651550+1536000`.
fn one_dword_an_element() -> Vec<Change> {
    [(0u64, 2736usize), (1_536_000 - 1360, 1360)]
        .into_iter()
        .map(|(off, n)| {
            let base = super::coherence::poison_bytes(n);
            let mut now = base.clone();
            now.chunks_mut(32).for_each(|e| e[..4].copy_from_slice(&[0x80, 0, 0, 0]));
            Change { off, base, now }
        })
        .collect()
}

#[test]
fn a_large_shadow_takes_a_bounded_number_of_rewrites() {
    let ch = one_dword_an_element();
    let taken = |used, allowed| super::edge::patches_max(&ch, super::edge::run_limit(false, used, allowed)).map(|p| p.len());
    assert_eq!(taken(0, 0), None, "off: home, as before");
    assert_eq!(taken(0, 2), Some(86 + 43));
    assert_eq!(taken(1, 2), Some(86 + 43));
    assert_eq!(taken(2, 2), None, "written again and again: home");
    assert_eq!(super::edge::run_limit(true, 9, 0), usize::MAX, "small shadows as before");
}

/// An adopted rewrite leaves in the shadow exactly the bytes a demotion would leave in the host.
#[test]
fn an_adopted_rewrite_keeps_the_bytes_the_way_home_keeps() {
    for c in one_dword_an_element() {
        let shadow: Vec<u8> = (0..c.now.len()).map(|i| i as u8).collect();
        let home = super::coherence::readback_bytes(&shadow, true, &[(0, &c.base, &c.now)]);
        let mut adopted = shadow.clone();
        let one = Change { off: 0, base: c.base.clone(), now: c.now.clone() };
        for (at, b) in super::edge::patches_max(&[one], super::edge::run_limit(false, 0, 1)).unwrap() {
            adopted[at as usize..at as usize + b.len()].copy_from_slice(&b);
        }
        assert_eq!(adopted, home);
    }
}

#[test]
fn diff_max_marks_unread_when_shadow_read_fails_and_clear_when_all_bytes_match() {
    let ch = [Change { off: 0x10, base: vec![0xe0, 0xe1, 0xe2], now: vec![0x08, 0xe1, 0x1f] }];
    let echo = super::edge::diff_max(&ch, MAX_RUNS, |_, buf| {
        buf.copy_from_slice(&[0x08, 0xaa, 0x1f]);
        true
    });
    assert!(!echo.unread);
    assert_eq!((echo.bytes, echo.equal), (2, 2));

    let failed = super::edge::diff_max(&ch, MAX_RUNS, |_, _| false);
    assert!(failed.unread);
    assert_eq!((failed.bytes, failed.equal), (2, 0));

    let diff = super::edge::diff_max(&ch, MAX_RUNS, |_, buf| {
        buf.copy_from_slice(&[0x08, 0xaa, 0x77]);
        true
    });
    assert!(!diff.unread);
    assert_eq!((diff.bytes, diff.equal), (2, 1));
}
