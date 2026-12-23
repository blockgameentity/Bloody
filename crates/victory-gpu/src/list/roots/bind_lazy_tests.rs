use super::super::*;

struct Switch;

impl Switch {
    fn set(on: bool) -> Self {
        super::TEST.with(|t| t.set(Some(on)));
        Self
    }
}

impl Drop for Switch {
    fn drop(&mut self) {
        super::TEST.with(|t| t.set(None));
        tests::RECORDING.with(|r| r.set(false));
        tests::WRITTEN.with(|w| w.borrow_mut().clear());
    }
}

/// What a draw reads: the words of the slice its last sets command names.
fn slices() -> Vec<tests::Written> {
    tests::WRITTEN.with(|w| std::mem::take(&mut *w.borrow_mut()))
}

#[test]
fn a_bind_writes_no_slice_and_the_draw_publishes_everything_set_around_it() {
    let _serial = crate::test_serial::lock();
    let list = 0xb14d_1000usize as crate::object::This;
    for compute in [false, true] {
        let _on = Switch::set(true);
        clear_list(list);
        tests::RECORDING.with(|r| r.set(true));
        slices();
        // No slice yet: the bind still writes none, and the draw's flush must.
        set_constants_for(list, compute, 0, 0, &[7, 9]);
        ensure_published(list, compute);
        assert!(slices().is_empty());
        let first = flush_if_dirty(list, compute).expect("the first draw publishes");
        assert_eq!(slices().len(), 1);
        // Clean: the bind names the slice in force and the draw writes none.
        assert_eq!(ensure_published(list, compute), first);
        assert!(flush_if_dirty(list, compute).is_none());
        // Dirty before the bind, more set after it: one slice, holding both.
        set_constants_for(list, compute, 0, 0, &[8]);
        assert_eq!(ensure_published(list, compute), first, "the old slice, still the list's own");
        set_constants_for(list, compute, 0, 1, &[10]);
        let second = flush_if_dirty(list, compute).expect("the bind left the roots dirty");
        assert_eq!(slices().len(), 1);
        assert_eq!(ensure_published(list, compute), second);
        clear_list(list);
    }
}

#[test]
fn a_list_without_a_slice_always_publishes_at_its_draw() {
    let _serial = crate::test_serial::lock();
    let _on = Switch::set(true);
    let list = 0xb14d_2000usize as crate::object::This;
    clear_list(list);
    set_constants_for(list, false, 0, 0, &[1]);
    assert!(flush_if_dirty(list, false).is_some());
    // A new root signature forgets the slice; nothing is set before the bind or after it.
    set_root_signature(list, false, 0x5160 as crate::object::This);
    ensure_published(list, false);
    assert!(flush_if_dirty(list, false).is_some(), "another list's slice must never reach a draw");
    // The same across a Reset seen by another thread than the one that remembers the list.
    std::thread::spawn(move || clear_list(0xb14d_2000usize as crate::object::This)).join().unwrap();
    set_constants_for(list, false, 0, 0, &[2]);
    ensure_published(list, false);
    assert!(flush_if_dirty(list, false).is_some());
    clear_list(list);
}

/// The draws of a random stream of sets, binds and draws read the same words with the switch on and off.
#[test]
fn a_random_stream_draws_the_same_words_as_publishing_at_the_bind() {
    let _serial = crate::test_serial::lock();
    // (Without a device every slice is offset 0, so the words are what is compared. The addresses are read by a diagnostic.)
    let buffers = [[0u32; 64]; 4];
    let run = |on: bool, seed: u64| {
        let _s = Switch::set(on);
        let lists = [0xb14d_3000usize, 0xb14d_4000].map(|l| l as crate::object::This);
        lists.iter().for_each(|&l| clear_list(l));
        tests::RECORDING.with(|r| r.set(true));
        slices();
        // The words each (list, bind point) reads at its next draw: the last slice written for it.
        let mut bound: [[Option<Vec<(u32, u64)>>; 2]; 2] = Default::default();
        let mut drawn = Vec::new();
        let mut s = seed;
        let mut next = |n: u64| {
            s = s.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
            (s >> 33) % n
        };
        for _ in 0..600 {
            let (l, w) = (next(2) as usize, next(2) as usize);
            let (list, compute) = (lists[l], w == 1);
            match next(8) {
                0..=2 => set_constants_for(list, compute, next(3) as u32, next(4) as u32, &[next(3) as u32]),
                3 => set_for(list, compute, 4 + next(3) as u32, buffers[next(4) as usize].as_ptr() as u64, false),
                4 => set_root_signature(list, compute, (0x100 + next(2) as usize) as crate::object::This),
                5 | 6 => {
                    ensure_published(list, compute);
                }
                _ => {
                    flush_if_dirty(list, compute);
                }
            }
            let wrote = slices();
            if let Some((_, words, _)) = wrote.last() {
                bound[l][w] = Some(words.clone());
            }
            if next(3) == 0 {
                flush_if_dirty(list, compute);
                if let Some((_, words, _)) = slices().last() {
                    bound[l][w] = Some(words.clone());
                }
                drawn.push(bound[l][w].clone());
            }
        }
        lists.iter().for_each(|&l| clear_list(l));
        drawn
    };
    for seed in 1..40 {
        assert_eq!(run(true, seed), run(false, seed), "seed {seed}");
    }
}

/// The bind and the draw of the title's order: roots set, pipeline bound, two more roots set, draw. The bind's share is what
/// `set_pipeline.roots` times.
#[test]
#[ignore = "timing"]
fn bench_bind_publish() {
    let _serial = crate::test_serial::lock();
    const N: u32 = 20_000;
    for threads in [1usize, 5] {
        for on in [false, true, false, true, false, true] {
            let ns: Vec<(f64, f64)> = std::thread::scope(|s| {
                let hs: Vec<_> = (0..threads)
                    .map(|t| {
                        s.spawn(move || {
                            bench::pin(t);
                            super::TEST.with(|x| x.set(Some(on)));
                            let list = (0xb14d_8000usize + t * 0x100) as crate::object::This;
                            clear_list(list);
                            let (mut bind, mut all) = (Vec::new(), Vec::new());
                            for block in 0..20 {
                                let (t0, mut b) = (std::time::Instant::now(), 0u128);
                                for i in 0..N / 20 {
                                    let v = block * N + i;
                                    set_constants_for(list, false, 0, 0, &[v, 1, 2, 3]);
                                    let t1 = std::time::Instant::now();
                                    std::hint::black_box(ensure_published(list, false));
                                    b += t1.elapsed().as_nanos();
                                    set_constants_for(list, false, 1, 0, &[v]);
                                    std::hint::black_box(flush_if_dirty(list, false));
                                }
                                bind.push(b as f64 / f64::from(N / 20));
                                all.push(t0.elapsed().as_nanos() as f64 / f64::from(N / 20));
                            }
                            clear_list(list);
                            bind.sort_by(f64::total_cmp);
                            all.sort_by(f64::total_cmp);
                            (bind[10], all[10])
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mean = |f: fn(&(f64, f64)) -> f64| ns.iter().map(f).sum::<f64>() / ns.len() as f64;
            println!("bind publish, {threads} thread(s), lazy {on}: bind {:.0} ns, set + bind + set + draw {:.0} ns", mean(|n| n.0), mean(|n| n.1));
        }
    }
}
