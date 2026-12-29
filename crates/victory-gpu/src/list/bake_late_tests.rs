use super::*;
use crate::descriptor::View;

const COUNT: u32 = 100_000;

/// Memory for a heap, a table and buffers.
struct Memory {
    heap: Vec<[u32; 8]>,
    words: Vec<[u32; 1024]>,
}

impl Memory {
    fn new() -> Self {
        // 16 trailing zero pages (64 KiB) keep `read_words(page(3), BUFFER)` inside `words`.
        Memory { heap: vec![[0; 8]; COUNT as usize], words: vec![[0; 1024]; 20] }
    }

    fn geometry(&self) -> (u64, u32, u64) {
        (self.heap.as_ptr() as u64, COUNT, 32)
    }

    fn slot(&self, i: u32) -> u64 {
        self.geometry().0 + u64::from(i) * 32
    }

    fn page(&self, k: usize) -> u64 {
        self.words[k].as_ptr() as u64
    }
}

fn work(roots: &[(u32, u64)], constants: &[u32]) -> Work {
    Work { program: "PS_BakeDecorations_0000", roots: roots.iter().copied().collect(), constants: constants.to_vec() }
}

fn found(m: &Memory, works: &[Work], late: &[u32]) -> Vec<u32> {
    let slots: Vec<u64> = late.iter().map(|&i| m.slot(i)).collect();
    let mut out: Vec<u32> = named(works, &slots, m.geometry()).iter().map(|s| ((s - m.geometry().0) / 32) as u32).collect();
    out.sort_unstable();
    out
}

#[test]
fn a_bake_waits_for_the_slots_it_can_name_and_no_others() {
    let _serial = crate::test_serial::lock();
    let mut m = Memory::new();
    let late = [30_000, 40_000, 50_000, 60_000, 70_000, 90_000];
    // Page 0: a table with a constant buffer, page 1. That names slot 40,000 and slot 20,000, a buffer: page 2, which names 50,000.
    m.words[1][3] = 40_000;
    m.words[1][4] = 20_000;
    m.words[2][9] = 50_000 - 10;
    // Page 3 is a constant buffer at a root address.
    m.words[3][1] = 60_000;
    let (one, two) = (m.page(1), m.page(2));
    crate::descriptor::test_record(m.page(0), View::Constant(one, 4096));
    crate::descriptor::test_record(m.slot(20_000), View::Constant(two, 4096));
    let roots = [(0, m.page(0)), (1, m.page(3))];
    assert_eq!(found(&m, &[work(&[], &[30_000])], &late), [30_000], "a root constant");
    assert_eq!(found(&m, &[work(&[(1, m.page(3))], &[])], &late), [60_000], "a buffer at a root address");
    assert_eq!(found(&m, &[work(&roots, &[])], &late), [40_000, 50_000, 60_000], "through the table and one buffer more");
    assert_eq!(found(&m, &[work(&[(0, m.slot(69_990))], &[])], &late), [70_000], "a table inside the heap");
    assert!(found(&m, &[work(&[], &[])], &late).is_empty());
}

#[test]
fn wait_reports_no_wait_when_nothing_is_owed() {
    let _serial = crate::test_serial::lock();
    let (stamped, waited) = wait(&[], false, Instant::now() + std::time::Duration::from_millis(50));
    assert!(stamped);
    assert!(!waited);
}

#[test]
fn what_cannot_be_looked_at_means_all() {
    let _serial = crate::test_serial::lock();
    let m = Memory::new();
    let late = [30_000, 90_000];
    assert_eq!(found(&m, &[work(&[(0, 0x1_0000)], &[])], &late), late, "no memory there");
    let many: Vec<Work> = (0..DRAWS).map(|_| work(&[], &[])).collect();
    assert_eq!(found(&m, &many, &late), late, "draws were left out");
}
