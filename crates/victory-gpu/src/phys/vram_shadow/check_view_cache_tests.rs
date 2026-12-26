use super::*;

#[test]
fn straddles_any_matches_snapshot_cover() {
    let p1 = plan::Plan::of(0x10_0500, 0x4_0000, 4096, 1 << 30, 1).unwrap();
    let p2 = plan::Plan::of(0x14_0500, 0x2_0000, 4096, 1 << 30, 1).unwrap();
    let p3 = plan::Plan::small(0x30_0000, 0x2000, 1024, 32 << 10).unwrap();
    let snap = Snapshot::default()
        .with(p1, 1)
        .unwrap()
        .with(p2, 2)
        .unwrap()
        .with(p3, 3)
        .unwrap();
    let spans: Vec<(u64, u64)> = snap.overlapping(0, u64::MAX).into_iter().map(|(p, _)| (p.start, p.end)).collect();

    let pts = [
        0u64,
        0x10_0000,
        0x10_04ff,
        0x10_0500,
        0x10_0600,
        0x14_04ff,
        0x14_0500,
        0x16_04ff,
        0x16_0500,
        0x20_0000,
        0x2f_ffff,
        0x30_0000,
        0x30_1fff,
        0x30_2000,
    ];
    let lens = [0u64, 1, 2, 0x100, 0x2000, 0x4_0000, 0x20_0000, u64::MAX];
    for &s in &pts {
        for &l in &lens {
            let want = {
                let (cover, hit) = snap.cover(s, l);
                cover == Cover::Straddles && hit.is_some()
            };
            assert_eq!(straddles_any(&spans, s, l), want, "s={s:#x} l={l:#x}");
        }
    }
}
