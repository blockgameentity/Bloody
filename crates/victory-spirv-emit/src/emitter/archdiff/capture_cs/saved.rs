//! Compare two saved modules with captured dispatch inputs. As in capture_cs,
//! texture reads use ARCHDIFF_TEXEL. Compare every buffer and image write.
use super::*;

#[test]
#[ignore = "requires a frame, a compute hash and two SPIR-V files"]
fn saved_dispatch_matches() {
    let (Ok(path), Ok(hash), Some(a), Some(b)) = (
        std::env::var("ARCHDIFF_CAPTURE"),
        std::env::var("ARCHDIFF_HASH"),
        std::env::var_os("ARCHDIFF_SPV_A"),
        std::env::var_os("ARCHDIFF_SPV_B"),
    ) else {
        panic!("set ARCHDIFF_CAPTURE, ARCHDIFF_HASH, ARCHDIFF_SPV_A and ARCHDIFF_SPV_B")
    };
    let mut open = Opened::open(File::open(path).unwrap()).unwrap();
    let (si, jobs, _) = plan(
        &mut open,
        &hash,
        &hash,
        env("ARCHDIFF_DISPATCH", 0) as usize,
    );
    let job = &jobs[0];
    let mut ranges: Vec<_> = open
        .meta
        .memory
        .iter()
        .filter_map(|m| Some((m.device_address?, m.len, memory_section(m.base))))
        .collect();
    ranges.sort();
    let mut cap = Captured::new(open, ranges, job.block.clone());
    cap.at_submission(si);
    cap.block[62] = 0x7000_0000;
    cap.install_real(0x7000_0000);
    let counts = match job.groups {
        Groups::Direct(g) => g,
        Groups::Indirect(Some(addr)) => [0, 4, 8].map(|i| cap.load(addr + i, 4) as u32),
        Groups::Indirect(None) => panic!("missing indirect argument buffer"),
    };
    assert_eq!(cap.misses, 0, "missing dispatch inputs");
    let total = counts.into_iter().try_fold(1u32, u32::checked_mul).unwrap();
    let samples = total.min(env("ARCHDIFF_GROUPS", 3));
    assert!(samples > 0, "empty dispatch {counts:?}");
    let local = local_size(&job.module);
    let host = host_wave();
    let mut rec = Recording {
        cap,
        trace_left: 0,
        recent: Default::default(),
        miss_said: Default::default(),
        kept: Default::default(),
        kept_wins: vec![],
        skewed: 0,
        written: HashMap::new(),
        stores: vec![],
        images: Some(vec![]),
    };
    let mut reference = vec![];
    for (side, file) in [a, b].into_iter().enumerate() {
        let module = std::fs::read(file).unwrap();
        assert_eq!(local_size(&module), local);
        rec.written.clear();
        let prepared = crate::emitter::sim::prep::prepare(&module, &mut rec);
        assert_eq!(rec.cap.misses, 0, "missing module inputs");
        for k in 0..samples {
            let n = (u64::from(k) * u64::from(total - 1) / u64::from((samples - 1).max(1))) as u32;
            let g = [
                n % counts[0],
                n / counts[0] % counts[1],
                n / counts[0] / counts[1],
            ];
            let invs: Vec<_> = (0..local.iter().product())
                .map(|i| group::builtins(i, local, g, host))
                .collect();
            rec.written.clear();
            let misses = rec.cap.misses;
            let result = group::run_prepared(
                &prepared,
                &invs,
                host,
                super::super::wg_ab::sched_unit(host as usize),
                &mut rec,
            );
            let writes = (
                std::mem::take(&mut rec.stores),
                std::mem::take(rec.images.as_mut().unwrap()),
            );
            println!(
                "side {side} group {g:?} of {counts:?}: {} stores, {} images, {} misses, max steps {:?}",
                writes.0.len(),
                writes.1.len(),
                rec.cap.misses - misses,
                result.steps.iter().max()
            );
            assert_eq!(rec.cap.misses, misses, "incomplete capture for {g:?}");
            if side == 0 {
                reference.push(writes);
            } else {
                assert!(
                    reference[k as usize] == writes,
                    "different writes for {g:?}"
                );
            }
        }
    }
    assert!(
        reference
            .iter()
            .any(|(s, i)| !s.is_empty() || !i.is_empty()),
        "no output exercised"
    );
}
