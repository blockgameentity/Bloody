//! `spv_mix <file.spv>...`: words of a SPIR-V module by section (debug names, annotations, types and
//! constants, function bodies), to see what the byte size the `auto` inline cap compares really holds.
fn main() {
    for p in std::env::args().skip(1) {
        let b = std::fs::read(&p).expect("read");
        let w: Vec<u32> = b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let (mut debug, mut annot, mut global, mut body, mut total) = (0, 0, 0, 0, 0);
        let mut in_fn = false;
        let mut at = 5;
        while at < w.len() {
            let (n, op) = ((w[at] >> 16) as usize, w[at] & 0xffff);
            if n == 0 {
                break;
            }
            total += n;
            match op {
                54 => {
                    in_fn = true;
                    body += n;
                }
                56 => {
                    in_fn = false;
                    body += n;
                }
                _ if in_fn => body += n,
                2..=7 | 8 | 317 => debug += n,
                71..=74 | 332 | 333 => annot += n,
                _ => global += n,
            }
            at += n;
        }
        println!(
            "{p}: {} KiB | debug {:.0}% annot {:.0}% types+consts+vars {:.0}% bodies {:.0}%",
            total * 4 / 1024,
            debug as f64 / total as f64 * 100.0,
            annot as f64 / total as f64 * 100.0,
            global as f64 / total as f64 * 100.0,
            body as f64 / total as f64 * 100.0
        );
    }
}
