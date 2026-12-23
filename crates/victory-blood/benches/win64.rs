//! What a call from the title costs, in Rust and in Blood. The two take turns; the fastest of the
//! turns is what the call costs with the machine to itself.
use std::hint::black_box;
use std::time::Instant;
use victory_blood::win64::*;

const TURNS: usize = 300;
const CALLS: u32 = 20_000;

fn pair(name: &str, per: u32, mut rust: impl FnMut(), mut blood: impl FnMut()) {
    let mut best = [f64::MAX; 2];
    for turn in 0..TURNS {
        for side in [turn % 2, 1 - turn % 2] {
            let start = Instant::now();
            for _ in 0..CALLS / per {
                if side == 0 { rust() } else { blood() }
            }
            best[side] = best[side].min(start.elapsed().as_nanos() as f64 / f64::from(CALLS / per * per));
        }
    }
    println!("{name:<44} rust {:6.2} ns   blood {:6.2} ns", best[0], best[1]);
}

unsafe extern "win64" fn visit(context: u64, index: u32, half: f64) -> u64 {
    context ^ u64::from(index) ^ half.to_bits()
}

fn main() {
    type Add = unsafe extern "win64" fn(u64, u64) -> u64;
    type Uuid = unsafe extern "win64" fn(*const u8, *mut Guid) -> i32;
    type Each = unsafe extern "win64" fn(Visit, u64, u32) -> u64;
    // SAFETY (all): live strings and GUIDs, a visitor that takes any context.
    let add = |f: Add| move || _ = black_box(unsafe { black_box(f)(black_box(3), black_box(4)) });
    pair("an empty call (add two numbers)", 1, add(rust::add), add(victory_blood64_add));
    let text = c"01234567-89ab-cdef-0123-456789ABCDEF";
    let uuid = |f: Uuid| {
        move || {
            let mut g = Guid::default();
            _ = black_box(unsafe { black_box(f)(black_box(text.as_ptr().cast()), &mut g) });
            black_box(g);
        }
    };
    pair("UuidFromStringA", 1, uuid(rust::UuidFromStringA), uuid(victory_blood64_UuidFromStringA));
    let each = |f: Each| move || _ = black_box(unsafe { black_box(f)(black_box(visit), 1, 1000) });
    pair("one call back into the title", 1000, each(rust::each), each(victory_blood64_each));
}
