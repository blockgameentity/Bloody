//! P4 end to end: `Image::new` with and without image blocks, on the
//! backend's own `Device`, with the BAR1 guard of `p4_bar1`.
//!
//! Opt-in (`VICTORY_GATES=P4B`), one process per mode:
//!
//! ```text
//! scripts/gpu env VICTORY_GATES=P4B VICTORY_IMAGE_BLOCKS=0 VICTORY_P4_COUNTS=256 cargo nextest run -p victory-vulkan p4_image_blocks --no-capture
//! scripts/gpu env VICTORY_GATES=P4B                        VICTORY_P4_COUNTS=256 cargo nextest run -p victory-vulkan p4_image_blocks --no-capture
//! ```
//!
//! For each of four texture shapes it makes N images (`Image::new` plus the
//! mip 0 `upload`, host copy where the device has it), reading BAR1 every 32
//! images (abort past the cap), then prints microseconds per image, BAR1 per
//! image and the block counters, drops the images, and checks BAR1 returns.
//! It never creates more than N images per shape (default 256).

use std::time::Instant;

use ash::vk;

use super::p4_bar1::{Abort, Guard, bar1};
use super::say;
use crate::image::{Description, Image};

const SHAPES: [(&str, vk::Format, u32, u32, u32); 4] = [
    ("16x16 RGBA8", vk::Format::R8G8B8A8_UNORM, 16, 16, 5),
    ("64x64 RGBA8", vk::Format::R8G8B8A8_UNORM, 64, 64, 7),
    ("256x256 RGBA8", vk::Format::R8G8B8A8_UNORM, 256, 256, 9),
    ("1024x1024 BC7", vk::Format::BC7_UNORM_BLOCK, 1024, 1024, 11),
];

fn shape(
    device: &crate::device::Device,
    guard: &Guard,
    (name, format, w, h, mips): (&str, vk::Format, u32, u32, u32),
    n: usize,
) -> Result<(), Abort> {
    let base = guard.read()?;
    let description = Description {
        mips,
        ..Description::sampled_2d(format, w, h)
    };
    let bytes = crate::upload::byte_size(format, w, h)
        .ok_or_else(|| Abort(format!("{format:?}: no byte size")))?;
    let texels = vec![0x5au8; bytes as usize];
    let mut images = Vec::with_capacity(n);
    let started = Instant::now();
    for i in 0..n {
        let image = Image::new(device, description).map_err(Abort)?;
        crate::upload::upload(device, &image, &texels).map_err(Abort)?;
        images.push(image);
        if (i + 1) % 32 == 0 {
            guard.read()?;
        }
    }
    let per_image_us = started.elapsed().as_secs_f64() * 1e6 / n as f64;
    let held = guard.read()? - base;
    let s = crate::blocks::stats();
    drop(images);
    let freed = guard.settled()? - base;
    say(
        "P4B",
        "ROW",
        &format!(
            "{name:<14} blocks={} n={n}: {per_image_us:.0} us per image (create+upload), BAR1 +{held} MiB held \
             ({:.0} KiB per image), {freed} MiB after drop; {}",
            crate::image_blocks() == crate::MemoryMode::Blocks,
            held as f64 * 1024.0 / n as f64,
            format_args!("blocks={} bytes={} used={}", s.blocks, s.bytes, s.used)
        ),
    );
    Ok(())
}

#[test]
fn p4_image_blocks_end_to_end() {
    if !super::opted_in("P4B") {
        say(
            "P4B",
            "SKIP",
            "opt-in: VICTORY_GATES=P4B (check `victory-soak gpu-check` first)",
        );
        return;
    }
    let Some((start, total)) = bar1().filter(|(_, total)| *total > 0) else {
        say("P4B", "SKIP", "no BAR1 reading from nvidia-smi");
        return;
    };
    let n = std::env::var("VICTORY_P4_COUNTS")
        .ok()
        .and_then(|v| v.split(',').next().and_then(|s| s.trim().parse().ok()))
        .unwrap_or(256usize);
    if start + 2048 > total / 4 {
        say(
            "P4B",
            "SKIP",
            &format!("BAR1 already at {start} of {total} MiB: no room under 25%"),
        );
        return;
    }
    let device = match crate::device::create(c"victory-p4b", &[]) {
        Ok(Some(device)) => device,
        other => {
            say("P4B", "SKIP", &format!("no device: {:?}", other.err()));
            return;
        }
    };
    say(
        "P4B",
        "INFO",
        &format!(
            "BAR1 {start}/{total} MiB; blocks={} maintenance4={} host_image_copy={}",
            crate::image_blocks() == crate::MemoryMode::Blocks,
            device.extensions.maintenance4,
            device.extensions.host_image_copy
        ),
    );
    let guard = Guard { start, total };
    for s in SHAPES {
        if let Err(Abort(why)) = shape(&device, &guard, s, n) {
            say("P4B", "ABORT", &format!("{}: {why}", s.0));
            return;
        }
    }
    say("P4B", "DONE", "see the ROW lines");
}
