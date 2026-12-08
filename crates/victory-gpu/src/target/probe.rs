//! `VICTORY_TEXTURE_DUMP`: a texture's memory written out while a run goes
//! (split out of `target.rs` for the line cap).

use crate::object::This;

/// `VICTORY_TEXTURE_DUMP=<resource hex>:<dir>`: once that texture is bound,
/// writes its mip 0 memory to `<dir>/<n>.bin` every 3 s (a probe).
pub(crate) fn probe_dump(resource: usize) {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    static STARTED: AtomicBool = AtomicBool::new(false);
    let Ok(spec) = std::env::var("VICTORY_TEXTURE_DUMP") else {
        return;
    };
    let Some((which, dir)) = spec.split_once(':') else {
        return;
    };
    let a8 = crate::resource::texture_memory(resource as This)
        .and_then(|(_, d)| d.vulkan_image().ok())
        .is_some_and(|i| format!("{:?}", i.format) == "A8_UNORM");
    // "ramp": every 256x1 and 2x2 float texture, each in its own file (`<dir>/<resource>-<n>.bin`).
    let ramp = which == "ramp"
        && crate::resource::texture_memory(resource as This)
            .and_then(|(_, d)| d.vulkan_image().ok())
            .is_some_and(|i| {
                (i.width == 256 && i.height == 1 || i.width == 2 && i.height == 2)
                    && format!("{:?}", i.format) == "R32G32B32A32_SFLOAT"
            });
    let named = usize::from_str_radix(which.trim_start_matches("0x"), 16).ok() == Some(resource);
    if !(named || ramp || (which == "a8" && a8)) || (!ramp && STARTED.swap(true, Relaxed)) {
        return;
    }
    let dir = dir.to_owned();
    std::thread::spawn(move || {
        for n in 0.. {
            let Some((ptr, desc)) = crate::resource::texture_memory(resource as This) else {
                return;
            };
            let Ok(image) = desc.vulkan_image() else {
                return;
            };
            let Some(needed) = victory_vulkan::upload::byte_size_3d(
                image.format,
                image.width,
                image.height,
                image.depth,
            ) else {
                return;
            };
            // SAFETY: a probe on a texture this backend already uploaded whole.
            let bytes = unsafe { std::slice::from_raw_parts(ptr, needed as usize) };
            let _ = std::fs::create_dir_all(&dir);
            let _ = std::fs::write(
                format!(
                    "{dir}/{}{n:04}.bin",
                    if ramp {
                        format!("{resource:x}-")
                    } else {
                        String::new()
                    }
                ),
                bytes,
            );
            std::thread::sleep(std::time::Duration::from_secs(3));
        }
    });
}
