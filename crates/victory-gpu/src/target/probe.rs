//! `VICTORY_TEXTURE_DUMP`: a texture's memory written out while a run goes
//! (split out of `target.rs` for the line cap).

use std::path::Path;
use std::time::Duration;

use crate::object::This;
use crate::resource::pin::Pin;

/// How long the dump thread sleeps between two files.
const EVERY: Duration = Duration::from_secs(3);

/// `VICTORY_TEXTURE_DUMP=<resource hex>:<dir>`: once that texture is bound,
/// writes its mip 0 memory to `<dir>/<n>.bin` every 3 s until the title
/// releases it (a probe).
pub(crate) fn probe_dump(resource: usize) {
    let Ok(spec) = std::env::var("VICTORY_TEXTURE_DUMP") else {
        return;
    };
    dump(resource, &spec);
}

/// `resource` is whole during this call (its binder reads it too).
fn dump(resource: usize, spec: &str) {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    static STARTED: AtomicBool = AtomicBool::new(false);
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
    // The thread outlives this call, and may outlive the title's last reference.
    let Some(pin) = Pin::named(resource as This) else {
        return;
    };
    let dir = dir.to_owned();
    let prefix = if ramp { format!("{resource:x}-") } else { String::new() };
    std::thread::spawn(move || {
        let _ = std::fs::create_dir_all(&dir);
        for n in 0.. {
            if !write_once(&pin, Path::new(&format!("{dir}/{prefix}{n:04}.bin"))) {
                return;
            }
            std::thread::sleep(EVERY);
        }
    });
}

/// Writes mip 0 of the pinned texture to `path`. `false`: the title released it, or it has no image to size it by.
fn write_once(pin: &Pin, path: &Path) -> bool {
    if pin.released() {
        return false;
    }
    let Some((ptr, desc)) = pin.texture_memory() else {
        return false;
    };
    let Ok(image) = desc.vulkan_image() else {
        return false;
    };
    let Some(needed) = victory_vulkan::upload::byte_size_3d(image.format, image.width, image.height, image.depth) else {
        return false;
    };
    // Copied through the kernel: memory the title mapped itself can go away under the read, pin or not.
    let mut bytes = vec![0u8; needed as usize];
    let at = ptr as u64;
    if crate::host_os::read_own_memory(at, &mut bytes) || crate::resource::read_mirror(at, &mut bytes) {
        let _ = std::fs::write(path, bytes);
    }
    true
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::object::slot;
    use crate::resource::pin::test_freed;
    use crate::resource::{test_buffer, test_texture_2d};

    fn release(this: This) -> u32 {
        slot::<extern "win64" fn(This) -> u32>(this, 0x10)(this)
    }

    /// Waits for `done`; the dump thread needs up to [`EVERY`] to notice a release.
    fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
        let until = Instant::now() + EVERY * 10;
        while !done() {
            assert!(Instant::now() < until, "{what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn a_dumped_texture_is_not_freed_under_the_thread_and_is_once_it_ended() {
        let _serial = crate::test_serial::lock();
        let dir = std::env::temp_dir().join(format!("victory-texture-dump-{}", std::process::id()));
        // 2x2 R32G32B32A32_FLOAT, a "ramp".
        let tex = test_texture_2d(2, 2, 2);
        let key = tex as usize;
        let freed = test_freed(key);
        dump(key, &format!("ramp:{}", dir.display()));
        let first = dir.join(format!("{key:x}-0000.bin"));
        wait_for("no file", || std::fs::metadata(&first).is_ok_and(|m| m.len() == 64));

        assert_eq!(release(tex), 0);
        assert_eq!(test_freed(key), freed, "freed while the dump thread still names it");
        // The thread sees the release, ends, and a later release frees what it held.
        wait_for("never freed", || {
            release(test_buffer(0x100));
            test_freed(key) > freed
        });
        let _ = std::fs::remove_dir_all(&dir);
    }
}
