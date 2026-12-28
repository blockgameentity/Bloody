//! P4 gate: what does NVIDIA charge BAR1 for an image: its memory object, or
//! the image?
//!
//! `PLAN.md` section 0 ("New, BAR1"): host-image-copy images ran BAR1 out at
//! ~26k textures and took the desktop with them. Suballocation (section 10)
//! only helps if the cost is per allocation rather than per byte. This gate
//! (1) allocates empty memory objects of several sizes in each device-local
//! type an image may use and reads BAR1 `Used` (`nvidia-smi -q -d MEMORY`),
//! (2) creates N images of a few shapes, with and without `HOST_TRANSFER`,
//! each in its own `vkAllocateMemory` and then all in 256 MiB blocks, host
//! copies mip 0 into the `HOST_TRANSFER` ones, and records BAR1 after every
//! stage.
//!
//! Opt-in (`VICTORY_GATES=P4`) and capped: a run aborts the moment BAR1 Used
//! rises more than [`CAP_MIB`] above its start (AGENTS.md allows 25% of the
//! total), and every mode frees what it made before the next. Run it through
//! `scripts/gpu`, with `--no-capture`. `VICTORY_P4_COUNTS=32,128` sets N.

use std::process::Command;
use std::time::{Duration, Instant};

use ash::vk;

use super::{Gate, say};
use crate::image::{Description, default_usage};

const CAP_MIB: u64 = 2048;
/// Images between two BAR1 readings.
const CHUNK: usize = 32;
const BLOCK: u64 = 256 << 20;

/// `(used, total)` MiB of BAR1 from the text of `nvidia-smi -q -d MEMORY`.
pub(crate) fn parse_bar1(text: &str) -> Option<(u64, u64)> {
    let mut inside = false;
    let (mut used, mut total) = (None, None);
    for line in text.lines().map(str::trim) {
        if line.starts_with("BAR1 Memory Usage") {
            inside = true;
        } else if let (true, Some((key, value))) = (inside, line.split_once(':')) {
            let mib = value
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok());
            match key.trim() {
                "Total" => total = mib,
                "Used" => used = mib,
                _ => {}
            }
            if used.is_some() && total.is_some() {
                break;
            }
        }
    }
    Some((used?, total?))
}

pub(super) fn bar1() -> Option<(u64, u64)> {
    let out = Command::new("nvidia-smi")
        .args(["-q", "-d", "MEMORY"])
        .output()
        .ok()?;
    parse_bar1(&String::from_utf8_lossy(&out.stdout))
}

#[derive(Clone, Copy)]
struct Profile {
    name: &'static str,
    format: vk::Format,
    width: u32,
    height: u32,
    mips: u32,
    /// Bytes of mip 0 the host copy writes.
    mip0_bytes: usize,
}

const RGBA8: vk::Format = vk::Format::R8G8B8A8_UNORM;
const PROFILES: [Profile; 4] = [
    Profile {
        name: "16x16 RGBA8",
        format: RGBA8,
        width: 16,
        height: 16,
        mips: 5,
        mip0_bytes: 16 * 16 * 4,
    },
    Profile {
        name: "64x64 RGBA8",
        format: RGBA8,
        width: 64,
        height: 64,
        mips: 7,
        mip0_bytes: 64 * 64 * 4,
    },
    Profile {
        name: "256x256 RGBA8",
        format: RGBA8,
        width: 256,
        height: 256,
        mips: 9,
        mip0_bytes: 256 * 256 * 4,
    },
    Profile {
        name: "1024x1024 BC7",
        format: vk::Format::BC7_UNORM_BLOCK,
        width: 1024,
        height: 1024,
        mips: 11,
        mip0_bytes: 1024 * 1024,
    },
];

/// What stopped a run early.
pub(super) struct Abort(pub(super) String);

impl From<vk::Result> for Abort {
    fn from(e: vk::Result) -> Abort {
        Abort(e.to_string())
    }
}

/// Reads BAR1 and refuses to go on past the cap.
pub(super) struct Guard {
    pub(super) start: u64,
    pub(super) total: u64,
}

impl Guard {
    pub(super) fn read(&self) -> Result<i64, Abort> {
        let Some((used, _)) = bar1() else {
            return Err(Abort("nvidia-smi gave no BAR1 line".into()));
        };
        let delta = used as i64 - self.start as i64;
        if delta > CAP_MIB as i64 || used > self.total / 4 {
            return Err(Abort(format!(
                "BAR1 used {used} MiB (+{delta}) passed the cap; stopped"
            )));
        }
        Ok(delta)
    }

    /// BAR1 growth after letting a free settle.
    pub(super) fn settled(&self) -> Result<i64, Abort> {
        std::thread::sleep(Duration::from_millis(300));
        self.read()
    }
}

fn info(p: &Profile, host: bool) -> vk::ImageCreateInfo<'static> {
    let mut usage = default_usage();
    if host {
        usage |= vk::ImageUsageFlags::HOST_TRANSFER;
    }
    Description {
        format: p.format,
        width: p.width,
        height: p.height,
        mips: p.mips,
        layers: 1,
        usage,
        ..Description::sampled_2d(p.format, p.width, p.height)
    }
    .create_info()
}

/// What `Image::new` picks today: the first device-local type the image allows
/// (not `Gate::memory_type`'s largest-heap choice).
fn production_type(g: &Gate, bits: u32) -> Option<u32> {
    (0..g.mem.memory_type_count).find(|i| {
        bits & (1 << i) != 0
            && g.mem.memory_types[*i as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
    })
}

fn bits_of(g: &Gate, info: &vk::ImageCreateInfo<'static>) -> Result<u32, Abort> {
    // SAFETY: a valid create info; the image is destroyed straight away.
    unsafe {
        let image = g.device.create_image(info, None)?;
        let bits = g
            .device
            .get_image_memory_requirements(image)
            .memory_type_bits;
        g.device.destroy_image(image, None);
        Ok(bits)
    }
}

/// Everything a run made, destroyed on drop (images before their memory).
struct Made<'a> {
    g: &'a Gate,
    images: Vec<vk::Image>,
    memories: Vec<vk::DeviceMemory>,
}

impl Drop for Made<'_> {
    fn drop(&mut self) {
        // SAFETY: made by this run on this device; host copies are synchronous.
        unsafe {
            for image in &self.images {
                self.g.device.destroy_image(*image, None);
            }
            for memory in &self.memories {
                self.g.device.free_memory(*memory, None);
            }
        }
    }
}

fn allocate(g: &Gate, size: u64, ty: u32) -> Result<vk::DeviceMemory, Abort> {
    let a = vk::MemoryAllocateInfo::default()
        .allocation_size(size)
        .memory_type_index(ty);
    // SAFETY: a plain allocation.
    unsafe { g.device.allocate_memory(&a, None) }
        .map_err(|e| Abort(format!("vkAllocateMemory {size}: {e}")))
}

/// The host layout transition and the mip 0 copy of one `HOST_TRANSFER` image.
fn host_fill(g: &Gate, image: vk::Image, p: &Profile, bytes: &[u8]) -> Result<(), Abort> {
    let color = vk::ImageAspectFlags::COLOR;
    let t = [vk::HostImageLayoutTransitionInfo::default()
        .image(image)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(color)
                .level_count(p.mips)
                .layer_count(1),
        )];
    // SAFETY: hostImageCopy is enabled and the image has HOST_TRANSFER.
    unsafe { g.device.transition_image_layout(&t) }?;
    let region = [vk::MemoryToImageCopy::default()
        .host_pointer(bytes.as_ptr().cast())
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(color)
                .layer_count(1),
        )
        .image_extent(vk::Extent3D {
            width: p.width,
            height: p.height,
            depth: 1,
        })];
    let copy = vk::CopyMemoryToImageInfo::default()
        .dst_image(image)
        .dst_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .regions(&region);
    // SAFETY: `bytes` covers mip 0 and outlives the synchronous copy.
    unsafe { g.device.copy_memory_to_image(&copy) }?;
    Ok(())
}

/// E1/E2: BAR1 cost of an empty memory object per type an image may use, at
/// 1/8/64/256 MiB, then of binding one image (and host-copying into it).
fn probe_objects(g: &Gate, guard: &Guard) -> Result<(), Abort> {
    for i in 0..g.mem.memory_type_count {
        let t = g.mem.memory_types[i as usize];
        say(
            "P4",
            "TYPE",
            &format!("{i}: {:?} heap {}", t.property_flags, t.heap_index),
        );
    }
    let p = PROFILES[3];
    for host in [true, false] {
        let info = info(&p, host);
        let bits = bits_of(g, &info)?;
        let types: Vec<u32> = (0..g.mem.memory_type_count)
            .filter(|i| {
                bits & (1 << i) != 0
                    && g.mem.memory_types[*i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .collect();
        for ty in types {
            let base = guard.read()?;
            let mut line = format!("host_transfer={host} image, type {ty}: empty object ->");
            for mib in [1u64, 8, 64, 256] {
                let m = allocate(g, mib << 20, ty)?;
                let delta = guard.read()? - base;
                // SAFETY: nothing is bound.
                unsafe { g.device.free_memory(m, None) };
                guard.settled()?;
                line.push_str(&format!(" {mib} MiB: +{delta} MiB;"));
            }
            // SAFETY: a valid create info; destroyed below (`Made`).
            let image = unsafe { g.device.create_image(&info, None) }?;
            let made = Made {
                g,
                images: vec![image],
                memories: vec![allocate(g, 8 << 20, ty)?],
            };
            let before = guard.read()?;
            // SAFETY: offset 0 of fresh memory, big enough.
            unsafe { g.device.bind_image_memory(image, made.memories[0], 0) }?;
            let bound = guard.read()? - before;
            line.push_str(&format!(
                " bind one image into an 8 MiB object: +{bound} MiB;"
            ));
            if host {
                host_fill(g, image, &p, &vec![1u8; p.mip0_bytes])?;
                line.push_str(&format!(
                    " host copy: +{} MiB;",
                    guard.read()? - before - bound
                ));
            }
            drop(made);
            guard.settled()?;
            say("P4", "PROBE", &line);
        }
    }
    Ok(())
}

struct Row {
    host: bool,
    blocked: bool,
    images: usize,
    allocations: usize,
    image_bytes: u64,
    /// BAR1 MiB over the start: after binding, after the host copy.
    bound: i64,
    copied: i64,
    freed: i64,
    us_per_image: f64,
}

/// Makes `n` images of `p`, each in its own memory object or all in 256 MiB
/// blocks, host copies into them when `host`, and reads BAR1 after each stage.
fn run(
    g: &Gate,
    p: &Profile,
    n: usize,
    host: bool,
    blocked: bool,
    guard: &Guard,
) -> Result<Row, Abort> {
    let info = info(p, host);
    let base = guard.read()?;
    let mut made = Made {
        g,
        images: Vec::new(),
        memories: Vec::new(),
    };
    let started = Instant::now();
    for _ in 0..n {
        // SAFETY: a valid create info on a live device.
        made.images
            .push(unsafe { g.device.create_image(&info, None) }?);
    }
    // SAFETY: images made above.
    let reqs: Vec<vk::MemoryRequirements> = made
        .images
        .iter()
        .map(|i| unsafe { g.device.get_image_memory_requirements(*i) })
        .collect();
    let image_bytes = reqs.iter().map(|r| r.size).sum();
    let ty = production_type(g, reqs[0].memory_type_bits)
        .ok_or_else(|| Abort("no device-local type".into()))?;
    let mut block: Option<(vk::DeviceMemory, u64)> = None;
    for (i, r) in reqs.iter().enumerate() {
        let (memory, offset) = if blocked {
            let fits =
                block.is_some_and(|(_, at)| at.next_multiple_of(r.alignment) + r.size <= BLOCK);
            if !fits {
                let m = allocate(g, BLOCK, ty)?;
                made.memories.push(m);
                block = Some((m, 0));
            }
            let (m, at) = block.expect("a block");
            let offset = at.next_multiple_of(r.alignment);
            block = Some((m, offset + r.size));
            (m, offset)
        } else {
            let m = allocate(g, r.size, ty)?;
            made.memories.push(m);
            (m, 0)
        };
        // SAFETY: the offset is aligned and the range is inside the memory.
        unsafe { g.device.bind_image_memory(made.images[i], memory, offset) }?;
        if (i + 1) % CHUNK == 0 {
            guard.read()?;
        }
    }
    let bound = guard.read()? - base;
    let mut copied = bound;
    if host {
        let bytes = vec![0x5au8; p.mip0_bytes];
        for (i, image) in made.images.iter().enumerate() {
            host_fill(g, *image, p, &bytes)?;
            if (i + 1) % CHUNK == 0 {
                guard.read()?;
            }
        }
        copied = guard.read()? - base;
    }
    let elapsed = started.elapsed();
    let allocations = made.memories.len();
    drop(made);
    let freed = guard.settled()? - base;
    Ok(Row {
        host,
        blocked,
        images: n,
        allocations,
        image_bytes,
        bound,
        copied,
        freed,
        us_per_image: elapsed.as_secs_f64() * 1e6 / n as f64,
    })
}

fn report(p: &Profile, row: &Row) {
    let kib = |v: i64| v as f64 * 1024.0 / row.images as f64;
    say(
        "P4",
        "ROW",
        &format!(
            "{:<14} host_transfer={:<5} {:<9} n={} objects={} image_bytes={:.1}MiB BAR1 +MiB bound/copied = {}/{} \
             = {:.0}/{:.0} KiB per image ({:.2}x the bytes); after free {} MiB; {:.0} us per image wall",
            p.name,
            row.host,
            if row.blocked { "blocks" } else { "dedicated" },
            row.images,
            row.allocations,
            row.image_bytes as f64 / 1048576.0,
            row.bound,
            row.copied,
            kib(row.bound),
            kib(row.copied),
            row.copied as f64 * 1048576.0 / row.image_bytes as f64,
            row.freed,
            row.us_per_image
        ),
    );
}

#[test]
fn parses_the_bar1_block_of_nvidia_smi() {
    let text = "    FB Memory Usage\n        Total : 24564 MiB\n        Used  : 1468 MiB\n    BAR1 Memory Usage\n        Total : 32768 MiB\n        Used  : 1502 MiB\n        Free  : 31266 MiB\n    Conf Compute Protected Memory Usage\n        Total : 0 MiB\n        Used  : 0 MiB\n";
    assert_eq!(parse_bar1(text), Some((1502, 32768)));
    assert_eq!(parse_bar1("nothing here"), None);
}

#[test]
fn p4_bar1_per_image_or_per_block() {
    let Some(g) = Gate::open("P4", &[]) else {
        return;
    };
    let mut v14 = vk::PhysicalDeviceVulkan14Features::default();
    let mut query = vk::PhysicalDeviceFeatures2 {
        p_next: std::ptr::from_mut(&mut v14).cast(),
        ..Default::default()
    };
    // SAFETY: locals outlive the call.
    unsafe {
        g.instance
            .get_physical_device_features2(g.physical, &mut query)
    };
    if v14.host_image_copy != vk::TRUE {
        say("P4", "SKIP", "hostImageCopy is not offered");
        return;
    }
    let Some((start, total)) = bar1().filter(|(_, total)| *total > 0) else {
        say("P4", "SKIP", "no BAR1 reading from nvidia-smi");
        return;
    };
    if start + 1024 + CAP_MIB / 2 > total / 4 {
        say(
            "P4",
            "SKIP",
            &format!("BAR1 already at {start} of {total} MiB: no room for the probe under 25%"),
        );
        return;
    }
    say(
        "P4",
        "INFO",
        &format!("BAR1 start {start} MiB of {total} MiB; cap +{CAP_MIB} MiB and 25%"),
    );
    let guard = Guard { start, total };
    if let Err(Abort(why)) = probe_objects(&g, &guard) {
        say("P4", "ABORT", &format!("probe: {why}"));
        return;
    }
    let counts: Vec<usize> = std::env::var("VICTORY_P4_COUNTS")
        .ok()
        .map(|v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![128]);
    for p in PROFILES {
        for &n in &counts {
            for host in [true, false] {
                for blocked in [false, true] {
                    match run(&g, &p, n, host, blocked, &guard) {
                        Ok(row) => report(&p, &row),
                        Err(Abort(why)) => {
                            say(
                                "P4",
                                "ABORT",
                                &format!("{} n={n} host={host} blocked={blocked}: {why}", p.name),
                            );
                            return;
                        }
                    }
                }
            }
        }
    }
    say("P4", "DONE", "see the ROW lines");
}
