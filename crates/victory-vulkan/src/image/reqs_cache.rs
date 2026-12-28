//! Memory requirements of an image create info, asked of the driver once per shape.
//!
//! `vkGetDeviceImageMemoryRequirements` (maintenance4) is a driver call per image, and a title
//! that streams textures makes ~60k images out of a few thousand distinct shapes (w103 plain:
//! `layout_cache.miss` 3.8k against 58.8k images; `image_create` mean 327 us against a p50 of
//! 22 us, `vkCreateImage` itself 82 us of it). The answer depends only on the create info, so it
//! is remembered by the fields that build it. `VICTORY_IMAGE_REQS_CACHE=0` asks every time (old).
//! Counters: `dur.image_reqs_query.*` (the calls that were made), `dur.image_reqs_hit.n`.

use std::collections::HashMap;
use std::sync::OnceLock;

use ash::vk;
use parking_lot::RwLock;

use super::Description;

/// Entries kept before the table starts over (a few thousand shapes exist in a load).
const MOST: usize = 16_384;

/// The fields that make up the create info the requirements are asked for.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) struct Key {
    device: u64,
    image_type: i32,
    format: i32,
    extent: [u32; 3],
    mips: u32,
    layers: u32,
    usage: u32,
    block_view: bool,
    mutable_format: bool,
    /// Queue families the image is shared between (`1` = exclusive).
    families: u8,
    /// Whether a `VkImageFormatListCreateInfo` is chained.
    format_list: bool,
}

/// Requirements and whether the driver requires or merely prefers a dedicated allocation.
#[derive(Clone, Copy, Debug)]
pub(super) struct Reqs {
    pub requirements: vk::MemoryRequirements,
    pub requires_dedicated: bool,
    pub prefers_dedicated: bool,
}

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_IMAGE_REQS_CACHE").map_or(true, |v| v != "0"))
}

pub(super) fn key(device: u64, d: &Description, families: usize, format_list: bool) -> Key {
    Key {
        device,
        image_type: d.image_type.as_raw(),
        format: d.format.as_raw(),
        extent: [d.width, d.height, d.depth],
        mips: d.mips,
        layers: d.layers,
        usage: d.usage.as_raw(),
        block_view: d.block_view_compatible,
        mutable_format: d.mutable_format,
        families: families.min(255) as u8,
        format_list,
    }
}

static TABLE: RwLock<Option<HashMap<Key, Reqs>>> = RwLock::new(None);

/// The remembered answer for `key`, or `query()` (which is then remembered).
pub(super) fn get_or_query(key: Key, query: impl FnOnce() -> Reqs) -> Reqs {
    if !enabled() {
        return query();
    }
    if let Some(hit) = TABLE.read().as_ref().and_then(|t| t.get(&key)) {
        HIT.add(0);
        return *hit;
    }
    let reqs = {
        let _t = QUERY.time();
        query()
    };
    let mut table = TABLE.write();
    let table = table.get_or_insert_with(HashMap::new);
    if table.len() >= MOST {
        table.clear();
    }
    table.insert(key, reqs);
    reqs
}

static QUERY: crate::waitstat::Stat = crate::waitstat::Stat::dur_named("image_reqs_query");
static HIT: crate::waitstat::Stat = crate::waitstat::Stat::dur_named("image_reqs_hit");

#[cfg(test)]
mod tests {
    use super::*;

    fn description() -> Description {
        Description {
            image_type: vk::ImageType::TYPE_2D,
            format: vk::Format::BC7_UNORM_BLOCK,
            width: 512,
            height: 512,
            depth: 1,
            mips: 10,
            layers: 1,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            prefers_dedicated: false,
            block_view_compatible: true,
            mutable_format: false,
        }
    }

    fn reqs(size: u64) -> Reqs {
        Reqs {
            requirements: vk::MemoryRequirements { size, alignment: 4096, memory_type_bits: 1 },
            requires_dedicated: false,
            prefers_dedicated: false,
        }
    }

    #[test]
    fn a_shape_is_asked_once_and_every_field_of_the_create_info_is_in_the_key() {
        let d = description();
        let base = key(7, &d, 1, true);
        let mut asked = 0;
        for _ in 0..3 {
            let got = get_or_query(base, || { asked += 1; reqs(42) });
            assert_eq!(got.requirements.size, 42);
        }
        assert_eq!(asked, 1, "the driver is asked once per shape");

        let other = |mut m: Description| { m.width = 1024; key(7, &m, 1, true) };
        let mut variants = vec![
            other(d),
            key(8, &d, 1, true),
            key(7, &d, 2, true),
            key(7, &d, 1, false),
        ];
        let mut f = d; f.format = vk::Format::BC1_RGBA_UNORM_BLOCK; variants.push(key(7, &f, 1, true));
        let mut m = d; m.mips = 11; variants.push(key(7, &m, 1, true));
        let mut l = d; l.layers = 2; variants.push(key(7, &l, 1, true));
        let mut u = d; u.usage |= vk::ImageUsageFlags::STORAGE; variants.push(key(7, &u, 1, true));
        let mut b = d; b.block_view_compatible = false; variants.push(key(7, &b, 1, true));
        let mut mu = d; mu.mutable_format = true; variants.push(key(7, &mu, 1, true));
        let mut t = d; t.image_type = vk::ImageType::TYPE_3D; variants.push(key(7, &t, 1, true));
        for v in variants {
            assert_ne!(v, base, "{v:?} must not share the base answer");
        }
        // A dedicated-allocation preference changes nothing the driver is asked.
        let mut p = d; p.prefers_dedicated = true;
        assert_eq!(key(7, &p, 1, true), base);
    }
}
