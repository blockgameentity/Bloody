use super::*;

/// What a full stamp found, gathered as it goes, kept by [`Fill::keep`].
pub(in crate::list) struct Fill {
    on: bool,
    words: [u32; 3],
    keys_gen: u64,
    gens: u64,
    target: u64,
    has_target: bool,
    size: u32,
    full: u32,
    dev: u64,
    keys: [usize; 2],
    volatile: bool,
    /// A kind-0 record: its entry's free count, read before the view was looked up.
    frees: u32,
    refused: bool,
    storage: bool,
    /// The caller knows the answer to the `fixed` question (`stamp_cbv`: a run holds the view).
    fixed_hint: Option<bool>,
}

impl Fill {
    /// Before the stamp resolves anything: the generations its answers will be checked against.
    #[inline]
    pub(in crate::list) fn begin(words: [u32; 3]) -> Fill {
        let kind = words[2] >> 30;
        let on = enabled() && match kind {
            1 | 2 => true,
            0 => kind0_enabled(),
            _ => false,
        };
        count([C::WholeEntry, C::WholeConstant, C::WholePlaced, C::WholeOther][kind as usize]);
        Fill {
            on,
            words,
            keys_gen: if on { crate::list::table_shared::keys_generation() } else { 0 },
            gens: if on { gens_now() } else { u64::MAX },
            target: 0,
            has_target: false,
            size: 0,
            full: 0,
            dev: 0,
            keys: [0; 2],
            volatile: false,
            frees: if on && kind == 0 { crate::descriptor::entry_frees(words[1]) } else { 0 },
            refused: false,
            storage: false,
            fixed_hint: None,
        }
    }

    /// The buffer the stamp names (`None`: no address) and the device address it resolved.
    pub(in crate::list) fn buffer(&mut self, target: Option<u64>, size: u32, dev: u64) {
        self.has_target = target.is_some();
        self.target = target.unwrap_or(0);
        self.size = size;
        self.dev = dev;
    }

    /// The covered address is the stamped one (a run of `stamp_cbv` holds the view): `keep` need not ask.
    pub(in crate::list) fn fixed(&mut self, yes: bool) {
        self.fixed_hint = Some(yes);
    }

    /// `stamp_room` cut the descriptor's `full` length to the stamped one: a hit that resolves the
    /// address again cuts `full` again, against the tables of then.
    pub(in crate::list) fn unclamped(&mut self, full: u32) {
        self.full = full;
    }

    /// A placed texture's slot: kept with its keys (address and image owner).
    pub(in crate::list) fn texture(&mut self, addr: u64, desc: &crate::resource::ResourceDesc) {
        if !self.on {
            return;
        }
        // One the CPU may rewrite is checked once a frame by the full stamp, which the frame
        // rule below keeps (`placed_volatile::status` answers once a frame anyway).
        self.volatile = crate::pipeline::placed_volatile::checked(addr, desc);
        self.keys = [addr as usize, crate::hazard::placed_owner(addr, desc)];
    }

    /// The sampled texture of a resource object (kind 0) and the slot it was bound in: kept with
    /// the resource as its key, under the frame rule (once a frame the whole stamp touches it,
    /// takes a stale mark and refreshes a mapped glyph cache). Refused for no slot (the bind may
    /// succeed at the next stamp) and for a texture the title `Map`s (the CPU writes it any time;
    /// the whole stamp compares it every 4 ms).
    pub(in crate::list) fn resource_texture(&mut self, res: usize, slot: u32) {
        if !self.on {
            return;
        }
        if slot == 0 || crate::target::is_mapped(res) {
            self.refuse();
            return;
        }
        self.volatile = true;
        self.keys = [res, 0];
    }

    /// A storage texture's slot (a resource object's or a placed one's): `key` is its image. Its bind asks what a sampled
    /// one's does (the stale mark, the description, the residency touch), so it is held to the same rules, and always to
    /// the frame rule of a volatile one: the whole stamp of each frame tells the tile map again that the range is written.
    pub(in crate::list) fn storage_texture(&mut self, key: usize, slot: u32) {
        if storage::enabled() {
            self.storage = true;
            self.resource_texture(key, slot);
        } else {
            self.refuse();
        }
    }

    /// Something not a function of the words decided this stamp.
    pub(in crate::list) fn refuse(&mut self) {
        if self.on {
            self.refused = true;
        }
        self.on = false;
    }

    /// The stamp wrote `word6` (`tex`: its texture slot part) and noted `owner_note` in
    /// `heap_owners`: remembered for the next stamp of the same record on this thread.
    pub(in crate::list) fn keep(self, word6: u32, tex: u32, owner_note: Option<u64>) {
        let unaddressed = self.storage && self.has_target && self.dev == 0;
        if self.refused || unaddressed {
            count(C::Refused);
        }
        // A storage texture over memory with no device address may be tagged as a buffer-form view (`texbuf`): its word
        // is not a function of the record alone.
        if unaddressed {
            return;
        }
        if self.storage && self.on {
            count(C::Storage);
        }
        // The counts before the generation: a retire in between shows in the generation (`table_shared::bump_key`).
        let epochs = self.keys.map(|k| if k != 0 { crate::list::table_shared::key_epoch(k) } else { 0 });
        if !self.on || crate::list::table_shared::keys_generation() != self.keys_gen {
            return;
        }
        let fixed = self.fixed_hint.unwrap_or_else(|| {
            self.target >= 0x10000
                && self.dev != 0
                && self.dev != self.target
                // (A texture view's size is 0: its own address must be covered.)
                && crate::resource::covered_device_address(self.target, u64::from(self.size.max(1))) == Some(self.dev)
        });
        let memo = Memo {
            words: [self.words[1], self.words[2]],
            target: self.target,
            dev: self.dev,
            gens: if fixed { self.gens } else { u64::MAX },
            tile: None,
            size: self.size,
            full: self.full,
            word6,
            tex,
            has_target: self.has_target,
            keys: self.keys,
            volatile: self.volatile,
            epochs,
            frame: crate::frame::current(),
            owner_note: owner_note.unwrap_or(0),
            frees: self.frees,
        };
        l1_put(set(self.words), memo);
        if shared::enabled() {
            shared::put(&memo);
        }
        count(C::Fill);
    }
}
