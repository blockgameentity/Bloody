//! The image layouts of a run of streams.

use super::*;

impl Stream {
    /// Computes each stream's initial `target_layout` snapshot in submission
    /// order so multiple streams can call [`Self::record_with`] in parallel
    /// without racing on global target layout state.
    pub fn plan_layouts(streams: &[Stream]) -> Vec<crate::target_layout::LayoutMap> {
        crate::target_layout::plan_with(|snapshot| Self::plan_layouts_in(streams, snapshot, true))
    }

    /// [`Self::plan_layouts`] on top of `snapshot`. `entry`: each list takes what the ones before it left
    /// ordered; without it the lists are recorded as the serial path records them.
    pub(crate) fn plan_layouts_in(
        streams: &[Stream],
        snapshot: &mut crate::target_layout::LayoutSnapshot<'_>,
        entry: bool,
    ) -> Vec<crate::target_layout::LayoutMap> {
        // `VICTORY_BARRIER_ENTRY`: what each list may take as ordered already goes along.
        let use_entry = entry
            && crate::title_barrier::entry::enabled()
            && crate::barrier_ranges::active_mode() == crate::barrier_ranges::Mode::Off
            && !crate::barrier_ranges::enhanced::enabled();
        Self::plan_layouts_with_entry(streams, snapshot, use_entry)
    }

    pub(crate) fn plan_layouts_with_entry(
        streams: &[Stream],
        snapshot: &mut crate::target_layout::LayoutSnapshot<'_>,
        use_entry: bool,
    ) -> Vec<crate::target_layout::LayoutMap> {
        let mut tail = use_entry.then(crate::title_barrier::entry::Tail::default);
        streams
            .iter()
            .map(|stream| {
                let steps = tail.as_mut().and_then(crate::title_barrier::entry::Tail::list);
                let (mut seed, clamp_plan) = stream.trace_layouts(snapshot, tail.as_mut());
                let replaced = stream.entry.is_replaced();
                if replaced
                    && let Some(tail) = &mut tail
                {
                    tail.forget();
                }
                // Reuse the computed clamp plan in `record_with` when this exact stream will be recorded.
                let saved_clamp = (!replaced).then(|| Box::new(clamp_plan));
                stream.entry.plan_with_clamp(steps, saved_clamp, &mut seed);
                seed
            })
            .collect()
    }

    pub(super) fn trace_layouts(
        &self,
        snapshot: &mut crate::target_layout::LayoutSnapshot<'_>,
        mut tail: Option<&mut crate::title_barrier::entry::Tail>,
    ) -> (crate::target_layout::LayoutMap, crate::indirect_clamp::Plan) {
        use crate::target_layout::TargetWriter;
        let mut seed = snapshot.start_stream();
        let mut pass_open = false;
        let mut open = crate::target_layout::OpenPass::default();
        let mut last_begin: Option<&Command> = None;
        let mut reopen_pending: Option<&Command> = None;
        let mut skipped_clears: Vec<usize> = Vec::new();
        let mut early_clamps: smallvec::SmallVec<[usize; 4]> = smallvec::SmallVec::new();
        let mut skip_cursor: usize = 0;
        let clamp_plan = crate::indirect_clamp::plan(&self.commands);
        let reopen_dispatch = dispatch_reopen_enabled();
        let merge_same_target = crate::stream_opt::pass_merge::merge_same_target_enabled();
        let mut merge_skip_begin: Option<usize> = None;
        let skip_empty = crate::stream_opt::pass_lean::enabled();
        let tags_fast = self.tags().filter(|_| bisect_off());

        let close_pass =
            |open: &mut crate::target_layout::OpenPass,
             seed: &mut crate::target_layout::LayoutMap,
             snapshot: &mut crate::target_layout::LayoutSnapshot<'_>| {
                // Colour and depth to GENERAL, as `OpenPass::close_barriers` records.
                for (image, _, writer) in open.take_closing() {
                    snapshot.touch_writer(seed, image, vk::ImageLayout::GENERAL, writer);
                }
            };
        let open_begin =
            |cmd: &Command,
             open: &mut crate::target_layout::OpenPass,
             seed: &mut crate::target_layout::LayoutMap,
             snapshot: &mut crate::target_layout::LayoutSnapshot<'_>| {
                if let Command::BeginTarget {
                    color,
                    depth,
                    extent,
                    ..
                } = cmd
                {
                    open.color = color.iter().map(|(i, _, f)| (*i, *f)).collect();
                    open.depth = depth.map(|(i, _, f)| (i, f));
                    open.color_views = color.iter().map(|(_, v, _)| *v).collect();
                    open.depth_view = depth.map(|(_, v, _)| v);
                    open.extent = *extent;
                    for (image, _, _) in color {
                        snapshot.touch_writer(
                            seed,
                            *image,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            TargetWriter::COLOR,
                        );
                    }
                    if let Some((image, _, _)) = depth {
                        snapshot.touch_writer(
                            seed,
                            *image,
                            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                            TargetWriter::DEPTH_STENCIL,
                        );
                    }
                }
            };
        let touch_outside_cmd =
            |cmd: &Command,
             seed: &mut crate::target_layout::LayoutMap,
             snapshot: &mut crate::target_layout::LayoutSnapshot<'_>| match cmd {
                Command::CopyImageRegion(r) => {
                    snapshot.peek(seed, r.from);
                    snapshot.touch_writer(seed, r.to, vk::ImageLayout::GENERAL, TargetWriter::TRANSFER);
                }
                Command::CopyDepthFromImage(r) => {
                    snapshot.peek(seed, r.src_image);
                    snapshot.touch_writer(
                        seed,
                        r.dst_image,
                        vk::ImageLayout::GENERAL,
                        TargetWriter::DEPTH_STENCIL,
                    );
                }
                Command::CopyImageToBuffer(r) => {
                    snapshot.touch_writer(
                        seed,
                        r.image,
                        vk::ImageLayout::GENERAL,
                        TargetWriter::TRANSFER,
                    );
                }
                Command::Ambient(op) => {
                    if op.depth_image != vk::Image::null() {
                        snapshot.peek(seed, op.depth_image);
                    }
                    if op.kind == crate::ambient::AmbientKind::Keep {
                        snapshot.peek(seed, op.image);
                    } else {
                        snapshot.touch_writer(
                            seed,
                            op.image,
                            vk::ImageLayout::GENERAL,
                            TargetWriter::COMPUTE,
                        );
                    }
                }
                _ => {}
            };

        let through_null = crate::indirect_clamp::through_null_enabled();
        let mut null_binds = crate::indirect_clamp::Null::default();
        for (command_index, command) in self.commands.iter().enumerate() {
            if let Some(tail) = tail.as_deref_mut()
                && crate::bisect::enabled(command, command_index)
            {
                tail.note(command);
            }
            if skipped_clears.get(skip_cursor) == Some(&command_index) {
                skip_cursor += 1;
                continue;
            }
            if !crate::bisect::enabled(command, command_index) {
                continue;
            }
            if let Command::ClearTarget { image, value, area, .. } = command {
                let area = area.as_deref();
                // What the recorder leaves behind an outside clear: a transfer
                // clear, or (rectangles) a pass of its own that closes to GENERAL.
                let outside_writer = if area.is_some_and(|a| !a.is_full() && a.view != vk::ImageView::null()) {
                    match value {
                        ClearValue::Color(_) => TargetWriter::COLOR,
                        ClearValue::DepthStencil { .. } => TargetWriter::DEPTH_STENCIL,
                    }
                } else {
                    TargetWriter::TRANSFER
                };
                if pass_open {
                    if !open.holds_clear(*image, area, *value) {
                        pass_open = false;
                        close_pass(&mut open, &mut seed, snapshot);
                        reopen_pending = last_begin;
                        snapshot.touch_writer(&mut seed, *image, vk::ImageLayout::GENERAL, outside_writer);
                    }
                } else if let Some(begin) = reopen_pending
                    && crate::stream_clear::begin_holds(begin, *image, area, *value)
                {
                    reopen_pending = None;
                    open_begin(begin, &mut open, &mut seed, snapshot);
                    pass_open = true;
                } else {
                    snapshot.touch_writer(&mut seed, *image, vk::ImageLayout::GENERAL, outside_writer);
                }
                continue;
            }
            if matches!(command, Command::CopyMemory(_)) {
                continue;
            }
            if let Command::Barrier(barriers) = command {
                if !barriers.is_empty() && pass_open && last_begin.is_some() {
                    pass_open = false;
                    close_pass(&mut open, &mut seed, snapshot);
                    reopen_pending = last_begin;
                }
                continue;
            }
            if clamp_plan.batch_at(command_index).is_some()
                && !early_clamps.contains(&command_index)
                && pass_open
                && last_begin.is_some()
            {
                pass_open = false;
                close_pass(&mut open, &mut seed, snapshot);
                reopen_pending = last_begin;
            }
            null_binds.note(command);
            // As the replay: a dispatch that is dropped does not end the pass.
            if through_null
                && matches!(command, Command::Dispatch { .. } | Command::DispatchIndirect { .. })
                && null_binds.drops(command)
            {
                continue;
            }
            let is_outside_work = matches!(
                command,
                Command::Dispatch { .. }
                    | Command::DispatchIndirect { .. }
                    | Command::Accel(_)
                    | Command::Ambient(_)
                    | Command::CopyImageRegion(_)
                    | Command::CopyDepthFromImage(_)
                    | Command::CopyImageToBuffer(_)
            );
            if is_outside_work && reopen_dispatch {
                if pass_open && last_begin.is_some() {
                    pass_open = false;
                    close_pass(&mut open, &mut seed, snapshot);
                    reopen_pending = last_begin;
                }
                touch_outside_cmd(command, &mut seed, snapshot);
                if matches!(
                    command,
                    Command::Dispatch { .. } | Command::DispatchIndirect { .. }
                ) {
                    snapshot.note_compute();
                }
                continue;
            }
            match command {
                Command::BeginTarget { color, depth, .. } => {
                    if merge_skip_begin == Some(command_index) {
                        merge_skip_begin = None;
                        continue;
                    }
                    reopen_pending = None;
                    if pass_open {
                        close_pass(&mut open, &mut seed, snapshot);
                    }
                    if skip_empty
                        && crate::stream_opt::pass_lean::empty_with_tags(
                            &self.commands,
                            tags_fast,
                            command_index,
                            crate::bisect::enabled,
                        )
                    {
                        // The recorder asks for the layouts whatever it then does.
                        for (image, ..) in color.iter().chain(depth) {
                            snapshot.peek(&mut seed, *image);
                        }
                        if crate::stream_opt::pass_lean::filled(command, |i| snapshot.get(i)) {
                            (pass_open, last_begin) = (false, None);
                            skipped_clears.clear();
                            skip_cursor = 0;
                            continue;
                        }
                    }
                    let color_from: smallvec::SmallVec<[_; 8]> = color.iter().map(|(i, _, _)| snapshot.get(*i)).collect();
                    let depth_from = depth.map(|(i, _, _)| snapshot.get(i));
                    skipped_clears = crate::stream_opt::plan_fused_clears_with_tags(
                        &self.commands,
                        tags_fast,
                        command_index,
                        color,
                        *depth,
                        &color_from,
                        depth_from,
                        [0.0; 4],
                        0.0,
                        true,
                    )
                    .skipped_indices;
                    // As the replay: barriers (and a following clamp batch) recorded before the pass do not end it.
                    let batch = |i| clamp_plan.batch_at(i).is_some();
                    let (early, early_clamp) = crate::title_barrier::before_draws_with_fused(
                        &self.commands,
                        command_index,
                        &skipped_clears,
                        batch,
                    );
                    skipped_clears.extend_from_slice(&early);
                    if let Some(batch_idx) = early_clamp {
                        early_clamps.push(batch_idx);
                    }
                    skipped_clears.sort_unstable();
                    skip_cursor = 0;
                    open_begin(command, &mut open, &mut seed, snapshot);
                    last_begin = Some(command);
                    pass_open = true;
                }
                Command::BeginRendering { .. } => {
                    reopen_pending = None;
                    last_begin = None;
                    skipped_clears.clear();
                    skip_cursor = 0;
                    pass_open = true;
                }
                Command::EndRendering => {
                    if merge_same_target
                        && pass_open
                        && let Some(prev) = last_begin
                        && let Some(next_idx) = crate::stream_opt::pass_merge::mergeable_same_target_with_tags(
                            &self.commands,
                            tags_fast,
                            command_index,
                            prev,
                            crate::bisect::enabled,
                            |i| clamp_plan.batch_at(i).is_some(),
                        )
                    {
                        merge_skip_begin = Some(next_idx);
                        skipped_clears.clear();
                        skip_cursor = 0;
                        continue;
                    }
                    reopen_pending = None;
                    last_begin = None;
                    skipped_clears.clear();
                    skip_cursor = 0;
                    if pass_open {
                        pass_open = false;
                        close_pass(&mut open, &mut seed, snapshot);
                    }
                }
                _ => {
                    let is_draw_cmd = crate::stream_opt::is_draw(command);
                    let needs_pass = is_draw_cmd
                        || matches!(
                            command,
                            Command::BeginQuery { .. } | Command::BeginConditional { .. }
                        );
                    if needs_pass
                        && !pass_open
                        && let Some(begin) = reopen_pending.take()
                    {
                        open_begin(begin, &mut open, &mut seed, snapshot);
                        pass_open = true;
                    }
                    if is_draw_cmd {
                        snapshot.note_graphics();
                    } else if matches!(
                        command,
                        Command::Dispatch { .. } | Command::DispatchIndirect { .. }
                    ) {
                        snapshot.note_compute();
                    } else if !pass_open {
                        touch_outside_cmd(command, &mut seed, snapshot);
                    }
                }
            }
        }
        if open.has_attachments() {
            close_pass(&mut open, &mut seed, snapshot);
        }
        (seed, clamp_plan)
    }
}
