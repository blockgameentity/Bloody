//! One submission of the dumped frame.

use super::*;

/// Records all passes and draws in `streams` into the current frame buffer.
pub(crate) fn record_submission(streams: &[Stream], lane: &'static str) -> u64 {
    let seq = dispatches::record_streams(streams, lane);
    if jobs::enabled() {
        jobs::record_streams(streams, lane, seq);
    }
    if dump_path().is_none() && !pass_targets_enabled() && probe_path().is_none() {
        return seq;
    }
    // `--dump-at t:..` walks only the frames next to a dump time (`settled::timed_window_open`).
    if dump_path().is_none() && probe_path().is_none() && !crate::settled::timed_window_open() {
        return seq;
    }
    crate::list::stamp_census::enable();
    let mut st = state().lock();
    capture_draw_inputs(&mut st);
    for stream in streams {
        let mut active_pipeline: u64 = 0;
        let mut active_param_offset: Option<u64> = None;
        let mut active_rect: Option<[i32; 4]> = None;
        let mut cur_depth_test: Option<bool> = None;
        let mut cur_depth_write: Option<bool> = None;
        let mut cur_depth_compare: Option<vk::CompareOp> = None;
        let mut cur_cull_mode: Option<vk::CullModeFlags> = None;
        let mut cur_stencil_test: Option<bool> = None;
        let mut cur_stencil_compare: Option<vk::CompareOp> = None;
        let mut cur_write_masks: Option<Arc<[u8]>> = None;
        let mut cur_blend_enable: Option<Arc<[bool]>> = None;
        let mut cur_vz: Option<(f32, f32)> = None;
        let mut cur_bias: Option<[f32; 3]> = None;
        let mut pending_clear_ds: Option<(Option<f32>, Option<u8>)> = None;
        let mut trail = victory_vulkan::viewport_trail::Trail::new(victory_vulkan::viewport_trail::Policy::from_env());
        for cmd in stream.commands() {
            if victory_vulkan::stream_opt::is_draw(cmd) {
                trail.draw();
            }
            match cmd {
                Command::ClearTarget {
                    value:
                        victory_vulkan::target_layout::ClearValue::DepthStencil { depth, stencil },
                    ..
                } => {
                    let pair = (*depth, *stencil);
                    pending_clear_ds = Some(pair);
                    if let Some(p) = st.passes.last_mut() {
                        p.clear_ds = Some(pair);
                    }
                }
                Command::Dynamic(d) => {
                    use victory_vulkan::dynamic::DynamicState;
                    match d {
                        DynamicState::DepthTest(v) => {
                            cur_depth_test = Some(*v);
                            if let Some(p) = st.passes.last_mut() {
                                p.depth_test = Some(*v);
                            }
                        }
                        DynamicState::DepthWrite(v) => {
                            cur_depth_write = Some(*v);
                            if let Some(p) = st.passes.last_mut() {
                                p.depth_write = Some(*v);
                            }
                        }
                        DynamicState::DepthCompare(op) => {
                            cur_depth_compare = Some(*op);
                            if let Some(p) = st.passes.last_mut() {
                                p.depth_compare = cur_depth_compare;
                            }
                        }
                        DynamicState::DepthBias { constant, clamp, slope } => cur_bias = Some([*constant, *clamp, *slope]),
                        DynamicState::DepthBiasEnable(false) => cur_bias = None,
                        DynamicState::CullMode(c) => {
                            cur_cull_mode = Some(*c);
                            if let Some(p) = st.passes.last_mut() {
                                p.cull_mode = cur_cull_mode;
                            }
                        }
                        DynamicState::StencilTest(v) => {
                            cur_stencil_test = Some(*v);
                            if let Some(p) = st.passes.last_mut() {
                                p.stencil_test = Some(*v);
                            }
                        }
                        DynamicState::StencilOp { faces, compare, .. }
                            if faces.as_raw() & 1 != 0 =>
                        {
                            cur_stencil_compare = Some(*compare);
                            if let Some(p) = st.passes.last_mut() {
                                p.stencil_compare = cur_stencil_compare;
                            }
                        }
                        DynamicState::ColorWriteMask { masks, .. } => {
                            let m: Arc<[u8]> = masks.iter().map(|f| f.as_raw() as u8).collect();
                            cur_write_masks = Some(m.clone());
                            if let Some(p) = st.passes.last_mut() {
                                p.write_masks = Some(m);
                            }
                        }
                        DynamicState::ColorBlendEnable { enable, .. } => {
                            let e: Arc<[bool]> = enable.iter().copied().collect();
                            cur_blend_enable = Some(e.clone());
                            if let Some(p) = st.passes.last_mut() {
                                p.blend_enable = Some(e);
                            }
                        }
                        _ => {}
                    }
                }
                Command::BeginTarget {
                    color,
                    depth,
                    extent,
                    clear,
                } => {
                    let first_raw = color.first().map(|(img, _, _)| handles::image_raw(*img));
                    let mut target_key = None;
                    let mut color_keys: Vec<(usize, i32)> = Vec::with_capacity(color.len());
                    for (at, (img, _, fmt)) in color.iter().enumerate() {
                        let key = crate::target::key_of_image(handles::image_raw(*img));
                        if at == 0 {
                            target_key = key;
                        }
                        color_keys.extend(key.map(|k| (k, handles::format_bits(*fmt))));
                    }
                    let formats = color
                        .iter()
                        .map(|(_, _, fmt)| handles::format_bits(*fmt))
                        .collect();
                    let depth_format = depth.map(|(img, _, fmt)| (handles::format_bits(fmt), crate::target::key_of_image(handles::image_raw(img))));
                    st.passes.push(PassRecord {
                        target_key,
                        target_image_raw: first_raw,
                        color_keys,
                        extent: (extent.width, extent.height),
                        formats,
                        depth_format,
                        clear: *clear,
                        depth_test: cur_depth_test,
                        depth_write: cur_depth_write,
                        depth_compare: cur_depth_compare,
                        cull_mode: cur_cull_mode,
                        stencil_test: cur_stencil_test,
                        stencil_compare: cur_stencil_compare,
                        write_masks: cur_write_masks.clone(),
                        blend_enable: cur_blend_enable.clone(),
                        clear_ds: pending_clear_ds.take(),
                        view: String::new(),
                        draws: Vec::new(),
                    });
                    let verdict = trail.begin((extent.width, extent.height));
                    if let Some(p) = st.passes.last_mut() {
                        p.view = view_note(&trail, p.extent, verdict.other_extent);
                    }
                    // Rect-list draws write inside the scissor the pass really had.
                    active_rect = Some(trail.effective_scissor((extent.width, extent.height)));
                }
                Command::SetViewport(v) => {
                    cur_vz = v.first().map(|v| (v.min_depth, v.max_depth));
                    trail.set_viewport(v);
                    refresh_view(&mut st, &trail);
                }
                Command::BeginRendering { extent, .. } => {
                    st.passes.push(PassRecord {
                        target_key: None,
                        target_image_raw: None,
                        color_keys: Vec::new(),
                        extent: (extent.width, extent.height),
                        formats: Vec::new(),
                        depth_format: None,
                        clear: [0.0; 4],
                        depth_test: cur_depth_test,
                        depth_write: cur_depth_write,
                        depth_compare: cur_depth_compare,
                        cull_mode: cur_cull_mode,
                        stencil_test: cur_stencil_test,
                        stencil_compare: cur_stencil_compare,
                        write_masks: cur_write_masks.clone(),
                        blend_enable: cur_blend_enable.clone(),
                        clear_ds: pending_clear_ds.take(),
                        view: String::new(),
                        draws: Vec::new(),
                    });
                }
                Command::SetScissor(rects) => {
                    trail.set_scissor(rects);
                    refresh_view(&mut st, &trail);
                    active_rect = rects.first().map(|r| [r.offset.x, r.offset.y, r.extent.width as i32, r.extent.height as i32]);
                }
                Command::BindPipeline { pipeline, .. } => {
                    active_pipeline = handles::pipeline_raw(*pipeline);
                }
                Command::PushDescriptorBuffer { offset, .. } => {
                    active_param_offset = Some(*offset);
                }
                Command::BindDescriptorSets {
                    dynamic_offsets, ..
                } => {
                    if let Some(&off) = dynamic_offsets.first() {
                        active_param_offset = Some(u64::from(off));
                    }
                }
                Command::Draw {
                    vertex_count,
                    instance_count,
                    first_vertex,
                    ..
                } => {
                    if let Some(pass) = st.passes.last_mut() {
                        pass.draws.push(DrawRecord {
                            key: DrawKey {
                                pipeline_raw: active_pipeline,
                                kind: "draw",
                                count: *vertex_count,
                                instances: *instance_count,
                                first_index: *first_vertex,
                                vertex_offset: 0,
                            },
                            param_offset: active_param_offset,
                            rect: active_rect,
                            ds: draw_ds::Tag { test: cur_depth_test, write: cur_depth_write, cmp: cur_depth_compare, stencil: cur_stencil_test, stencil_cmp: cur_stencil_compare, vz: cur_vz, bias: cur_bias },
                        });
                    }
                }
                Command::DrawIndexed {
                    index_count,
                    instance_count,
                    first_index,
                    vertex_offset,
                    ..
                } => {
                    if let Some(pass) = st.passes.last_mut() {
                        pass.draws.push(DrawRecord {
                            key: DrawKey {
                                pipeline_raw: active_pipeline,
                                kind: "draw_indexed",
                                count: *index_count,
                                instances: *instance_count,
                                first_index: *first_index,
                                vertex_offset: *vertex_offset,
                            },
                            param_offset: active_param_offset,
                            rect: active_rect,
                            ds: draw_ds::Tag { test: cur_depth_test, write: cur_depth_write, cmp: cur_depth_compare, stencil: cur_stencil_test, stencil_cmp: cur_stencil_compare, vz: cur_vz, bias: cur_bias },
                        });
                    }
                }
                Command::DrawIndirect { buffer, offset, count }
                | Command::DrawIndirectCount { buffer, offset, max_count: count, .. } => {
                    if !st.passes.is_empty() {
                        let pass_idx = st.passes.len() - 1;
                        st.pass_indirects.entry(pass_idx).or_default().push(("draw_indirect", *buffer, *offset));
                    }
                    if let Some(pass) = st.passes.last_mut() {
                        pass.draws.push(DrawRecord {
                            key: DrawKey {
                                pipeline_raw: active_pipeline,
                                kind: "draw_indirect",
                                count: *count,
                                instances: 1,
                                first_index: 0,
                                vertex_offset: 0,
                            },
                            param_offset: active_param_offset,
                            rect: active_rect,
                            ds: draw_ds::Tag { test: cur_depth_test, write: cur_depth_write, cmp: cur_depth_compare, stencil: cur_stencil_test, stencil_cmp: cur_stencil_compare, vz: cur_vz, bias: cur_bias },
                        });
                    }
                }
                Command::DrawIndexedIndirect { buffer, offset, count }
                | Command::DrawIndexedIndirectCount { buffer, offset, max_count: count, .. } => {
                    if !st.passes.is_empty() {
                        let pass_idx = st.passes.len() - 1;
                        st.pass_indirects.entry(pass_idx).or_default().push(("draw_indexed_indirect", *buffer, *offset));
                    }
                    if let Some(pass) = st.passes.last_mut() {
                        pass.draws.push(DrawRecord {
                            key: DrawKey {
                                pipeline_raw: active_pipeline,
                                kind: "draw_indexed_indirect",
                                count: *count,
                                instances: 1,
                                first_index: 0,
                                vertex_offset: 0,
                            },
                            param_offset: active_param_offset,
                            rect: active_rect,
                            ds: draw_ds::Tag { test: cur_depth_test, write: cur_depth_write, cmp: cur_depth_compare, stencil: cur_stencil_test, stencil_cmp: cur_stencil_compare, vz: cur_vz, bias: cur_bias },
                        });
                    }
                }
                Command::DrawMeshTasks { x, y, z } => {
                    if let Some(pass) = st.passes.last_mut() {
                        pass.draws.push(DrawRecord {
                            key: DrawKey {
                                pipeline_raw: active_pipeline,
                                kind: "draw_mesh",
                                count: x.saturating_mul(*y).saturating_mul(*z),
                                instances: 1,
                                first_index: 0,
                                vertex_offset: 0,
                            },
                            param_offset: active_param_offset,
                            rect: active_rect,
                            ds: draw_ds::Tag { test: cur_depth_test, write: cur_depth_write, cmp: cur_depth_compare, stencil: cur_stencil_test, stencil_cmp: cur_stencil_compare, vz: cur_vz, bias: cur_bias },
                        });
                    }
                }
                Command::DrawMeshTasksIndirect { buffer, offset, count }
                | Command::DrawMeshTasksIndirectCount { buffer, offset, max_count: count, .. } => {
                    if !st.passes.is_empty() {
                        let pass_idx = st.passes.len() - 1;
                        st.pass_indirects.entry(pass_idx).or_default().push(("draw_mesh_indirect", *buffer, *offset));
                    }
                    if let Some(pass) = st.passes.last_mut() {
                        pass.draws.push(DrawRecord {
                            key: DrawKey {
                                pipeline_raw: active_pipeline,
                                kind: "draw_mesh_indirect",
                                count: *count,
                                instances: 1,
                                first_index: 0,
                                vertex_offset: 0,
                            },
                            param_offset: active_param_offset,
                            rect: active_rect,
                            ds: draw_ds::Tag { test: cur_depth_test, write: cur_depth_write, cmp: cur_depth_compare, stencil: cur_stencil_test, stencil_cmp: cur_stencil_compare, vz: cur_vz, bias: cur_bias },
                        });
                    }
                }
                Command::Dispatch { .. } | Command::DispatchIndirect { .. } => {
                    st.dispatches += 1;
                }
                _ => {}
            }
        }
    }
    seq
}
