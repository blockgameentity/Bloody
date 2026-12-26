//! The walk by the index against the walk over every command, on random lists; and what each costs.

use super::*;

impl State {
    /// The walk before the index, word for word: every command, the stencil state noted as it comes.
    fn walk_all(&mut self, commands: &[Command], did: impl FnMut(Did)) -> Vec<(usize, Edit)> {
        let mut out = Out { edits: Vec::new(), did };
        let mut attached = Attached::None;
        let mut stencil = Stencil::default();
        // A new twin holds whatever its memory held, and its plane may have nothing to copy into it.
        for p in self.pairs.iter_mut().filter(|p| !p.cleared) {
            let (image, layout) = (p.copy.src_image, vk::ImageLayout::GENERAL);
            out.insert(0, Command::ClearColorImage { image, layout, color: [0.0; 4] });
            out.insert(0, cleared(image));
            p.cleared = true;
            (out.did)(Did::Cleared);
        }
        // A view of a plane handed out since the last submission: the plane has to be right from here on.
        for p in self.pairs.iter_mut().filter(|p| self.plane_views.contains(&p.copy.dst_image)) {
            out.demand(0, p, Did::ForPlaneView);
        }
        for (i, c) in commands.iter().enumerate() {
            // Draws of the pass that wrote the plane cannot sample it before a barrier; everything else may.
            let inside = matches!(kind(c), Kind::Draw | Kind::State);
            for p in self.pairs.iter_mut().filter(|p| p.newest == Side::Plane) {
                if !(inside && attached.is(p.copy.dst_image)) {
                    out.insert(i, p.back());
                    p.newest = Side::Same;
                    (out.did)(Did::Back);
                }
            }
            match c {
                Command::Dynamic(state) => stencil.note(&Command::Dynamic(state.clone())),
                Command::BeginTarget { depth, .. } => {
                    attached = depth.map_or(Attached::None, |(image, _, _)| Attached::Image(image));
                }
                Command::BeginRendering { .. } => attached = Attached::Unknown,
                Command::EndRendering => attached = Attached::None,
                Command::CopyDepthFromImage(copy) if copy.mode == DepthCopyMode::Stencil8 && copy.extent != (0, 0) => {
                    self.uav_ended(i, copy, &mut out);
                }
                // The other modes read and write the depth plane alone.
                Command::CopyDepthFromImage(_) => {}
                Command::ClearTarget { image, value, area, .. } => {
                    if !matches!(value, ClearValue::DepthStencil { stencil: None, .. }) {
                        let whole = area.as_ref().is_none_or(|a| a.is_full());
                        self.plane_written(i, *image, whole, Did::ForClear, &mut out);
                    }
                }
                Command::CopyImage { from, to, .. } => self.copied(i, Some(*from), Some(*to), &mut out),
                Command::CopyImageRegion(r) => self.copied(i, Some(r.from), Some(r.to), &mut out),
                Command::CopyBufferToImage { image, .. } => self.copied(i, None, Some(*image), &mut out),
                Command::CopyImageToBuffer(r) if r.stencil => self.copied(i, Some(r.image), None, &mut out),
                Command::ClearColorImage { image, .. } => self.twin_written(*image),
                _ if kind(c) == Kind::Draw && stencil.tests() => {
                    for p in self.pairs.iter_mut().filter(|p| attached.is(p.copy.dst_image)) {
                        out.demand(i, p, Did::ForDraw);
                        if stencil.writes() {
                            p.newest = Side::Plane;
                        }
                    }
                }
                _ => {}
            }
        }
        for p in self.pairs.iter_mut().filter(|p| p.newest == Side::Plane) {
            out.insert(commands.len(), p.back());
            p.newest = Side::Same;
            (out.did)(Did::Back);
        }
        out.edits
    }
}

fn random(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

const TWINS: [u64; 3] = [TWIN, 0x12, 0x13];
const IMAGES: [u64; 6] = [TWIN, 0x12, 0x13, PLANE, 0x21, 0x99];

fn any(seed: &mut u64) -> Command {
    let image = |seed: &mut u64| handles::image(IMAGES[random(seed) as usize % IMAGES.len()]);
    let extent = handles::extent(2560, 1440);
    match random(seed) % 26 {
        0..4 => DRAW,
        4 | 5 => RUN,
        6 => TEST_OFF,
        7 => TEST_ON,
        8 => NO_WRITES,
        9 => Command::Dynamic(DynamicState::StencilWriteMask(0xff)),
        10 => {
            let op = |seed: &mut u64| if random(seed) % 3 == 0 { vk::StencilOp::REPLACE } else { vk::StencilOp::KEEP };
            let faces = [vk::StencilFaceFlags::FRONT, vk::StencilFaceFlags::BACK, vk::StencilFaceFlags::FRONT_AND_BACK];
            Command::Dynamic(DynamicState::StencilOp {
                faces: faces[random(seed) as usize % 3],
                fail: op(seed),
                pass: op(seed),
                depth_fail: vk::StencilOp::KEEP,
                compare: vk::CompareOp::EQUAL,
            })
        }
        11..14 => pass([PLANE, 0x21, 0x99][random(seed) as usize % 3]),
        14 => Command::BeginRendering { color: Vec::new(), depth: None, extent, clears: Vec::new() },
        15 | 16 => END,
        17 | 18 => {
            let mut copy = copy_of(DepthCopyMode::Stencil8, TWINS[random(seed) as usize % 3]);
            if random(seed) % 3 == 0 {
                copy.dst_image = handles::image(0x21);
            }
            if random(seed) % 5 == 0 {
                copy.mode = DepthCopyMode::Steps16;
            }
            if random(seed) % 7 == 0 {
                copy.extent = (0, 0);
            }
            Command::CopyDepthFromImage(copy)
        }
        19 => clear([None, Some(0)][random(seed) as usize % 2]),
        20 => Command::CopyImage { from: image(seed), to: image(seed), extent },
        21 => Command::ClearColorImage { image: image(seed), layout: vk::ImageLayout::GENERAL, color: [0.0; 4] },
        22 => Command::CopyBufferToImage { src: handles::buffer(1), src_offset: 0, image: image(seed), extent },
        23 => Command::Barrier(Vec::new()),
        _ => Command::SetStencilReference(1),
    }
}

/// Three twins of two planes, in any state.
fn pairs(seed: &mut u64) -> State {
    let mut state = State::new();
    for (i, twin) in TWINS.into_iter().enumerate().take(random(seed) as usize % 4) {
        let mut copy = copy_of(DepthCopyMode::Stencil8, twin);
        if i == 2 || random(seed) % 3 != 0 {
            copy.dst_image = handles::image([PLANE, 0x21][random(seed) as usize % 2]);
        }
        state.made(&copy);
        let p = &mut state.pairs[i];
        p.cleared = random(seed) % 4 != 0;
        p.newest = [Side::Same, Side::Twin, Side::Plane][random(seed) as usize % 3];
    }
    if random(seed) % 4 == 0 {
        state.plane_views.push(handles::image(PLANE));
    }
    state
}

#[test]
fn the_index_finds_what_a_walk_over_every_command_finds() {
    let mut seed = 0x9e37_79b9_7f4a_7c15;
    let mut edited = 0;
    for _ in 0..20_000 {
        let mut all = pairs(&mut seed);
        let (mut by_index, mut without) = (all.clone(), all.clone());
        // Lists of one state after the other: what one leaves is where the next begins.
        for _ in 0..3 {
            let mut stream = Stream::new();
            for _ in 0..random(&mut seed) % 40 {
                stream.push(any(&mut seed));
            }
            let (list, images) = (stream.commands(), stream.index().map(Index::images));
            assert!(images.is_some());
            let mut did = [Vec::new(), Vec::new(), Vec::new()];
            let want = all.walk_all(list, |d| did[0].push(d));
            let got = by_index.walk(list, images, |d| did[1].push(d));
            let too = without.walk(list, None, |d| did[2].push(d));
            assert_eq!(words(&got), words(&want));
            assert_eq!(words(&too), words(&want));
            assert!(did[1] == did[0] && did[2] == did[0]);
            assert!(left(&by_index) == left(&all) && left(&without) == left(&all));
            edited += want.len();
        }
    }
    assert!(edited > 50_000, "the lists hold too little to compare: {edited}");
}

#[test]
#[ignore = "a bench"]
fn twin_stencil_walk_cost() {
    use crate::submit_walk_cost::{frame, time};
    let frame = frame();
    let mut state = settled();
    let none = |_: Did| {};
    for _ in 0..2 {
        time("twin stencil, every command", || {
            for s in frame.iter().flatten() {
                assert!(state.walk_all(s.commands(), none).is_empty());
            }
        });
        time("twin stencil, by index", || {
            for s in frame.iter().flatten() {
                assert!(state.walk(s.commands(), s.index().map(Index::images), none).is_empty());
            }
        });
    }
}
