//! One build or copy of a submission as it goes on the command buffer.
use super::*;

pub(super) struct Prepared {
    pub(super) compactable: Vec<Arc<Object>>,
    pub(super) sizes: Option<Arc<compact::Sizes>>,
    pub(super) tally: Option<Arc<Tally<Range>>>,
    /// The cell write naming this op's top level, after its build or copy.
    pub(super) publish: Option<(AccelCommand, Arc<Publication>)>,
    /// The structures this op makes, marked built once it is recorded.
    pub(super) makes: Vec<Arc<Object>>,
    pub(super) pipeline: Option<Arc<Decoders<'static>>>,
    pub(super) decode: Vec<Decode>,
    pub(super) command: AccelCommand,
}
impl Prepared {
    // All full BLAS builds get disjoint private storage, scratch and decode
    // ranges. Neither an update nor a TLAS may cross its input producer.
    pub(super) fn combine(&mut self, next: &mut Self) -> bool {
        let (AccelCommand::Build(group), AccelCommand::Build(add)) = (&mut self.command, &mut next.command) else {
            return false;
        };
        // Its cell write would be lost, and the cell would name a freed structure.
        if next.publish.is_some() {
            return false;
        }
        let independent = |b: &Build| !b.top && b.mode == vk::BuildAccelerationStructureModeKHR::BUILD;
        if !group.first().is_some_and(independent) || !add.first().is_some_and(independent) {
            return false;
        }
        group.append(add);
        self.makes.append(&mut next.makes);
        self.compactable.append(&mut next.compactable);
        if self.pipeline.is_none() {
            self.pipeline = next.pipeline.take();
        }
        self.decode.append(&mut next.decode);
        true
    }
    pub(super) fn only(command: AccelCommand) -> Self {
        Self {
            compactable: Vec::new(),
            sizes: None,
            tally: None,
            publish: None,
            makes: Vec::new(),
            pipeline: None,
            decode: Vec::new(),
            command,
        }
    }
    pub(super) fn command(mut self, d: &'static Device, flight: &mut Flight) -> Command {
        flight.tallies.extend(self.tally.clone());
        self.sizes = compact::Sizes::new(d, std::mem::take(&mut self.compactable));
        if let Some(sizes) = &self.sizes {
            flight.sizes.push(sizes.clone());
        }
        // Consecutive decodes of one type share a compute pipeline bind.
        self.decode.sort_unstable_by_key(|op| match op {
            Decode::Positions(_) => 0,
            Decode::Indices(_) => 1,
            Decode::Instances(_) => 2,
        });
        Command::Accel(AccelCommand::Work(Work(Arc::new(self))))
    }
}
impl Operation for Prepared {
    fn record(&self, cb: &CommandBuffer<'_>) -> bool {
        // SAFETY: resolve checked every input span, and each decoded output is
        // an independent range kept until the queue retires.
        let decoded = self.pipeline.as_ref().is_none_or(|p| unsafe { p.record(cb, &self.decode) });
        let made = decoded && accel::record(cb, &self.command);
        if decoded && self.pipeline.is_some() && let Some(tally) = &self.tally {
            tally.recorded();
        }
        if made && let Some(sizes) = &self.sizes {
            sizes.record(cb);
        }
        if made {
            self.makes.iter().for_each(|o| o.built.store(true, Ordering::Relaxed));
        }
        if let Some((publish, publication)) = &self.publish {
            // A top level that was not recorded is not named.
            let publish = match publish {
                &AccelCommand::Publish { buffer, offset, .. } if !made => AccelCommand::Publish { buffer, offset, value: 0 },
                other => other.clone(),
            };
            if !made {
                count(C::Unpublished, 1);
            }
            if accel::record(cb, &publish) {
                publication.written(made);
            }
        }
        made
    }
}

