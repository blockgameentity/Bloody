//! Replay-time command filters used by `victory-soak --bisect-gpu`.
//!
//! The stream is already a value, so a diagnostic run can omit commands
//! without changing how the title records them. Filters are opt-in process
//! state: normal runs never pay for parsing or matching a range.

use std::ops::RangeInclusive;
use std::sync::OnceLock;

use crate::stream::Command;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    All,
    Passes,
    Draws,
    Clears,
    Barriers,
    Dispatches,
}

impl Group {
    fn parse(text: &str) -> Option<Self> {
        match text {
            "all" => Some(Self::All),
            "passes" => Some(Self::Passes),
            "draws" => Some(Self::Draws),
            "clears" => Some(Self::Clears),
            "barriers" => Some(Self::Barriers),
            "dispatches" => Some(Self::Dispatches),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Passes => "passes",
            Self::Draws => "draws",
            Self::Clears => "clears",
            Self::Barriers => "barriers",
            Self::Dispatches => "dispatches",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Filter {
    pub group: Group,
    pub indices: Option<RangeInclusive<usize>>,
}

impl Filter {
    pub fn parse(text: &str) -> Option<Self> {
        let (group, range) = text.split_once(':')?;
        let group = Group::parse(group)?;
        let indices = if range == "all" {
            None
        } else if let Some((first, last)) = range.split_once("..") {
            let first = first.parse().ok()?;
            let last = last.parse().ok()?;
            Some((first <= last).then_some(first..=last)?)
        } else {
            let at = range.parse().ok()?;
            Some(at..=at)
        };
        Some(Self { group, indices })
    }

    pub fn spec(&self) -> String {
        match &self.indices {
            Some(range) => format!("{}:{}..{}", self.group.name(), range.start(), range.end()),
            None => format!("{}:all", self.group.name()),
        }
    }

    fn contains(&self, index: usize) -> bool {
        self.indices
            .as_ref()
            .is_none_or(|range| range.contains(&index))
    }
}

static FILTER: OnceLock<Option<Filter>> = OnceLock::new();

fn active() -> Option<&'static Filter> {
    FILTER
        .get_or_init(|| {
            std::env::var("VICTORY_GPU_FILTER")
                .ok()
                .and_then(|text| Filter::parse(&text))
        })
        .as_ref()
}

pub fn active_spec() -> Option<String> {
    active().map(Filter::spec)
}

/// Whether the command at `index` is replayed. Every variant, including
/// future state commands, remains enabled under draw/clear/barrier filters.
pub fn barriers_enabled() -> bool {
    !matches!(active(), Some(filter) if filter.group == Group::Barriers)
}

pub fn enabled(command: &Command, index: usize) -> bool {
    let Some(filter) = active() else { return true };
    if !filter.contains(index) {
        return true;
    }
    match filter.group {
        Group::All => false,
        Group::Passes => !matches!(
            command,
            Command::BeginTarget { .. } | Command::BeginRendering { .. }
        ),
        Group::Draws => !is_draw(command),
        Group::Clears => !matches!(
            command,
            Command::ClearTarget { .. } | Command::ClearColorImage { .. }
        ),
        Group::Barriers => !matches!(command, Command::Barrier(_)),
        // The other half of the card's work: a compute dispatch is the one
        // class of command the draw/clear/barrier filters never touch, and a
        // fault that survives all three is either a dispatch or a copy.
        Group::Dispatches => !matches!(
            command,
            Command::Dispatch { .. } | Command::DispatchIndirect { .. }
        ),
    }
}

pub fn is_draw(command: &Command) -> bool {
    matches!(
        command,
        Command::Draw { .. }
            | Command::DrawIndexed { .. }
            | Command::DrawIndirect { .. }
            | Command::DrawIndexedIndirect { .. }
            | Command::DrawIndirectCount { .. }
            | Command::DrawIndexedIndirectCount { .. }
            | Command::MultiDraw { .. }
            | Command::MultiDrawIndexed { .. }
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_and_empty_ranges_are_unambiguous() {
        assert_eq!(Filter::parse("draws:all").unwrap().spec(), "draws:all");
        assert_eq!(Filter::parse("draws:2..4").unwrap().spec(), "draws:2..4");
        assert!(Filter::parse("draws:4..2").is_none());
        assert!(Filter::parse("unknown:all").is_none());
        assert!(Filter::parse("draws").is_none());
        assert_eq!(
            Filter::parse("dispatches:all").unwrap().spec(),
            "dispatches:all"
        );
        assert_eq!(Filter::parse("all:all").unwrap().indices, None);
        assert_eq!(Filter::parse("all:0..0").unwrap().spec(), "all:0..0");
        assert_eq!(Filter::parse("all:0").unwrap().spec(), "all:0..0");
    }
}
