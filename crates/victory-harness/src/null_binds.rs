//! Counting the child's "a null host pipeline was bound" lines.
//!
//! Older children wrote one line per null bind; newer ones write the first 64 binds of each bind
//! point and then at most one line a second, each carrying the point's running count (`n=`).
//! [`Tally::add`] turns either form into binds: a line with `n=` adds what the count grew by since
//! the point's last line, a line without adds one.

use std::collections::BTreeMap;

/// The text every such line holds.
pub const LINE: &str = "a null host pipeline was bound";

#[derive(Default, Debug)]
pub struct Tally {
    /// Running count of each bind point's last line with `n=`.
    last: BTreeMap<String, u64>,
    /// Binds counted so far, by point.
    pub by_point: BTreeMap<String, u64>,
}

impl Tally {
    /// Binds that `line` stands for, and its bind point (`UNKNOWN` without one); `None` for any
    /// other line.
    pub fn add(&mut self, line: &str) -> Option<(String, u64)> {
        if !line.contains(LINE) {
            return None;
        }
        let point = word_after(line, "bind_point=").unwrap_or("UNKNOWN").to_owned();
        let binds = match word_after(line, " n=").and_then(|n| n.parse::<u64>().ok()) {
            Some(n) => {
                let last = self.last.entry(point.clone()).or_insert(0);
                let grew = n.saturating_sub(*last);
                *last = (*last).max(n);
                grew
            }
            None => 1,
        };
        *self.by_point.entry(point.clone()).or_insert(0) += binds;
        Some((point, binds))
    }

    /// Binds counted over every point.
    pub fn total(&self) -> u64 {
        self.by_point.values().sum()
    }
}

fn word_after<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let rest = &line[line.find(key)? + key.len()..];
    let end = rest.find(|c: char| c.is_whitespace()).unwrap_or(rest.len());
    Some(&rest[..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    const OLD: &str = "WARN victory_vulkan::command::record: a null host pipeline was bound: the bind is dropped bind_point=COMPUTE";

    #[test]
    fn a_line_per_bind_counts_one_each() {
        let mut t = Tally::default();
        for _ in 0..3 {
            assert_eq!(t.add(OLD), Some(("COMPUTE".to_owned(), 1)));
        }
        assert_eq!(t.add("WARN something else"), None);
        assert_eq!(t.total(), 3);
    }

    #[test]
    fn rate_limited_lines_add_what_the_count_grew_by() {
        let mut t = Tally::default();
        let line = |p: &str, n: u64| {
            format!("2026-12-12T16:47:01.1Z WARN victory_vulkan::command::null_bind: a null host pipeline was bound: the bind is dropped bind_point={p} n={n}")
        };
        assert_eq!(t.add(&line("GRAPHICS", 1)), Some(("GRAPHICS".to_owned(), 1)));
        assert_eq!(t.add(&line("GRAPHICS", 2)), Some(("GRAPHICS".to_owned(), 1)));
        assert_eq!(t.add(&line("COMPUTE", 1)), Some(("COMPUTE".to_owned(), 1)));
        assert_eq!(t.add(&line("GRAPHICS", 900)), Some(("GRAPHICS".to_owned(), 898)));
        // Two threads' lines may land out of order: the older count adds nothing.
        assert_eq!(t.add(&line("GRAPHICS", 850)), Some(("GRAPHICS".to_owned(), 0)));
        assert_eq!(t.add(&line("GRAPHICS", 1000)), Some(("GRAPHICS".to_owned(), 100)));
        assert_eq!(t.by_point["GRAPHICS"], 1000);
        assert_eq!(t.total(), 1001);
    }
}
