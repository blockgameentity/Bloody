//! `VICTORY_HOST_SLIM` (runtime, on, `=0` = old, no warm): the cuts of our own host memory that change no answer, all at once.
//!
//! Each cut has a variable of its own that wins over this one (`=0` leaves it out, `=1` turns it on alone):
//! `VICTORY_VIEW_NUMBERS` (index of the views table), `VICTORY_SHADER_BORROW` (title containers read from the kept
//! file), `VICTORY_CRIT_RING_LAZY` (recorder rings), `VICTORY_TABLE_STORE_SMALL` (big root-table array).
//! Not measured yet and off: `VICTORY_SCRATCH_POOL=1` (tile upload buffers in one bounded pool).

/// Whether the cut named by the variable `name` is on. Reads the environment: keep the answer.
pub fn wanted(name: &str) -> bool {
    decide(std::env::var(name).ok().as_deref(), std::env::var("VICTORY_HOST_SLIM").ok().as_deref())
}

fn decide(own: Option<&str>, all: Option<&str>) -> bool {
    match own.map(str::trim).filter(|v| !v.is_empty()) {
        Some(v) => v != "0",
        None => all.map(str::trim) != Some("0"),
    }
}

/// As [`wanted`] for a cut that is off until its own variable or `VICTORY_HOST_SLIM=1` asks for it.
pub fn asked(name: &str) -> bool {
    let all = std::env::var("VICTORY_HOST_SLIM").ok();
    decide(std::env::var(name).ok().as_deref(), Some(all.as_deref().unwrap_or("0")))
}

#[cfg(test)]
mod tests {
    use super::decide;

    #[test]
    fn a_cut_follows_the_common_switch_unless_its_own_says_otherwise() {
        assert!(decide(None, None), "on by default");
        assert!(decide(None, Some("1")) && !decide(None, Some("0")));
        assert!(decide(Some("1"), None) && !decide(Some("0"), Some("1")));
        assert!(decide(Some(" "), Some("1")), "an empty variable says nothing");
    }
}
