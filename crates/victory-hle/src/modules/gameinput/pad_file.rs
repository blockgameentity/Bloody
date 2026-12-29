//! `VICTORY_PAD_FILE=<file>`: a scripted pad a driver outside the process
//! steers by appending lines while the title runs, one button per line,
//! `<BUTTON> [<hold seconds> [<after seconds>]]` (`A`, `MENU`, `DOWN`, ...,
//! as `VICTORY_PAD` names them; 0.5 s held by default). `VICTORY_PAD` is a
//! script on a clock, so a run that boots slowly (a loaded machine) misses
//! its screens; this one is pressed after looking at the picture. Lines
//! already in the file when the run starts are skipped; it is read at most
//! every 50 ms.
#![cfg_attr(windows, allow(dead_code))]

use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

struct Press {
    from: Instant,
    to: Instant,
    bit: u32,
}

struct Live {
    path: std::path::PathBuf,
    at: u64,
    rest: String,
    checked: Instant,
    held: Vec<Press>,
}

static LIVE: Mutex<Option<Live>> = Mutex::new(None);
/// 0 = uninitialized, 1 = disabled (`VICTORY_PAD_FILE` unset), 2 = enabled.
static STATE: AtomicU8 = AtomicU8::new(0);

#[cold]
fn init_state() -> u8 {
    let mut guard = LIVE.lock();
    let cur = STATE.load(Ordering::Acquire);
    if cur != 0 {
        return cur;
    }
    let Some(path) = std::env::var_os("VICTORY_PAD_FILE") else {
        STATE.store(1, Ordering::Release);
        return 1;
    };
    tracing::info!(file = %std::path::Path::new(&path).display(), "pad presses are read from a file as it grows (VICTORY_PAD_FILE)");
    let at = std::fs::metadata(&path).map_or(0, |m| m.len());
    *guard = Some(Live {
        path: path.into(),
        at,
        rest: String::new(),
        checked: Instant::now(),
        held: Vec::new(),
    });
    STATE.store(2, Ordering::Release);
    2
}

fn button(name: &str) -> Option<u32> {
    use super::{A, B, DOWN, LEFT, LEFT_SHOULDER, MENU, RIGHT, RIGHT_SHOULDER, UP, VIEW, X, Y};
    Some(match name.to_ascii_uppercase().as_str() {
        "A" => A,
        "B" => B,
        "X" => X,
        "Y" => Y,
        "MENU" | "START" => MENU,
        "VIEW" | "BACK" => VIEW,
        "UP" => UP,
        "DOWN" => DOWN,
        "LEFT" => LEFT,
        "RIGHT" => RIGHT,
        "LB" => LEFT_SHOULDER,
        "RB" => RIGHT_SHOULDER,
        _ => return None,
    })
}

fn line(text: &str, read: Instant) -> Option<Press> {
    let mut words = text.split_whitespace();
    let bit = button(words.next()?)?;
    let mut seconds = || {
        words
            .next()
            .and_then(|w| w.parse::<f64>().ok())
            .and_then(|s| Duration::try_from_secs_f64(s).ok())
    };
    let hold = seconds()
        .unwrap_or(Duration::from_millis(500))
        .min(Duration::from_secs(60));
    let after = seconds().unwrap_or_default().min(Duration::from_secs(600));
    Some(Press {
        from: read + after,
        to: read + after + hold,
        bit,
    })
}

/// The buttons the file holds down now (0 when `VICTORY_PAD_FILE` is unset).
pub(super) fn buttons() -> u32 {
    let state = STATE.load(Ordering::Relaxed);
    if state == 1 {
        return 0;
    }
    if state == 0 && init_state() == 1 {
        return 0;
    }
    let mut guard = LIVE.lock();
    let Some(live) = guard.as_mut() else { return 0 };
    let now = Instant::now();
    if now.duration_since(live.checked) >= Duration::from_millis(50) {
        live.checked = now;
        if let Ok(mut file) = std::fs::File::open(&live.path) {
            let len = file.metadata().map_or(0, |m| m.len());
            if len < live.at {
                live.at = 0;
                live.rest.clear();
            }
            if len > live.at && file.seek(SeekFrom::Start(live.at)).is_ok() {
                let mut bytes = Vec::new();
                if let Ok(n) = file.read_to_end(&mut bytes) {
                    live.at += n as u64;
                    live.rest.push_str(&String::from_utf8_lossy(&bytes));
                    if let Some(end) = live.rest.rfind('\n') {
                        let lines: String = live.rest.drain(..=end).collect();
                        live.held.extend(lines.lines().filter_map(|l| line(l, now)));
                    }
                }
            }
        }
    }
    live.held.retain(|p| now < p.to);
    live.held
        .iter()
        .filter(|p| p.from <= now)
        .fold(0, |bits, p| bits | p.bit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines() {
        let t = Instant::now();
        let p = line("A", t).unwrap();
        assert_eq!(
            (p.bit, p.to - p.from),
            (super::super::A, Duration::from_millis(500))
        );
        let p = line("menu 1.5 2", t).unwrap();
        assert_eq!(
            (p.bit, p.from - t, p.to - p.from),
            (
                super::super::MENU,
                Duration::from_secs(2),
                Duration::from_millis(1500)
            )
        );
        assert!(line("nope", t).is_none());
    }
}
