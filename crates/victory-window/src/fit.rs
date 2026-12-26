//! The first size of a window that shows a given output size.

/// `output` whole when it fits into `monitor`, else scaled down to fit with its
/// aspect kept. A monitor of unknown size (a zero side) limits nothing.
pub fn fit(output: (u32, u32), monitor: (u32, u32)) -> (u32, u32) {
    let ((w, h), (mw, mh)) = (output, monitor);
    if mw == 0 || mh == 0 || (w <= mw && h <= mh) {
        return output;
    }
    let scale = (f64::from(mw) / f64::from(w)).min(f64::from(mh) / f64::from(h));
    let side = |v: u32| ((f64::from(v) * scale).round() as u32).max(1);
    (side(w), side(h))
}

/// The monitor to fit into when none is the primary one (Wayland names none and
/// says where a window went only after it is open): the one that shows the
/// output largest. Each entry is a size in pixels and a scale factor.
pub fn best(output: (u32, u32), monitors: impl Iterator<Item = ((u32, u32), f64)>) -> Option<((u32, u32), f64)> {
    monitors
        .filter(|((w, h), _)| *w > 0 && *h > 0)
        .max_by_key(|(size, _)| u64::from(fit(output, *size).0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_output_that_fits_is_whole_and_a_larger_one_keeps_its_aspect() {
        let wide = (3440, 1440);
        assert_eq!(fit(wide, (3440, 1440)), wide);
        assert_eq!(fit(wide, (3840, 2160)), wide);
        assert_eq!(fit(wide, (0, 0)), wide);
        assert_eq!(fit(wide, (2560, 1440)), (2560, 1072));
        assert_eq!(fit(wide, (1920, 1080)), (1920, 804));
        // Limited by the height.
        assert_eq!(fit((3840, 2160), (3440, 1440)), (2560, 1440));
    }

    #[test]
    fn the_monitor_that_shows_it_largest_is_taken() {
        let list = [((1920, 1080), 1.0), ((3440, 1440), 1.0), ((0, 0), 1.0), ((2560, 1440), 2.0)];
        assert_eq!(best((3440, 1440), list.into_iter()), Some(((3440, 1440), 1.0)));
        assert_eq!(best((3440, 1440), std::iter::empty()), None);
    }
}
