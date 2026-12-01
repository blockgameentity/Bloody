//! Which frames a `--screenshot` argument asks for, and how one is written.
//!
//! The harness passes `VICTORY_SCREENSHOT` to the child, so this is the child's
//! side of the decision: the argument's shape, whether *this* frame is wanted,
//! and the file a wanted frame lands in. A frame's numbers cannot say a shader
//! is wrong or a texture is the wrong format; an image can, which is why the
//! capture is written where a run can be looked at and never silently dropped.

use std::path::{Path, PathBuf};

use victory_vulkan::png::rgba_png;

/// Which frames a `--screenshot` argument asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Which {
    /// Nothing is captured: the flag is absent, or its value is empty.
    None,
    /// One frame, then never again (`--screenshot 17`).
    Only(u64),
    /// Every presented frame (`--screenshot all`).
    All,
    /// Every n-th frame, counting from zero (`--screenshot every:25`): frame 0,
    /// 25, 50, ...
    EveryNth(u64),
}

/// The flag's value, as a decision. The shapes are `""`, `all`, a frame number
/// and `every:N`; `Err` names the shape that was wanted. An invalid value is
/// never quietly treated as `None`: a run asked for pictures and got none is a
/// run whose pictures are missing for no stated reason.
pub fn parse(value: &str) -> Result<Which, String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Ok(Which::None);
    }
    if trimmed.eq_ignore_ascii_case("all") {
        return Ok(Which::All);
    }
    if let Some(count) = trimmed
        .strip_prefix("every:")
        .or_else(|| trimmed.strip_prefix("EVERY:"))
    {
        let count = count.trim();
        let every: u64 = count
            .parse()
            .map_err(|_| format!("--screenshot every:N wants a whole frame count, not `{count}`"))?;
        if every == 0 {
            return Err("--screenshot every:N wants N >= 1, not 0".to_owned());
        }
        return Ok(Which::EveryNth(every));
    }
    trimmed
        .parse::<u64>()
        .map(Which::Only)
        .map_err(|_| {
            format!(
                "--screenshot wants `all`, a frame number or `every:N`, not `{trimmed}`"
            )
        })
}

/// Whether this frame is wanted. `Which::Only` fires exactly once.
pub fn wants(which: &Which, frame: u64) -> bool {
    match *which {
        Which::None => false,
        Which::Only(only) => frame == only,
        Which::All => true,
        // `parse` refuses `every:0`; a zero that got here some other way
        // would divide by zero, so it is answered rather than trusted.
        Which::EveryNth(every) => every != 0 && frame % every == 0,
    }
}

/// The file a frame is written to, `<dir>/frame-<n>.png`, making `dir` first.
pub fn path_for(dir: &Path, frame: u64) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    Ok(dir.join(format!("frame-{frame}.png")))
}

/// Writes one frame and says where. A frame that could not be written is an
/// error naming the frame and the reason: a capture that silently did not
/// happen is worse than one that failed loudly.
pub fn write(
    dir: &Path,
    frame: u64,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<PathBuf, String> {
    // A frame can arrive before the surface has a size; there is nothing in it
    // to look at, so it is refused rather than encoded as a header alone.
    if width == 0 || height == 0 {
        return Err(format!(
            "frame {frame}: a {width}x{height} frame has no pixels to write"
        ));
    }
    let need = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| format!("frame {frame}: a {width}x{height} frame is too large to index"))?;
    if rgba.len() < need {
        return Err(format!(
            "frame {frame}: {width}x{height} RGBA wants {need} bytes, got {}",
            rgba.len()
        ));
    }
    // Anything past the last row is not this frame's pixels.
    let pixels = &rgba[..need];
    let path = path_for(dir, frame).map_err(|why| {
        format!("frame {frame}: cannot make {}: {why}", dir.display())
    })?;
    std::fs::write(&path, rgba_png(width, height, pixels))
        .map_err(|why| format!("frame {frame}: cannot write {}: {why}", path.display()))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each shape the flag may carry, and the empty value, which asks for none.
    #[test]
    fn the_four_shapes_parse() {
        assert_eq!(parse("").unwrap(), Which::None);
        assert_eq!(parse("all").unwrap(), Which::All);
        assert_eq!(parse("17").unwrap(), Which::Only(17));
        assert_eq!(parse("every:25").unwrap(), Which::EveryNth(25));
        assert_eq!(parse("  17  ").unwrap(), Which::Only(17));
        assert_eq!(parse("ALL").unwrap(), Which::All);
        assert_eq!(parse("every:0"), Err("--screenshot every:N wants N >= 1, not 0".to_owned()));
    }

    /// A value of the wrong shape is an error naming the shape, not `None`.
    #[test]
    fn a_bad_value_names_the_shape() {
        let why = parse("sometimes").unwrap_err();
        assert!(why.contains("`all`, a frame number or `every:N`"), "{why}");
        assert!(why.contains("sometimes"), "{why}");
        assert!(parse("every:").is_err());
        assert!(parse("every:many").is_err());
        assert!(parse("-3").is_err());
    }

    /// `Only` fires for its frame and for no other: once, however long the run.
    #[test]
    fn only_fires_exactly_once() {
        let which = parse("3").unwrap();
        let fired: Vec<u64> = (0..10).filter(|f| wants(&which, *f)).collect();
        assert_eq!(fired, vec![3]);
        assert!(!wants(&Which::None, 0));
        assert!(wants(&Which::All, 0) && wants(&Which::All, 12345));
        assert!(wants(&Which::EveryNth(25), 0));
        assert!(!wants(&Which::EveryNth(25), 24));
        assert!(wants(&Which::EveryNth(25), 50));
        assert!(!wants(&Which::EveryNth(0), 0));
    }

    /// A zero-sized frame is an error, not a panic: a capture before the
    /// surface has a size reaches this.
    #[test]
    fn a_zero_size_frame_is_an_error() {
        let dir = std::env::temp_dir().join(format!("victory-shot-zero-{}", std::process::id()));
        assert!(write(&dir, 0, 0, 0, &[]).is_err());
        assert!(write(&dir, 0, 2, 0, &[255u8; 8]).is_err());
        // A buffer too small for the size it claims is refused as well.
        let why = write(&dir, 0, 2, 2, &[255u8; 4]).unwrap_err();
        assert!(why.contains("wants 16 bytes, got 4"), "{why}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A real frame is written where the run can find it.
    #[test]
    fn a_frame_lands_at_its_path() {
        let dir = std::env::temp_dir().join(format!("victory-shot-ok-{}", std::process::id()));
        let path = write(&dir, 7, 2, 2, &[255u8; 16]).unwrap();
        assert_eq!(path, dir.join("frame-7.png"));
        assert!(path.starts_with(&dir));
        let png = std::fs::read(&path).unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
