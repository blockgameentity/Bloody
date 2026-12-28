use super::super::cpu_ref;
use super::super::title_font;
use super::*;

fn captured() -> Option<Movie> {
    find_movie(&title_font::movies_dir(&title_font::default_dir()?))
}

/// With the title's `input_icons.gfx` in the user's cache: every `Main_Button_N`
/// renders to ink, and a contact sheet (ascending N, 8 per row, on the title's
/// dark page colour) goes to `target/overlay-renders/input_icons.png`. Skips
/// cleanly without game data.
#[test]
fn every_captured_button_renders_and_a_contact_sheet_is_written() {
    let Some(movie) = captured() else { return };
    let all = buttons(&movie);
    assert!(all.len() >= 30, "{} buttons", all.len());
    sheet(&movie, &all, 96, 72, "input_icons.png");
    let small: Vec<_> = all.iter().copied().filter(|b| b.0 < 30).collect();
    sheet(&movie, &small, 180, 160, "input_icons_sticks.png");
}

#[test]
fn every_mapped_glyph_renders_and_the_cache_round_trips() {
    let Some(base) = title_font::default_dir() else { return };
    let Some(movie) = find_movie(&title_font::movies_dir(&base)) else { return };
    let have = buttons(&movie);
    for &(n, name) in XBOX_MAP {
        assert!(have.iter().any(|b| b.0 == n), "Main_Button_{n} ({name}) missing");
    }
    // A scratch copy of the movies so the user's cache is not written by a test.
    let tmp = std::env::temp_dir().join(format!("title-glyphs-{}", std::process::id()));
    let movies = title_font::movies_dir(&tmp);
    std::fs::create_dir_all(&movies).unwrap();
    for e in std::fs::read_dir(title_font::movies_dir(&base)).unwrap().flatten() {
        std::fs::copy(e.path(), movies.join(e.file_name())).unwrap();
    }
    let first = cached_sprites(&tmp, 48);
    assert_eq!(first.len(), XBOX_MAP.len());
    let second = cached_sprites(&tmp, 48);
    assert_eq!(first, second);
    std::fs::remove_dir_all(&tmp).unwrap();
}

fn sheet(movie: &Movie, all: &[(u32, u16)], cell: u32, size: u32, name: &str) {
    let cols = 8u32;
    let rows = (all.len() as u32).div_ceil(cols);
    let (w, h) = (cols * cell, rows * cell);
    let mut sheet = cpu_ref::flat(w, h, [0x20, 0x20, 0x29, 255]);
    for (i, &(n, _)) in all.iter().enumerate() {
        let img = render_button(movie, n, size).unwrap_or_else(|| panic!("Main_Button_{n} does not render"));
        let ink = img.rgba.as_chunks::<4>().0.iter().filter(|p| p[3] > 128).count();
        assert!(ink > 50, "Main_Button_{n} has {ink} inked px");
        let (cx, cy) = ((i as u32 % cols) * cell + 12, (i as u32 / cols) * cell + 12);
        for y in 0..img.height.min(cell - 12) {
            for x in 0..img.width.min(cell - 12) {
                let s = ((y * img.width + x) * 4) as usize;
                let d = (((cy + y) * w + cx + x) * 4) as usize;
                let a = f32::from(img.rgba[s + 3]) / 255.0;
                for k in 0..3 {
                    sheet[d + k] = (f32::from(img.rgba[s + k]) * a + f32::from(sheet[d + k]) * (1.0 - a)) as u8;
                }
            }
        }
    }
    let path = cpu_ref::render_dir().join(name);
    cpu_ref::write_png(&path, w, h, &sheet).unwrap();
    println!("contact sheet: {} ({:?})", path.display(), all.iter().map(|b| b.0).collect::<Vec<_>>());
}
