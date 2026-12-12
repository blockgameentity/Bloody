use super::super::swf_bits::Matrix;
use super::super::swf_movie::{Movie, Placed, Sprite};
use super::super::swf_shape::Path;
use super::*;

fn square(id: u16, x: f32, y: f32, side: f32, fill: Fill) -> Shape {
    let s = side;
    Shape {
        id,
        bounds: [x as i32, (x + s) as i32, y as i32, (y + s) as i32],
        fills: vec![fill],
        lines: Vec::new(),
        paths: vec![Path {
            fill0: 0,
            fill1: 1,
            line: 0,
            segs: vec![Seg::Move(x, y), Seg::Line(x + s, y), Seg::Line(x + s, y + s), Seg::Line(x, y + s), Seg::Line(x, y)],
        }],
    }
}

fn at(img: &Image, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * img.width + x) * 4) as usize;
    [img.rgba[i], img.rgba[i + 1], img.rgba[i + 2], img.rgba[i + 3]]
}

#[test]
fn a_square_fills_its_box_with_soft_edges_only_at_the_border() {
    let mut m = Movie::default();
    m.characters.insert(1, Character::Shape(square(1, 0.0, 0.0, 200.0, Fill::Solid([255, 0, 0, 255]))));
    let img = render(&m, 1, 40, 2).unwrap();
    assert_eq!((img.width, img.height), (40, 40));
    assert_eq!(at(&img, 20, 20), [255, 0, 0, 255]);
    assert_eq!(at(&img, 0, 0)[3], 0);
    assert_eq!(at(&img, 2, 20)[3], 255);
}

#[test]
fn a_sprite_mask_clips_the_depths_under_it_and_cxform_tints() {
    let mut m = Movie::default();
    m.characters.insert(1, Character::Shape(square(1, 0.0, 0.0, 200.0, Fill::Solid([255, 255, 255, 255]))));
    m.characters.insert(2, Character::Shape(square(2, 0.0, 0.0, 100.0, Fill::Solid([0, 0, 0, 255]))));
    let placed = |id, clip| Placed { id, matrix: Matrix::IDENTITY, cxform: Cxform::default(), clip_depth: clip, name: None };
    let mut tint = placed(1, None);
    tint.cxform.mul = [1.0, 0.0, 0.0, 1.0];
    let frame = [(1u16, placed(2, Some(2))), (2, tint)].into_iter().collect();
    m.characters.insert(3, Character::Sprite(Sprite { frames: vec![frame], labels: Vec::new() }));
    // The sprite's bounds are the big square; only its masked top-left quarter is drawn, red.
    let img = render(&m, 3, 40, 0).unwrap();
    assert_eq!(at(&img, 5, 5), [255, 0, 0, 255]);
    assert_eq!(at(&img, 30, 30)[3], 0);
}

#[test]
fn a_linear_gradient_runs_across_its_square() {
    let mut m = Movie::default();
    let stops = vec![Stop { ratio: 0, color: [0, 0, 0, 255] }, Stop { ratio: 255, color: [255, 255, 255, 255] }];
    // Gradient square scaled to the 2000-twip shape and centred on it.
    let matrix = Matrix { a: 2000.0 / 32768.0, d: 2000.0 / 32768.0, tx: 1000.0, ty: 1000.0, ..Matrix::IDENTITY };
    m.characters.insert(1, Character::Shape(square(1, 0.0, 0.0, 2000.0, Fill::Linear { matrix, stops })));
    let img = render(&m, 1, 100, 0).unwrap();
    let (l, r) = (at(&img, 5, 50)[0], at(&img, 95, 50)[0]);
    assert!(l < 30 && r > 225, "{l} {r}");
}
