//! Geometric screen coverage before depth, face culling, viewport and scissor.
type Point = [f64; 4];

fn distance([x, y, z, w]: Point, plane: usize) -> f64 {
    [w + x, w - x, w + y, w - y, z, w - z][plane]
}

/// Clip in homogeneous coordinates before dividing by w. A large x/w at a
/// vertex behind the camera says little about the projected triangle.
pub(super) fn footprint(tri: [[f32; 4]; 3]) -> Option<(f64, f64)> {
    if !tri.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    let mut polygon: Vec<Point> = tri.into_iter().map(|p| p.map(f64::from)).collect();
    let mut next = Vec::with_capacity(9);
    for plane in 0..6 {
        let Some(mut a) = polygon.last().copied() else { return Some((0.0, 0.0)) };
        let mut da = distance(a, plane);
        for &b in &polygon {
            let db = distance(b, plane);
            if (da < 0.0) != (db < 0.0) {
                let t = da / (da - db);
                next.push(std::array::from_fn(|i| a[i] + t * (b[i] - a[i])));
            }
            if db >= 0.0 {
                next.push(b);
            }
            (a, da) = (b, db);
        }
        std::mem::swap(&mut polygon, &mut next);
        next.clear();
    }
    if polygon.len() < 3 {
        return Some((0.0, 0.0));
    }
    if polygon.iter().any(|p| p[3] <= 0.0) {
        return None;
    }
    let twice_area: f64 = polygon.iter().zip(polygon.iter().cycle().skip(1))
        .map(|(a, b)| (a[0] * b[1] - a[1] * b[0]) / (a[3] * b[3])).sum();
    // A fan of thin triangles can span the screen without any one of
    // them reaching the area threshold. Ignore zero-area primitives.
    let area = twice_area.abs() / 8.0;
    let (left, right) = polygon.iter().map(|p| p[0] / p[3])
        .fold((1.0_f64, -1.0_f64), |(l, r), x| (l.min(x), r.max(x)));
    Some((area, if area > 0.0 { (right - left) * 0.5 } else { 0.0 }))
}

#[test]
fn clips_before_projecting_and_rejects_nonfinite_positions() {
    let coverage = |tri| footprint(tri).map(|p| p.0);
    let a = [-1., -1., 0.5, 1.];
    let b = [1., -1., 0.5, 1.];
    assert_eq!(coverage([a, b, [0., 1., 0.5, 1.]]), Some(0.5));
    assert_eq!(coverage([a, b, [0., 1., -0.5, 1.]]), Some(0.375));
    assert_eq!(coverage([[0., 100., 1., 0.001]; 3]), Some(0.0));
    assert_eq!(coverage([a, b, [f32::NAN; 4]]), None);
    assert_eq!(coverage([a, [3., -1., 0.5, 1.], [-1., 3., 0.5, 1.]]), Some(1.0));
}

#[test]
fn thin_streaks_retain_their_clipped_width() {
    let edge = [[-4., 0., 0.5, 1.], [4., 0., 0.5, 1.]];
    let (area, width) = footprint([edge[0], edge[1], [0., 0.001, 0.5, 1.]]).unwrap();
    assert!(area > 0.0 && area < 0.001);
    assert_eq!(width, 1.0);
    assert_eq!(footprint([edge[0], edge[1], [0., 0., 0.5, 1.]]), Some((0., 0.)));
}
