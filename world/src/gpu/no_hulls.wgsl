// In place of hulls.wgsl, for worlds without hulls.

fn touch_any(a: Solid, b: Solid, reach: f32, closing: f32) -> Manifold { return touch(a, b, reach, closing); }
fn apart_any(a: Solid, b: Solid) -> Apart { return apart(a, b); }
