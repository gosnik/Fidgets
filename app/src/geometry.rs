//! Poses, rays and the orbit camera, after `scene_math.hpp` and
//! `orbit_camera.hpp`. Z points up.

use fidgets_physics::cpu::{PointerRay, Quat, Shape, Vec3};
use glam::Mat4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub position: Vec3,
    pub rotation: Quat,
}

impl Default for Pose {
    fn default() -> Self {
        Self { position: Vec3::ZERO, rotation: Quat::IDENTITY }
    }
}

/// Rounds like the archived sources, unlike the vectorized operators.
pub fn rotate(q: Quat, p: Vec3) -> Vec3 {
    let u = Vec3::new(q.x, q.y, q.z);
    let t = u.cross(p) * 2.0;
    p + t * q.w + u.cross(t)
}

/// The product, rounded like in the archived sources.
pub fn mul(a: Quat, b: Quat) -> Quat {
    Quat::from_xyzw(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    )
}

/// Nearest body on a ray, and the hit in its coordinates.
pub fn pick_body(
    ray: PointerRay,
    bodies: impl Iterator<Item = (usize, Shape, Vec3, Pose)>,
) -> Option<(usize, Vec3)> {
    let length = ray.direction.length();
    if !(length > 1e-4 && length.is_finite()) {
        return None;
    }
    let direction = ray.direction / length;
    let mut nearest = (f32::INFINITY, None);
    for (body, shape, size, pose) in bodies {
        let back = pose.rotation.conjugate();
        let origin = rotate(back, ray.origin - pose.position);
        let direction = rotate(back, direction);
        let distance = match shape {
            Shape::Sphere => hit_sphere(origin, direction, size.x * 0.5),
            Shape::Box => hit_box(origin, direction, size * 0.5),
        };
        if let Some(t) = distance.filter(|t| *t < nearest.0) {
            nearest = (t, Some((body, origin + direction * t)));
        }
    }
    nearest.1
}

fn hit_sphere(origin: Vec3, direction: Vec3, radius: f32) -> Option<f32> {
    let b = origin.dot(direction);
    let discriminant = b * b - (origin.length_squared() - radius * radius);
    if discriminant < 0.0 {
        return None;
    }
    let root = discriminant.sqrt();
    [-b - root, -b + root].into_iter().find(|t| *t >= 0.0)
}

fn hit_box(origin: Vec3, direction: Vec3, half: Vec3) -> Option<f32> {
    let (mut enter, mut exit) = (0.0_f32, f32::INFINITY);
    for axis in 0..3 {
        let (o, d, h) = (origin[axis], direction[axis], half[axis]);
        if d.abs() < 1e-6 {
            if o.abs() > h {
                return None;
            }
            continue;
        }
        let inverse = 1.0 / d;
        let (a, b) = ((-h - o) * inverse, (h - o) * inverse);
        enter = enter.max(a.min(b));
        exit = exit.min(a.max(b));
    }
    (enter <= exit).then_some(enter)
}

/// Turns Z towards a direction.
pub fn rotation_from_z(direction: Vec3) -> Quat {
    let d = direction.normalize_or_zero();
    if d.z < -0.99999 {
        return Quat::from_xyzw(1.0, 0.0, 0.0, 0.0);
    }
    let scale = 1.0 / (d.x * d.x + d.y * d.y + (1.0 + d.z) * (1.0 + d.z)).sqrt();
    Quat::from_xyzw(-d.y * scale, d.x * scale, 0.0, (1.0 + d.z) * scale)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub max_distance: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::new(0.0, 0.0, 1.1),
            yaw: -1.0,
            pitch: 0.5,
            distance: 10.5,
            max_distance: 22.0,
        }
    }
}

impl OrbitCamera {
    pub const MIN_DISTANCE: f32 = 4.0;
    pub const PITCH: std::ops::RangeInclusive<f32> = 0.08..=1.45;

    pub fn eye(&self) -> Vec3 {
        let (yaw, pitch) = (self.yaw.sin_cos(), self.pitch.sin_cos());
        self.target + Vec3::new(yaw.1 * pitch.1, yaw.0 * pitch.1, pitch.0) * self.distance
    }

    /// Follow a drag in points.
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.007;
        self.pitch = (self.pitch + dy * 0.007).clamp(*Self::PITCH.start(), *Self::PITCH.end());
    }

    pub fn zoom(&mut self, wheel: f32) {
        let distance = self.distance * (-wheel * 0.12).exp();
        self.distance = distance.clamp(Self::MIN_DISTANCE, self.max_distance);
    }

    /// The narrower side of the view spans 45 degrees.
    fn slope(aspect: f32) -> f32 {
        std::f32::consts::FRAC_PI_8.tan() / aspect.min(1.0)
    }

    pub fn view_projection(&self, aspect: f32) -> Mat4 {
        let fov = 2.0 * Self::slope(aspect).atan();
        let projection = Mat4::perspective_rh(fov, aspect, 0.1, 100.0);
        projection * Mat4::look_at_rh(self.eye(), self.target, Vec3::Z)
    }

    /// Ray through a point of the view, whose sides are at -1 and 1 with Y up.
    pub fn ray(&self, x: f32, y: f32, aspect: f32) -> PointerRay {
        let eye = self.eye();
        let forward = (self.target - eye).normalize();
        let right = forward.cross(Vec3::Z).normalize();
        let up = right.cross(forward);
        let slope = Self::slope(aspect);
        let direction = forward + right * (x * aspect * slope) + up * (y * slope);
        PointerRay::new(eye, direction.normalize())
    }
}
