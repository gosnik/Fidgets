//! A short, retractable hose for scene dressing and pointer tools.
//!
//! The hose has twelve equal articulated spans. Its endpoints are always
//! pinned; the stored positions are only the eleven joints between them.
use glam::Vec3;

const POINTS: usize = 13;
const SEGMENTS: usize = POINTS - 1;
const GRAVITY: Vec3 = Vec3::new(0., -3., 0.);
const MIN_LENGTH: f32 = 0.24;
const MAX_LENGTH: f32 = 12.;

/// A retractable, lightly sagging hose with fixed world-space endpoints.
#[derive(Clone, Debug)]
pub struct Hose {
    anchor: Vec3,
    tip: Vec3,
    position: [Vec3; POINTS],
    previous: [Vec3; POINTS],
    velocity: [Vec3; POINTS],
    length: f32,
}

impl Hose {
    /// Creates a hose coiled at `anchor`. Call [`step`](Self::step) before
    /// rendering it with a tip position.
    pub fn new(anchor: Vec3) -> Self {
        assert!(anchor.is_finite(), "hose anchor must be finite");
        Self {
            anchor,
            tip: anchor,
            position: [anchor; POINTS],
            previous: [anchor; POINTS],
            velocity: [Vec3::ZERO; POINTS],
            length: MIN_LENGTH,
        }
    }

    /// Advances the articulated hose towards a fixed `tip`.
    ///
    /// The reel extends immediately when necessary to reach a teleported tip,
    /// and retracts smoothly when slack becomes available. `dt` is in seconds.
    pub fn step(&mut self, tip: Vec3, dt: f32) {
        assert!(tip.is_finite(), "hose tip must be finite");
        assert!(
            dt.is_finite() && dt >= 0.,
            "hose timestep must be finite and nonnegative"
        );
        // Bound the simulated interval after a suspend. Integrating a
        // stale wall-clock gap in sixteen large steps destabilizes the reel.
        let dt = dt.min(16. / 120.);
        self.tip = tip;
        self.previous = self.position;
        self.previous[0] = self.anchor;
        self.previous[SEGMENTS] = tip;

        let span = self.anchor.distance(tip);
        // Slack makes a catenary-like bend. The reach term is immediate, so
        // pointer teleports cannot make constraints fight an impossible span.
        let desired = (span * 1.054 + 0.19).clamp(MIN_LENGTH, MAX_LENGTH);
        let reachable = (span * 1.015).min(MAX_LENGTH);
        let reel = 1. - (-dt * 7.).exp();
        self.length = (self.length + (desired - self.length) * reel)
            .max(reachable)
            // The spring reel takes up large loops as the user slides
            // back towards the anchor. Leave a little slack for inertia.
            .min((1.21 * span + 0.29).min(MAX_LENGTH));

        if dt == 0. {
            self.pin_ends();
            self.constrain();
            return;
        }

        // Fixed substeps keep damping and gravity consistent at normal frame
        // rates and prevent a hitch from producing a positional explosion.
        let steps = (dt * 120.).ceil().clamp(1., 16.) as usize;
        let h = dt / steps as f32;
        for _ in 0..steps {
            let before = self.position;
            let drag = (-h * 5.).exp();
            for i in 1..SEGMENTS {
                self.velocity[i] = (self.velocity[i] + GRAVITY * h) * drag;
                self.position[i] += self.velocity[i] * h;
            }
            self.pin_ends();
            for pass in 0..16 {
                // Resist kinks at the ferrules. Use a snapshot to avoid
                // propagating a bend preferentially towards one endpoint.
                if pass < 12 {
                    let p = self.position;
                    for i in 1..SEGMENTS {
                        let chord = (p[i - 1] + p[i + 1]) * 0.5;
                        self.position[i] = p[i].lerp(chord, 0.085);
                    }
                }
                self.constrain();
            }
            for (i, old) in before.iter().enumerate().take(SEGMENTS).skip(1) {
                self.velocity[i] = ((self.position[i] - *old) / h).clamp_length_max(30.);
            }
        }
    }

    /// Returns the thirteen points, interpolated across the last step.
    /// `fraction` is clamped to `0.0..=1.0`.
    pub fn points(&self, fraction: f32) -> [Vec3; POINTS] {
        let t = fraction.clamp(0., 1.);
        let mut points = std::array::from_fn(|i| self.previous[i].lerp(self.position[i], t));
        points[0] = self.anchor;
        points[SEGMENTS] = self.tip;
        points
    }

    fn pin_ends(&mut self) {
        self.position[0] = self.anchor;
        self.position[SEGMENTS] = self.tip;
        self.velocity[0] = Vec3::ZERO;
        self.velocity[SEGMENTS] = Vec3::ZERO;
    }

    fn constrain(&mut self) {
        let rest = self.length / SEGMENTS as f32;
        let fallback = (self.tip - self.anchor).normalize_or_zero();
        for i in 0..SEGMENTS {
            let delta = self.position[i + 1] - self.position[i];
            let direction = delta.try_normalize().unwrap_or_else(|| {
                if fallback == Vec3::ZERO {
                    Vec3::X
                } else {
                    fallback
                }
            });
            let correction = direction * (delta.length() - rest);
            match (i == 0, i + 1 == SEGMENTS) {
                (true, false) => self.position[i + 1] -= correction,
                (false, true) => self.position[i] += correction,
                (false, false) => {
                    self.position[i] += correction * 0.5;
                    self.position[i + 1] -= correction * 0.5;
                }
                (true, true) => {}
            }
        }
        for point in &mut self.position[1..SEGMENTS] {
            point.z = point.z.max(0.);
        }
        self.pin_ends();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoints_stay_pinned_and_interpolation_is_bounded() {
        let anchor = Vec3::new(3.68, 3.76, 1.1);
        let tip = Vec3::new(-4.5, -3.3, 1.);
        let mut hose = Hose::new(anchor);
        hose.step(tip, 1. / 60.);
        let start = hose.points(-4.);
        let end = hose.points(3.);
        assert_eq!(start[0], anchor);
        assert_eq!(start[SEGMENTS], tip);
        assert_eq!(end[0], anchor);
        assert_eq!(end[SEGMENTS], tip);
        assert!(end.into_iter().all(Vec3::is_finite));
    }

    #[test]
    fn settles_to_equal_spans_with_downward_slack() {
        let mut hose = Hose::new(Vec3::new(0., 0., 1.1));
        let tip = Vec3::new(4., 0., 1.);
        for _ in 0..240 {
            hose.step(tip, 1. / 60.);
        }
        let points = hose.points(1.);
        let rest = hose.length / SEGMENTS as f32;
        for pair in points.windows(2) {
            assert!((pair[0].distance(pair[1]) - rest).abs() < 0.015);
        }
        assert!(points[1..SEGMENTS].iter().any(|point| point.y < -0.03));
    }

    #[test]
    fn suspension_does_not_corrupt_the_next_step() {
        let mut hose = Hose::new(Vec3::new(3.68, 3.56, 1.1));
        for dt in [f32::MAX, 1. / 60.] {
            hose.step(Vec3::new(-3.6, -2.475, 1.1), dt);
            assert!(hose.points(0.5).into_iter().all(Vec3::is_finite));
        }
    }

    #[test]
    fn teleports_remain_finite_and_above_the_floor() {
        let mut hose = Hose::new(Vec3::new(3.68, 3.76, 1.1));
        for i in 0..360 {
            let tip = if i % 2 == 0 {
                Vec3::new(-4.5, -3.3, 1.)
            } else {
                Vec3::new(4.5, 4., 1.)
            };
            hose.step(tip, 1. / 60.);
            for point in hose.points(1.) {
                assert!(point.is_finite());
                assert!(point.z >= 0.);
            }
        }
    }
}
