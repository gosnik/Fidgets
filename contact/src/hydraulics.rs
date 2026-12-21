//! Steady flow in small networks of resistive pipes. The inlet has unit
//! pressure and all outlets vent to zero. Positive conductances determine
//! flow by Q = C (P_a - P_b). Supply each undirected edge exactly once.
#[derive(Clone, Copy, Debug)]
pub struct Pipe {
    pub ends: [usize; 2],
    pub conductance: f32,
}
impl Pipe {
    fn validate(self, n: usize) {
        assert!(
            self.ends.iter().all(|&i| i < n),
            "pipe endpoint outside network"
        );
        assert!(
            self.conductance.is_finite() && self.conductance >= 0.,
            "invalid pipe conductance"
        );
    }
    /// Signed flow from the first endpoint to the second.
    ///
    /// # Panics
    /// Both endpoints must index finite pressures. Conductance must be finite
    /// and nonnegative.
    pub fn flow(self, pressures: &[f32]) -> f32 {
        self.validate(pressures.len());
        assert!(self.ends.iter().all(|&i| pressures[i].is_finite()));
        (pressures[self.ends[0]] - pressures[self.ends[1]]) * self.conductance
    }
}

/// A rotor with inertia and linear drag. Speed follows the commanded
/// angular velocity with the given time constant. Motion is integrated
/// analytically so a low frame rate cannot reverse a coasting rotor.
#[derive(Clone, Copy, Debug, Default)]
pub struct Rotor {
    speed: f32,
    angle: f32,
    travel: f32,
    drive_start_speed: f32,
    drive_target: f32,
    drive_time_constant: f32,
    drive_dt: f32,
}

impl Rotor {
    pub fn at_speed(speed: f32) -> Self {
        assert!(speed.is_finite());
        Self {
            speed,
            ..Self::default()
        }
    }

    pub fn speed(&self) -> f32 {
        self.speed
    }

    /// Advance under constant drive. Speeds are radians per second.
    pub fn drive(&mut self, target: f32, time_constant: f32, dt: f32) {
        assert!(target.is_finite() && time_constant.is_finite() && time_constant > 0.);
        assert!(dt.is_finite() && dt >= 0.);
        self.drive_start_speed = self.speed;
        self.drive_target = target;
        self.drive_time_constant = time_constant;
        self.drive_dt = dt;
        let response = -(-dt / time_constant).exp_m1();
        let change = (target - self.speed) * response;
        self.travel = target * dt - change * time_constant;
        self.angle = (self.angle + self.travel).rem_euclid(std::f32::consts::TAU);
        self.speed += change;
    }

    /// Interpolate the last turn, including crossings of the zero mark.
    pub fn angle(&self, fraction: f32) -> f32 {
        self.angle - self.travel * (1. - fraction.clamp(0., 1.))
    }

    /// Unsigned double-acting piston travel during the most recent drive,
    /// in crank radii, for a piston positioned at `cos(angle)`.
    ///
    /// This is evaluated on demand, so [`drive`](Self::drive) does not pay for
    /// the trigonometry when no piston travel is needed.
    pub fn piston_travel(&self) -> f32 {
        let start = self.angle - self.travel;
        let end = self.angle;
        let mut distance = cosine_travel(start, end);

        // The first-order response can change direction at most once. Split
        // the path at that point so its signed motion cannot cancel.
        if self.drive_start_speed * self.drive_target < 0. {
            let delta = self.drive_start_speed - self.drive_target;
            let decay_at_turn = -self.drive_target / delta;
            let turn_time = -self.drive_time_constant * decay_at_turn.ln();
            if turn_time > 0. && turn_time < self.drive_dt {
                let turn = start
                    + self.drive_target * turn_time
                    + delta * self.drive_time_constant * (1. - decay_at_turn);
                distance = cosine_travel(start, turn) + cosine_travel(turn, end);
            }
        }
        distance
    }
}

/// Total variation of `cos(angle)` between two angles.
fn cosine_travel(a: f32, b: f32) -> f32 {
    fn primitive(angle: f32) -> f32 {
        let half_turns = (angle / std::f32::consts::PI).floor();
        let remainder = angle - half_turns * std::f32::consts::PI;
        2. * half_turns + 1. - remainder.cos()
    }
    (primitive(b) - primitive(a)).abs()
}

/// A hydraulic level during one step. Before the inlet opens the contents
/// drain, possibly to empty. After opening, inflow and demand act together.
/// All times here are fractions of the step, including the arrival time.
#[derive(Clone, Copy, Debug, Default)]
pub struct FillTrace {
    start: f32,
    arrival: f32,
    drain: f32,
    gain: f32,
}

impl FillTrace {
    /// Build a trace in fractions of capacity. `drain` and `gain` are the
    /// changes over a whole step at each rate. Net gain may be negative.
    pub fn new(start: f32, arrival: f32, drain: f32, gain: f32) -> Self {
        assert!((0.0..=1.).contains(&start) && (0.0..=1.).contains(&arrival));
        assert!(drain.is_finite() && drain >= 0. && gain.is_finite());
        Self {
            start,
            arrival,
            drain,
            gain,
        }
    }

    /// Retained fraction, with the empty and full stops applied in order.
    pub fn sample(self, fraction: f32) -> f32 {
        let t = fraction.clamp(0., 1.);
        let left = (self.start - self.drain * t.min(self.arrival)).max(0.);
        (left + self.gain * (t - self.arrival).max(0.)).clamp(0., 1.)
    }

    /// When a rising front reaches the far end. A previously full but
    /// disconnected segment must refill what drained before reconnection.
    pub fn full_at(self) -> Option<f32> {
        let remaining = 1. - self.sample(self.arrival);
        if self.gain < 0. || self.sample(1.) < 1. {
            None
        } else if remaining == 0. {
            Some(self.arrival)
        } else {
            Some((self.arrival + remaining / self.gain).min(1.))
        }
    }
}

/// A finite receiver for integrating steady hydraulic flow over time.
///
/// `capacity` and the rates passed to [`advance`](Self::advance) use the same
/// volume units. A new reservoir is empty. Its [`fraction`](Self::fraction)
/// is consequently suitable for a normalized arcade gauge, while `advance`
/// returns the volume which could not be retained because the receiver filled.
#[derive(Clone, Copy, Debug)]
pub struct Reservoir {
    capacity: f32,
    volume: f32,
}

impl Reservoir {
    /// Creates an empty reservoir with a strictly positive finite capacity.
    ///
    /// # Panics
    /// `capacity` must be finite and positive.
    pub fn new(capacity: f32) -> Self {
        assert!(
            capacity.is_finite() && capacity > 0.,
            "reservoir capacity must be finite and positive"
        );
        Self {
            capacity,
            volume: 0.,
        }
    }

    /// The retained volume, normalized to the range `0.0..=1.0`.
    pub fn fraction(&self) -> f32 {
        self.volume / self.capacity
    }

    /// Drain until water arrives, then switch to the supplied rates.
    /// `arrival` is a fraction of the step. Use `1.0` for a dry interval.
    /// The returned trace can be sampled without mutating the reservoir.
    pub fn advance_after(
        &mut self,
        arrival: f32,
        dry_drain: f32,
        inflow: f32,
        wet_drain: f32,
        dt: f32,
    ) -> FillTrace {
        let trace = FillTrace::new(
            self.fraction(),
            arrival,
            dry_drain * dt / self.capacity,
            (inflow - wet_drain) * dt / self.capacity,
        );
        self.advance(0., dry_drain, dt * arrival);
        self.advance(inflow, wet_drain, dt * (1. - arrival));
        trace
    }

    /// Integrates nonnegative inflow and drain rates for `dt` seconds.
    ///
    /// Draining an empty receiver leaves it empty. Filling a full receiver
    /// leaves it full and returns the excess volume from this timestep.
    ///
    /// # Panics
    /// Rates and `dt` must be finite and nonnegative.
    pub fn advance(&mut self, inflow: f32, drain: f32, dt: f32) -> f32 {
        assert!(
            inflow.is_finite() && drain.is_finite() && dt.is_finite(),
            "reservoir inputs must be finite"
        );
        assert!(
            inflow >= 0. && drain >= 0. && dt >= 0.,
            "reservoir rates and timestep must be nonnegative"
        );
        let attempted = self.volume + (inflow - drain) * dt;
        let overflow = (attempted - self.capacity).max(0.);
        self.volume = attempted.clamp(0., self.capacity);
        overflow
    }
}

/// One pressure per node, indexed as in `outlets` (total conductance to
/// ambient at each node). Isolated subgraphs have zero gauge pressure.
/// Solve after a topology or valve change, outside the integration loop.
/// Intended for tens of nodes. Storage is quadratic and work is cubic.
///
/// # Panics
/// The inlet and pipe endpoints must be valid node indices. All outlet
/// and pipe conductances must be finite and nonnegative.
pub fn pressures(inlet: usize, outlets: &[f32], pipes: &[Pipe]) -> Vec<f32> {
    let n = outlets.len();
    assert!(inlet < n);
    let mut rows = vec![vec![0_f64; n + 1]; n];
    for (i, &load) in outlets.iter().enumerate() {
        assert!(load.is_finite() && load >= 0.);
        rows[i][i] = load as f64;
    }
    for &pipe in pipes {
        pipe.validate(n);
        let [a, b] = pipe.ends;
        let c = pipe.conductance as f64;
        rows[a][a] += c;
        rows[b][b] += c;
        rows[a][b] -= c;
        rows[b][a] -= c;
    }
    // Pin the source, then eliminate. Each reachable component now has
    // a fixed boundary value. Floating components have a zero RHS.
    rows[inlet].fill(0.);
    rows[inlet][inlet] = 1.;
    rows[inlet][n] = 1.;
    for i in 0..n {
        let (head, tail) = rows.split_at_mut(i + 1);
        let pivot = &head[i];
        if pivot[i] == 0. {
            continue;
        }
        for row in tail {
            if row[i] == 0. {
                continue;
            }
            let ratio = row[i] / pivot[i];
            for j in i + 1..=n {
                row[j] -= ratio * pivot[j];
            }
        }
    }
    let mut p = vec![0.; n];
    for i in (0..n).rev() {
        if rows[i][i] == 0. {
            continue;
        }
        let rhs = rows[i][n] - (i + 1..n).map(|j| rows[i][j] * p[j]).sum::<f64>();
        p[i] = (rhs / rows[i][i]).clamp(0., 1.);
    }
    p.into_iter().map(|v| v as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[should_panic(expected = "pipe endpoint outside network")]
    fn invalid_port_is_rejected_before_assembly() {
        pressures(0, &[0.], &[pipe(0, 1)]);
    }
    #[test]
    #[should_panic(expected = "invalid pipe conductance")]
    fn flow_rejects_invalid_conductance() {
        Pipe {
            ends: [0, 1],
            conductance: f32::NAN,
        }
        .flow(&[1., 0.]);
    }
    fn pipe(a: usize, b: usize) -> Pipe {
        Pipe {
            ends: [a, b],
            conductance: 1.,
        }
    }
    #[test]
    fn fork_conserves_flow_and_open_leak_reduces_delivery() {
        let pipes = [pipe(2, 1), pipe(1, 0), pipe(1, 3)];
        let tight = pressures(2, &[1., 0., 0., 0.], &pipes);
        let leak = pressures(2, &[1., 0., 0., 1.], &pipes);
        assert!((tight[0] - 1. / 3.).abs() < 1e-6);
        assert_eq!(leak, vec![0.25, 0.5, 1., 0.25]);
        assert_eq!(
            pipes[0].flow(&leak),
            pipes[1].flow(&leak) + pipes[2].flow(&leak)
        );
        assert!(leak[0] < tight[0]);
    }
    #[test]
    fn closed_valve_isolates_free_loop_and_dead_end_holds_pressure() {
        let p = pressures(
            1,
            &[0.; 5],
            &[
                pipe(1, 0),
                Pipe {
                    ends: [0, 2],
                    conductance: 0.,
                },
                pipe(2, 3),
                pipe(3, 4),
                pipe(4, 2),
            ],
        );
        assert_eq!(p, vec![1., 1., 0., 0., 0.]);
    }
    #[test]
    fn an_empty_interval_cannot_borrow_from_a_later_inflow() {
        let mut tank = Reservoir::new(2.);
        tank.advance(0.5, 0., 1.);
        let trace = tank.advance_after(0.5, 2., 10., 2., 1.);
        assert_eq!(trace.sample(0.), 0.25);
        assert_eq!(trace.sample(0.375), 0.);
        assert_eq!(trace.sample(0.625), 0.5);
        assert_eq!(trace.full_at(), Some(0.75));
        assert_eq!(trace.sample(1.), tank.fraction());
        let reconnect = tank.advance_after(0.5, 1., 1., 0., 1.);
        assert_eq!(reconnect.full_at(), Some(1.));
        assert_eq!(reconnect.sample(0.5), 0.75);
    }

    #[test]
    fn reservoir_conserves_volume_across_a_timestep() {
        let mut receiver = Reservoir::new(10.);
        assert_eq!(receiver.advance(3., 0., 2.), 0.);
        assert_eq!(receiver.fraction(), 0.6);
        let before = receiver.volume;
        let inflow = 10.;
        let drain = 2.;
        let overflow = receiver.advance(inflow, drain, 1.);
        assert_eq!(overflow, 4.);
        assert_eq!(receiver.fraction(), 1.);
        assert!((before + inflow - (receiver.volume + drain + overflow)).abs() < 1e-6);
    }
    #[test]
    fn reservoir_stays_within_empty_and_full_bounds() {
        let mut receiver = Reservoir::new(2.);
        assert_eq!(receiver.advance(0., 3., 1.), 0.);
        assert_eq!(receiver.fraction(), 0.);
        assert_eq!(receiver.advance(5., 0., 1.), 3.);
        assert_eq!(receiver.fraction(), 1.);
        assert_eq!(receiver.advance(0., 100., 1.), 0.);
        assert_eq!(receiver.fraction(), 0.);
    }
    #[test]
    #[should_panic(expected = "reservoir inputs must be finite")]
    fn reservoir_rejects_nonfinite_inputs() {
        Reservoir::new(1.).advance(f32::NAN, 0., 1.);
    }
    #[test]
    fn rotor_coasts_across_zero_and_agrees_with_small_steps() {
        let mut rotor = Rotor::at_speed(40.);
        let mut fine = rotor;
        rotor.drive(0., 0.25, 0.5);
        for _ in 0..120 {
            fine.drive(0., 0.25, 1. / 240.);
        }
        let expected = 10. * (1. - (-2.0_f32).exp());
        assert!((rotor.angle(1.) - rotor.angle(0.) - expected).abs() < 1e-5);
        assert!(rotor.angle(0.) < rotor.angle(0.5) && rotor.angle(0.5) < rotor.angle(1.));
        assert!((rotor.speed() - fine.speed()).abs() < 2e-5);
        assert!((rotor.angle(1.) - fine.angle(1.)).abs() < 2e-5);
        rotor.drive(0., 0.25, 5.);
        assert!(rotor.speed().abs() < 1e-5);
    }
    #[test]
    fn piston_travel_counts_double_acting_strokes_across_wraps_and_revolutions() {
        let mut rotor = Rotor::at_speed(std::f32::consts::PI);
        rotor.drive(std::f32::consts::PI, 1., 7. / 4.);
        rotor.drive(std::f32::consts::PI, 1., 1. / 2.);
        assert!((rotor.piston_travel() - (2. - 2_f32.sqrt())).abs() < 1e-5);

        let mut multiple = Rotor::at_speed(5. * std::f32::consts::PI);
        multiple.drive(5. * std::f32::consts::PI, 1., 1.);
        assert!((multiple.piston_travel() - 10.).abs() < 1e-5);
    }
    #[test]
    fn piston_travel_counts_a_reversal_inside_one_drive() {
        let mut rotor = Rotor::at_speed(1.);
        rotor.drive(-1., 1., 2.);

        let turn = 1. - 2_f32.ln();
        let end = -2. + 2. * (1. - (-2_f32).exp());
        let expected = 3. - 2. * turn.cos() - end.cos();
        assert!((rotor.piston_travel() - expected).abs() < 1e-5);
    }
}
