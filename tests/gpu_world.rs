use std::sync::OnceLock;

use fidgets_physics::{Body, GpuContext, GpuWorld, Plane, Settings, WorldStatus};

fn context() -> &'static GpuContext {
    static CONTEXT: OnceLock<GpuContext> = OnceLock::new();
    CONTEXT.get_or_init(|| {
        pollster::block_on(GpuContext::request())
            .unwrap_or_else(|error| {
                panic!("a headless wgpu adapter is required for GPU tests: {error}")
            })
            .0
    })
}

fn assert_close(actual: f32, expected: f32, tolerance: f32) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected} +/- {tolerance}, got {actual}"
    );
}

fn dot(left: [f32; 3], right: [f32; 3]) -> f32 {
    left.into_iter().zip(right).map(|(a, b)| a * b).sum()
}

fn length(value: [f32; 3]) -> f32 {
    dot(value, value).sqrt()
}

fn world_angular_momentum(body: &Body) -> [f32; 3] {
    let [x, y, z, w] = body.orientation;
    let rotation_rows = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
        ],
        [
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
        ],
        [
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];
    let body_momentum = std::array::from_fn(|axis| {
        let world_axis = rotation_rows.map(|row| row[axis]);
        body.principal_inertia[axis] * dot(world_axis, body.angular_velocity)
    });
    rotation_rows.map(|row| dot(row, body_momentum))
}

#[test]
fn free_fall_matches_fixed_interval_reference() {
    let settings = Settings {
        dt: 0.01,
        gravity: [0.0, 0.0, -10.0],
        iterations: 8,
    };
    let fixed = Body::sphere([1.0, 2.0, 3.0], 0.5, 0.0);
    let mut world = GpuWorld::new(
        context(),
        settings,
        &[Body::sphere([1.0, -2.0, 10.0], 0.5, 2.0), fixed],
        &[],
    )
    .expect("valid falling world");

    world.advance(10).expect("submit falling steps");
    let snapshot = world.snapshot().expect("read falling state");
    let body = snapshot.bodies[0];

    assert_eq!(snapshot.status, WorldStatus::Ready);
    assert_eq!(snapshot.completed_steps, 10);
    assert_close(body.position[0], 1.0, 2.0e-4);
    assert_close(body.position[1], -2.0, 2.0e-4);
    assert_close(body.position[2], 9.945, 2.0e-4);
    assert_close(body.linear_velocity[2], -1.0, 2.0e-4);
    assert_eq!(snapshot.bodies[1], fixed);
}

#[test]
fn anisotropic_free_top_preserves_world_momentum_and_rotates() {
    let settings = Settings {
        dt: 0.005,
        gravity: [0.0; 3],
        iterations: 1,
    };
    let mut body = Body::sphere([0.0; 3], 1.0, 1.0);
    body.principal_inertia = [2.0, 3.0, 5.0];
    body.angular_velocity = [0.7, 1.1, -0.9];
    let initial_momentum = world_angular_momentum(&body);
    let mut world = GpuWorld::new(context(), settings, &[body], &[]).expect("valid free top");

    world.advance(120).expect("submit free-top steps");
    let snapshot = world.snapshot().expect("read free-top state");
    let result = snapshot.bodies[0];
    let final_momentum = world_angular_momentum(&result);

    assert_eq!(snapshot.status, WorldStatus::Ready);
    assert_eq!(snapshot.completed_steps, 120);
    assert!(
        length([
            final_momentum[0] - initial_momentum[0],
            final_momentum[1] - initial_momentum[1],
            final_momentum[2] - initial_momentum[2],
        ]) < 1.0e-2,
        "world angular momentum drifted: {initial_momentum:?} -> {final_momentum:?}"
    );
    // Golden values came from the original `predict_rotation` implementation
    // and the same world-angular-momentum reconstruction used above.
    for (actual, expected) in result
        .orientation
        .into_iter()
        .zip([0.2689545, 0.2404338, -0.2876002, 0.8872099])
    {
        assert_close(actual, expected, 2.0e-4);
    }
    for (actual, expected) in result
        .angular_velocity
        .into_iter()
        .zip([0.9306196, 0.5411538, -1.2380724])
    {
        assert_close(actual, expected, 5.0e-4);
    }
}

#[test]
fn sphere_plane_avbd_support_applies_friction() {
    let settings = Settings {
        dt: 0.01,
        gravity: [0.0, 0.0, -9.81],
        iterations: 8,
    };
    let mut body = Body::sphere([0.0, 0.0, 0.25], 1.0, 1.0);
    body.linear_velocity = [3.0, 0.0, 0.0];
    let plane = Plane {
        normal: [0.0, 0.0, 1.0],
        offset: 0.0,
        friction: 0.8,
    };
    let mut world =
        GpuWorld::new(context(), settings, &[body], &[plane]).expect("valid contact world");

    world.advance(24).expect("submit sustained contact steps");
    let snapshot = world.snapshot().expect("read contact state");
    let result = snapshot.bodies[0];

    assert_eq!(snapshot.status, WorldStatus::Ready);
    assert!(
        result.position[2] >= result.radius - 2.0e-4,
        "sphere remained unsupported: {result:?}"
    );
    assert!(
        result.linear_velocity[0].abs() < 3.0 - 1.0e-4,
        "friction did not slow tangent velocity: {result:?}"
    );
    assert!(
        result.linear_velocity[2].abs() < 0.1,
        "supported sphere accumulated normal speed: {result:?}"
    );
}

#[test]
fn latest_wrench_replaces_earlier_wrench_and_persists_across_advance() {
    let settings = Settings {
        dt: 0.02,
        gravity: [0.0; 3],
        iterations: 1,
    };
    let mut world = GpuWorld::new(
        context(),
        settings,
        &[Body::sphere([0.0; 3], 1.0, 2.0)],
        &[],
    )
    .expect("valid wrench world");
    world
        .set_wrench(0, [2.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        .expect("initial wrench");
    world
        .set_wrench(0, [6.0, 0.0, 0.0], [0.0, 3.0, 0.0])
        .expect("replacement wrench");
    world.advance(3).expect("submit several wrench steps");
    let snapshot = world.snapshot().expect("read wrench state");
    let result = &snapshot.bodies[0];

    assert_close(result.linear_velocity[0], 0.18, 3.0e-4);
    assert_close(result.position[0], 0.0072, 3.0e-4);
    assert!(
        result.angular_velocity[1] > 0.1,
        "final torque was not retained: {result:?}"
    );
}

#[test]
fn rotated_plane_corner_supports_a_sphere() {
    let settings = Settings {
        dt: 0.01,
        gravity: [0.0; 3],
        iterations: 16,
    };
    let planes = [
        Plane {
            normal: [0.6, 0.0, 0.8],
            offset: 0.0,
            friction: 0.0,
        },
        Plane {
            normal: [-0.8, 0.0, 0.6],
            offset: 0.0,
            friction: 0.0,
        },
    ];
    let mut world = GpuWorld::new(
        context(),
        settings,
        &[Body::sphere([0.0, 0.0, 0.1], 0.5, 1.0)],
        &planes,
    )
    .expect("valid rotated corner");
    world.advance(1).expect("submit corner step");
    let snapshot = world.snapshot().expect("read corner state");
    let result = &snapshot.bodies[0];

    assert_eq!(snapshot.status, WorldStatus::Ready);
    for plane in planes {
        assert!(
            dot(plane.normal, result.position) >= result.radius - 2.0e-4,
            "sphere penetrated rotated corner plane {plane:?}: {result:?}"
        );
    }
}

#[test]
fn batch_dispatch_updates_the_tail_body() {
    let settings = Settings {
        dt: 0.02,
        gravity: [0.0, 0.0, -2.0],
        iterations: 1,
    };
    let bodies: Vec<_> = (0..65)
        .map(|index| Body::sphere([index as f32, 0.0, 4.0], 0.25, 1.0))
        .collect();
    let mut world =
        GpuWorld::new(context(), settings, &bodies, &[]).expect("valid multi-workgroup world");

    world.advance(1).expect("submit batched step");
    let snapshot = world.snapshot().expect("read batched state");

    assert_eq!(snapshot.status, WorldStatus::Ready);
    assert_eq!(snapshot.bodies.len(), 65);
    for &index in &[0, 63, 64] {
        let body = &snapshot.bodies[index];
        assert_close(body.position[0], index as f32, 2.0e-4);
        assert_close(body.position[2], 3.9992, 2.0e-4);
        assert_close(body.linear_velocity[2], -0.04, 2.0e-4);
    }
}

#[test]
fn rejected_angular_travel_freezes_world_until_reset() {
    let settings = Settings {
        dt: 0.01,
        gravity: [0.0; 3],
        iterations: 1,
    };
    let mut stable = Body::sphere([1.0, 2.0, 3.0], 0.5, 1.0);
    stable.linear_velocity = [1.0, 0.0, 0.0];
    let mut invalid_step = Body::sphere([-1.0, 0.0, 2.0], 0.5, 1.0);
    invalid_step.angular_velocity = [60.0, 0.0, 0.0]; // omega * dt > the 0.5-radian predictor bound.
    let mut initial = vec![stable; 65];
    initial[64] = invalid_step;
    let mut world = GpuWorld::new(context(), settings, &initial, &[]).expect("valid initial world");

    world.advance(1).expect("submit rejecting step");
    let rejected = world.snapshot().expect("read rejected state");
    assert_eq!(rejected.status, WorldStatus::Rejected);
    assert_eq!(rejected.completed_steps, 0);
    assert_eq!(
        rejected.bodies, initial,
        "a rejected interval must not partially commit across workgroups"
    );

    world.advance(3).expect("submit intervals after rejection");
    let still_rejected = world.snapshot().expect("read frozen state");
    assert_eq!(still_rejected.status, WorldStatus::Rejected);
    assert_eq!(still_rejected.completed_steps, 0);
    assert_eq!(still_rejected.bodies, initial);

    let reset = Body::sphere([0.0, 0.0, 1.0], 0.5, 1.0);
    world.reset(&vec![reset; 65]).expect("reset rejected world");
    world.advance(1).expect("submit after reset");
    let recovered = world.snapshot().expect("read recovered state");
    assert_eq!(recovered.status, WorldStatus::Ready);
    assert_eq!(recovered.completed_steps, 1);
    assert_eq!(recovered.bodies, vec![reset; 65]);
}

#[test]
fn respawning_a_batch_preserves_neighbors_and_simulation_time() {
    let seed = Body::sphere([0., 0., 2.], 0.1, 1.);
    let mut world = GpuWorld::new(context(), Settings::default(), &[seed; 4], &[]).unwrap();
    world.advance(10).unwrap();
    let replacement = Body::sphere([3., 2., 1.], 0.04, 1.);
    let mut invalid = replacement;
    invalid.radius = -1.;
    assert!(matches!(
        world.replace_bodies(1, &[replacement, invalid]),
        Err(fidgets_physics::Error::InvalidBody(2))
    ));
    assert!(world.replace_bodies(usize::MAX, &[seed]).is_err());
    let before = world.snapshot().unwrap();
    assert_eq!(before.bodies[0], before.bodies[1]);
    world.replace_bodies(1, &[replacement; 2]).unwrap();
    world.advance(1).unwrap();
    let after = world.snapshot().unwrap();
    assert_eq!(after.completed_steps, 11);
    assert_eq!(after.bodies[0], after.bodies[3]);
    assert!(after.bodies[0].position[2] < before.bodies[0].position[2]);
    assert_eq!(after.bodies[1], after.bodies[2]);
    assert_eq!(after.bodies[1].position[0], 3.);
    assert!(after.bodies[1].position[2] < 1.);
}
