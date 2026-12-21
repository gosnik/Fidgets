use std::sync::{Arc, OnceLock};

use fidgets_physics::{
    Body, Collider, ColliderShape, GpuContext, JointFeedbackDrive, PositionMotor, RayQuery,
    RevoluteJoint, RobotGpuContext, RobotMicrostep, RobotSnapshot, RobotWorld, Settings, Soil,
    TerrainMaterial, TerrainMaterialMap, WorldStatus,
};

fn contexts() -> &'static (GpuContext, RobotGpuContext) {
    static CONTEXTS: OnceLock<(GpuContext, RobotGpuContext)> = OnceLock::new();
    CONTEXTS.get_or_init(|| {
        let base = pollster::block_on(GpuContext::request())
            .unwrap_or_else(|error| {
                panic!("a headless wgpu adapter is required for robot tests: {error}")
            })
            .0;
        let robot = pollster::block_on(RobotGpuContext::new(&base))
            .unwrap_or_else(|error| panic!("robot GPU pipelines must compile: {error}"));
        (base, robot)
    })
}

fn robot_context() -> &'static RobotGpuContext {
    &contexts().1
}

fn capsule(body: Option<usize>) -> Collider {
    Collider::new(
        body,
        ColliderShape::Capsule {
            radius: 0.5,
            half_length: 0.0,
        },
    )
}

fn separated_plane_contacts(count: usize) -> (Vec<Body>, Vec<Collider>) {
    let mut bodies = Vec::with_capacity(count);
    let mut colliders = vec![Collider::new(None, ColliderShape::HalfSpace)];
    for index in 0..count {
        // Keep link-link pairs out of contact while retaining their candidate slots.
        let x = (index % 9) as f32 * 3.0;
        let z = (index / 9) as f32 * 3.0;
        bodies.push(Body::sphere([x, 0.49, z], 0.5, 1.0));
        colliders.push(capsule(Some(index)));
    }
    (bodies, colliders)
}

fn assert_snapshot_matches_full_readback(full: &RobotSnapshot, fused: &RobotSnapshot) {
    assert_eq!(fused.state.completed_steps, full.state.completed_steps);
    assert_eq!(fused.state.status, full.state.status);
    assert_eq!(fused.state.bodies, full.state.bodies);
    assert_eq!(fused.schedule, full.schedule);
    assert_eq!(fused.joints, full.joints);
    assert_eq!(fused.contacts, full.contacts);
}

fn box_terrain(center: [f32; 3]) -> Collider {
    let mut collider = Collider::new(
        None,
        ColliderShape::Box {
            half_extents: [0.5; 3],
        },
    );
    collider.center = center;
    collider
}

fn assert_close(actual: f32, expected: f32, tolerance: f32) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected} +/- {tolerance}, got {actual}"
    );
}

fn heightfield(rows: u32, columns: u32, heights: &[f32]) -> Collider {
    Collider::new(
        None,
        ColliderShape::HeightField {
            rows,
            columns,
            spacing: [1.0, 1.0],
            heights: Arc::from(heights),
        },
    )
}

fn mud() -> Soil {
    Soil {
        cohesive_modulus: 2.0e3,
        frictional_modulus: 300.0e3,
        sinkage_exponent: 0.5,
        viscous_damping: 1.0e5,
        creep_velocity: 0.03,
        max_sinkage: 0.12,
        min_contact_radius: 0.02,
        bulldozing_friction_gain: 0.15,
    }
}

#[test]
fn mud_limits_bearing_and_creeps_under_a_loaded_toe() {
    let settings = Settings {
        dt: 0.002,
        iterations: 12,
        gravity: [0.0, -9.81, 0.0],
    };
    let body = Body::sphere([0.0, 0.007, 0.0], 0.006, 0.6);
    let mut ground = Collider::new(None, ColliderShape::HalfSpace);
    ground.soil = Some(mud());
    ground.terrain_material_id = 1;
    ground.friction = 0.3;
    ground.friction_limit = 0.25;
    let mut toe = Collider::new(
        Some(0),
        ColliderShape::Capsule {
            radius: 0.006,
            half_length: 0.0,
        },
    );
    toe.friction = 1.0;
    let mut world = RobotWorld::new(robot_context(), settings, &[body], &[ground, toe], &[], &[])
        .expect("deformable terrain scene");
    world.advance(50).unwrap();
    let early = world.snapshot().unwrap();
    let early_soil = early.contacts[0].soil.unwrap();
    world.advance(200).unwrap();
    let settled = world.snapshot().unwrap();
    assert_eq!(settled.state.status, WorldStatus::Ready);
    let contact = settled.contacts[0];
    let soil = contact.soil.unwrap();
    assert!(
        soil.creep > early_soil.creep + 0.001,
        "{early_soil:?} -> {soil:?}"
    );
    assert!(settled.state.bodies[0].position[1] < early.state.bodies[0].position[1] - 0.001);
    assert!(
        soil.bearing_capacity.is_finite() && soil.bearing_capacity > 0.0,
        "{contact:?}"
    );
    assert!(contact.normal_force > 1.0 && contact.normal_force <= soil.bearing_capacity + 1.0e-4);
    assert!(soil.bulldozing_friction > 0.0);
    assert_close(contact.friction, 0.25 + soil.bulldozing_friction, 1.0e-5);
}

#[test]
fn firm_layer_supports_a_toe_below_a_shallow_terrain_box() {
    let settings = Settings {
        dt: 0.005,
        iterations: 12,
        gravity: [0.0, -9.81, 0.0],
    };
    let mut body = Body::sphere([0.0, 0.012, 0.0], 0.01, 1.0);
    body.linear_velocity = [0.0, -20.0, 0.0];
    let mut terrain = Collider::new(
        None,
        ColliderShape::Box {
            half_extents: [1.0, 0.01, 1.0],
        },
    );
    terrain.center = [0.0, -0.01, 0.0];
    terrain.terrain_material_id = 1;
    terrain.soil = Some(Soil {
        cohesive_modulus: 0.0,
        frictional_modulus: 1.0,
        viscous_damping: 0.0,
        creep_velocity: 0.0,
        max_sinkage: 0.08,
        ..mud()
    });
    let toe = Collider::new(
        Some(0),
        ColliderShape::Capsule {
            radius: 0.01,
            half_length: 0.0,
        },
    );
    let mut world = RobotWorld::new(
        robot_context(),
        settings,
        &[body],
        &[terrain, toe],
        &[],
        &[],
    )
    .expect("shallow deformable terrain scene");
    world.advance(1).unwrap();
    let impact = world.snapshot().unwrap();
    assert_eq!(impact.state.status, WorldStatus::Ready);
    assert!(
        impact.contacts[0].normal_force > 0.0,
        "{:?}",
        impact.contacts
    );
    assert!(impact.state.bodies[0].position[1] > -0.074);
    world.advance(139).unwrap();
    let snapshot = world.snapshot().unwrap();
    assert_eq!(snapshot.state.status, WorldStatus::Ready);
    assert_close(snapshot.state.bodies[0].position[1], -0.07, 0.004);
    let contact = snapshot.contacts[0];
    assert!(contact.normal_a_to_b[1] > 0.99, "{contact:?}");
    assert_close(contact.point[1], -0.08, 0.004);
    assert!(
        contact.soil.unwrap().bearing_capacity.is_infinite(),
        "{contact:?}"
    );

    let mut ray = RayQuery::new([0.0, 0.5, 0.0], [0.0, -1.0, 0.0], 1.0);
    ray.terrain_only = true;
    let hit = world.raycast_batch(&[ray]).unwrap()[0].unwrap();
    assert_close(hit.point[1], 0.0, 1.0e-6);
}

#[test]
fn loaded_toes_sample_different_materials_on_a_rotated_heightfield() {
    let settings = Settings {
        dt: 0.002,
        iterations: 12,
        gravity: [0.0, -9.81, 0.0],
    };
    let rigid = TerrainMaterial {
        id: 11,
        friction: 0.9,
        friction_limit: f32::INFINITY,
        restitution: 0.0,
        soil: None,
    };
    let mut terrain = heightfield(2, 2, &[0.0; 4]);
    terrain.center = [2.0, 0.0, 3.0];
    terrain.orientation = glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array();
    terrain.terrain_map = Some(TerrainMaterialMap {
        columns: 2,
        rows: 2,
        cells: Arc::from([0, 0, 1, 1]),
        materials: Arc::from([
            rigid,
            TerrainMaterial {
                id: 22,
                friction: 0.3,
                friction_limit: 0.25,
                soil: Some(mud()),
                ..rigid
            },
        ]),
    });
    let bodies = [
        Body::sphere([2.25, 0.007, 2.75], 0.006, 0.6),
        Body::sphere([2.75, 0.007, 2.75], 0.006, 0.6),
    ];
    let toe = |body| {
        Collider::new(
            Some(body),
            ColliderShape::Capsule {
                radius: 0.006,
                half_length: 0.0,
            },
        )
    };
    let mut world = RobotWorld::new(
        robot_context(),
        settings,
        &bodies,
        &[terrain, toe(0), toe(1)],
        &[],
        &[],
    )
    .expect("mapped heightfield");
    world.advance(150).unwrap();
    let snapshot = world.snapshot().unwrap();
    assert_eq!(snapshot.state.status, WorldStatus::Ready);
    let rigid_contact = snapshot
        .contacts
        .iter()
        .find(|c| c.bodies[1] == Some(0))
        .unwrap();
    let soil_contact = snapshot
        .contacts
        .iter()
        .find(|c| c.bodies[1] == Some(1))
        .unwrap();
    assert_eq!(rigid_contact.terrain_material_id, Some(11));
    assert_eq!(soil_contact.terrain_material_id, Some(22));
    assert!(rigid_contact.soil.is_none());
    assert_close(rigid_contact.friction, 0.7, 1.0e-5);
    assert!(soil_contact.soil.unwrap().creep > 0.001);
    assert!(snapshot.state.bodies[1].position[1] < snapshot.state.bodies[0].position[1] - 0.001);
}

#[test]
fn capsule_box_collision_changes_momentum_and_filters_pairs() {
    let settings = Settings {
        dt: 0.01,
        gravity: [0.0; 3],
        iterations: 12,
    };
    let mut left = Body::sphere([-0.45, 0.0, 0.0], 0.5, 1.0);
    let mut right = Body::sphere([0.45, 0.0, 0.0], 0.5, 1.0);
    left.linear_velocity = [1.0, 0.0, 0.0];
    right.linear_velocity = [-1.0, 0.0, 0.0];
    let mut colliders = [
        capsule(Some(0)),
        Collider::new(
            Some(1),
            ColliderShape::Box {
                half_extents: [0.5; 3],
            },
        ),
    ];
    let mut world = RobotWorld::new(
        robot_context(),
        settings,
        &[left, right],
        &colliders,
        &[],
        &[],
    )
    .expect("valid colliding links");
    world.advance(1).expect("submit collision");
    let hit = world.snapshot().expect("read collision");
    assert_eq!(hit.state.status, WorldStatus::Ready);
    assert!(
        hit.state.bodies[0].linear_velocity[0] < 0.0,
        "left link did not rebound: {:?}",
        hit.state.bodies
    );
    assert!(
        hit.state.bodies[1].linear_velocity[0] > 0.0,
        "right link did not rebound: {:?}",
        hit.state.bodies
    );
    assert!(!hit.contacts.is_empty(), "collision report missing");

    colliders[1].membership = 2;
    colliders[1].collision_mask = 2;
    colliders[0].membership = 1;
    colliders[0].collision_mask = 1;
    let mut filtered = RobotWorld::new(
        robot_context(),
        settings,
        &[left, right],
        &colliders,
        &[],
        &[[0, 1]],
    )
    .expect("valid excluded collision pair");
    filtered.advance(1).expect("submit filtered collision");
    let ignored = filtered.snapshot().expect("read filtered collision");
    assert!(ignored.contacts.is_empty());
    assert_close(ignored.state.bodies[0].linear_velocity[0], 1.0, 1.0e-5);
    assert_close(ignored.state.bodies[1].linear_velocity[0], -1.0, 1.0e-5);
}

#[test]
fn revolute_motor_drives_relative_angle_while_preserving_anchor_and_stop() {
    let settings = Settings {
        dt: 0.01,
        gravity: [0.0; 3],
        iterations: 24,
    };
    let fixed = Body::sphere([0.0; 3], 0.5, 0.0);
    let arm = Body::sphere([0.0; 3], 0.5, 1.0);
    let joint = RevoluteJoint {
        bodies: [0, 1],
        anchors: [[0.0; 3], [0.0; 3]],
        axes: [[0.0, 1.0, 0.0]; 2],
        references: [[1.0, 0.0, 0.0]; 2],
        limits: [-0.25, 0.25],
        motor: PositionMotor {
            target: 0.8,
            stiffness: 30.0,
            damping: 3.0,
            max_torque: 20.0,
        },
    };
    let mut world = RobotWorld::new(robot_context(), settings, &[fixed, arm], &[], &[joint], &[])
        .expect("valid revolute world");
    world.advance(80).expect("drive hinge");
    let snapshot = world.snapshot().expect("read hinge");
    assert_eq!(snapshot.state.status, WorldStatus::Ready);
    assert_eq!(snapshot.state.completed_steps, 80);
    let state = snapshot.joints[0];
    assert!(
        state.angle > 0.04,
        "motor did not drive positive angle: {state:?}"
    );
    assert!(state.angle <= 0.28, "joint stop was exceeded: {state:?}");
    for axis in 0..3 {
        assert_close(
            snapshot.state.bodies[0].position[axis],
            snapshot.state.bodies[1].position[axis],
            2.0e-3,
        );
    }
}

#[test]
fn shared_link_keeps_both_off_center_hinges_assembled_under_load() {
    let settings = Settings {
        dt: 0.005,
        gravity: [0.0, -9.81, 0.0],
        iterations: 24,
    };
    let bodies = [
        Body::sphere([0.0; 3], 0.2, 0.0),
        Body::sphere([0.0, -0.5, 0.0], 0.2, 0.8),
        Body::sphere([0.0, -1.5, 0.0], 0.2, 0.5),
    ];
    let hinge = |bodies, anchors, target| RevoluteJoint {
        bodies,
        anchors,
        axes: [[0.0, 0.0, 1.0]; 2],
        references: [[1.0, 0.0, 0.0]; 2],
        limits: [-1.0, 1.0],
        motor: PositionMotor {
            target,
            stiffness: 16.0,
            damping: 2.0,
            max_torque: 8.0,
        },
    };
    let joints = [
        hinge([0, 1], [[0.0; 3], [0.0, 0.5, 0.0]], 0.35),
        hinge([1, 2], [[0.0, -0.5, 0.0], [0.0, 0.5, 0.0]], -0.4),
    ];
    let mut world = RobotWorld::new(robot_context(), settings, &bodies, &[], &joints, &[])
        .expect("valid shared-link scene");
    world.advance(120).expect("drive shared-link hinges");
    let snapshot = world.snapshot().expect("read shared-link scene");
    assert_eq!(snapshot.state.status, WorldStatus::Ready);
    assert_eq!(snapshot.state.completed_steps, 120);
    assert!(snapshot.joints.iter().all(|state| state.angle.abs() > 0.04));
    for joint in joints {
        let to_world = |side: usize| {
            let body = snapshot.state.bodies[joint.bodies[side]];
            glam::Vec3::from_array(body.position)
                + glam::Quat::from_array(body.orientation)
                    * glam::Vec3::from_array(joint.anchors[side])
        };
        assert!(
            to_world(0).distance(to_world(1)) < 0.005,
            "hinge anchors drifted: {snapshot:?}"
        );
    }
}

#[test]
fn batched_feedback_reacts_to_joint_motion_between_host_exchanges() {
    let settings = Settings {
        dt: 0.0002,
        gravity: [0.0; 3],
        iterations: 4,
    };
    let bodies = [
        Body::sphere([0.0; 3], 0.1, 0.0),
        Body::sphere([0.0; 3], 0.1, 1.0),
    ];
    let joint = RevoluteJoint {
        bodies: [0, 1],
        anchors: [[0.0; 3]; 2],
        axes: [[0.0, 1.0, 0.0]; 2],
        references: [[1.0, 0.0, 0.0]; 2],
        limits: [-1.0, 1.0],
        motor: PositionMotor::default(),
    };
    let world = || RobotWorld::new(robot_context(), settings, &bodies, &[], &[joint], &[]).unwrap();
    let drive = JointFeedbackDrive {
        torque: 2.0,
        max_torque: 2.0,
        reference_angle: 0.0,
        reference_velocity: 0.0,
        target_velocity: 0.0,
        stiffness: 0.0,
        damping: 4.0,
        max_correction: 2.0,
    };
    let mut batched = world();
    batched.set_joint_feedback(0, drive).unwrap();
    let batch = batched.advance_and_snapshot(5).unwrap();

    let mut sequential = world();
    sequential.set_joint_feedback(0, drive).unwrap();
    for _ in 0..4 {
        sequential.advance_and_snapshot(1).unwrap();
    }
    let individual = sequential.advance_and_snapshot(1).unwrap();
    assert_eq!(batch.state.status, WorldStatus::Ready);
    assert_eq!(batch.state.completed_steps, 5);
    assert_eq!(batch.joints, individual.joints);

    let mut held = world();
    held.set_joint_effort(0, 2.0, 2.0).unwrap();
    let open_loop = held.advance_and_snapshot(5).unwrap();
    let closed_rate = batch.joints[0].angular_velocity;
    assert!(closed_rate > 0.0 && closed_rate < open_loop.joints[0].angular_velocity - 0.05);

    let moving_reference = JointFeedbackDrive {
        torque: 0.0,
        target_velocity: 10.0,
        stiffness: 100.0,
        damping: 0.0,
        ..drive
    };
    batched.advance(20).unwrap();
    batched.set_joint_feedback(0, moving_reference).unwrap();
    batched.reset(&bodies).unwrap();
    let reused = batched.advance_and_snapshot(5).unwrap();
    let mut fresh = world();
    fresh.set_joint_feedback(0, moving_reference).unwrap();
    let reference = fresh.advance_and_snapshot(5).unwrap();
    assert!(reference.joints[0].angular_velocity > 0.0);
    assert_eq!(reused.joints, reference.joints);
}

#[test]
fn phased_drive_and_wrench_inputs_match_sequential_steps() {
    let settings = Settings {
        dt: 0.0002,
        gravity: [0.0; 3],
        iterations: 4,
    };
    let bodies = [
        Body::sphere([0.0; 3], 0.1, 0.0),
        Body::sphere([0.0; 3], 0.1, 1.0),
        Body::sphere([1.0, 0.0, 0.0], 0.1, 1.0),
    ];
    let joint = RevoluteJoint {
        bodies: [0, 1],
        anchors: [[0.0; 3]; 2],
        axes: [[0.0, 1.0, 0.0]; 2],
        references: [[1.0, 0.0, 0.0]; 2],
        limits: [-1.0, 1.0],
        motor: PositionMotor::default(),
    };
    let world = || RobotWorld::new(robot_context(), settings, &bodies, &[], &[joint], &[]).unwrap();
    let drives = [1.0, -0.3, 2.0, 0.0, -0.5].map(|torque| {
        [JointFeedbackDrive {
            torque,
            max_torque: 2.0,
            damping: 1.5,
            max_correction: 0.4,
            ..JointFeedbackDrive::default()
        }]
    });
    let wrenches = [50.0, 50.0, -10.0, -10.0, 0.0].map(|force| {
        [
            ([0.0; 3], [0.0; 3]),
            ([0.0; 3], [0.0; 3]),
            ([0.0, force, 0.0], [0.0; 3]),
        ]
    });
    let frames: [_; 5] = core::array::from_fn(|i| RobotMicrostep {
        drives: &drives[i],
        wrenches: &wrenches[i],
    });
    let (batch, history) = world().advance_microsteps_and_snapshot(&frames).unwrap();
    assert_eq!(history.len(), 4);

    let mut streamed = world();
    assert!(streamed.submit_microstep_prefix(&frames[..1]).unwrap());
    streamed.extend_microstep_batch(&frames[1..3]).unwrap();
    let (split, split_history) = streamed.finish_microstep_batch(&frames[3..]).unwrap();
    assert_snapshot_matches_full_readback(&batch, &split);
    assert_eq!(history, split_history);

    let mut sequential = world();
    let mut expected = sequential.snapshot().unwrap();
    for frame in frames {
        sequential.set_joint_feedback(0, frame.drives[0]).unwrap();
        for (body, &(force, torque)) in frame.wrenches.iter().enumerate() {
            sequential.set_wrench(body, force, torque).unwrap();
        }
        expected = sequential.advance_and_snapshot(1).unwrap();
        if expected.state.completed_steps < 5 {
            let captured = &history[expected.state.completed_steps as usize - 1];
            assert_eq!(captured.bodies, expected.state.bodies);
            assert_eq!(captured.joints, expected.joints);
        }
    }

    assert_eq!(batch.state.status, WorldStatus::Ready);
    assert_eq!(batch.state.completed_steps, 5);
    assert_eq!(batch.joints, expected.joints);
    assert_eq!(batch.state.bodies, expected.state.bodies);
    assert!(batch.joints[0].angular_velocity > 0.0);
    assert!(batch.state.bodies[2].linear_velocity[1] > 0.0);
}

#[test]
fn rejected_microstep_keeps_the_preceding_commit_for_every_body() {
    let settings = Settings {
        dt: 0.0002,
        gravity: [0.0; 3],
        iterations: 4,
    };
    let mut moving = Body::sphere([2.0, 0.0, 0.0], 0.5, 1.0);
    moving.linear_velocity[0] = 1.0;
    let bodies = [Body::sphere([0.0; 3], 0.01, 1.0), moving];
    let world = || RobotWorld::new(robot_context(), settings, &bodies, &[], &[], &[]).unwrap();
    let mut reference = world();
    reference.advance(1).unwrap();
    let accepted = reference.snapshot().unwrap();

    let wrench_phases = [0.0, 1.0e6, 0.0, 0.0, 0.0]
        .map(|torque| [([0.0; 3], [torque, 0.0, 0.0]), ([0.0; 3], [0.0; 3])]);
    let phases: [_; 5] = core::array::from_fn(|phase| RobotMicrostep {
        drives: &[],
        wrenches: &wrench_phases[phase],
    });
    let (rejected, history) = world().advance_microsteps_and_snapshot(&phases).unwrap();
    assert_eq!(rejected.state.status, WorldStatus::Rejected);
    assert_eq!(rejected.state.completed_steps, 1);
    assert_eq!(rejected.state.bodies, accepted.state.bodies);
    assert!(history.is_empty());

    let mut overlapped = world();
    assert!(overlapped.submit_microstep_prefix(&phases[..1]).unwrap());
    overlapped.extend_microstep_batch(&phases[1..3]).unwrap();
    let (split, history) = overlapped.finish_microstep_batch(&phases[3..]).unwrap();
    assert_snapshot_matches_full_readback(&rejected, &split);
    assert!(history.is_empty());
}

#[test]
fn batched_contact_feedback_includes_an_early_contact_impulse() {
    let settings = Settings {
        dt: 0.0002,
        gravity: [0.0; 3],
        iterations: 12,
    };
    let mut body = Body::sphere([0.0, 0.0096, 0.0], 0.01, 1.0);
    body.linear_velocity[1] = 0.1;
    let colliders = [
        Collider::new(None, ColliderShape::HalfSpace),
        Collider::new(
            Some(0),
            ColliderShape::Capsule {
                radius: 0.01,
                half_length: 0.0,
            },
        ),
    ];
    let world =
        || RobotWorld::new(robot_context(), settings, &[body], &colliders, &[], &[]).unwrap();
    let mut sequential = world();
    let mut total_impulse = 0.0;
    for step in 0..5 {
        let snapshot = sequential.advance_and_snapshot(1).unwrap();
        assert_eq!(snapshot.state.status, WorldStatus::Ready);
        total_impulse += snapshot
            .contacts
            .iter()
            .map(|contact| contact.normal_impulse)
            .sum::<f32>();
        if step == 4 {
            assert!(snapshot.contacts.is_empty(), "{:?}", snapshot.contacts);
        }
    }
    assert!(total_impulse > 0.0);
    let mut batched = world();
    let batch = batched.advance_and_snapshot_averaged_contacts(5).unwrap();
    assert_eq!(batch.state.status, WorldStatus::Ready);
    assert_eq!(batch.state.completed_steps, 5);
    let contact = &batch.contacts[0];
    assert_close(contact.normal_impulse, total_impulse, 1.0e-6);
    assert_close(
        contact.normal_force * (settings.dt * 5.0),
        total_impulse,
        1.0e-6,
    );

    let mut staged = world();
    let mut overlapped = world();
    let wrenches = [([0.0; 3], [0.0; 3])];
    let phases: [_; 5] = core::array::from_fn(|_| RobotMicrostep {
        drives: &[],
        wrenches: &wrenches,
    });
    staged.advance(1).unwrap();
    overlapped.advance(1).unwrap();
    let before = overlapped.snapshot().unwrap();
    assert!(!before.contacts.is_empty());
    assert!(overlapped.extend_microstep_batch(&phases[..1]).is_err());
    assert!(overlapped.submit_microstep_prefix(&phases[..1]).unwrap());
    overlapped.extend_microstep_batch(&phases[1..3]).unwrap();
    assert!(overlapped.snapshot().is_err());
    assert!(overlapped.extend_microstep_batch(&phases[3..]).is_err());
    let invalid_suffix: [_; 2] = core::array::from_fn(|_| RobotMicrostep {
        drives: &[],
        wrenches: &[],
    });
    assert!(overlapped.finish_microstep_batch(&invalid_suffix).is_err());
    overlapped.cancel_microstep_batch();
    assert_snapshot_matches_full_readback(&before, &overlapped.snapshot().unwrap());

    // Finish the next batch from the restored warm contact and check the
    // four interior samples, accepted state and aggregate impulse.
    assert!(overlapped.submit_microstep_prefix(&phases[..1]).unwrap());
    overlapped.extend_microstep_batch(&phases[1..3]).unwrap();
    let (split, split_history) = overlapped.finish_microstep_batch(&phases[3..]).unwrap();
    let (whole, whole_history) = staged.advance_microsteps_and_snapshot(&phases).unwrap();
    assert_snapshot_matches_full_readback(&whole, &split);
    assert_eq!(split_history, whole_history);
}

#[test]
fn torque_drive_caps_opposite_efforts_at_the_hinge() {
    let settings = Settings {
        dt: 0.01,
        gravity: [0.0; 3],
        iterations: 8,
    };
    let body = Body::sphere([0.0; 3], 0.5, 1.0);
    let joint = RevoluteJoint {
        bodies: [0, 1],
        anchors: [[0.0; 3]; 2],
        axes: [[0.0, 1.0, 0.0]; 2],
        references: [[1.0, 0.0, 0.0]; 2],
        limits: [-0.5, 0.5],
        motor: PositionMotor::default(),
    };
    let mut world = RobotWorld::new(robot_context(), settings, &[body; 2], &[], &[joint], &[])
        .expect("valid effort-driven hinge");
    world
        .set_joint_effort(0, 100.0, 2.0)
        .expect("set capped effort");
    world.advance(1).expect("submit effort interval");
    let snapshot = world.snapshot().expect("read effort interval");
    assert_eq!(snapshot.state.status, WorldStatus::Ready);
    assert_close(snapshot.state.bodies[0].angular_velocity[1], -0.2, 2.0e-4);
    assert_close(snapshot.state.bodies[1].angular_velocity[1], 0.2, 2.0e-4);
    assert_close(snapshot.joints[0].angular_velocity, 0.4, 4.0e-4);
}

#[test]
fn batched_rays_choose_nearest_terrain_and_respect_filters() {
    let settings = Settings {
        dt: 0.01,
        gravity: [0.0; 3],
        iterations: 1,
    };
    let body = Body::sphere([0.0, 2.0, 0.0], 0.5, 1.0);
    let mut terrain_box = box_terrain([0.0, 0.0, 0.0]);
    terrain_box.membership = 1;
    let mut plane = Collider::new(None, ColliderShape::HalfSpace);
    plane.center = [0.0, -2.0, 0.0];
    plane.membership = 1;
    let mut moving = capsule(Some(0));
    moving.membership = 2;
    let mut world = RobotWorld::new(
        robot_context(),
        settings,
        &[body],
        &[terrain_box, plane, moving],
        &[],
        &[],
    )
    .expect("valid ray scene");
    let rays: Vec<_> = (0..65)
        .map(|_| RayQuery {
            terrain_only: true,
            membership_mask: 1,
            ..RayQuery::new([0.0, 4.0, 0.0], [0.0, -1.0, 0.0], 10.0)
        })
        .collect();
    let hits = world.raycast_batch(&rays).expect("batched terrain rays");
    assert_eq!(hits.len(), 65);
    for hit in hits {
        let hit = hit.expect("terrain box hit");
        assert_eq!(hit.collider, 0);
        assert_eq!(hit.body, None);
        assert!(hit.distance < 4.0);
    }

    let dynamic = world
        .raycast_batch(&[RayQuery::new([0.0, 4.0, 0.0], [0.0, -1.0, 0.0], 10.0)])
        .expect("dynamic ray");
    assert_eq!(dynamic[0].expect("dynamic capsule hit").collider, 2);
    let all = world
        .raycast_all_batch(&[RayQuery::new([0.0, 4.0, 0.0], [0.0, -1.0, 0.0], 10.0)])
        .expect("all collider ray");
    assert_eq!(
        all[0].iter().map(|hit| hit.collider).collect::<Vec<_>>(),
        vec![2, 0, 1],
        "all hits must be distance sorted rather than collider sorted"
    );
    let nearest_after_all = world
        .raycast_batch(&[RayQuery::new([0.0, 4.0, 0.0], [0.0, -1.0, 0.0], 10.0)])
        .expect("nearest ray after all ray");
    assert_eq!(
        nearest_after_all[0].expect("dynamic capsule hit").collider,
        2
    );
    let ignored = world
        .raycast_batch(&[RayQuery {
            ignore_body: Some(0),
            ..RayQuery::new([0.0, 4.0, 0.0], [0.0, -1.0, 0.0], 10.0)
        }])
        .expect("ignored-body ray");
    assert_eq!(ignored[0].expect("terrain hit after ignore").collider, 0);
}

#[test]
fn resting_contact_reports_normal_force_and_report_lifetime() {
    let settings = Settings {
        dt: 0.01,
        gravity: [0.0, -9.81, 0.0],
        iterations: 16,
    };
    let mut body = Body::sphere([0.0, 0.45, 0.0], 0.5, 1.0);
    body.linear_velocity = [0.0, -0.1, 0.0];
    let mut plane = Collider::new(None, ColliderShape::HalfSpace);
    plane.friction = 0.2;
    let mut moving = capsule(Some(0));
    moving.friction = 0.8;
    let mut world = RobotWorld::new(
        robot_context(),
        settings,
        &[body],
        &[plane, moving],
        &[],
        &[],
    )
    .expect("valid resting contact scene");
    world
        .set_collider_friction(0, 1.0)
        .expect("replace terrain friction in place");
    world.set_timestep(0.005).expect("change interval");
    world.advance(1).expect("submit contact");
    world
        .set_timestep(0.01)
        .expect("change the next interval without rewriting accepted contact history");
    let accepted = world.snapshot().expect("read accepted contact");
    let contact = accepted
        .contacts
        .iter()
        .find(|sample| sample.bodies == [None, Some(0)])
        .expect("terrain contact");
    assert!(
        contact.normal_a_to_b[1] > 0.9,
        "contact normal points away from capsule: {contact:?}"
    );
    assert!(
        contact.normal_force > 0.0,
        "contact force was not reported: {contact:?}"
    );
    assert_close(contact.normal_impulse, contact.normal_force * 0.005, 2.0e-6);
    assert!(
        contact.generation_separation <= 0.0,
        "generated gap must be retained before the solve: {contact:?}"
    );
    assert_close(contact.friction, 0.8_f32.sqrt(), 2.0e-4);

    world
        .set_wrench(0, [0.0; 3], [1.0e6, 0.0, 0.0])
        .expect("set rejecting torque");
    world.advance(1).expect("submit rejecting step");
    let rejected = world.snapshot().expect("read rejected contact report");
    assert_eq!(rejected.state.status, WorldStatus::Rejected);
    assert_eq!(
        rejected.contacts, accepted.contacts,
        "rejection must retain last accepted report"
    );

    world.reset(&[body]).expect("reset scene");
    let reset = world.snapshot().expect("read reset report");
    assert!(
        reset.contacts.is_empty(),
        "reset must clear accepted reports"
    );
}

#[test]
fn heightfield_rays_return_sloped_surface_and_enter_from_outside_extent() {
    let settings = Settings {
        dt: 0.01,
        gravity: [0.0; 3],
        iterations: 1,
    };
    // y = x over the local unit square; triangle normals point [-1, 1, 0] / sqrt(2).
    let field = heightfield(2, 2, &[0.0, 1.0, 0.0, 1.0]);
    let mut world = RobotWorld::new(robot_context(), settings, &[], &[field], &[], &[])
        .expect("valid sloped heightfield");
    let diagonal = 2.0_f32.sqrt().recip();
    let rays = [
        RayQuery::new([0.25, 3.0, 0.5], [0.0, -1.0, 0.0], 4.0),
        // This starts outside local XZ bounds and enters the grid before its hit.
        RayQuery::new(
            [-1.0, 3.0, 0.5],
            [1.0 / 5.0_f32.sqrt(), -2.0 / 5.0_f32.sqrt(), 0.0],
            4.0,
        ),
    ];
    let hits = world.raycast_batch(&rays).expect("heightfield ray batch");
    let vertical = hits[0].expect("interior slope hit");
    assert_eq!(vertical.collider, 0);
    assert_close(vertical.point[1], 0.25, 2.0e-4);
    assert_close(vertical.distance, 2.75, 2.0e-4);
    assert_close(vertical.normal[0], -diagonal, 2.0e-4);
    assert_close(vertical.normal[1], diagonal, 2.0e-4);
    let entering = hits[1].expect("outside-to-inside terrain hit");
    assert!(entering.point[0] > 0.0 && entering.point[0] < 1.0);
    assert_close(entering.point[1], entering.point[0], 2.0e-4);
}

#[test]
fn oversized_heightfield_contact_footprint_fails_during_scene_creation() {
    let field = heightfield(2, 66, &[0.0; 132]);
    let link = Collider::new(
        Some(0),
        ColliderShape::Box {
            half_extents: [33.0, 0.5, 0.5],
        },
    );
    let body = Body::sphere([33.0, 1.0, 0.5], 0.5, 1.0);
    let result = RobotWorld::new(
        robot_context(),
        Settings::default(),
        &[body],
        &[field, link],
        &[],
        &[],
    );
    assert!(matches!(
        result,
        Err(fidgets_physics::Error::HeightFieldFootprint {
            collider: 1,
            terrain: 0
        })
    ));
}

#[test]
fn flat_heightfield_reports_resting_capsule_contact_and_inside_capsule_ray_exits_cap() {
    let settings = Settings {
        dt: 0.01,
        gravity: [0.0, -9.81, 0.0],
        iterations: 16,
    };
    let body = Body::sphere([0.5, 0.45, 0.5], 0.5, 1.0);
    let field = heightfield(2, 2, &[0.0; 4]);
    let foot = capsule(Some(0));
    let mut contact_world =
        RobotWorld::new(robot_context(), settings, &[body], &[field, foot], &[], &[])
            .expect("valid heightfield contact world");
    contact_world.advance(1).expect("submit terrain contact");
    let snapshot = contact_world.snapshot().expect("read terrain contact");
    let contact = snapshot
        .contacts
        .iter()
        .find(|contact| contact.colliders == [0, 1])
        .expect("heightfield contact report");
    assert!(
        contact.normal_a_to_b[1] > 0.9,
        "heightfield normal is inverted: {contact:?}"
    );

    let long_body = Body::sphere([0.0; 3], 0.5, 1.0);
    let long_capsule = Collider::new(
        Some(0),
        ColliderShape::Capsule {
            radius: 0.5,
            half_length: 2.0,
        },
    );
    let mut ray_world = RobotWorld::new(
        robot_context(),
        settings,
        &[long_body],
        &[long_capsule],
        &[],
        &[],
    )
    .expect("valid elongated capsule world");
    let short = RayQuery::new([0.0; 3], [0.0, 1.0, 0.0], 2.49);
    let exact = RayQuery::new([0.0; 3], [0.0, 1.0, 0.0], 2.5);
    let hits = ray_world
        .raycast_batch(&[short, exact])
        .expect("inside capsule rays");
    assert!(hits[0].is_none(), "max distance before cap must miss");
    let exit = hits[1].expect("ray must exit capsule cap");
    assert_close(exit.distance, 2.5, 2.0e-4);
    assert_close(exit.point[1], 2.5, 2.0e-4);
}

#[test]
fn advance_and_snapshot_matches_full_readback_for_sparse_contacts() {
    let (bodies, colliders) = separated_plane_contacts(9);
    let settings = Settings {
        dt: 0.01,
        gravity: [0.0, -9.81, 0.0],
        iterations: 12,
    };
    let mut full = RobotWorld::new(robot_context(), settings, &bodies, &colliders, &[], &[])
        .expect("sparse contact scene");
    let mut fused = RobotWorld::new(robot_context(), settings, &bodies, &colliders, &[], &[])
        .expect("sparse contact scene");

    full.advance(1).expect("submit full readback step");
    let full_snapshot = full.snapshot().expect("read full contact report");
    let fused_snapshot = fused
        .advance_and_snapshot(1)
        .expect("submit compact feedback step");

    assert!(
        full_snapshot.contacts.len() < 32,
        "scene must exercise the compact feedback path: {:?}",
        full_snapshot.contacts
    );
    assert_snapshot_matches_full_readback(&full_snapshot, &fused_snapshot);
}

#[test]
fn advance_and_snapshot_falls_back_to_full_readback_on_contact_overflow() {
    let (bodies, colliders) = separated_plane_contacts(36);
    let settings = Settings {
        dt: 0.01,
        gravity: [0.0, -9.81, 0.0],
        iterations: 12,
    };
    let mut full = RobotWorld::new(robot_context(), settings, &bodies, &colliders, &[], &[])
        .expect("overflow contact scene");
    let mut fused = RobotWorld::new(robot_context(), settings, &bodies, &colliders, &[], &[])
        .expect("overflow contact scene");

    full.advance(1).expect("submit full readback step");
    let full_snapshot = full.snapshot().expect("read full contact report");
    let fused_snapshot = fused
        .advance_and_snapshot(1)
        .expect("submit overflowing compact feedback step");

    assert!(
        full_snapshot.contacts.len() > 32,
        "scene must overflow compact feedback: {:?}",
        full_snapshot.contacts
    );
    assert_snapshot_matches_full_readback(&full_snapshot, &fused_snapshot);
}
#[test]
fn microstep_contact_readback_preserves_order_and_history_at_capacity() {
    let settings = Settings {
        dt: 0.0002,
        gravity: [0.0, -9.81, 0.0],
        iterations: 4,
    };
    for count in [9, 32, 36] {
        let (bodies, colliders) = separated_plane_contacts(count);
        let world =
            || RobotWorld::new(robot_context(), settings, &bodies, &colliders, &[], &[]).unwrap();
        let wrenches = vec![([0.0; 3], [0.0; 3]); count];
        let frames = core::array::from_fn::<_, 5, _>(|_| RobotMicrostep {
            drives: &[],
            wrenches: &wrenches,
        });
        let reference = world().advance_and_snapshot_averaged_contacts(5).unwrap();
        assert_eq!(
            reference.contacts.len(),
            count,
            "fixture must exercise the chosen capacity"
        );
        let (snapshot, history) = world().advance_microsteps_and_snapshot(&frames).unwrap();
        assert_snapshot_matches_full_readback(&reference, &snapshot);
        assert_eq!(history.len(), 4);
        let mut sequential = world();
        for frame in history {
            sequential.advance(1).unwrap();
            let expected = sequential.snapshot().unwrap();
            assert_eq!(frame.bodies, expected.state.bodies);
            assert_eq!(frame.joints, expected.joints);
        }
    }
}

#[test]
fn workgroup_trial_poses_match_storage_across_colored_joint_and_contact_updates() {
    let settings = Settings {
        dt: 0.002,
        gravity: [0.0, -9.81, 0.0],
        iterations: 8,
    };
    let bodies = [
        Body::sphere([0.0, 0.499, 0.0], 0.5, 1.0),
        Body::sphere([1.0, 0.499, 0.0], 0.5, 1.0),
        Body::sphere([1.999, 0.499, 0.0], 0.5, 1.0),
    ];
    let colliders = [
        Collider::new(None, ColliderShape::HalfSpace),
        capsule(Some(0)),
        capsule(Some(1)),
        capsule(Some(2)),
    ];
    let joints = [RevoluteJoint {
        bodies: [0, 1],
        anchors: [[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]],
        axes: [[0.0, 1.0, 0.0]; 2],
        references: [[1.0, 0.0, 0.0]; 2],
        limits: [-0.8, 0.8],
        motor: PositionMotor {
            target: 0.2,
            stiffness: 18.0,
            damping: 2.0,
            max_torque: 10.0,
        },
    }];
    // Collider-less, fixed bodies force the general pipeline without adding
    // colors, joints or contact work to the three interacting bodies.
    let mut padded = bodies.to_vec();
    padded.resize(17, Body::sphere([0.0; 3], 0.5, 0.0));
    let scene = |bodies: &[Body]| {
        RobotWorld::new(robot_context(), settings, bodies, &colliders, &joints, &[])
            .expect("valid articulation with a separate contacting link")
    };
    let mut local = scene(&bodies);
    let mut storage = scene(&padded);
    let mut saw_link_contact = false;
    for steps in [1, 5, 5, 5] {
        let local = local.advance_and_snapshot(steps).expect("local solve");
        let storage = storage.advance_and_snapshot(steps).expect("storage solve");
        assert_eq!(local.state.status, WorldStatus::Ready);
        assert_eq!(local.state.status, storage.state.status);
        assert_eq!(local.state.completed_steps, storage.state.completed_steps);
        assert_eq!(local.state.bodies, storage.state.bodies[..bodies.len()]);
        assert_eq!(local.schedule, storage.schedule);
        assert_eq!(local.joints, storage.joints);
        assert_eq!(local.contacts, storage.contacts);
        saw_link_contact |= local
            .contacts
            .iter()
            .any(|contact| contact.colliders == [2, 3]);
    }
    assert!(
        saw_link_contact,
        "the comparison must include a dynamic contact"
    );
}

#[test]
fn workgroup_joint_cache_keeps_contact_order_across_batches() {
    let settings = Settings {
        dt: 0.002,
        gravity: [0.0, -9.81, 0.0],
        iterations: 8,
    };
    let mut bodies = Vec::new();
    let mut colliders = vec![Collider::new(None, ColliderShape::HalfSpace)];
    for body in 0..8 {
        bodies.push(Body::sphere([body as f32 * 3.0, 0.49, 0.0], 0.5, 1.0));
        for [x, z] in [
            [0.0, 0.0],
            [-0.25, -0.25],
            [-0.25, 0.25],
            [0.25, -0.25],
            [0.25, 0.25],
        ] {
            let mut toe = Collider::new(
                Some(body),
                ColliderShape::Capsule {
                    radius: 0.1,
                    half_length: 0.0,
                },
            );
            toe.center = [x, -0.391, z];
            colliders.push(toe);
        }
    }
    let mut padded = bodies.clone();
    padded.resize(17, Body::sphere([0.0; 3], 0.5, 0.0));
    let scene = |bodies: &[Body]| {
        RobotWorld::new(robot_context(), settings, bodies, &colliders, &[], &[])
            .expect("valid multi-contact scene")
    };
    let mut local = scene(&bodies);
    let mut storage = scene(&padded);
    let local = local.advance_and_snapshot(1).expect("local solve");
    let storage = storage.advance_and_snapshot(1).expect("storage solve");
    assert_eq!(local.state.status, WorldStatus::Ready);
    assert_eq!(local.state.status, storage.state.status);
    assert_eq!(local.schedule.colors, 1);
    assert_eq!(local.schedule, storage.schedule);
    assert_eq!(local.contacts.len(), 40);
    assert_eq!(local.contacts, storage.contacts);
    assert_eq!(local.state.bodies, storage.state.bodies[..bodies.len()]);
}

#[test]
fn fused_microsteps_match_one_uniform_fallback_including_wrench_bits() {
    let instance = wgpu::Instance::new(
        wgpu::InstanceDescriptor::new_without_display_handle_from_env(),
    );
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .expect("headless adapter");
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            required_limits: wgpu::Limits {
                max_uniform_buffers_per_shader_stage: 1,
                ..wgpu::Limits::default()
            },
            ..Default::default()
        },
    ))
    .expect("device with one uniform per shader stage");
    assert_eq!(device.limits().max_uniform_buffers_per_shader_stage, 1);
    let base = pollster::block_on(GpuContext::from_device(&device, &queue)).unwrap();
    let fallback = pollster::block_on(RobotGpuContext::new(&base)).unwrap();
    let settings = Settings {
        dt: 0.0002,
        gravity: [0.0; 3],
        iterations: 4,
    };
    let body = Body::sphere([0.0; 3], 0.1, 1.0);
    let mut fused = RobotWorld::new(robot_context(), settings, &[body], &[], &[], &[]).unwrap();
    let mut copy = RobotWorld::new(&fallback, settings, &[body], &[], &[], &[]).unwrap();
    let wrenches = [
        [([-0.0, 4.0, 0.0], [0.0; 3])],
        [([0.0, -2.0, 0.0], [0.0; 3])],
        [([-0.0, 1.0, 0.0], [0.0; 3])],
        [([0.0, 0.0, 0.0], [0.0; 3])],
        [([-0.0, 3.0, 0.0], [0.0; 3])],
    ];
    let phases: [_; 5] = core::array::from_fn(|i| RobotMicrostep {
        drives: &[],
        wrenches: &wrenches[i],
    });
    let (fused_end, fused_history) = fused.advance_microsteps_and_snapshot(&phases).unwrap();
    assert!(!copy.submit_microstep_prefix(&phases[..2]).unwrap());
    let (copy_end, copy_history) = copy.advance_microsteps_and_snapshot(&phases).unwrap();
    assert_eq!(fused_end.state.status, WorldStatus::Ready);
    assert_snapshot_matches_full_readback(&copy_end, &fused_end);
    assert_eq!(fused_history, copy_history);
    assert_eq!(fused_history.len(), 4);
    for history in [&fused_history, &copy_history] {
        for (frame, wrench) in history.iter().zip(&wrenches) {
            assert_eq!(frame.bodies[0].force[0].to_bits(), wrench[0].0[0].to_bits());
        }
    }
    for end in [&fused_end, &copy_end] {
        assert_eq!(end.state.bodies[0].force[0].to_bits(), (-0.0f32).to_bits());
    }
}

#[test]
fn local_finalize_rejection_prevents_every_body_commit() {
    let settings = Settings {
        dt: 0.0002,
        gravity: [0.0; 3],
        iterations: 12,
    };
    let fixed = Body::sphere([0.0; 3], 0.5, 0.0);
    let mut hinge_arm = Body::sphere([0.0; 3], 0.5, 1.0);
    let (sin, cos) = 1.52_f32.sin_cos();
    hinge_arm.orientation = [0.0, sin, 0.0, cos];
    let mut free_body = Body::sphere([3.0, 0.0, 0.0], 0.5, 1.0);
    free_body.linear_velocity[0] = 1.0;
    let joint = RevoluteJoint {
        bodies: [0, 1],
        anchors: [[0.0; 3]; 2],
        axes: [[0.0, 1.0, 0.0]; 2],
        references: [[1.0, 0.0, 0.0]; 2],
        limits: [-0.01, 0.01],
        motor: PositionMotor::default(),
    };
    // The hinge limit correction exceeds the allowed turn at finalization.
    // An unrelated, valid moving body must still keep its accepted pose.
    let mut world = RobotWorld::new(
        robot_context(),
        settings,
        &[fixed, hinge_arm, free_body],
        &[],
        &[joint],
        &[],
    )
    .unwrap();
    let before = world.snapshot().unwrap();
    let after = world.advance_and_snapshot(1).unwrap();
    assert_eq!(after.state.status, WorldStatus::Rejected);
    assert_eq!(after.state.completed_steps, before.state.completed_steps);
    assert_eq!(after.state.bodies, before.state.bodies);
}
