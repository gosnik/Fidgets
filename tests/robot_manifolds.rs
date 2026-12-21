use std::sync::{Arc, OnceLock};

use fidgets_physics::{
    Body, Collider, ColliderShape, GpuContext, RayQuery, RobotGpuContext, RobotWorld, Settings,
    WorldStatus,
};

fn robot_context() -> &'static RobotGpuContext {
    static CONTEXT: OnceLock<(GpuContext, RobotGpuContext)> = OnceLock::new();
    &CONTEXT
        .get_or_init(|| {
            let base = pollster::block_on(GpuContext::request())
                .unwrap_or_else(|error| panic!("a headless wgpu adapter is required: {error}"))
                .0;
            let robot = pollster::block_on(RobotGpuContext::new(&base))
                .unwrap_or_else(|error| panic!("robot GPU pipelines must compile: {error}"));
            (base, robot)
        })
        .1
}

fn capsule(body: usize) -> Collider {
    Collider::new(
        body.into(),
        ColliderShape::Capsule {
            radius: 0.5,
            half_length: 0.0,
        },
    )
}

fn ground() -> Collider {
    Collider::new(None, ColliderShape::HalfSpace)
}

fn assert_close(actual: f32, expected: f32, tolerance: f32) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected} +/- {tolerance}, got {actual}"
    );
}

#[test]
fn schedule_colors_touching_bodies_but_not_separated_or_ground_islands() {
    let settings = Settings {
        dt: 0.01,
        gravity: [0.0; 3],
        iterations: 8,
    };
    let left = Body::sphere([-0.45, 0.0, 0.0], 0.5, 1.0);
    let right = Body::sphere([0.45, 0.0, 0.0], 0.5, 1.0);
    let mut touching = RobotWorld::new(
        robot_context(),
        settings,
        &[left, right],
        &[capsule(0), capsule(1)],
        &[],
        &[],
    )
    .expect("valid touching pair");
    touching.advance(1).expect("submit touching pair");
    let touching = touching.snapshot().expect("read touching schedule");
    assert_eq!(
        touching.schedule.colors, 2,
        "active dynamic pair needs distinct colors"
    );
    assert!(touching.schedule.assignment_rounds > 0);

    let far = Body::sphere([5.0, 0.0, 0.0], 0.5, 1.0);
    let mut separated = RobotWorld::new(
        robot_context(),
        settings,
        &[left, far],
        &[capsule(0), capsule(1)],
        &[],
        &[],
    )
    .expect("valid separated pair");
    separated.advance(1).expect("submit separated pair");
    assert_eq!(
        separated
            .snapshot()
            .expect("read separated schedule")
            .schedule
            .colors,
        1
    );

    let settings = Settings {
        gravity: [0.0, -9.81, 0.0],
        ..settings
    };
    let a = Body::sphere([-3.0, 0.45, 0.0], 0.5, 1.0);
    let b = Body::sphere([3.0, 0.45, 0.0], 0.5, 1.0);
    let mut islands = RobotWorld::new(
        robot_context(),
        settings,
        &[a, b],
        &[ground(), capsule(0), capsule(1)],
        &[],
        &[],
    )
    .expect("valid ground islands");
    islands.advance(1).expect("submit ground islands");
    assert_eq!(
        islands
            .snapshot()
            .expect("read island schedule")
            .schedule
            .colors,
        1,
        "constraints sharing only a fixed ground should share a color"
    );
}

#[test]
fn schedule_recolors_after_an_edge_disappears_and_after_mass_reset() {
    let settings = Settings {
        dt: 0.01,
        gravity: [0.0; 3],
        iterations: 4,
    };
    let mut left = Body::sphere([-0.495, 0.0, 0.0], 0.5, 1.0);
    let mut right = Body::sphere([0.495, 0.0, 0.0], 0.5, 1.0);
    left.linear_velocity[0] = -2.0;
    right.linear_velocity[0] = 2.0;
    let bodies = [left, right];
    let mut world = RobotWorld::new(
        robot_context(),
        settings,
        &bodies,
        &[capsule(0), capsule(1)],
        &[],
        &[],
    )
    .unwrap();

    let touching = world.advance_and_snapshot(1).unwrap();
    assert_eq!(touching.schedule.colors, 2);
    let separated = world.advance_and_snapshot(1).unwrap();
    assert!(separated.contacts.is_empty());
    assert_eq!(separated.schedule.colors, 1);
    let reused = world.advance_and_snapshot(1).unwrap();
    assert_eq!(reused.schedule, separated.schedule);

    let still = reused
        .state
        .bodies
        .iter()
        .map(|body| Body::sphere(body.position, body.radius, 0.0))
        .collect::<Vec<_>>();
    world.reset(&still).unwrap();
    let fixed = world.advance_and_snapshot(1).unwrap();
    assert_eq!(fixed.state.status, WorldStatus::Ready);
    assert_eq!(fixed.schedule.colors, 0);
    assert_eq!(fixed.schedule.assignment_rounds, 0);
}

#[test]
fn coloring_budget_rejects_a_65_body_clique_without_committing() {
    let settings = Settings {
        dt: 0.01,
        gravity: [0.0; 3],
        iterations: 1,
    };
    let bodies = vec![Body::sphere([0.0; 3], 0.5, 1.0); 65];
    let colliders: Vec<_> = (0..65).map(capsule).collect();
    let mut world = RobotWorld::new(robot_context(), settings, &bodies, &colliders, &[], &[])
        .expect("valid over-budget graph topology");
    world.advance(1).expect("submit over-budget graph");
    let snapshot = world.snapshot().expect("read rejected graph");
    assert_eq!(snapshot.state.status, WorldStatus::Rejected);
    assert_eq!(snapshot.state.completed_steps, 0);
    assert_eq!(
        snapshot.state.bodies, bodies,
        "failed coloring must retain the prior accepted state"
    );
}

#[test]
fn flat_box_manifold_has_four_spread_points_and_supports_weight() {
    let settings = Settings {
        dt: 0.005,
        gravity: [0.0, -9.81, 0.0],
        iterations: 24,
    };
    let box_body = Body::sphere([0.0, 0.5, 0.0], 0.5, 1.0);
    let box_shape = Collider::new(
        Some(0),
        ColliderShape::Box {
            half_extents: [0.6, 0.5, 0.4],
        },
    );
    let mut world = RobotWorld::new(
        robot_context(),
        settings,
        &[box_body],
        &[ground(), box_shape],
        &[],
        &[],
    )
    .expect("valid box-on-plane world");
    world.advance(80).expect("settle flat box");
    let snapshot = world.snapshot().expect("read box manifold");
    let contacts: Vec<_> = snapshot
        .contacts
        .iter()
        .filter(|contact| contact.colliders == [0, 1])
        .collect();
    assert!(
        contacts.len() >= 4,
        "flat box should publish a four-point manifold: {contacts:?}"
    );
    let mut points: Vec<_> = contacts.iter().map(|contact| contact.point).collect();
    points.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[2].total_cmp(&b[2])));
    points.dedup_by(|a, b| (a[0] - b[0]).abs() < 0.05 && (a[2] - b[2]).abs() < 0.05);
    assert!(
        points.len() >= 4,
        "manifold points were not well-spaced: {points:?}"
    );
    let normal_force: f32 = contacts.iter().map(|contact| contact.normal_force).sum();
    assert_close(normal_force, 9.81, 3.0);
    let orientation = snapshot.state.bodies[0].orientation;
    assert!(
        orientation[0].abs() < 0.08 && orientation[2].abs() < 0.08,
        "flat box tilted: {orientation:?}"
    );
}

#[test]
fn rotated_box_faces_clip_to_an_eight_point_manifold() {
    let settings = Settings {
        dt: 0.005,
        gravity: [0.0, -9.81, 0.0],
        iterations: 24,
    };
    let shape = ColliderShape::Box {
        half_extents: [1.0, 0.5, 1.0],
    };
    let mut floor = Collider::new(None, shape.clone());
    floor.center = [0.0, -0.5, 0.0];
    let mut upper = Collider::new(Some(0), shape);
    upper.orientation = glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_4).to_array();
    let body = Body::sphere([0.0, 0.5, 0.0], 0.5, 1.0);
    let mut world = RobotWorld::new(
        robot_context(),
        settings,
        &[body],
        &[floor, upper],
        &[],
        &[],
    )
    .expect("valid rotated box stack");
    world.advance(1).expect("submit clipped face contact");
    let snapshot = world.snapshot().expect("read clipped face contact");
    assert_eq!(snapshot.state.status, WorldStatus::Ready);
    assert_eq!(
        snapshot.contacts.len(),
        8,
        "expected the full clipped octagon: {:?}",
        snapshot.contacts
    );
    for (index, contact) in snapshot.contacts.iter().enumerate() {
        assert_eq!(contact.manifold_point, index as u32);
        assert_close(contact.normal_a_to_b[1], 1.0, 1.0e-4);
    }
}

fn toe_hull(body: Option<usize>) -> Collider {
    Collider::new(
        body,
        ColliderShape::ConvexHull {
            points: Arc::from([
                [-0.7, -0.25, -0.35],
                [0.8, -0.25, -0.25],
                [0.35, -0.25, 0.4],
                [-0.35, 0.35, -0.2],
                [0.45, 0.25, -0.15],
                [0.1, 0.3, 0.3],
            ]),
        },
    )
}

#[test]
fn asymmetric_convex_toe_contacts_box_and_plane_and_rays_exit_interior() {
    let settings = Settings {
        dt: 0.01,
        gravity: [0.0; 3],
        iterations: 16,
    };
    let toe = Body::sphere([0.0, 0.1, 0.0], 0.5, 1.0);
    let terrain_box = Collider::new(
        None,
        ColliderShape::Box {
            half_extents: [0.5, 0.2, 0.5],
        },
    );
    let mut box_world = RobotWorld::new(
        robot_context(),
        settings,
        &[toe],
        &[terrain_box, toe_hull(Some(0))],
        &[],
        &[],
    )
    .expect("valid convex toe against box");
    box_world.advance(1).expect("submit convex-box contact");
    assert!(
        box_world
            .snapshot()
            .expect("read convex-box contact")
            .contacts
            .iter()
            .any(|contact| contact.colliders == [0, 1])
    );

    let mut plane_world = RobotWorld::new(
        robot_context(),
        settings,
        &[toe],
        &[ground(), toe_hull(Some(0))],
        &[],
        &[],
    )
    .expect("valid convex toe against plane");
    plane_world.advance(1).expect("submit convex-plane contact");
    assert!(
        plane_world
            .snapshot()
            .expect("read convex-plane contact")
            .contacts
            .iter()
            .any(|contact| contact.colliders == [0, 1])
    );

    let rays = [
        RayQuery::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 5.0),
        RayQuery::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.1),
    ];
    let hits = plane_world
        .raycast_batch(&rays)
        .expect("convex interior rays");
    assert!(hits[0].is_some(), "inside convex ray must report its exit");
    assert!(
        hits[1].is_none(),
        "short interior ray must not reach the convex exit"
    );
}

#[test]
fn coplanar_convex_hull_is_rejected() {
    let points: Arc<[[f32; 3]]> = Arc::from([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
    ]);
    let result = RobotWorld::new(
        robot_context(),
        Settings::default(),
        &[Body::sphere([0.0; 3], 0.5, 1.0)],
        &[Collider::new(Some(0), ColliderShape::ConvexHull { points })],
        &[],
        &[],
    );
    assert!(result.is_err(), "coplanar convex input must be rejected");
}

fn rectangular_hull(body: Option<usize>, half_extents: [f32; 3]) -> Collider {
    let vertices: [[f32; 3]; 8] = std::array::from_fn(|index| {
        std::array::from_fn(|axis| {
            if index & (1 << axis) == 0 {
                -half_extents[axis]
            } else {
                half_extents[axis]
            }
        })
    });
    Collider::new(
        body,
        ColliderShape::ConvexHull {
            points: Arc::from(vertices),
        },
    )
}

#[test]
fn convex_edge_axis_separates_a_sphere_with_overlapping_face_projections() {
    let cube = rectangular_hull(None, [0.5; 3]);
    let settings = Settings {
        gravity: [0.0; 3],
        ..Settings::default()
    };
    let sphere = Body::sphere([0.9, 0.9, 0.0], 0.5, 1.0);
    let mut world = RobotWorld::new(
        robot_context(),
        settings,
        &[sphere],
        &[cube, capsule(0)],
        &[],
        &[],
    )
    .expect("valid sphere and hull edge");
    world.advance(1).expect("submit separated edge interval");
    let separated = world.snapshot().expect("read separated edge");
    assert_eq!(separated.state.status, WorldStatus::Ready);
    assert!(separated.contacts.is_empty());
    assert_eq!(separated.state.bodies[0].position, sphere.position);

    let mut approaching = Body::sphere([0.84, 0.84, 0.0], 0.5, 1.0);
    approaching.linear_velocity = [-0.5, -0.5, 0.0];
    world
        .reset(&[approaching])
        .expect("start closer to the hull edge");
    world.advance(1).expect("submit touching edge interval");
    let touching = world.snapshot().expect("read touching edge");
    assert_eq!(touching.state.status, WorldStatus::Ready);
    let contact = touching.contacts.first().expect("edge contact");
    assert!(contact.normal_a_to_b[0] > 0.5 && contact.normal_a_to_b[1] > 0.5);
}

#[test]
fn heightfield_peak_contacts_the_middle_of_a_convex_toe() {
    let terrain = Collider::new(
        None,
        ColliderShape::HeightField {
            rows: 3,
            columns: 3,
            spacing: [1.0; 2],
            heights: Arc::from([0.0, 0.0, 0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 0.0]),
        },
    );
    // Every hull corner is clear. The central grid point penetrates the bottom face.
    let body = Body::sphere([1.0, 0.65, 1.0], 0.5, 1.0);
    let toe = rectangular_hull(Some(0), [0.75, 0.15, 0.75]);
    let settings = Settings {
        gravity: [0.0; 3],
        iterations: 16,
        ..Settings::default()
    };
    let mut world = RobotWorld::new(
        robot_context(),
        settings,
        &[body],
        &[terrain, toe],
        &[],
        &[],
    )
    .expect("valid toe over terrain peak");
    world.advance(1).expect("submit peak contact");
    let result = world.snapshot().expect("read peak contact");
    assert_eq!(result.state.status, WorldStatus::Ready);
    let contact = result
        .contacts
        .first()
        .expect("terrain peak must contact the hull interior");
    assert_close(contact.point[0], 1.0, 1.0e-3);
    assert_close(contact.point[2], 1.0, 1.0e-3);
    assert!(contact.normal_force > 0.0 && contact.normal_a_to_b[1] > 0.9);
    assert!(result.state.bodies[0].position[1] > 0.7);
}

#[test]
fn lateral_motion_does_not_inflate_the_heightfield_contact_window() {
    let terrain = Collider::new(
        None,
        ColliderShape::HeightField {
            rows: 128,
            columns: 128,
            spacing: [0.01; 2],
            heights: vec![0.0; 128 * 128].into(),
        },
    );
    let foot = Collider::new(
        Some(0),
        ColliderShape::Capsule {
            radius: 0.05,
            half_length: 0.0,
        },
    );
    let mut body = Body::sphere([0.2, 0.05, 0.5], 0.05, 1.0);
    body.linear_velocity = [180.0, 0.0, 0.0];
    let settings = Settings {
        gravity: [0.0, -9.81, 0.0],
        ..Settings::default()
    };
    let mut world = RobotWorld::new(
        robot_context(),
        settings,
        &[body],
        &[terrain, foot],
        &[],
        &[],
    )
    .expect("valid small foot on a large terrain grid");
    world.advance(1).expect("submit fast lateral step");
    let result = world.snapshot().expect("read fast lateral step");
    assert_eq!(result.state.status, WorldStatus::Ready);
    assert_close(result.state.bodies[0].position[0], 1.1, 0.001);
    assert_close(result.state.bodies[0].position[1], 0.05, 0.001);
    assert!(
        result
            .contacts
            .iter()
            .any(|contact| contact.bodies == [None, Some(0)])
    );
}

#[test]
fn one_bodys_contacts_can_cross_workgroup_batches() {
    let settings = Settings {
        dt: 0.005,
        gravity: [0.0, -9.81, 0.0],
        iterations: 12,
    };
    let box_body = Body::sphere([0.0, 0.5, 0.0], 0.5, 1.0);
    // The same box has 68 face witnesses. In the second world, an unrelated
    // sphere shifts its first witness by 17 slots in the color's worklist.
    let run = |offset: bool, ground_count| {
        let mut bodies = Vec::new();
        let mut colliders: Vec<_> = (0..ground_count).map(|_| ground()).collect();
        if offset {
            bodies.push(Body::sphere([4.0, 0.5, 0.0], 0.5, 1.0));
            colliders.push(capsule(0));
        }
        let id = bodies.len();
        bodies.push(box_body);
        colliders.push(Collider::new(
            Some(id),
            ColliderShape::Box {
                half_extents: [0.6, 0.5, 0.4],
            },
        ));
        let mut world =
            RobotWorld::new(robot_context(), settings, &bodies, &colliders, &[], &[]).unwrap();
        world.advance(8).unwrap();
        let snapshot = world.snapshot().unwrap();
        assert_eq!(snapshot.state.completed_steps, 8);
        let impulses: Vec<_> = snapshot
            .contacts
            .iter()
            .filter(|c| c.bodies.contains(&Some(id)))
            .map(|c| c.normal_impulse)
            .collect();
        assert_eq!(impulses.len(), ground_count * 4);
        (snapshot.state.bodies[id], impulses)
    };
    assert_eq!(run(false, 17), run(true, 17));
    // The box alone fills the compact list. The extra independent sphere
    // exceeds its capacity and exercises the exact full-array fallback.
    assert_eq!(run(false, 56), run(true, 56));
}

#[test]
fn worklist_tracks_manifold_growth_and_release_without_recoloring() {
    let settings = Settings {
        dt: 0.005,
        gravity: [0.0, -9.81, 0.0],
        iterations: 24,
    };
    let mut body = Body::sphere([0.0, 0.54, 0.0], 0.5, 1.0);
    body.orientation = glam::Quat::from_euler(glam::EulerRot::XYZ, 0.03, 0.0, 0.04).to_array();
    let box_shape = Collider::new(
        Some(0),
        ColliderShape::Box {
            half_extents: [0.6, 0.5, 0.4],
        },
    );
    let mut world = RobotWorld::new(
        robot_context(),
        settings,
        &[body],
        &[ground(), box_shape],
        &[],
        &[],
    )
    .expect("valid tilted box");

    let mut saw_partial_manifold = false;
    for _ in 0..80 {
        let snapshot = world.advance_and_snapshot(1).expect("observe landing");
        assert_eq!(snapshot.state.status, WorldStatus::Ready);
        assert_eq!(snapshot.schedule.colors, 1);
        let count = snapshot
            .contacts
            .iter()
            .filter(|p| p.normal_force > 0.0)
            .count();
        saw_partial_manifold |= (1..4).contains(&count);
    }
    let settled = world.snapshot().expect("observe settled box");
    assert!(
        saw_partial_manifold,
        "landing should load a subset of the box corners"
    );
    assert_eq!(settled.schedule.colors, 1);
    assert_eq!(
        settled
            .contacts
            .iter()
            .filter(|p| p.normal_force > 0.0)
            .count(),
        4
    );
    assert_close(
        settled.contacts.iter().map(|p| p.normal_force).sum(),
        9.81,
        3.0,
    );

    world
        .set_wrench(0, [0.0, 30.0, 0.0], [0.0; 3])
        .expect("lift settled box");
    let lifted = world
        .advance_and_snapshot(20)
        .expect("observe box lifting off");
    assert_eq!(lifted.state.status, WorldStatus::Ready);
    assert_eq!(lifted.schedule.colors, 1);
    assert!(
        lifted.contacts.is_empty(),
        "lift-off must clear the prior manifold"
    );
    assert!(lifted.state.bodies[0].position[1] > settled.state.bodies[0].position[1] + 0.04);

    world.reset(&[body]).expect("reset after lift-off");
    let reset = world
        .advance_and_snapshot(1)
        .expect("observe first step after reset");
    assert_eq!(reset.state.status, WorldStatus::Ready);
    assert_eq!(reset.schedule.colors, 1);
    assert!(reset.contacts.is_empty());
}
