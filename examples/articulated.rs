//! Time a small articulated world and a large pile of boxes.
use fidgets_physics::{
    Body, Collider, ColliderShape, GpuContext, PositionMotor, RevoluteJoint, RobotGpuContext, RobotWorld, Settings,
    WorldStatus,
};
use std::time::Instant;

fn floor() -> Collider {
    let mut floor = Collider::new(None, ColliderShape::Box { half_extents: [100.0, 100.0, 0.5] });
    floor.center = [0.0, 0.0, -0.5];
    floor
}

fn link(position: [f32; 3], half: f32) -> Body {
    Body { principal_inertia: [half * half * 2.0 / 3.0; 3], ..Body::sphere(position, half, 1.0) }
}

fn time(label: &str, world: &mut RobotWorld, steps: u32) -> Result<(), Box<dyn std::error::Error>> {
    // Compile and warm up before timing the batch.
    world.advance_and_snapshot(10)?;
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let start = Instant::now();
        let state = world.advance_and_snapshot(steps)?.state;
        best = best.min(start.elapsed().as_secs_f64());
        if state.status != WorldStatus::Ready {
            return Err(format!("{label} stopped after {} steps", state.completed_steps).into());
        }
    }
    println!("{label}: {:.1} us per step", best * 1.0e6 / f64::from(steps));
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (gpu, adapter) = pollster::block_on(GpuContext::request())?;
    let context = pollster::block_on(RobotGpuContext::new(&gpu))?;
    println!("{} ({:?})", adapter.name, adapter.backend);
    let settings = Settings { dt: 1.0 / 240.0, iterations: 8, gravity: [0.0, 0.0, -9.81] };
    for links in [12, 60] {
        let mut colliders = vec![floor()];
        let mut bodies = Vec::new();
        let mut joints = Vec::new();
        for index in 0..links {
            bodies.push(link([0.4 * index as f32, 0.0, 0.11], 0.1));
            colliders.push(Collider::new(Some(index), ColliderShape::Box { half_extents: [0.1; 3] }));
            if index > 0 {
                joints.push(RevoluteJoint {
                    bodies: [index - 1, index],
                    anchors: [[0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]],
                    axes: [[0.0, 1.0, 0.0]; 2],
                    references: [[1.0, 0.0, 0.0]; 2],
                    limits: [-1.0, 1.0],
                    motor: PositionMotor::default(),
                });
            }
        }
        let mut world = RobotWorld::new(&context, settings, &bodies, &colliders, &joints, &[])?;
        time(&format!("{links} hinged links"), &mut world, 400)?;
    }
    let side: usize = std::env::args().nth(1).map_or(Ok(0), |side| side.parse())?;
    if side > 0 {
        let mut colliders = vec![floor()];
        let mut bodies = Vec::new();
        for z in 0..5 {
            for index in 0..(side - z).pow(2) {
                let [x, y] = [index % (side - z), index / (side - z)].map(|i| 0.5 * i as f32 + 0.25 * z as f32);
                colliders.push(Collider::new(Some(bodies.len()), ColliderShape::Box { half_extents: [0.2; 3] }));
                bodies.push(link([x - 40.0, y - 40.0, 0.2 + 0.4 * z as f32], 0.2));
            }
        }
        let mut world = RobotWorld::new(&context, settings, &bodies, &colliders, &[], &[])?;
        time(&format!("{} stacked boxes", bodies.len()), &mut world, 60)?;
    }
    Ok(())
}
