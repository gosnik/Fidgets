use fidgets_physics::{Body, GpuContext, GpuWorld, Plane, Settings, WorldStatus};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (gpu, adapter) = pollster::block_on(GpuContext::request())?;
    let settings = Settings::default();
    let floor = Plane {
        normal: [0.0, 0.0, 1.0],
        offset: 0.0,
        friction: 0.6,
    };
    let count = 1_024;
    let bodies: Vec<_> = (0..count)
        .map(|index| {
            let mut body = Body::sphere([index as f32, 0.0, 1.0], 0.1, 1.0);
            body.linear_velocity[1] = 1.0;
            body
        })
        .collect();
    let mut world = GpuWorld::new(&gpu, settings, &bodies, &[floor])?;
    // Compile and run a dispatch before timing the batch.
    world.advance(1)?;
    world.snapshot()?;
    world.reset(&bodies)?;
    world.snapshot()?;

    let steps = 400;
    let start = Instant::now();
    world.advance(steps)?;
    let result = world.snapshot()?;
    let elapsed = start.elapsed().as_secs_f64();
    if result.status != WorldStatus::Ready || result.completed_steps != steps {
        return Err(format!("simulation stopped after {} steps", result.completed_steps).into());
    }
    println!("{} ({:?})", adapter.name, adapter.backend);
    println!("{count} spheres × {steps} steps in {elapsed:.3} s, including final readback");
    println!("sample position: {:?}", result.bodies[0].position);
    Ok(())
}
