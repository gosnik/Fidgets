use std::sync::OnceLock;

use fidgets_physics::{ChainParticle, ChainSettings, GpuContext, Settings, WorldStatus, XpbdChain};

fn context() -> &'static GpuContext {
    static CONTEXT: OnceLock<GpuContext> = OnceLock::new();
    CONTEXT.get_or_init(|| {
        pollster::block_on(GpuContext::request())
            .unwrap_or_else(|error| panic!("a headless wgpu adapter is required: {error}"))
            .0
    })
}

fn particle(position: [f32; 3], inverse_mass: f32) -> ChainParticle {
    ChainParticle {
        position,
        inverse_mass,
        velocity: [0.0; 3],
    }
}

fn close(a: f32, b: f32, tolerance: f32) {
    assert!(
        (a - b).abs() <= tolerance,
        "expected {b} +/- {tolerance}, got {a}"
    );
}

#[test]
fn grab_release_and_reset_restore_initial_particles() {
    let mut chain = XpbdChain::demo(context()).unwrap();
    let initial = chain.snapshot().unwrap().particles;
    chain.set_grab(Some((16, [0.2, -0.6, 0.0]))).unwrap();
    chain.advance(240).unwrap();
    let held = chain.snapshot().unwrap();
    assert!(held.particles[16].position[1] < -0.1);
    chain.set_grab(None).unwrap();
    chain.advance(1200).unwrap();
    let released = chain.snapshot().unwrap();
    assert_eq!(released.status, WorldStatus::Ready);
    assert_eq!(released.completed_steps, 1440);
    assert_eq!(released.particles[0], initial[0]);
    assert_eq!(released.particles[32], initial[32]);
    assert!(released.particles[16].position[1] > held.particles[16].position[1]);
    assert!(released
        .particles
        .iter()
        .all(|p| p.position[2] == 0.0 && p.position.iter().all(|x| x.abs() < 2.0)));
    chain.reset();
    let reset = chain.snapshot().unwrap();
    assert_eq!(reset.particles, initial);
    assert_eq!(reset.completed_steps, 0);
}

#[test]
fn lower_compliance_produces_stiffer_chain() {
    let initial = [
        particle([0.0, 0.0, 0.0], 0.0),
        particle([0.2, 0.0, 0.0], 1.0),
    ];
    let settings = ChainSettings {
        step: Settings {
            gravity: [0.0; 3],
            ..Settings::default()
        },
        ..ChainSettings::default()
    };
    let mut soft = XpbdChain::new(context(), settings, &initial).expect("soft chain");
    soft.set_compliance(0.01).expect("soft compliance");
    soft.advance(1).expect("soft step");
    let mut stiff = XpbdChain::new(context(), settings, &initial).expect("stiff chain");
    stiff.set_compliance(0.0).expect("stiff compliance");
    stiff.advance(1).expect("stiff step");
    let soft_error =
        (soft.snapshot().expect("soft snapshot").particles[1].position[0] - 0.05).abs();
    let stiff_error =
        (stiff.snapshot().expect("stiff snapshot").particles[1].position[0] - 0.05).abs();
    assert!(stiff_error < soft_error);
}

#[test]
fn two_particle_compliance_matches_xpbd_iteration_solution() {
    let initial = [
        particle([0.0, 0.0, 0.0], 0.0),
        particle([0.2, 0.0, 0.0], 1.0),
    ];
    let settings = ChainSettings {
        step: Settings {
            iterations: 8,
            gravity: [0.0; 3],
            ..Settings::default()
        },
        compliance: 0.000025,
        damping: 0.0,
        ..ChainSettings::default()
    };
    let mut chain = XpbdChain::new(context(), settings, &initial).expect("chain");
    chain.advance(1).expect("one step");
    let snapshot = chain.snapshot().expect("snapshot");
    let alpha = settings.compliance / (settings.step.dt * settings.step.dt);
    let expected = 0.2 - (0.2 - settings.rest_length) / (1.0 + alpha);
    close(snapshot.particles[1].position[0], expected, 2.0e-4);
    close(
        snapshot.particles[1].velocity[0],
        (expected - 0.2) / settings.step.dt,
        3.0e-2,
    );
    // The multiplier must start at zero again on the next interval.
    chain.advance(1).unwrap();
    let predicted = 2.0 * expected - 0.2;
    let next = predicted - (predicted - settings.rest_length) / (1.0 + alpha);
    close(
        chain.snapshot().unwrap().particles[1].position[0],
        next,
        1e-6,
    );
}

#[test]
fn last_link_of_full_chain_solves_in_three_dimensions() {
    let mut initial = [particle([0.0; 3], 0.0); 256];
    initial[255] = particle([0.0, 0.0, 1.0], 1.0);
    let settings = ChainSettings {
        step: Settings {
            gravity: [0.0; 3],
            ..Settings::default()
        },
        compliance: 0.0,
        ..ChainSettings::default()
    };
    let mut chain = XpbdChain::new(context(), settings, &initial).unwrap();
    chain.advance(1).unwrap();
    let state = chain.snapshot().unwrap();
    assert_eq!(state.status, WorldStatus::Ready);
    assert_eq!(state.particles[..255], initial[..255]);
    close(state.particles[255].position[2], settings.rest_length, 1e-6);
}

#[test]
fn rejected_step_preserves_whole_chain_until_reset() {
    let mut chain = XpbdChain::demo(context()).unwrap();
    let initial = chain.snapshot().unwrap().particles;
    chain.set_grab(Some((16, [1e8, 0.0, 0.0]))).unwrap();
    chain.advance(1).unwrap();
    chain.set_grab(None).unwrap();
    chain.advance(2).unwrap();
    let rejected = chain.snapshot().unwrap();
    assert_eq!(rejected.status, WorldStatus::Rejected);
    assert_eq!(rejected.completed_steps, 0);
    assert_eq!(rejected.particles, initial);
    chain.reset();
    chain.advance(1).unwrap();
    assert_eq!(chain.snapshot().unwrap().completed_steps, 1);
}
