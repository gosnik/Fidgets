//! The sand tray and the slime against the archived C++ toys.

use fidgets_physics::cpu::{SandTool, SandTray, Slime, SlimeTool, SurfaceVertex, Vec3};

/// Compare with the reference line that starts with these words.
fn check(label: &str, actual: impl IntoIterator<Item = f32>) {
    let prefix = format!("{label} ");
    let line = include_str!("reference/toys.txt")
        .lines()
        .find_map(|line| line.strip_prefix(&prefix))
        .unwrap();
    let expected: Vec<f32> = line.split_whitespace().map(|word| word.parse().unwrap()).collect();
    let actual: Vec<_> = actual.into_iter().collect();
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (index, (a, b)) in actual.iter().zip(&expected).enumerate() {
        assert!((a - b).abs() <= 1.0e-4 * (1.0 + b.abs()), "{label} {index}: {a} is not {b}");
    }
}

fn flat(vectors: impl IntoIterator<Item = Vec3>) -> impl Iterator<Item = f32> {
    vectors.into_iter().flat_map(|v| v.to_array())
}

#[test]
fn every_sand_tool_follows_the_archived_tray() {
    for (index, tool) in [SandTool::Rake, SandTool::Dig, SandTool::Pour].into_iter().enumerate() {
        let mut tray = SandTray::new();
        tray.tool = tool;
        tray.sieve = tool == SandTool::Dig;
        for step in 0..360 {
            if step == 60 {
                tray.held = true;
                tray.target = Vec3::new(-0.6, 0.1, 0.4);
            }
            if tray.held && tool != SandTool::Pour {
                tray.previous_target = tray.target;
                tray.target.x += 0.003;
            }
            if tool == SandTool::Pour && step % 12 == 0 {
                tray.pour(Vec3::new(0.2, 0.3, 2.8));
            }
            if step == 200 {
                tray.held = false;
                tray.tilt = [0.3, -0.4];
            }
            tray.step();
            if step % 120 == 119 {
                let grains = tray.grains.iter().step_by(37);
                let values = flat(grains.flat_map(|g| [g.position, g.velocity, g.spin]));
                let count = [tray.grains.len() as f32];
                check(&format!("sand {index} {}", step + 1), count.into_iter().chain(values));
            }
        }
    }
}

#[test]
fn every_slime_tool_follows_the_archived_slime() {
    for (index, tool) in
        [SlimeTool::Pull, SlimeTool::Poke, SlimeTool::Twist].into_iter().enumerate()
    {
        let mut slime = Slime::new();
        slime.tool = tool;
        for step in 0..180 {
            match step {
                30 => assert!(slime.begin_grab(Vec3::new(0.1, -5.0, 0.8), Vec3::Y)),
                31..=119 => {
                    let t = (step - 30) as f32;
                    slime.move_grab(Vec3::new(0.1 + 0.004 * t, -5.0, 0.8 + 0.006 * t), Vec3::Y);
                }
                120 => slime.held = false,
                _ => {}
            }
            slime.step();
            if step % 60 == 59 {
                let mut values = vec![slime.points.len() as f32];
                for p in slime.points.iter().step_by(23) {
                    values.extend(flat([p.position, p.velocity, p.strain.0[1]]));
                    values.push(p.volume);
                }
                check(&format!("slime {index} {}", step + 1), values);
            }
        }
        let surface = slime.surface();
        let mut values = vec![surface.len() as f32];
        for SurfaceVertex { position, normal, uv } in surface.into_iter().step_by(397) {
            values.extend(flat([position, normal]));
            values.extend(uv);
        }
        check(&format!("skin {index}"), values);
    }
}
