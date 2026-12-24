//! Sand, slime and soft bodies against known physics.

mod common;
use common::{make, on_gpu};
use fidgets::{
    Body, BodyHandle, Collider, Error, Filter, Grains, MatterHandle, Pose, Quat, Settings, Shape,
    Slime, Soft, SoftSpring, Vec3, World, fill_box,
};

const DT: f32 = 1.0 / 60.0;
const G: f32 = 9.81;

fn world() -> World {
    make(Settings::default())
}

fn space() -> World {
    make(Settings { gravity: Vec3::ZERO, sleep: None, ..Settings::default() })
}

/// A floor with walls around a square.
fn tray(world: &mut World, half: f32) {
    let ground = world.add_body(Body::fixed()).unwrap();
    world.add_collider(ground, Collider::new(Shape::half_space(Vec3::Y).unwrap())).unwrap();
    for (x, z) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
        let long = |across: f32| if across == 0.0 { half + 0.4 } else { 0.2 };
        let shape = Shape::cuboid(Vec3::new(long(x), 2.0, long(z))).unwrap();
        let place = Vec3::new(x * (half + 0.2), 2.0, z * (half + 0.2));
        let pose = Pose::from_parts(place, Quat::IDENTITY);
        world.add_collider(ground, Collider::new(shape).pose(pose)).unwrap();
    }
}

fn ball(world: &mut World, place: Vec3, radius: f32, density: f32) -> BodyHandle {
    let body = world.add_body(Body::dynamic().position(place)).unwrap();
    let shape = Shape::ball(radius).unwrap();
    world.add_collider(body, Collider::new(shape).density(density)).unwrap();
    body
}

fn cuboid(world: &mut World, place: Vec3, half: Vec3, density: f32) -> BodyHandle {
    let body = world.add_body(Body::dynamic().position(place)).unwrap();
    let shape = Shape::cuboid(half).unwrap();
    world.add_collider(body, Collider::new(shape).density(density)).unwrap();
    body
}

/// Places that aren't quite regular.
fn shaken(mut places: Vec<Vec3>, by: f32) -> Vec<Vec3> {
    for (at, place) in places.iter_mut().enumerate() {
        let t = at as f32;
        *place += by * Vec3::new((12.9 * t).sin(), (7.7 * t).sin(), (3.1 * t).sin());
    }
    places
}

fn steps(world: &mut World, count: usize) {
    (0..count).for_each(|_| world.step(DT).unwrap());
}

fn middle(world: &World, matter: MatterHandle) -> Vec3 {
    let places = world.points(matter).unwrap().positions;
    places.iter().sum::<Vec3>() / places.len() as f32
}

fn lowest(world: &World, matter: MatterHandle) -> f32 {
    let places = world.points(matter).unwrap().positions;
    places.iter().map(|place| place.y).fold(f32::INFINITY, f32::min)
}

fn highest(world: &World, matter: MatterHandle) -> f32 {
    let places = world.points(matter).unwrap().positions;
    places.iter().map(|place| place.y).fold(f32::NEG_INFINITY, f32::max)
}

/// Momentum and angular momentum of bodies and of matter with this mass per
/// point.
fn momentum(world: &World, matter: &[(MatterHandle, Vec<f32>)]) -> (Vec3, Vec3) {
    let (mut push, mut turn) = (Vec3::ZERO, Vec3::ZERO);
    for (_, body) in world.bodies().filter(|(_, body)| body.mass() > 0.0) {
        let own = body.mass() * body.velocity();
        push += own;
        turn += body.center_of_mass().cross(own) + body.inertia() * body.spin();
    }
    for (matter, masses) in matter {
        let points = world.points(*matter).unwrap();
        for ((place, velocity), mass) in points.positions.iter().zip(points.velocities).zip(masses)
        {
            push += *mass * *velocity;
            turn += place.cross(*mass * *velocity);
        }
    }
    (push, turn)
}

fn grain_mass(grains: &Grains) -> f32 {
    4.0 / 3.0 * std::f32::consts::PI * grains.radius.powi(3) * grains.density
}

/// Each tetrahedron gives a quarter of its mass to each of its nodes.
fn soft_masses(soft: &Soft) -> Vec<f32> {
    let mut masses = vec![0.0; soft.nodes.len()];
    for nodes in &soft.tetrahedra {
        let [a, b, c, d] = nodes.map(|node| soft.nodes[node as usize]);
        let volume = (b - a).cross(c - a).dot(d - a) / 6.0;
        nodes.iter().for_each(|&node| masses[node as usize] += 0.25 * volume * soft.density);
    }
    masses
}

/// Sand, slime or a soft block of about the same size, and its masses.
fn lump(world: &mut World, kind: usize, center: Vec3) -> (MatterHandle, Vec<f32>) {
    let half = Vec3::splat(0.3);
    match kind {
        0 => {
            let grains = Grains::default();
            let places = shaken(fill_box(center - half, center + half, 0.1), 0.003);
            let matter = world.add_grains(grains, &places).unwrap();
            (matter, vec![grain_mass(&grains); places.len()])
        }
        1 => {
            let slime = Slime::default();
            let places = fill_box(center - half, center + half, slime.spacing);
            let matter = world.add_slime(slime, &places).unwrap();
            (matter, vec![slime.density * slime.spacing.powi(3); places.len()])
        }
        _ => {
            let soft = Soft::block(center, 2.0 * half, [4; 3]).unwrap();
            (world.add_soft(&soft).unwrap(), soft_masses(&soft))
        }
    }
}

#[test]
fn everything_shares_momentum() {
    for kind in 0..3 {
        let mut world = space();
        let lump = lump(&mut world, kind, Vec3::ZERO);
        let ball = ball(&mut world, Vec3::new(-1.2, 0.1, 0.05), 0.25, 2000.0);
        world.set_velocity(ball, Vec3::new(4.0, 0.0, 0.0), Vec3::new(0.0, 3.0, 5.0)).unwrap();
        let lumps = [lump];
        let (push, turn) = momentum(&world, &lumps);
        steps(&mut world, 60);
        let after = momentum(&world, &lumps);
        // The ball gave a good part of its momentum away.
        assert!(world.body(ball).unwrap().velocity().x < 3.6, "kind {kind} was not hit");
        let lost = (after.0 - push).length() / push.length();
        assert!(lost < 2.0e-3, "kind {kind} lost {lost} of the momentum");
        let lost = (after.1 - turn).length() / push.length();
        assert!(lost < 2.0e-2, "kind {kind} lost {lost} of the angular momentum");
    }
}

#[test]
fn different_matter_shares_momentum() {
    for (a, b) in [(0, 1), (0, 2), (1, 2), (2, 2)] {
        let mut world = space();
        let first = lump(&mut world, a, Vec3::new(-0.5, 0.0, 0.0));
        let second = lump(&mut world, b, Vec3::new(0.5, 0.05, 0.0));
        world.edit_points(first.0, |_, _, velocity| velocity.x = 3.0).unwrap();
        let before = middle(&world, second.0);
        let lumps = [first, second];
        let (push, _) = momentum(&world, &lumps);
        steps(&mut world, 40);
        let after = momentum(&world, &lumps).0;
        assert!((after - push).length() < 2.0e-3 * push.length(), "{a} and {b}: {push} {after}");
        // They did meet, and hardly passed through each other.
        assert!(middle(&world, lumps[1].0).x > before.x + 0.1, "{a} passed through {b}");
        assert!(middle(&world, lumps[1].0).x > middle(&world, lumps[0].0).x + 0.2);
    }
}

#[test]
fn a_stack_weighs_on_sand_and_slime() {
    for slimy in [false, true] {
        let mut world = world();
        tray(&mut world, 1.0);
        let (low, high) = (Vec3::new(-1.0, 0.0, -1.0), Vec3::new(1.0, 0.6, 1.0));
        if slimy {
            let slime = Slime { flow: 0.0, ..Slime::default() };
            world.add_slime(slime, &fill_box(low, high, slime.spacing)).unwrap();
        } else {
            world
                .add_grains(Grains::default(), &shaken(fill_box(low, high, 0.105), 0.004))
                .unwrap();
        }
        let half = Vec3::new(0.4, 0.2, 0.4);
        let stack: Vec<BodyHandle> = (0..4)
            .map(|at| {
                cuboid(&mut world, Vec3::new(0.0, 0.85 + 0.401 * at as f32, 0.0), half, 300.0)
            })
            .collect();
        steps(&mut world, 180);
        let weight = stack.iter().map(|&body| world.body(body).unwrap().mass()).sum::<f32>() * G;
        let mut load = Vec3::ZERO;
        let start = world.body(stack[0]).unwrap().pose().translation;
        for _ in 0..60 {
            world.step(DT).unwrap();
            load += world.matter_load(stack[0]).unwrap().0 / 60.0;
            // The others don't touch it.
            assert_eq!(world.matter_load(stack[2]).unwrap().0, Vec3::ZERO);
        }
        let share = load.y / DT / weight;
        // While all sleep the GPU goes on telling of the last step before.
        let limit = if on_gpu() { 0.03 } else { 0.01 };
        assert!((share - 1.0).abs() < limit, "slimy {slimy}: the lowest box carries {share}");
        let moved = world.body(stack[0]).unwrap().pose().translation.distance(start);
        assert!(moved < 0.005, "slimy {slimy}: the stack moved by {moved}");
        let tall = world.body(stack[3]).unwrap().pose().translation.y - start.y;
        assert!((tall - 1.2).abs() < 0.01, "slimy {slimy}: the stack is {tall} high");
    }
}

/// How steep a heap of poured grains gets, in degrees.
fn slope(friction: f32) -> f32 {
    let mut world = world();
    let ground = world.add_body(Body::fixed()).unwrap();
    let floor = Collider::new(Shape::half_space(Vec3::Y).unwrap()).friction(1.0);
    world.add_collider(ground, floor).unwrap();
    let grains = Grains { radius: 0.03, friction, ..Grains::default() };
    let mut heap = Vec::new();
    for round in 0..36 {
        let (low, high) = (Vec3::new(-0.15, 1.2, -0.15), Vec3::new(0.15, 1.5, 0.15));
        let places = shaken(fill_box(low, high, 0.07), 0.02 + 1.0e-4 * round as f32);
        heap.push(world.add_grains(grains, &places).unwrap());
        steps(&mut world, 15);
    }
    steps(&mut world, 240);
    let mut rings = [0.0f32; 40];
    for &part in &heap {
        for place in world.points(part).unwrap().positions {
            let ring = (place.x.hypot(place.z) / 0.08) as usize;
            if let Some(ring) = rings.get_mut(ring) {
                *ring = ring.max(place.y);
            }
        }
    }
    let foot = rings.iter().rposition(|&height| height > 0.12).unwrap_or(1).max(2);
    ((rings[1] - rings[foot]) / (0.08 * (foot - 1) as f32)).atan().to_degrees()
}

#[test]
fn sand_heaps_up_as_steep_as_its_friction_allows() {
    let slippery = slope(0.0);
    assert!(slippery < 3.0, "grains without friction made a slope of {slippery}");
    let sand = slope(0.3);
    assert!((26.0..38.0).contains(&sand), "sand made a slope of {sand}");
    let rough = slope(0.6);
    assert!(rough > sand + 10.0, "rough grains made a slope of {rough}, sand {sand}");
}

/// How far a hanging bar gets longer, over what theory says.
fn stretch(young: f32, cells: u32, substeps: u32) -> f32 {
    let settings = Settings { sleep: None, substeps, ..Settings::default() };
    let mut world = make(settings);
    let mut soft =
        Soft::block(Vec3::ZERO, Vec3::new(0.2, 1.0, 0.2), [cells, 5 * cells, cells]).unwrap();
    (soft.young, soft.poisson, soft.damping) = (young, 0.3, 0.01);
    let limit = soft.stiffest(DT / substeps as f32).unwrap();
    assert!(young < limit, "{young} Pa is above the limit of {limit}");
    let end = soft.nodes.iter().map(|node| node.y).fold(0.0, f32::max);
    let matter = world.add_soft(&soft).unwrap();
    for (at, node) in soft.nodes.iter().enumerate().filter(|(_, node)| node.y > end - 1.0e-4) {
        world.pin_point(matter, at, None, *node).unwrap();
    }
    steps(&mut world, 500);
    let long = 2.0 * end;
    (-end - lowest(&world, matter)) / (soft.density * G * long * long / (2.0 * young))
}

#[test]
fn a_hanging_bar_stretches_as_theory_says() {
    for (young, cells, substeps) in [(1.0e5, 2, 8), (1.0e5, 4, 8), (3.0e5, 2, 8), (1.0e6, 2, 24)] {
        let ratio = stretch(young, cells, substeps);
        assert!((ratio - 1.0).abs() < 0.04, "E = {young}, {cells} cells: {ratio} of theory");
    }
}

#[test]
fn stiff_matter_keeps_its_shape_and_spin() {
    for (young, cells) in [(1.0e7, 2), (1.0e10, 3)] {
        let mut world = space();
        let size = Vec3::new(1.0, 0.2, 0.2);
        let mut soft = Soft::block(Vec3::ZERO, size, [5 * cells, cells, cells]).unwrap();
        soft.young = young;
        let matter = world.add_soft(&soft).unwrap();
        // Turning, and every point pushed another way.
        world
            .edit_points(matter, |at, place, velocity| {
                let t = at as f32;
                let shake = Vec3::new((12.9 * t).sin(), (7.7 * t).sin(), (3.1 * t).sin());
                *velocity = Vec3::new(0.0, 0.0, 6.0).cross(*place) + 0.3 * shake;
            })
            .unwrap();
        let lumps = [(matter, soft_masses(&soft))];
        let before = momentum(&world, &lumps).1;
        steps(&mut world, 300);
        let lost = (momentum(&world, &lumps).1 - before).length() / before.length();
        assert!(lost < 0.002, "E = {young}, {cells} cells: lost {lost} of its spin");
        let places = world.points(matter).unwrap().positions;
        let ends = [0, places.len() - 1];
        let long = places[ends[0]].distance(places[ends[1]]);
        let rest = soft.nodes[ends[0]].distance(soft.nodes[ends[1]]);
        assert!((long / rest - 1.0).abs() < 0.03, "E = {young}: {long} long and not {rest}");
    }
}

#[test]
fn a_stiff_sheet_stays_whole() {
    let mut world = space();
    let sheet = Soft::sheet(Vec3::ZERO, [1.0, 1.0], [10, 10], 1.0e8, 1.0).unwrap();
    let matter = world.add_soft(&sheet).unwrap();
    world
        .edit_points(matter, |at, place, velocity| {
            *velocity = Vec3::Y.cross(*place) * 5.0 + 0.3 * Vec3::Y * (12.9 * at as f32).sin();
        })
        .unwrap();
    steps(&mut world, 300);
    let points = world.points(matter).unwrap();
    for spring in &sheet.springs {
        let [a, b] = spring.nodes.map(|node| node as usize);
        let now = points.positions[a].distance(points.positions[b]);
        let rest = sheet.nodes[a].distance(sheet.nodes[b]);
        assert!(now / rest < 1.05, "a thread is {now} long and not {rest}");
    }
    let fastest = points.velocities.iter().map(|speed| speed.length()).fold(0.0, f32::max);
    assert!(fastest < 5.0, "up to {fastest} m/s");
}

#[test]
fn soft_blocks_of_any_stiffness_come_to_rest() {
    for young in [2.0e4, 1.0e6, 1.0e8] {
        let mut world = world();
        tray(&mut world, 2.0);
        let mut soft = Soft::block(Vec3::new(0.0, 0.8, 0.0), Vec3::splat(0.5), [3; 3]).unwrap();
        (soft.young, soft.damping) = (young, 0.01);
        let matter = world.add_soft(&soft).unwrap();
        let mut fastest = 0.0f32;
        for _ in 0..240 {
            world.step(DT).unwrap();
            let speeds = world.points(matter).unwrap().velocities;
            fastest = speeds.iter().map(|speed| speed.length()).fold(fastest, f32::max);
        }
        // It fell 0.55 m.
        assert!(fastest < 1.4 * (2.0 * G * 0.55f32).sqrt(), "E = {young}: up to {fastest} m/s");
        assert!(world.points(matter).unwrap().sleeping, "E = {young} doesn't rest");
        let high = highest(&world, matter) + soft.radius;
        let least = if young < 1.0e5 { 0.42 } else { 0.49 };
        assert!((least..0.505).contains(&high), "E = {young}: {high} high");
    }
}

#[test]
fn a_soft_block_recovers_from_being_crushed() {
    let mut world = space();
    let mut soft = Soft::block(Vec3::ZERO, Vec3::splat(0.5), [3; 3]).unwrap();
    soft.young = 1.0e5;
    soft.damping = 0.01;
    let matter = world.add_soft(&soft).unwrap();
    // Flat, and partly inside out.
    world
        .edit_points(matter, |at, place, _| place.y *= if at % 3 == 0 { -0.2 } else { 0.05 })
        .unwrap();
    steps(&mut world, 300);
    let places = world.points(matter).unwrap().positions;
    for spring in soft.tetrahedra.iter().flat_map(|n| [[n[0], n[1]], [n[1], n[2]], [n[2], n[3]]]) {
        let [a, b] = spring.map(|node| node as usize);
        let (now, rest) = (places[a].distance(places[b]), soft.nodes[a].distance(soft.nodes[b]));
        assert!((now / rest - 1.0).abs() < 0.02, "an edge is {now} long and not {rest}");
    }
}

#[test]
fn a_spring_swings_at_its_frequency() {
    let mut world = space();
    let soft = Soft {
        nodes: vec![Vec3::ZERO, Vec3::X],
        springs: vec![SoftSpring { nodes: [0, 1], stiffness: 200.0 }],
        node_mass: 2.0,
        damping: 0.0,
        ..Soft::default()
    };
    let matter = world.add_soft(&soft).unwrap();
    world.edit_points(matter, |at, place, _| place.x += 0.1 * at as f32).unwrap();
    let apart = |world: &World| {
        let places = world.points(matter).unwrap().positions;
        places[1].x - places[0].x - 1.0
    };
    let (mut crossings, mut before, mut last) = (Vec::new(), apart(&world), 0.0);
    for step in 1..=240 {
        world.step(DT).unwrap();
        let now = apart(&world);
        if before * now < 0.0 {
            crossings.push(step as f32 - now / (now - before));
        }
        last = f32::max(now.abs(), if step > 180 { last } else { 0.0 });
        before = now;
    }
    let half = (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f32 * DT;
    // Two masses on a spring: the reduced mass is half of one.
    let theory = std::f32::consts::PI * (1.0f32 / 200.0).sqrt();
    assert!((half / theory - 1.0).abs() < 0.01, "half a swing takes {half} s and not {theory} s");
    assert!(last > 0.005, "the swing died: {last}");
}

#[test]
fn a_body_hangs_from_a_soft_sheet() {
    let mut world = world();
    let mut sheet = Soft::sheet(Vec3::ZERO, [1.0, 1.0], [8, 8], 4000.0, 1.0).unwrap();
    sheet.damping = 0.2;
    let matter = world.add_soft(&sheet).unwrap();
    for corner in [0, 8, 72, 80] {
        world.pin_point(matter, corner, None, sheet.nodes[corner]).unwrap();
    }
    // Air slows the bouncing.
    let load = Body::dynamic().position(Vec3::new(0.0, -0.5, 0.0)).damping(3.0);
    let load = world.add_body(load).unwrap();
    let shape = Shape::ball(0.1).unwrap();
    world.add_collider(load, Collider::new(shape).density(500.0)).unwrap();
    world.pin_point(matter, 40, Some(load), Vec3::new(0.0, 0.5, 0.0)).unwrap();
    steps(&mut world, 900);
    let mut pull = Vec3::ZERO;
    for _ in 0..60 {
        world.step(DT).unwrap();
        pull += world.matter_load(load).unwrap().0 / 60.0;
    }
    let weight = world.body(load).unwrap().mass() * G * DT;
    assert!((pull.y / weight - 1.0).abs() < 0.02, "the sheet pulls with {}", pull.y / weight);
    let node = world.points(matter).unwrap().positions[40];
    let anchor = world.body(load).unwrap().pose() * Vec3::new(0.0, 0.5, 0.0);
    assert!(node.distance(anchor) < 0.002, "the pin opened by {}", node.distance(anchor));
    // Without the pin it falls.
    world.unpin_point(matter, 40).unwrap();
    let before = world.body(load).unwrap().pose().translation.y;
    steps(&mut world, 30);
    let fell = before - world.body(load).unwrap().pose().translation.y;
    assert!((fell / (0.5 * G * 0.25) - 1.0).abs() < 0.4, "it fell {fell} m");
}

#[test]
fn stiff_matter_pinned_to_bodies_stays_whole() {
    // Pins on both ends, bodies much lighter and much heavier than the bar.
    for (young, density) in [(1.0e6, 20.0), (1.0e7, 20.0), (1.0e6, 20_000.0), (1.0e8, 1000.0)] {
        let mut world = space();
        let mut soft = Soft::block(Vec3::ZERO, Vec3::new(1.0, 0.2, 0.2), [10, 2, 2]).unwrap();
        (soft.young, soft.damping) = (young, 0.01);
        let edge = soft.nodes.iter().map(|node| node.x).fold(0.0, f32::max);
        let matter = world.add_soft(&soft).unwrap();
        let bodies = [-1.0, 1.0].map(|side: f32| {
            let place = Vec3::new(side * (edge + 0.3), 0.0, 0.0);
            let body = cuboid(&mut world, place, Vec3::splat(0.12), density);
            for (at, node) in soft.nodes.iter().enumerate() {
                if side * node.x > edge - 1.0e-4 {
                    world.pin_point(matter, at, Some(body), *node - place).unwrap();
                }
            }
            body
        });
        // Thrown and turning about its middle.
        let spin = Vec3::new(0.0, 0.0, 2.0);
        let along = Vec3::new(0.0, 0.0, 1.0);
        for body in bodies {
            let place = world.body(body).unwrap().pose().translation;
            world.set_velocity(body, along + spin.cross(place), spin).unwrap();
        }
        world
            .edit_points(matter, |_, place, velocity| *velocity = along + spin.cross(*place))
            .unwrap();
        let lumps = [(matter, soft_masses(&soft))];
        let (push, turn) = momentum(&world, &lumps);
        steps(&mut world, 240);
        let after = momentum(&world, &lumps);
        let what = format!("E = {young}, density {density}");
        assert!((after.0 - push).length() < 2.0e-3 * push.length(), "{what}: {push} {}", after.0);
        assert!((after.1 - turn).length() < 2.0e-2 * turn.length(), "{what}: {turn} {}", after.1);
        let ends = bodies.map(|body| world.body(body).unwrap().pose());
        let long = ends[0].translation.distance(ends[1].translation) / (2.0 * (edge + 0.3));
        assert!((long - 1.0).abs() < 0.05, "{what}: {long} of its length");
        let places = world.points(matter).unwrap().positions;
        for (at, node) in soft.nodes.iter().enumerate().filter(|(_, n)| n.x.abs() > edge - 1.0e-4) {
            let side = usize::from(node.x > 0.0);
            let anchor = ends[side] * (*node - Vec3::X * node.x.signum() * (edge + 0.3));
            let open = places[at].distance(anchor);
            assert!(open < 0.003, "{what}: a pin opened by {open}");
        }
    }
}

#[test]
fn a_pull_at_a_corner_turns_a_body_as_much_as_it_should() {
    let errors = [8, 32].map(turn_from_nothing);
    assert!(errors[0] < 0.006 && errors[1] < 0.0015, "turns from nothing: {errors:?}");
}

/// The most angular momentum of two bodies and a rope, over their momentum.
fn turn_from_nothing(substeps: u32) -> f32 {
    // Two boxes, one much lighter than the end of the rope at its corner.
    let settings = Settings { gravity: Vec3::ZERO, sleep: None, substeps, ..Settings::default() };
    let mut world = make(settings);
    let sizes = [(0.2, 20.0), (0.3, 1000.0)];
    let places = [Vec3::new(-0.8, 0.0, 0.0), Vec3::new(0.8, 0.1, 0.2)];
    let corners = [Vec3::new(0.2, 0.2, -0.1), Vec3::new(-0.3, -0.3, 0.2)];
    let bodies = [0, 1].map(|at| {
        let (half, density) = sizes[at];
        cuboid(&mut world, places[at], Vec3::splat(half), density)
    });
    let nodes = [0, 1].map(|at| places[at] + corners[at]);
    // As if it had been pulled to 1.3 times its length.
    let rope = Soft {
        nodes: vec![nodes[0], nodes[0] + (nodes[1] - nodes[0]) / 1.3],
        springs: vec![SoftSpring { nodes: [0, 1], stiffness: 400.0 }],
        node_mass: 1.0,
        damping: 0.0,
        ..Soft::default()
    };
    let matter = world.add_soft(&rope).unwrap();
    world.edit_points(matter, |at, place, _| *place = nodes[at]).unwrap();
    for at in 0..2 {
        world.pin_point(matter, at, Some(bodies[at]), corners[at]).unwrap();
    }
    let lumps = [(matter, vec![1.0; 2])];
    let (mut fastest, mut worst) = (0.0f32, 0.0f32);
    for _ in 0..60 {
        world.step(DT).unwrap();
        let (push, turn) = momentum(&world, &lumps);
        let body = world.body(bodies[1]).unwrap();
        fastest = fastest.max((body.mass() * body.velocity()).length());
        // A GPU adds up pushes in units of a 8,388,608th of the mass.
        let limit = if on_gpu() { 2.0e-3 } else { 1.0e-3 };
        assert!(push.length() < limit * fastest, "{push} from nothing, and {fastest} at one end");
        worst = worst.max(turn.length() / fastest);
    }
    assert!(fastest > 5.0, "the rope hardly pulls: {fastest}");
    worst
}

#[test]
fn sand_under_a_load_doesnt_creep() {
    // Without sleep, which would hide it.
    let mut world = make(Settings { sleep: None, ..Settings::default() });
    tray(&mut world, 0.8);
    let (low, high) = (Vec3::new(-0.8, 0.0, -0.8), Vec3::new(0.8, 0.6, 0.8));
    let grains = Grains { friction: 0.6, ..Grains::default() };
    world.add_grains(grains, &shaken(fill_box(low, high, 0.105), 0.004)).unwrap();
    let load = cuboid(&mut world, Vec3::new(0.0, 0.95, 0.0), Vec3::new(0.3, 0.3, 0.3), 3000.0);
    steps(&mut world, 240);
    let start = world.body(load).unwrap().pose().translation;
    steps(&mut world, 360);
    let moved = world.body(load).unwrap().pose().translation.distance(start);
    assert!(moved < 0.001, "the load moved by {moved} in 6 seconds");
}

#[test]
fn light_things_float_on_slime_and_heavy_ones_sink() {
    let mut world = world();
    tray(&mut world, 0.8);
    let slime = Slime { flow: 40.0, shear: 200.0, ..Slime::default() };
    let (low, high) = (Vec3::new(-0.8, 0.0, -0.8), Vec3::new(0.8, 0.7, 0.8));
    let lump = world.add_slime(slime, &fill_box(low, high, slime.spacing)).unwrap();
    let light = ball(&mut world, Vec3::new(-0.4, 0.95, 0.0), 0.2, 300.0);
    let heavy = ball(&mut world, Vec3::new(0.4, 0.95, 0.0), 0.2, 6000.0);
    steps(&mut world, 480);
    let [light, heavy] = [light, heavy].map(|body| world.body(body).unwrap().pose().translation.y);
    let top = highest(&world, lump);
    assert!(light > 0.55, "the light ball is at {light}, the slime at {top}");
    assert!(heavy < 0.3, "the heavy ball is at {heavy}");
    assert!((0.6..0.95).contains(&top), "the slime is {top} high");
}

#[test]
fn a_jelly_bar_swings_along_at_its_frequency() {
    for (spacing, stiff) in [(0.06, 1.0), (0.03, 1.0), (0.04, 20.0)] {
        let mut world = space();
        let slime = Slime {
            spacing,
            flow: 0.0,
            damping: 0.0,
            shear: 10.0e3 * stiff,
            bulk: 20.0e3 * stiff,
            ..Slime::default()
        };
        let half = Vec3::new(0.72, 0.12, 0.12);
        let bar = world.add_slime(slime, &fill_box(-half, half, spacing)).unwrap();
        let shape = |x: f32| (std::f32::consts::PI * x / 1.44).sin();
        world.edit_points(bar, |_, place, velocity| velocity.x = 0.2 * shape(place.x)).unwrap();
        let weights: Vec<f32> =
            world.points(bar).unwrap().positions.iter().map(|place| shape(place.x)).collect();
        let swing = |world: &World| {
            let velocities = world.points(bar).unwrap().velocities;
            velocities
                .iter()
                .zip(&weights)
                .map(|(velocity, weight)| velocity.x * weight)
                .sum::<f32>()
        };
        let (mut crossings, mut before) = (Vec::new(), swing(&world));
        for step in 1..=240 {
            world.step(DT / 4.0).unwrap();
            let now = swing(&world);
            if before * now < 0.0 {
                crossings.push(step as f32 - now / (now - before));
            }
            before = now;
        }
        let count = crossings.len() - 1;
        let half = (crossings[count] - crossings[0]) / count as f32 * DT / 4.0;
        // A wave runs once along the bar in half a swing.
        let young = 9.0 * 20.0e3 * 10.0e3 / (3.0 * 20.0e3 + 10.0e3) * stiff;
        let theory = 1.44 / (young / slime.density).sqrt();
        assert!((half / theory - 1.0).abs() < 0.02, "half a swing takes {half} s, not {theory} s");
    }
}

#[test]
fn fine_and_stiff_jelly_comes_to_rest() {
    // Without friction below, a jelly gets lower by about ρgh²/2E.
    for (spacing, stiff) in [(0.03, 1.0), (0.04, 4.0), (0.03, 16.0)] {
        let mut world = make(Settings { sleep: None, ..Settings::default() });
        let ground = world.add_body(Body::fixed()).unwrap();
        let floor = Collider::new(Shape::half_space(Vec3::Y).unwrap()).friction(0.0);
        world.add_collider(ground, floor).unwrap();
        let slime = Slime {
            spacing,
            flow: 0.0,
            damping: 0.01,
            shear: 10.0e3 * stiff,
            bulk: 60.0e3 * stiff,
            ..Slime::default()
        };
        let (low, high) = (Vec3::new(-0.3, 0.0, -0.3), Vec3::new(0.3, 0.6, 0.3));
        let lump = world.add_slime(slime, &fill_box(low, high, spacing)).unwrap();
        steps(&mut world, 300);
        let young = 9.0 * 60.0e3 * 10.0e3 / (3.0 * 60.0e3 + 10.0e3) * stiff;
        let tall = highest(&world, lump) - lowest(&world, lump);
        let theory = 0.6 - spacing - 1100.0 * G * 0.6 * (0.6 - spacing) / (2.0 * young);
        assert!((tall - theory).abs() < 0.02, "a jelly is {tall} high and not {theory}");
        let velocities = world.points(lump).unwrap().velocities;
        let sum = velocities.iter().map(|speed| speed.length_squared()).sum::<f32>();
        let speed = (sum / velocities.len() as f32).sqrt();
        assert!(speed < 0.12, "it still moves with {speed}");
    }
}

#[test]
fn slime_flows_flat_and_not_into_the_ground() {
    let mut world = world();
    let ground = world.add_body(Body::fixed()).unwrap();
    world.add_collider(ground, Collider::new(Shape::half_space(Vec3::Y).unwrap())).unwrap();
    let slime = Slime { flow: 20.0, ..Slime::default() };
    let (low, high) = (Vec3::new(-0.3, 0.0, -0.3), Vec3::new(0.3, 0.6, 0.3));
    let lump = world.add_slime(slime, &fill_box(low, high, slime.spacing)).unwrap();
    steps(&mut world, 240);
    assert!(lowest(&world, lump) > 0.02, "slime sank into the ground");
    let tall = highest(&world, lump);
    assert!(tall < 0.25, "slime is still {tall} high");
}

#[test]
fn matter_stays_out_of_every_shape() {
    let sloped = |x: f32| 0.2 * x * x;
    let heights: Vec<f32> = (0..81).map(|at| sloped((at % 9) as f32 / 4.0 - 1.0)).collect();
    let vertices: Vec<Vec3> = (0..81)
        .map(|at| Vec3::new((at % 9) as f32 / 4.0 - 1.0, heights[at], (at / 9) as f32 / 4.0 - 1.0))
        .collect();
    let faces = (0..8u32).flat_map(|z| (0..8).map(move |x| x + 9 * z));
    let triangles = faces.flat_map(|a| [[a, a + 9, a + 1], [a + 1, a + 9, a + 10]]).collect();
    let hull: Vec<Vec3> = (0..8)
        .map(|c| Vec3::new((c & 1) as f32, (c >> 1 & 1) as f32, (c >> 2) as f32) - 0.5)
        .collect();
    let shapes = [
        Shape::ball(0.8).unwrap(),
        Shape::cuboid(Vec3::new(0.8, 0.2, 0.8)).unwrap(),
        Shape::capsule(0.5, 0.4).unwrap(),
        Shape::cylinder(0.2, 0.8).unwrap(),
        Shape::cone(0.4, 0.8).unwrap(),
        Shape::convex_hull(&hull).unwrap(),
        Shape::compound(&[
            (Pose::from_parts(Vec3::X * 0.3, Quat::IDENTITY), Shape::ball(0.5).unwrap()),
            (Pose::from_parts(Vec3::X * -0.3, Quat::IDENTITY), Shape::ball(0.5).unwrap()),
        ])
        .unwrap(),
        Shape::height_field(9, &heights, [2.0, 2.0]).unwrap(),
        Shape::mesh(vertices, triangles).unwrap(),
    ];
    for (number, shape) in shapes.into_iter().enumerate() {
        let mut world = world();
        let ground = world.add_body(Body::fixed()).unwrap();
        world.add_collider(ground, Collider::new(shape.clone())).unwrap();
        let (low, high) = (Vec3::new(-0.15, 1.2, -0.15), Vec3::new(0.15, 1.6, 0.15));
        let grains = Grains { friction: 1.0, ..Grains::default() };
        let sand = world.add_grains(grains, &shaken(fill_box(low, high, 0.105), 0.004)).unwrap();
        let mut touched = false;
        for _ in 0..90 {
            world.step(DT).unwrap();
            touched |= world.matter_load(ground).unwrap().0 != Vec3::ZERO;
            for &place in world.points(sand).unwrap().positions {
                let near = place.x.abs() < 0.95 && place.z.abs() < 0.95;
                let found = world.closest_point(place, 1.0, &Default::default()).unwrap();
                let far =
                    found.map_or(1.0, |hit| if hit.inside { -hit.distance } else { hit.distance });
                assert!(far > 0.035, "shape {number}: a grain is {far} from the shape at {place}");
                // Nothing got through the open surfaces.
                if number >= 7 && near {
                    assert!(place.y > sloped(place.x) - 0.03, "shape {number}: {place} is below");
                }
            }
        }
        assert!(touched, "nothing touched shape {number}");
    }
}

#[test]
fn filters_and_sensors_let_matter_pass() {
    for pass in ["filter", "sensor", "neither"] {
        let mut world = world();
        let ground = world.add_body(Body::fixed()).unwrap();
        let mut floor = Collider::new(Shape::cuboid(Vec3::new(1.0, 0.1, 1.0)).unwrap());
        floor.sensor = pass == "sensor";
        if pass == "filter" {
            floor.filter = Filter { groups: 2, mask: 2 };
        }
        world.add_collider(ground, floor).unwrap();
        let grain = world.add_grains(Grains::default(), &[Vec3::new(0.0, 0.5, 0.0)]).unwrap();
        steps(&mut world, 60);
        assert_eq!(middle(&world, grain).y < 0.0, pass != "neither", "{pass}");
    }
}

#[test]
fn moving_bodies_carry_and_push_matter() {
    let mut world = world();
    let board = world.add_body(Body::kinematic()).unwrap();
    let shape = Shape::cuboid(Vec3::new(0.6, 0.1, 0.6)).unwrap();
    world.add_collider(board, Collider::new(shape).friction(1.0)).unwrap();
    let grains = Grains { friction: 1.0, ..Grains::default() };
    let places = fill_box(Vec3::new(-0.2, 0.1, -0.2), Vec3::new(0.2, 0.2, 0.2), 0.101);
    let sand = world.add_grains(grains, &places).unwrap();
    steps(&mut world, 60);
    world.set_velocity(board, Vec3::new(0.5, 0.0, 0.0), Vec3::ZERO).unwrap();
    let start = middle(&world, sand);
    steps(&mut world, 120);
    let moved = middle(&world, sand) - start;
    assert!((moved.x - 1.0).abs() < 0.03, "the board carried the sand {} m", moved.x);
    // A fast one throws it.
    world.set_velocity(board, Vec3::new(0.0, 6.0, 0.0), Vec3::ZERO).unwrap();
    steps(&mut world, 10);
    let speed = world.points(sand).unwrap().velocities.iter().map(|v| v.y).fold(f32::MAX, f32::min);
    assert!(speed > 5.0, "a grain left behind: {speed} m/s");
}

#[test]
fn a_turning_body_wakes_what_is_pinned_to_it() {
    let mut world = make(Settings { gravity: Vec3::ZERO, ..Settings::default() });
    let wheel = world.add_body(Body::kinematic()).unwrap();
    let rope = Soft {
        nodes: vec![Vec3::X, Vec3::X * 1.5],
        springs: vec![SoftSpring { nodes: [0, 1], stiffness: 1000.0 }],
        node_mass: 0.1,
        ..Soft::default()
    };
    let rope = world.add_soft(&rope).unwrap();
    world.pin_point(rope, 0, Some(wheel), Vec3::X).unwrap();
    steps(&mut world, 120);
    assert!(world.points(rope).unwrap().sleeping);
    world.set_velocity(wheel, Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0)).unwrap();
    steps(&mut world, 60);
    let end = world.points(rope).unwrap().positions[0];
    let there = Vec3::new(1.0f32.cos(), 1.0f32.sin(), 0.0);
    assert!(end.distance(there) < 0.005, "the pinned end is at {end} and not at {there}");
}

#[test]
fn rest_and_wake() {
    for kind in 0..3 {
        let mut world = world();
        tray(&mut world, 0.35);
        let (matter, _) = lump(&mut world, kind, Vec3::new(0.0, 0.32, 0.0));
        let body = cuboid(&mut world, Vec3::new(0.0, 0.8, 0.0), Vec3::splat(0.12), 300.0);
        let asleep = |world: &World| {
            (world.points(matter).unwrap().sleeping, world.body(body).unwrap().is_sleeping())
        };
        let mut waited = 0;
        while asleep(&world) != (true, true) {
            world.step(DT).unwrap();
            waited += 1;
            assert!(waited < 900, "kind {kind} stays awake: {:?}", asleep(&world));
        }
        // They stay asleep, and where they are.
        let start = (middle(&world, matter), world.body(body).unwrap().pose());
        steps(&mut world, 120);
        assert_eq!(asleep(&world), (true, true), "kind {kind} woke for nothing");
        assert_eq!(start, (middle(&world, matter), world.body(body).unwrap().pose()));
        // Another body wakes them.
        let hit = ball(&mut world, Vec3::new(0.0, 1.6, 0.0), 0.12, 3000.0);
        steps(&mut world, 40);
        assert_ne!(asleep(&world), (true, true), "kind {kind} slept through a hit");
        world.remove_body(hit).unwrap();
        // Without the matter the body falls, asleep or not.
        for _ in 0..900 {
            if asleep(&world) == (true, true) {
                break;
            }
            world.step(DT).unwrap();
        }
        world.remove_matter(matter).unwrap();
        assert!(world.points(matter).is_none());
        steps(&mut world, 60);
        let low = world.body(body).unwrap().pose().translation.y;
        assert!((low - 0.12).abs() < 0.02, "kind {kind}: the body hangs at {low}");
    }
}

#[test]
fn threads_don_t_change_the_result() {
    let run = |threads: usize| {
        let mut world = make(Settings { threads, ..Settings::default() });
        tray(&mut world, 1.0);
        let lumps: Vec<MatterHandle> = (0..3)
            .map(|kind| lump(&mut world, kind, Vec3::new(0.65 * kind as f32 - 0.65, 0.35, 0.0)).0)
            .collect();
        let half = Vec3::new(0.15, 0.1, 0.2);
        let bodies: Vec<BodyHandle> = (0..12)
            .map(|at| {
                let place =
                    Vec3::new(0.3 * (at % 6) as f32 - 0.75, 1.0 + 0.3 * (at / 6) as f32, 0.0);
                cuboid(&mut world, place, half, 800.0)
            })
            .collect();
        world.pin_point(lumps[2], 0, Some(bodies[5]), Vec3::ZERO).unwrap();
        steps(&mut world, 90);
        let mut bits: Vec<u32> = Vec::new();
        for lump in lumps {
            let points = world.points(lump).unwrap();
            let all = points.positions.iter().chain(points.velocities);
            bits.extend(all.flat_map(|value| value.to_array().map(f32::to_bits)));
        }
        for body in bodies {
            let pose = world.body(body).unwrap().pose();
            bits.extend(pose.translation.to_array().map(f32::to_bits));
        }
        bits
    };
    let alone = run(1);
    for threads in [2, 5, 8] {
        assert!(run(threads) == alone, "{threads} threads differ from one");
    }
}

#[test]
fn wrong_input_is_refused() {
    let mut world = world();
    let refused = |result: Result<MatterHandle, Error>| {
        assert!(matches!(result, Err(Error::InvalidInput(_))), "{result:?}");
    };
    refused(world.add_grains(Grains::default(), &[]));
    refused(world.add_grains(Grains::default(), &[Vec3::NAN]));
    refused(world.add_grains(Grains { radius: 0.0, ..Grains::default() }, &[Vec3::ZERO]));
    refused(world.add_slime(Slime { bulk: 1.0e10, ..Slime::default() }, &[Vec3::ZERO]));
    refused(world.add_soft(&Soft { tetrahedra: vec![[0, 1, 2, 9]], ..Soft::default() }));
    let block = Soft::block(Vec3::ZERO, Vec3::ONE, [1; 3]).unwrap();
    refused(world.add_soft(&Soft { poisson: 0.5, ..block.clone() }));
    let mut flat = block.clone();
    flat.tetrahedra[0].swap(0, 1);
    refused(world.add_soft(&flat));

    let first = world.add_grains(Grains::default(), &[Vec3::Y]).unwrap();
    let second = world.add_soft(&block).unwrap();
    assert!(world.pin_point(first, 1, None, Vec3::ZERO).is_err());
    world.remove_matter(first).unwrap();
    assert_eq!(world.remove_matter(first), Err(Error::Stale));
    // The place is used again, the old name isn't.
    let third = world.add_grains(Grains::default(), &[Vec3::Y]).unwrap();
    assert!(world.points(first).is_none() && world.points(third).is_some());
    steps(&mut world, 10);
    let places = world.points(second).unwrap().positions;
    let size = places.iter().map(|p| p.distance(places[0])).fold(0.0, f32::max);
    assert!((size - 3.0f32.sqrt() * 0.5).abs() < 0.02, "the block is broken: {size}");

    // A step that fails leaves the matter as it was.
    let before = world.points(second).unwrap().positions.to_vec();
    world.edit_points(third, |_, _, velocity| velocity.x = f32::NAN).unwrap();
    assert_eq!(world.step(DT), Err(Error::Diverged));
    assert_eq!(world.points(second).unwrap().positions, before);
}

#[test]
fn matter_stays_awake_with_what_it_lies_on() {
    // A soft block at rest on another that is kept from sleeping by a body
    // that is not allowed to.
    let mut world = world();
    tray(&mut world, 0.6);
    let block = |world: &mut World, y: f32| {
        let mut soft = Soft::block(Vec3::Y * y, Vec3::new(0.4, 0.2, 0.4), [4, 2, 4]).unwrap();
        soft.young = 2.0e5;
        world.add_soft(&soft).unwrap()
    };
    let lower = block(&mut world, 0.13);
    let upper = block(&mut world, 0.38);
    let motor = Body::dynamic().position(Vec3::new(0.32, 0.1, 0.0)).can_sleep(false);
    let motor = world.add_body(motor).unwrap();
    let shape = Shape::cuboid(Vec3::splat(0.1)).unwrap();
    world.add_collider(motor, Collider::new(shape)).unwrap();
    world.pin_point(lower, 0, Some(motor), Vec3::new(-0.52, 0.0, -0.2)).unwrap();
    steps(&mut world, 360);
    let sleeping = |world: &World| [lower, upper].map(|at| world.points(at).unwrap().sleeping);
    assert_eq!(sleeping(&world), [false; 2], "one sleeps on what moves");
    world.remove_body(motor).unwrap();
    steps(&mut world, 360);
    assert_eq!(sleeping(&world), [true; 2], "they never rest");
}

#[test]
fn a_world_steps_on_after_its_only_pinned_matter_went() {
    let mut world = World::new(Settings::default()).unwrap();
    let sheet = Soft::sheet(Vec3::ZERO, [1.0, 1.0], [4, 4], 1000.0, 1.0).unwrap();
    let matter = world.add_soft(&sheet).unwrap();
    world.pin_point(matter, 0, None, sheet.nodes[0]).unwrap();
    world.step(DT).unwrap();
    world.remove_matter(matter).unwrap();
    world.step(DT).unwrap();
}

#[test]
fn new_matter_in_the_place_of_old_takes_nobody_the_ground() {
    let mut world = world();
    tray(&mut world, 1.0);
    let grains = Grains { radius: 0.05, ..Default::default() };
    let heap = |x: f32| fill_box(Vec3::new(x, 0.0, -0.2), Vec3::new(x + 0.4, 0.3, 0.2), 0.1);
    let first = world.add_grains(grains, &heap(-0.9)).unwrap();
    let second = world.add_grains(grains, &heap(-0.2)).unwrap();
    steps(&mut world, 30);
    world.remove_matter(first).unwrap();
    let third = world.add_grains(grains, &heap(0.5)).unwrap();
    steps(&mut world, 60);
    for matter in [second, third] {
        let positions = world.points(matter).unwrap().positions;
        let lowest = positions.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
        assert!(lowest > 0.0, "a grain sank to {lowest}");
    }
}
