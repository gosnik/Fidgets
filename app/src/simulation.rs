//! The scene that is being played.

use fidgets_physics::{
    cpu::{AvbdCord, ElasticLattice, LatticeShape, PointerRay, Quat, SandTray, Slime, Vec3},
    CordWorld, Error, GpuContext, RobotGpuContext, SoftNodeState, SoftWorld, Viewer,
};

use crate::{
    catalogue::{self, PLAYGROUND},
    device::{Device, Profile},
    draw::{palette, Drawing, Finish, BLOCK, BOWL, GLOSSY, LINK, PLASTIC, ROD, WIRE, WOOD},
    geometry::{mul, rotate, Pose},
    toy::{Rig, Toy},
};
use fidgets_physics::{cpu::Shape, scene::SceneConstraint};

const STEP: f64 = 1.0 / 120.0;

/// Contexts of a device with compute shaders.
#[derive(Clone)]
pub struct Gpu {
    pub base: GpuContext,
    pub robot: RobotGpuContext,
}

impl Gpu {
    pub async fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Self, Error> {
        let base = GpuContext::from_device(device, queue).await?;
        let robot = RobotGpuContext::new(&base).await?;
        Ok(Self { base, robot })
    }
}

/// What a new scene depends on.
#[derive(Clone)]
pub struct Setup {
    pub index: usize,
    pub gpu: Option<Gpu>,
    pub lattice: LatticeShape,
    /// Run the lattice on the GPU if there is one.
    pub gpu_lattice: bool,
    pub box3d: bool,
    pub profile: Profile,
}

/// The lattice on the GPU, seen through its last view.
pub struct GpuLattice {
    /// Its edges, and its nodes before the first view.
    pub model: ElasticLattice,
    world: SoftWorld,
    viewer: Viewer,
    nodes: Vec<SoftNodeState>,
    held: Option<usize>,
    plane: [Vec3; 2],
    pending: f64,
}

/// The cord on the CPU or the GPU.
pub struct Cord {
    host: AvbdCord,
    gpu: Option<(CordWorld, Viewer)>,
    positions: Vec<Vec3>,
    /// Normal of the plane that the pointer moves in.
    plane: Option<Vec3>,
    pending: f64,
}

pub enum Play {
    Rigid(Box<Toy>),
    Device(Box<Device>),
    Lattice(Box<ElasticLattice>),
    GpuLattice(Box<GpuLattice>),
    Sand(Box<SandTray>),
    Slime(Box<Slime>),
    Cord(Box<Cord>),
}

pub struct Simulation {
    pub setup: Setup,
    pub play: Play,
    /// Where the skin of a material is made if its scene runs on the CPU.
    skin: Option<GpuContext>,
}

fn rig(index: usize) -> Option<Rig> {
    Some(match index {
        1 => Rig::ChainCurtain,
        2 => Rig::SpringPlatform,
        3 => Rig::CollapsingTower,
        4 => Rig::FoldingShapes,
        5 => Rig::SuspensionBridge,
        6 => Rig::BallBowlTray,
        7 => Rig::PendulumSculpture,
        9 => Rig::ChainReactionTable,
        10 => Rig::GearBoard,
        14 => Rig::SharedAssemblies,
        15 => Rig::CoupledElastic,
        16 => Rig::ElasticSling,
        PLAYGROUND => Rig::Playground,
        _ => return None,
    })
}

/// Whether a scene can run in Box3D, which knows rigid bodies only.
pub fn suits_box3d(index: usize) -> bool {
    index < 15 && rig(index).is_some()
}

/// The coupled scenes other than the playground are small. A step takes the CPU
/// far less time than the GPU needs to start its many passes one after another.
pub fn faster_on_cpu(index: usize) -> bool {
    (17..=23).contains(&index)
}

impl Simulation {
    pub fn new(setup: Setup) -> Result<Self, Error> {
        let robot = setup.gpu.as_ref().map(|gpu| &gpu.robot);
        let base = setup.gpu.as_ref().map(|gpu| &gpu.base);
        let play = match setup.index {
            0 => match base.filter(|_| setup.gpu_lattice) {
                Some(context) => {
                    Play::GpuLattice(Box::new(GpuLattice::new(context, setup.lattice)?))
                }
                None => Play::Lattice(Box::new(ElasticLattice::new(setup.lattice))),
            },
            8 => Play::Lattice(Box::new(ElasticLattice::new(LatticeShape::Press))),
            11 => Play::Sand(Box::default()),
            12 => Play::Slime(Box::new(Slime::new())),
            13 => Play::Cord(Box::new(Cord::new(base))),
            PLAYGROUND if robot.is_some() => {
                Play::Device(Box::new(Device::new(PLAYGROUND, robot, &setup.profile)?))
            }
            index => match rig(index) {
                Some(rig) => {
                    let mut toy = Toy::new(rig);
                    toy.set_box3d(setup.box3d && suits_box3d(index));
                    Play::Rigid(Box::new(toy))
                }
                None => Play::Device(Box::new(Device::new(index, robot, &setup.profile)?)),
            },
        };
        Ok(Self { setup, play, skin: None })
    }

    /// Run a scene where it is fastest. A material still gets its skin.
    pub fn fastest(mut setup: Setup) -> Result<Self, Error> {
        let gpu = setup.gpu.take_if(|_| faster_on_cpu(setup.index));
        let mut simulation = Self::new(setup)?;
        simulation.skin = gpu.map(|gpu| gpu.base);
        simulation.add_skin();
        Ok(simulation)
    }

    fn add_skin(&mut self) {
        if let (Some(context), Play::Device(device)) = (&self.skin, &mut self.play) {
            if let Err(error) = device.add_skin(context) {
                log::warn!("drawing the material as balls: {error}");
            }
        }
    }

    /// Start over, with the current settings of rigid toys.
    pub fn rebuild(&mut self) -> Result<(), Error> {
        if let Play::Rigid(toy) = &mut self.play {
            toy.reset();
            return Ok(());
        }
        self.play = Self::new(self.setup.clone())?.play;
        self.add_skin();
        Ok(())
    }

    /// Pass real time. Slow frames of the small toys slow them down.
    pub fn advance(&mut self, elapsed: f64, paused: bool) {
        match &mut self.play {
            Play::Rigid(toy) => {
                let limit = if self.setup.index == PLAYGROUND { f64::INFINITY } else { 0.1 };
                toy.advance(elapsed.min(limit), paused);
            }
            Play::Device(device) => device.advance(elapsed, paused),
            Play::GpuLattice(lattice) => lattice.advance(elapsed, paused),
            Play::Cord(cord) => cord.advance(elapsed, paused),
            _ if paused => {}
            Play::Lattice(lattice) => lattice.advance(elapsed),
            Play::Sand(sand) => sand.advance(elapsed),
            Play::Slime(slime) => slime.advance(elapsed),
        }
    }

    /// Press on whatever a ray hits. Returns whether it holds something.
    pub fn press(&mut self, ray: PointerRay) -> bool {
        let PointerRay { origin, direction, .. } = ray;
        match &mut self.play {
            Play::Rigid(toy) => toy.grab(ray),
            Play::Device(device) => device.press(ray),
            Play::Lattice(lattice) => lattice.begin_grab(origin, direction),
            Play::GpuLattice(lattice) => lattice.press(ray),
            Play::Sand(sand) => {
                sand.held = true;
                sand.target = on_sand(ray).unwrap_or(sand.target);
                sand.previous_target = sand.target;
                true
            }
            Play::Slime(slime) => slime.begin_grab(origin, direction),
            Play::Cord(cord) => {
                cord.plane = Some(direction);
                cord.drag(ray);
                true
            }
        }
    }

    pub fn drag(&mut self, ray: PointerRay) {
        let PointerRay { origin, direction, .. } = ray;
        match &mut self.play {
            Play::Rigid(toy) => toy.move_grab(ray),
            Play::Device(device) => device.drag(ray),
            Play::Lattice(lattice) if lattice.grab.is_some() => {
                lattice.move_grab(origin, direction);
            }
            Play::GpuLattice(lattice) => lattice.drag(ray),
            Play::Sand(sand) if sand.held => {
                sand.previous_target = sand.target;
                sand.target = on_sand(ray).unwrap_or(sand.target);
            }
            Play::Slime(slime) if slime.held => slime.move_grab(origin, direction),
            Play::Cord(cord) => cord.drag(ray),
            _ => {}
        }
    }

    pub fn release(&mut self) {
        match &mut self.play {
            Play::Rigid(toy) => toy.release(),
            Play::Device(device) => device.release(),
            Play::Lattice(lattice) => lattice.grab = None,
            Play::GpuLattice(lattice) => lattice.release(),
            Play::Sand(sand) => sand.held = false,
            Play::Slime(slime) => slime.held = false,
            Play::Cord(cord) => cord.release(),
        }
    }

    pub fn is_holding(&self) -> bool {
        match &self.play {
            Play::Rigid(toy) => toy.is_grabbing(),
            Play::Device(device) => device.is_holding(),
            Play::Lattice(lattice) => lattice.grab.is_some(),
            Play::GpuLattice(lattice) => lattice.held.is_some(),
            Play::Sand(sand) => sand.held,
            Play::Slime(slime) => slime.held,
            Play::Cord(cord) => cord.plane.is_some(),
        }
    }

    pub fn nudge(&mut self) -> Result<(), Error> {
        match &mut self.play {
            Play::Rigid(toy) => toy.nudge(),
            Play::Device(device) if self.setup.index == PLAYGROUND => device.nudge(),
            Play::Device(_) => return self.rebuild(),
            Play::Lattice(lattice) => lattice.push(Vec3::X * 1.5),
            Play::GpuLattice(lattice) => return lattice.push(Vec3::X * 1.5),
            Play::Sand(sand) => sand.grains.iter_mut().for_each(|grain| grain.velocity.z += 0.8),
            Play::Slime(slime) => {
                slime.points.iter_mut().for_each(|point| point.velocity.x += 0.8);
            }
            Play::Cord(_) => {}
        }
        Ok(())
    }

    /// Simulated time, where the scene keeps it.
    pub fn time(&self) -> Option<f64> {
        match &self.play {
            Play::Rigid(toy) => Some(toy.time()),
            Play::Device(device) => Some(device.time()),
            _ => None,
        }
    }

    pub fn fault(&self) -> Option<&str> {
        match &self.play {
            Play::Rigid(toy) => toy.fault.as_deref(),
            Play::Device(device) => device.fault.as_deref(),
            _ => None,
        }
    }

    pub fn retry(&mut self) {
        match &mut self.play {
            Play::Rigid(toy) => toy.fault = None,
            Play::Device(device) => device.retry(),
            _ => {}
        }
    }

    pub fn is_gpu(&self) -> bool {
        match &self.play {
            Play::Device(device) => device.is_gpu(),
            Play::GpuLattice(_) => true,
            Play::Cord(cord) => cord.gpu.is_some(),
            _ => false,
        }
    }

    pub fn solver(&self) -> &'static str {
        match &self.play {
            Play::Rigid(toy) if toy.uses_box3d() => "Box3D",
            _ => catalogue::solver(self.setup.index),
        }
    }

    pub fn draw(&self) -> Drawing {
        let mut drawing = Drawing::default();
        if !matches!(self.play, Play::Device(_)) && self.setup.index != PLAYGROUND {
            drawing.table();
        }
        match &self.play {
            Play::Rigid(toy) => draw_toy(toy, self.setup.index, &mut drawing),
            Play::Device(device) => device.draw(&mut drawing),
            Play::Lattice(lattice) if lattice.is_press() => draw_press(lattice, &mut drawing),
            Play::Lattice(lattice) => {
                let nodes: Vec<_> = lattice.body().nodes().iter().map(|n| n.position).collect();
                draw_lattice(lattice, &nodes, &mut drawing);
            }
            Play::GpuLattice(lattice) => {
                let nodes =
                    lattice.nodes.iter().map(|node| node.position.into()).collect::<Vec<_>>();
                draw_lattice(&lattice.model, &nodes, &mut drawing);
            }
            Play::Sand(sand) => draw_sand(sand, &mut drawing),
            Play::Slime(slime) => draw_slime(slime, &mut drawing),
            Play::Cord(cord) => cord.draw(&mut drawing),
        }
        drawing
    }
}

/// Where a ray crosses the height of the sand tools.
fn on_sand(ray: PointerRay) -> Option<Vec3> {
    let slope = ray.direction.z;
    (slope.abs() > 1e-6).then(|| ray.origin + ray.direction * ((0.55 - ray.origin.z) / slope))
}

/// Steps that are due, after at most `limit` seconds of a slow frame.
fn due(pending: &mut f64, elapsed: f64, limit: f64, paused: bool) -> u32 {
    if paused || !(elapsed > 0.0) {
        return 0;
    }
    *pending += elapsed.min(limit);
    let steps = (*pending / STEP + 1e-10) as u32;
    *pending = (*pending - f64::from(steps) * STEP).max(0.0);
    steps
}

impl GpuLattice {
    fn new(context: &GpuContext, shape: LatticeShape) -> Result<Self, Error> {
        let model = ElasticLattice::new(shape);
        let nodes = model.body().nodes().iter().map(|node| SoftNodeState {
            position: node.position.to_array(),
            inverse_mass: node.inverse_mass,
            velocity: [0.0; 3],
        });
        Ok(Self {
            nodes: nodes.collect(),
            world: SoftWorld::lattice(context, shape)?,
            viewer: Viewer::new(),
            model,
            held: None,
            plane: [Vec3::ZERO; 2],
            pending: 0.0,
        })
    }

    fn advance(&mut self, elapsed: f64, paused: bool) {
        let steps = due(&mut self.pending, elapsed, 0.05, paused);
        // Neither fails for a fixed step of a valid world.
        if steps > 0 {
            let _ = self.world.advance(steps);
        }
        if let Ok(Some(nodes)) = self.viewer.poll(&self.world) {
            self.nodes = nodes;
        }
    }

    /// Like `ElasticLattice::begin_grab`, in the last view.
    fn press(&mut self, ray: PointerRay) -> bool {
        self.release();
        let near = |node: &SoftNodeState| {
            let offset = Vec3::from(node.position) - ray.origin;
            let along = offset.dot(ray.direction);
            let hit = node.inverse_mass > 0.0
                && along >= 0.0
                && (offset - ray.direction * along).length() < 0.22;
            hit.then_some(along)
        };
        let hits = self.nodes.iter().enumerate().filter_map(|(i, node)| Some((i, near(node)?)));
        self.held = hits.min_by(|a, b| a.1.total_cmp(&b.1)).map(|(index, _)| index);
        if let Some(index) = self.held {
            let position = self.nodes[index].position;
            self.plane = [position.into(), ray.direction];
            let _ = self.world.set_grab(Some((index, position)));
        }
        self.held.is_some()
    }

    fn drag(&mut self, ray: PointerRay) {
        let Some(index) = self.held else { return };
        if let Some(target) = in_plane(ray, self.plane) {
            let target = target.clamp(Vec3::new(-3.0, -2.0, 0.15), Vec3::new(3.0, 2.0, 4.0));
            let _ = self.world.set_grab(Some((index, target.to_array())));
        }
    }

    fn release(&mut self) {
        self.held = None;
        let _ = self.world.set_grab(None);
    }

    /// Give all free nodes a push over one step.
    fn push(&mut self, velocity: Vec3) -> Result<(), Error> {
        let force = |node: &SoftNodeState| {
            let mass = if node.inverse_mass > 0.0 { node.inverse_mass.recip() } else { 0.0 };
            (velocity * mass / STEP as f32).to_array()
        };
        let forces: Vec<_> = self.nodes.iter().map(force).collect();
        self.world.set_forces(&forces)?;
        self.world.advance(1)?;
        self.world.set_forces(&vec![[0.0; 3]; forces.len()])
    }
}

/// Where a ray crosses a plane in front of its origin.
fn in_plane(ray: PointerRay, [point, normal]: [Vec3; 2]) -> Option<Vec3> {
    let slope = ray.direction.dot(normal);
    let along = (point - ray.origin).dot(normal) / slope;
    (slope.abs() > 1e-6 && along > 0.0).then(|| ray.origin + ray.direction * along)
}

impl Cord {
    fn new(context: Option<&GpuContext>) -> Self {
        let host = AvbdCord::default();
        Self {
            positions: (0..AvbdCord::COUNT).map(|i| host.position(i)).collect(),
            gpu: context.map(|context| (CordWorld::new(context), Viewer::new())),
            host,
            plane: None,
            pending: 0.0,
        }
    }

    fn advance(&mut self, elapsed: f64, paused: bool) {
        let steps = due(&mut self.pending, elapsed, 0.1, paused);
        match &mut self.gpu {
            Some((world, viewer)) => {
                if steps > 0 {
                    world.advance(steps);
                }
                if let Ok(Some(view)) = viewer.poll(world) {
                    self.positions = view.positions.into_iter().map(Vec3::from).collect();
                }
            }
            None => {
                (0..steps).for_each(|_| self.host.step());
                self.positions = (0..AvbdCord::COUNT).map(|i| self.host.position(i)).collect();
            }
        }
    }

    fn drag(&mut self, ray: PointerRay) {
        let Some(normal) = self.plane else { return };
        if let Some(target) = in_plane(ray, [Vec3::Z * 2.4, normal]) {
            let target = target.clamp(Vec3::new(-2.0, -2.0, 0.7), Vec3::new(2.0, 2.0, 4.0));
            self.set_target(Some(target));
        }
    }

    fn release(&mut self) {
        self.plane = None;
        self.set_target(None);
    }

    fn set_target(&mut self, target: Option<Vec3>) {
        self.host.target = target;
        if let Some((world, _)) = &mut self.gpu {
            let _ = world.set_target(target.map(|target| target.to_array()));
        }
    }

    fn draw(&self, drawing: &mut Drawing) {
        let table = Vec3::new(9.0, 5.0, 0.4);
        drawing.meshes.clear();
        drawing.block(Vec3::Z * -0.2, table, [0.23, 0.31, 0.38, 1.0], PLASTIC);
        for x in [-2.4, 2.4] {
            let size = Vec3::new(0.18, 0.18, 2.8);
            drawing.block(Vec3::new(x, 0.0, 1.4), size, [0.35, 0.44, 0.51, 1.0], PLASTIC);
        }
        for ends in self.positions.windows(2) {
            drawing.beam([ends[0], ends[1]], 0.1, [0.7, 0.6, 1.0, 1.0]);
        }
    }
}

fn draw_lattice(lattice: &ElasticLattice, nodes: &[Vec3], drawing: &mut Drawing) {
    for edge in &lattice.body().description().edges {
        let [a, b] = edge.map(|node| node as usize);
        drawing.line([nodes[a], nodes[b]], 0.065, palette(a));
    }
    for (index, node) in nodes.iter().enumerate() {
        drawing.ball(*node, 0.2, palette(index), PLASTIC);
    }
}

fn draw_press(lattice: &ElasticLattice, drawing: &mut Drawing) {
    let platen = lattice.platen;
    let blue = palette(4);
    drawing.skin(lattice.surface(), [0.74, 0.39, 0.94, 1.0], 0.25);
    let plate = [0.44, 0.86, 1.0, 0.32];
    drawing.block(Vec3::Z * (platen + 0.09), Vec3::new(3.7, 2.2, 0.18), plate, Finish(0.1, 1));
    for x in [-1.85, 1.85] {
        let pose = Pose { position: Vec3::new(x, 0.0, 1.25), rotation: Quat::IDENTITY };
        drawing.mesh(ROD, pose, Vec3::new(0.13, 0.13, 2.5), blue, PLASTIC);
    }
    drawing.block(Vec3::Z * 2.6, Vec3::new(4.1, 0.25, 0.18), blue, PLASTIC);
    let ends = [Vec3::Z * (platen + 0.18), Vec3::Z * 2.6];
    drawing.line(ends, 0.14, [0.8, 0.82, 0.9, 1.0]);
}

/// A tray with glass walls.
fn draw_tray(width: f32, depth: f32, drawing: &mut Drawing) {
    let glass = [0.55, 0.8, 1.0, 0.25];
    let floor = Vec3::new(width, depth, 0.15);
    drawing.block(Vec3::Z * 0.04, floor, [0.2, 0.29, 0.4, 1.0], Finish(0.6, 1));
    for side in [-0.5, 0.5] {
        let clear = Finish(0.08, 1);
        let size = Vec3::new(0.12, depth, 1.0);
        drawing.block(Vec3::new(side * width, 0.0, 0.5), size, glass, clear);
        let size = Vec3::new(width, 0.12, 1.0);
        drawing.block(Vec3::new(0.0, side * depth, 0.5), size, glass, clear);
    }
}

fn draw_sand(sand: &SandTray, drawing: &mut Drawing) {
    draw_tray(4.15, 3.35, drawing);
    for grain in &sand.grains {
        let color = palette(grain.color as usize);
        drawing.ball(grain.position, 2.0 * grain.radius, color, Finish(0.6, 2));
    }
    if sand.sieve {
        let steel = [0.75, 0.8, 0.86, 1.0];
        for i in -10..=10 {
            let x = i as f32 * 0.2;
            drawing.line([Vec3::new(x, -1.6, 1.4), Vec3::new(x, 1.6, 1.4)], 0.05, steel);
        }
        for i in -8..=8 {
            let y = i as f32 * 0.2;
            drawing.line([Vec3::new(-2.0, y, 1.4), Vec3::new(2.0, y, 1.4)], 0.05, steel);
        }
    }
}

fn draw_slime(slime: &Slime, drawing: &mut Drawing) {
    draw_tray(4.3, 4.3, drawing);
    drawing.skin(slime.surface(), [0.3, 0.92, 0.68, 0.84], 0.06);
    for (index, point) in slime.points.iter().enumerate().step_by(19) {
        drawing.ball(point.position, 0.028, palette(index), Finish(0.05, 2));
    }
}

fn draw_toy(toy: &Toy, index: usize, drawing: &mut Drawing) {
    // Colors follow the moving bodies, the newest first.
    let mut moving = 0;
    for body in (0..toy.body_count()).rev() {
        let (shape, mut size, fixed) = toy.solid(body);
        if size == Vec3::new(9.0, 5.0, 0.4) {
            // The table.
            continue;
        }
        let mut pose = toy.pose(body);
        let mut color = [0.32, 0.4, 0.5, 1.0];
        let mut mesh = usize::from(shape == Shape::Sphere);
        if !fixed {
            color = palette(moving);
            moving += 1;
            if index == 1 {
                // Every other link of a chain is turned.
                mesh = LINK;
                size = Vec3::new(0.43, 0.6, 0.54);
                if moving % 2 == 1 {
                    let quarter = std::f32::consts::FRAC_1_SQRT_2;
                    let turn = Quat::from_xyzw(0.0, 0.0, quarter, quarter);
                    pose.rotation = mul(pose.rotation, turn);
                }
            } else if index == 7 {
                mesh = if size.z > 0.5 { ROD } else { 1 };
            }
        }
        if let Some(visual) = toy.visual(body) {
            if visual.hidden {
                continue;
            }
            mesh = visual.mesh;
            color = palette(visual.color);
            color[3] = visual.alpha;
            if mesh == BOWL {
                size = Vec3::new(4.0, 4.0, 3.0);
            }
        }
        if index == 10 && fixed && mesh == BLOCK {
            color = [0.25, 0.32, 0.42, 1.0];
        }
        let finish = match mesh {
            1 => GLOSSY,
            _ if index == 3 || index == 5 => WOOD,
            _ => PLASTIC,
        };
        drawing.mesh(mesh, pose, size, color, finish);
    }
    let end = |body: u32, anchor: Vec3| {
        let pose = toy.pose(body as usize);
        rotate(pose.rotation, anchor) + pose.position
    };
    for constraint in toy.constraints() {
        match *constraint {
            SceneConstraint::Spring { a, b, anchor_a, anchor_b, .. } => {
                let ends = [a.map_or(anchor_a, |a| end(a, anchor_a)), end(b, anchor_b)];
                if index == 2 {
                    drawing.coil(ends);
                } else {
                    drawing.line(ends, 0.045, WIRE);
                }
            }
            SceneConstraint::Joint { a: None, b, anchor_a, anchor_b, linear_stiffness, .. }
                if linear_stiffness.is_infinite() && (index == 14 || index == 16) =>
            {
                let along = if index == 16 { Vec3::Y * anchor_b.y } else { Vec3::ZERO };
                drawing.line([anchor_a, end(b, along)], 0.035, WIRE);
            }
            SceneConstraint::Joint { .. } => {}
        }
    }
    for (slot, id) in toy.world.grains().into_iter().enumerate() {
        if let Some(grain) = toy.world.grain(id) {
            let pose = Pose { position: grain.position, rotation: grain.rotation };
            let size = Vec3::splat(2.0 * grain.radius);
            drawing.mesh(1, pose, size, palette(slot), GLOSSY);
        }
    }
    for material in toy.world.mpm_bodies().into_iter().filter_map(|id| toy.world.mpm(id)) {
        for point in material.points() {
            let diameter = 1.25 * (point.rest_volume * point.volume_ratio).cbrt();
            drawing.ball(point.position, diameter, [0.66, 0.45, 1.0, 0.85], GLOSSY);
        }
    }
    for (slot, id) in toy.world.meshes().into_iter().enumerate() {
        let Some(mesh) = toy.world.mesh(id) else { continue };
        let nodes: Vec<_> = mesh.nodes().iter().map(|node| node.position).collect();
        let description = mesh.description();
        drawing.sheet(&nodes, &description.surface, [0.32, 0.85, 0.94, 0.65], 0.25);
        for edge in &description.edges {
            drawing.line(edge.map(|node| nodes[node as usize]), 0.04, palette(slot));
        }
        for node in nodes {
            drawing.ball(node, 0.085, palette(slot), PLASTIC);
        }
    }
}
