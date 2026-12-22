//! Scenes that run on the GPU where there are compute shaders, and else on the
//! CPU.

use fidgets_physics::{
    cpu::{
        BodyDesc, ImpulseCommand, MaterialSurface, Motion, MpmGrid, MpmPoint, PointSpace,
        PointerRay, PointerSettings, Quat, Shape, StepFailure, Vec3, WorldPointer,
    },
    scene::{Scene, SceneConstraint, SceneInstance},
    CoupledPointer, CoupledView, Error, GpuContext, Impulse, RobotGpuContext, SceneWorld,
    SurfaceMesher, Viewer,
};
use web_time::Instant;

use crate::{
    draw::{palette, Drawing, BALL, BLOCK, BOWL, GLOSSY, PLASTIC, TABLE, WOOD},
    geometry::{rotate, Pose},
    render::MaterialSkin,
    toy::{Rig, Toy, Visual},
};

/// Tuning of the playground on the GPU.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Profile {
    pub iterations: u32,
    pub retry_halvings: u32,
    /// Steps per frame at most.
    pub max_intervals: u32,
    pub timestep: f64,
    pub coarse_material: bool,
    pub material_scale: f32,
    pub grain_scale: f32,
    pub grain_damping: f32,
    pub grain_drop: f32,
    pub pointer_stiffness: f32,
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            iterations: 1,
            retry_halvings: 0,
            max_intervals: 32,
            timestep: 0.00375,
            coarse_material: true,
            material_scale: 16.0,
            grain_scale: 7.0,
            grain_damping: 0.5,
            grain_drop: 0.08,
            pointer_stiffness: 85.0,
        }
    }
}

impl Profile {
    pub fn apply(&self, scene: &mut Scene) {
        scene.world.timestep = self.timestep;
        scene.world.iterations = self.iterations;
        scene.world.max_step_halvings = self.retry_halvings;
        scene.world.max_substeps = self.max_intervals;
        for material in &mut scene.materials {
            if let (true, Some(first)) = (self.coarse_material, material.points.first()) {
                // A slab that is big enough to see and grab on a coarse grid.
                let rest_volume = 0.12 * 0.12 * 0.08;
                let mass = first.mass / first.rest_volume * rest_volume;
                let sample = MpmPoint { rest_volume, mass, ..*first };
                let at = |x: i32, y: i32, z: i32| {
                    let [x, y] = [x, y].map(|i| (i as f32 - 1.5) * 0.12);
                    Vec3::new(x, 10.0 + y, 0.22 + z as f32 * 0.08)
                };
                let places =
                    (0..3).flat_map(|z| (0..4).flat_map(move |y| (0..4).map(move |x| at(x, y, z))));
                material.points = places.map(|position| MpmPoint { position, ..sample }).collect();
                material.grid =
                    MpmGrid { origin: Vec3::new(-0.6, 9.4, -0.1401), size: [13; 3], spacing: 0.1 };
            }
            for point in &mut material.points {
                point.material.shear_modulus *= self.material_scale;
                point.material.lame_lambda *= self.material_scale;
            }
        }
        if self.coarse_material {
            // The coarse grid would see through thin walls, so thicken the dish
            // outside of its interior.
            for (_, body) in &mut scene.bodies {
                let near = |a: f32, b: f32| (a - b).abs() < 1e-5;
                let (at, size) = (&mut body.position, &mut body.size);
                if body.motion != Motion::Fixed || at.x.abs() > 1.0 || (at.y - 10.0).abs() > 1.0 {
                    continue;
                }
                if near(size.z, 0.12) && near(size.x, 1.2) {
                    *size = Vec3::new(2.0, 2.0, 1.12);
                    at.z = -0.44;
                } else if near(size.x, 0.08) {
                    size.x = 0.32;
                    at.x = 0.68_f32.copysign(at.x);
                } else if near(size.y, 0.08) {
                    size.y = 0.32;
                    at.y = if at.y < 10.0 { 9.32 } else { 10.68 };
                }
            }
        }
        let scale = self.grain_scale;
        if scale > 1.0 {
            for (i, (_, grain)) in scene.grains.iter_mut().enumerate() {
                grain.radius *= scale;
                grain.position = Vec3::new(
                    12.75 + ((i % 6) as f32 - 2.5) * 0.18 * scale,
                    6.5 + ((i / 6) as f32 - 1.5) * 0.18 * scale,
                    self.grain_drop + grain.radius,
                );
                grain.material.normal_stiffness *= 0.5 * scale;
                grain.material.tangent_stiffness *= 0.5 * scale;
                grain.material.normal_damping *= scale * scale * self.grain_damping;
                grain.material.tangent_damping *= scale * scale * self.grain_damping;
            }
        }
    }
}

/// Scenes 17 to 23.
fn recipe(scene: usize) -> &'static str {
    match scene {
        17 => include_str!("../assets/scenes/rigid-collision-board.fscene"),
        18 => include_str!("../assets/scenes/elastic-mechanism-board.fscene"),
        19 => include_str!("../assets/scenes/elastic-contact-tray.fscene"),
        20 => include_str!("../assets/scenes/granular-platform.fscene"),
        21 => include_str!("../assets/scenes/mixed-granular-tray.fscene"),
        22 => include_str!("../assets/scenes/material-spring-plate.fscene"),
        _ => include_str!("../assets/scenes/material-mechanism-press.fscene"),
    }
}

/// Halvings of the step after a rejection, if a scene doesn't allow more.
const RECOVERY: u32 = 3;
/// Views without a rejection until steps get longer again.
const CALM: u32 = 30;

/// Simulated time per frame that every scene may take.
const CATCH_UP: f64 = 0.034;
/// Seconds that the steps of a frame may take on the CPU.
const FRAME_SHARE: f64 = 0.012;

struct Gpu {
    world: SceneWorld,
    /// Halvings of the step since a rejection, and good views since then.
    level: u32,
    calm: u32,
    viewer: Viewer,
    view: Option<CoupledView>,
    pointer: CoupledPointer,
    skin: Option<SurfaceMesher>,
}

struct Host {
    instance: SceneInstance,
    pointer: WorldPointer,
    skin: Option<SurfaceMesher>,
}

enum Engine {
    Gpu(Box<Gpu>),
    Host(Box<Host>),
}

/// Extra things of the playground.
struct Toys {
    visuals: Vec<Visual>,
    trigger: Option<usize>,
    nudges: Vec<(usize, Vec3, Vec3)>,
}

pub struct Device {
    index: usize,
    scene: Scene,
    toys: Option<Toys>,
    settings: PointerSettings,
    budget: u32,
    engine: Engine,
    /// Time that is still to be simulated.
    pub pending: f64,
    simulated: f64,
    first_step: bool,
    pub fault: Option<String>,
}

/// State to draw.
struct Shown {
    bodies: Vec<Pose>,
    meshes: Vec<Vec<Vec3>>,
    /// Place, rotation and radius.
    grains: Vec<(Vec3, Quat, f32)>,
    material: Vec<(Vec3, f32)>,
}

impl Device {
    /// Scenes 17 to 23, and the playground, 24, which needs the GPU.
    pub fn new(
        index: usize,
        gpu: Option<&RobotGpuContext>,
        profile: &Profile,
    ) -> Result<Self, Error> {
        let mut settings = PointerSettings::default();
        let (mut scene, toys) = if index == 24 {
            let toy = Toy::new(Rig::Playground);
            let mut scene = toy.scene()?;
            profile.apply(&mut scene);
            settings = PointerSettings {
                stiffness: profile.pointer_stiffness,
                node_radius: 0.08,
                max_target_speed: 2.0,
            };
            let visual = |body: usize| {
                let ball = toy.solid(body).0 == Shape::Sphere;
                let plain = Visual {
                    mesh: if ball { BALL } else { BLOCK },
                    color: body % 6,
                    alpha: 1.0,
                    hidden: false,
                };
                toy.visual(body).unwrap_or(plain)
            };
            let toys = Toys {
                visuals: (0..toy.body_count()).map(visual).collect(),
                trigger: toy.trigger_constraint(),
                nudges: toy.nudges(),
            };
            (scene, Some(toys))
        } else {
            (Scene::read(recipe(index))?, None)
        };
        // Its many small steps wait for each other on the GPU, which makes it
        // several times slower there.
        let gpu = gpu.filter(|_| index != 21);
        // Room to catch up after a slow frame. Some scenes ask for less than
        // real time needs.
        let budget = scene.world.max_substeps.max((CATCH_UP / scene.world.timestep) as u32);
        let engine = if let Some(context) = gpu {
            let mut world = SceneWorld::new(context, &scene)?;
            let skin = world.world.material().map(|material| {
                let grid = surface_grid(index, material.grid());
                SurfaceMesher::new(material, grid, 120_000)
            });
            Engine::Gpu(Box::new(Gpu {
                skin: skin.transpose()?,
                world,
                level: 0,
                calm: 0,
                viewer: Viewer::new(),
                view: None,
                pointer: CoupledPointer::new(),
            }))
        } else {
            scene.world.max_step_halvings = 6;
            let instance = scene.instantiate()?;
            Engine::Host(Box::new(Host { instance, pointer: WorldPointer::new(), skin: None }))
        };
        Ok(Self {
            index,
            scene,
            toys,
            settings,
            budget,
            engine,
            pending: 0.0,
            simulated: 0.0,
            first_step: false,
            fault: None,
        })
    }

    /// Draw the material of a scene on the CPU with a skin that the GPU makes.
    pub fn add_skin(&mut self, context: &GpuContext) -> Result<(), Error> {
        let Engine::Host(host) = &mut self.engine else { return Ok(()) };
        let SceneInstance { world, materials, .. } = &host.instance;
        if let Some(material) = materials.first().and_then(|id| world.mpm(*id)) {
            let grid = surface_grid(self.index, material.grid());
            let mut skin = SurfaceMesher::from_points(context, material.points(), grid, 120_000)?;
            skin.update();
            host.skin = Some(skin);
        }
        Ok(())
    }

    pub fn is_gpu(&self) -> bool {
        matches!(self.engine, Engine::Gpu(_))
    }

    /// Whether the GPU has yet to finish the first step.
    pub fn is_preparing(&self) -> bool {
        match &self.engine {
            Engine::Gpu(gpu) => gpu.view.as_ref().is_none_or(|view| view.completed_steps == 0),
            Engine::Host(_) => false,
        }
    }

    /// Time that the solver was given to simulate.
    pub fn time(&self) -> f64 {
        self.simulated
    }

    pub fn timestep(&self) -> f64 {
        self.scene.world.timestep
    }

    pub fn advance(&mut self, elapsed: f64, paused: bool) {
        if let Err(error) = self.try_advance(elapsed, paused) {
            self.release();
            self.fault = Some(error.to_string());
        }
    }

    fn try_advance(&mut self, elapsed: f64, paused: bool) -> Result<(), Error> {
        let running = !paused && self.fault.is_none() && elapsed.is_finite() && elapsed >= 0.0;
        let dt = self.scene.world.timestep;
        let mut steps = 0;
        if self.is_preparing() {
            // Browsers compile shaders when they are first used, which can take
            // seconds. The scene waits for one step instead of catching up later.
            if let (true, Engine::Gpu(gpu)) = (running && !self.first_step, &mut self.engine) {
                self.first_step = true;
                gpu.world.advance(1)?;
            }
        } else if running {
            self.pending += elapsed;
            steps = ((self.pending / dt + 1e-10) as u32).min(self.budget);
            self.pending = (self.pending - f64::from(steps) * dt).max(0.0);
        }
        match &mut self.engine {
            Engine::Gpu(gpu) => {
                self.simulated += f64::from(steps) * dt;
                if steps > 0 {
                    let time = steps as f32 * dt as f32;
                    gpu.pointer.advance(&mut gpu.world.world, time)?;
                    gpu.world.advance_divided(steps, gpu.level)?;
                }
                let view = gpu.viewer.poll(&gpu.world.world)?;
                if let Some(view) = view.filter(|_| self.fault.is_none()) {
                    let levels = self.scene.world.max_step_halvings.max(RECOVERY);
                    if let Some(failure) = gpu.take(view, levels)? {
                        gpu.pointer.release(&mut gpu.world.world)?;
                        self.fault = Some(describe(failure).into());
                    }
                }
                if let Some(skin) = &mut gpu.skin {
                    skin.update();
                }
            }
            Engine::Host(host) => {
                let start = Instant::now();
                for left in (0..steps).rev() {
                    host.pointer.advance(&mut host.instance.world, dt as f32)?;
                    host.instance.world.step()?;
                    self.simulated += dt;
                    if start.elapsed().as_secs_f64() >= FRAME_SHARE {
                        // Keep the picture moving on slow machines.
                        self.pending += f64::from(left) * dt;
                        break;
                    }
                }
                let SceneInstance { world, materials, .. } = &host.instance;
                let material = materials.first().and_then(|id| world.mpm(*id));
                if let (true, Some(skin), Some(material)) = (steps > 0, &mut host.skin, material) {
                    skin.set_points(material.points())?;
                    skin.update();
                }
            }
        }
        Ok(())
    }

    /// Continue after a rejected step.
    pub fn retry(&mut self) {
        self.fault = None;
        if let Engine::Gpu(gpu) = &mut self.engine {
            if let Some(view) = &gpu.view {
                if let Err(error) = gpu.world.resume_in_view(view) {
                    self.fault = Some(error.to_string());
                }
            }
            gpu.calm = 0;
            // Older copies would report the same failure again.
            gpu.viewer = Viewer::new();
        }
    }

    pub fn press(&mut self, ray: PointerRay) -> bool {
        let held = match &mut self.engine {
            Engine::Gpu(gpu) => gpu.press(ray, self.settings),
            Engine::Host(host) => {
                let begun = host.pointer.begin(&mut host.instance.world, ray, self.settings);
                begun.map(|()| host.pointer.is_holding())
            }
        };
        held.unwrap_or(false)
    }

    pub fn drag(&mut self, ray: PointerRay) {
        // An invalid ray keeps the last target.
        let _ = match &mut self.engine {
            Engine::Gpu(gpu) => gpu.pointer.move_to(ray),
            Engine::Host(host) => host.pointer.move_to(ray),
        };
    }

    pub fn release(&mut self) {
        match &mut self.engine {
            Engine::Gpu(gpu) => {
                if let Err(error) = gpu.pointer.release(&mut gpu.world.world) {
                    self.fault = Some(error.to_string());
                }
            }
            Engine::Host(host) => host.pointer.release(&mut host.instance.world),
        }
    }

    pub fn is_holding(&self) -> bool {
        match &self.engine {
            Engine::Gpu(gpu) => gpu.pointer.is_holding(),
            Engine::Host(host) => host.pointer.is_holding(),
        }
    }

    /// Push the body that the buttons of a scene move, to the left or right.
    pub fn swing(&mut self, direction: f32) {
        let (body, impulse) = match self.index {
            22 => (0, 0.15),
            21 => (1, 0.15),
            20 => (0, 8.0),
            18 | 19 => (4, 0.15),
            17 => (3, 0.8),
            _ => return,
        };
        let impulse = Vec3::X * direction * impulse;
        let pushed = match &mut self.engine {
            Engine::Gpu(gpu) => {
                let push = Impulse { linear: impulse.to_array(), ..Impulse::default() };
                gpu.world.world.apply_impulse(body, push)
            }
            Engine::Host(host) => {
                let instance = &mut host.instance;
                instance.world.enqueue_impulse(ImpulseCommand {
                    body: instance.bodies[body],
                    impulse,
                    point: Vec3::ZERO,
                    step: instance.world.step_count(),
                    space: PointSpace::Local,
                })
            }
        };
        if let Err(error) = pushed {
            self.fault = Some(error.to_string());
        }
    }

    /// Set the playground in motion.
    pub fn nudge(&mut self) {
        let (Engine::Gpu(gpu), Some(toys)) = (&mut self.engine, &mut self.toys) else { return };
        let mut nudged = toys.trigger.take().map_or(Ok(()), |t| gpu.world.release_constraint(t));
        for &(body, velocity, spin) in &toys.nudges {
            let (mass, moments) = inertia(&self.scene.bodies[body].1);
            let push = Impulse {
                linear: (velocity * mass).to_array(),
                // They only turn about an axis of symmetry that points up.
                angular: (spin * moments).to_array(),
                ..Impulse::default()
            };
            nudged = nudged.and_then(|()| gpu.world.world.apply_impulse(body, push));
        }
        if let Err(error) = nudged {
            self.fault = Some(error.to_string());
        }
    }

    fn skin(&self) -> Option<&SurfaceMesher> {
        match &self.engine {
            Engine::Gpu(gpu) => gpu.skin.as_ref(),
            Engine::Host(host) => host.skin.as_ref(),
        }
    }

    pub fn has_gpu_material(&self) -> bool {
        self.skin().is_some()
    }

    pub fn material_skin(&self, translucent: bool) -> Option<MaterialSkin<'_>> {
        self.skin().map(|skin| MaterialSkin {
            vertices: skin.vertex_buffer(),
            draw: skin.draw_buffer(),
            translucent,
        })
    }

    fn shown(&self) -> Shown {
        let size =
            |point: &MpmPoint| 2.0 * (point.rest_volume * point.volume_ratio * 0.238_732_41).cbrt();
        match &self.engine {
            Engine::Gpu(gpu) => match &gpu.view {
                Some(view) => Shown {
                    bodies: view
                        .bodies
                        .iter()
                        .map(|body| Pose {
                            position: body.position.into(),
                            rotation: Quat::from_array(body.orientation),
                        })
                        .collect(),
                    meshes: view
                        .soft
                        .iter()
                        .map(|nodes| nodes.iter().map(|node| node.position.into()).collect())
                        .collect(),
                    grains: view
                        .grains
                        .iter()
                        .map(|(_, grain)| (grain.position, grain.rotation, grain.radius))
                        .collect(),
                    material: Vec::new(),
                },
                None => self.start(),
            },
            Engine::Host(host) => {
                let SceneInstance { world, bodies, meshes, grains, materials, .. } = &host.instance;
                let pose = |id| {
                    world.body(id).map_or(Pose::default(), |state| Pose {
                        position: state.position,
                        rotation: state.rotation,
                    })
                };
                let meshes = meshes.iter().filter_map(|id| world.mesh(*id));
                let grains = grains.iter().filter_map(|id| world.grain(*id));
                let points = materials.iter().filter_map(|id| world.mpm(*id));
                let points = points.filter(|_| host.skin.is_none());
                Shown {
                    bodies: bodies.iter().map(|id| pose(*id)).collect(),
                    meshes: meshes
                        .map(|mesh| mesh.nodes().iter().map(|node| node.position).collect())
                        .collect(),
                    grains: grains.map(|g| (g.position, g.rotation, g.radius)).collect(),
                    material: points
                        .flat_map(|material| material.points())
                        .map(|point| (point.position, size(point)))
                        .collect(),
                }
            }
        }
    }

    /// The scene before the first view arrives.
    fn start(&self) -> Shown {
        let Scene { bodies, meshes, grains, .. } = &self.scene;
        Shown {
            bodies: bodies
                .iter()
                .map(|(_, body)| Pose { position: body.position, rotation: body.rotation })
                .collect(),
            meshes: meshes
                .iter()
                .map(|(_, mesh)| mesh.nodes.iter().map(|node| node.position).collect())
                .collect(),
            grains: grains.iter().map(|(_, g)| (g.position, g.rotation, g.radius)).collect(),
            material: Vec::new(),
        }
    }

    pub fn draw(&self, drawing: &mut Drawing) {
        let shown = self.shown();
        for (index, (pose, (_, body))) in shown.bodies.iter().zip(&self.scene.bodies).enumerate() {
            let ball = body.shape == Shape::Sphere;
            let large = body.size.x > 3.0 && body.size.y > 2.0;
            let (mut mesh, mut size) = (if ball { BALL } else { BLOCK }, body.size);
            let mut color = if large { TABLE } else { palette(index) };
            if let Some(toys) = &self.toys {
                let visual = toys.visuals[index];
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
            let finish = if ball {
                GLOSSY
            } else if large {
                WOOD
            } else {
                PLASTIC
            };
            drawing.mesh(mesh, *pose, size, color, finish);
        }
        if self.toys.is_some() {
            for constraint in &self.scene.constraints {
                self.draw_link(constraint, &shown.bodies, drawing);
            }
        }
        if self.index == 23 {
            let ends = [shown.bodies[1].position, shown.bodies[2].position];
            drawing.line(ends, 0.06, palette(3));
        }
        for (index, (position, rotation, radius)) in shown.grains.into_iter().enumerate() {
            let size = Vec3::splat(2.0 * radius);
            drawing.mesh(BALL, Pose { position, rotation }, size, palette(index), GLOSSY);
        }
        for (index, (position, diameter)) in shown.material.into_iter().enumerate() {
            drawing.ball(position, diameter, palette(index), GLOSSY);
        }
        for (index, (nodes, (_, mesh))) in shown.meshes.iter().zip(&self.scene.meshes).enumerate() {
            drawing.sheet(nodes, &mesh.surface, palette(0), 0.3);
            for edge in &mesh.edges {
                drawing.line(edge.map(|node| nodes[node as usize]), 0.06, palette(index));
            }
            for node in nodes {
                drawing.ball(*node, 0.11, palette(index), PLASTIC);
            }
        }
    }

    /// Springs of the playground.
    fn draw_link(&self, constraint: &SceneConstraint, bodies: &[Pose], drawing: &mut Drawing) {
        if let SceneConstraint::Spring { a, b, anchor_a, anchor_b, .. } = *constraint {
            let end = |body: u32, anchor| {
                let pose = bodies[body as usize];
                pose.position + rotate(pose.rotation, anchor)
            };
            let ends = [a.map_or(anchor_a, |a| end(a, anchor_a)), end(b, anchor_b)];
            drawing.line(ends, 0.045, palette(3));
        }
    }
}

impl Gpu {
    /// Show a view. A rejected step is taken again in halves, until that no longer
    /// helps. The steps that were queued behind it are lost, which is one or two
    /// frames. The clock of the scene goes back by them.
    fn take(&mut self, view: CoupledView, levels: u32) -> Result<Option<StepFailure>, Error> {
        self.calm += 1;
        if view.failure.is_some() {
            self.calm = 0;
        } else if self.calm >= CALM && self.level > 0 {
            self.calm = 0;
            self.level -= 1;
        }
        let failure = view.failure;
        if failure.is_some() && self.level < levels {
            self.level += 1;
            self.world.resume_in_view(&view)?;
            // Copies that are on their way show the same rejection.
            self.viewer = Viewer::new();
            self.view = Some(view);
            return Ok(None);
        }
        self.view = Some(view);
        Ok(failure)
    }

    fn press(&mut self, ray: PointerRay, settings: PointerSettings) -> Result<bool, Error> {
        let Some(view) = &self.view else { return Ok(false) };
        let hit = self.world.pick(view, ray, settings.node_radius)?;
        self.pointer.begin_in_view(&mut self.world.world, view, hit, ray, settings)?;
        Ok(self.pointer.is_holding())
    }
}

/// Where the skin of a scene's material is looked for.
fn surface_grid(index: usize, grid: &MpmGrid) -> MaterialSurface {
    let (grid, radius) = match index {
        // The whole way of the press.
        23 => {
            let origin = Vec3::new(0.6, 0.6, 0.8);
            (MpmGrid { origin, size: [25; 3], spacing: 1.6 / 24.0 }, 0.15)
        }
        24 => (*grid, 1.5 * grid.spacing),
        _ => {
            let size = grid.size.map(|nodes| 3 * (nodes - 1) + 1);
            let spacing = grid.spacing / 3.0;
            (MpmGrid { size, spacing, ..*grid }, 0.75 * grid.spacing)
        }
    };
    MaterialSurface { grid, radius, level: 0.2 }
}

fn describe(failure: StepFailure) -> &'static str {
    match failure {
        StepFailure::Nonfinite => "the state is no longer finite",
        StepFailure::CollisionSearch => "bodies moved too far in one step",
        StepFailure::InterfaceResidual => "rigid and soft parts disagree",
        StepFailure::AngularPrediction => "a body spins too fast",
        StepFailure::GrainStability => "grains overlap too much",
        StepFailure::MaterialStability => "the material moves too fast for the step",
        _ => "a step was rejected",
    }
}

/// Mass and principal moments.
fn inertia(body: &BodyDesc) -> (f32, Vec3) {
    let size = body.size;
    match body.shape {
        Shape::Sphere => {
            let radius = size.x * 0.5;
            let mass = 4.0 / 3.0 * std::f32::consts::PI * radius.powi(3) * body.density;
            (mass, Vec3::splat(0.4 * mass * radius * radius))
        }
        Shape::Box => {
            let mass = size.x * size.y * size.z * body.density;
            let square = size * size;
            let sums = Vec3::new(square.y + square.z, square.x + square.z, square.x + square.y);
            (mass, sums * mass / 12.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_goes_on_from_the_last_accepted_step() {
        let base = pollster::block_on(GpuContext::request()).unwrap().0;
        let context = pollster::block_on(RobotGpuContext::new(&base)).unwrap();
        let mut device = Device::new(17, Some(&context), &Profile::default()).unwrap();
        fn world(device: &mut Device) -> &mut SceneWorld {
            let Engine::Gpu(gpu) = &mut device.engine else { panic!("not on the GPU") };
            &mut gpu.world
        }
        let play = |device: &mut Device, frames: u32| {
            for _ in 0..frames {
                device.advance(1.0 / 60.0, false);
                std::thread::sleep(std::time::Duration::from_millis(3));
            }
        };
        let spin = |device: &mut Device, angular: f32| {
            let spin = Impulse { angular: [angular, 0.0, 0.0], ..Impulse::default() };
            world(device).world.apply_impulse(3, spin).unwrap();
        };
        play(&mut device, 30);
        assert_eq!(device.fault, None);
        // Too fast for the smallest steps.
        spin(&mut device, 1.0e4);
        play(&mut device, 60);
        assert!(device.fault.is_some());
        let stopped = world(&mut device).step_count().unwrap();
        play(&mut device, 5);
        assert_eq!(world(&mut device).step_count().unwrap(), stopped);
        spin(&mut device, -1.0e4);
        device.retry();
        play(&mut device, 30);
        assert_eq!(device.fault, None);
        let count = world(&mut device).step_count().unwrap();
        assert!((stopped + 40..=stopped + 60).contains(&count), "{stopped} {count}");
    }
}
