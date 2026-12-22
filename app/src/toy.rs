//! The rigid toys, after `avbd_toy.cpp` and `scenes/playground.cpp`.

use fidgets_physics::{
    cpu::{
        BodyDesc, BodyId, CollisionFilter, ConstraintId, CpuPolicy, GrainDesc, GrainMaterial,
        JointDesc, Motion, MpmGrid, MpmMaterial, MpmPoint, PhysicsWorld, PointerRay,
        PointerSettings, PointerTarget, Quat, Shape, SoftBodyDesc, SoftCollision, SoftNodeDesc,
        SpringDesc, Vec3, WorldConfig, WorldPointer,
    },
    scene::{Scene, SceneConstraint, SceneMaterial},
    Error,
};
use web_time::Instant;

use crate::geometry::{mul, pick_body, rotate, Pose};

/// Mesh and look of a body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Visual {
    pub mesh: usize,
    pub color: usize,
    pub alpha: f32,
    pub hidden: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Rig {
    ElasticLattice,
    ChainCurtain,
    SpringPlatform,
    CollapsingTower,
    FoldingShapes,
    SuspensionBridge,
    BallBowlTray,
    PendulumSculpture,
    ChainReactionTable,
    GearBoard,
    SharedAssemblies,
    CoupledElastic,
    ElasticSling,
    Playground,
}

#[cfg(feature = "box3d")]
impl Rig {
    /// Whether soft bodies take part.
    fn is_elastic(self) -> bool {
        matches!(self, Rig::CoupledElastic | Rig::ElasticSling | Rig::Playground)
    }
}

#[cfg(feature = "box3d")]
const TIMESTEP: f64 = 1.0 / 120.0;
const PLAYGROUND_STEP: f64 = 0.001;
const DROPS: usize = 18;
/// Where the grab may pull to.
const REACH: [Vec3; 2] = [Vec3::new(-3.9, -2.1, 0.1), Vec3::new(3.9, 2.1, 5.0)];

fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

/// Turn by `angle` about Y.
fn pitch(angle: f32) -> Quat {
    Quat::from_xyzw(0.0, (angle * 0.5).sin(), 0.0, (angle * 0.5).cos())
}

struct BowlPart {
    body: usize,
    position: Vec3,
    rotation: Quat,
}

#[derive(Clone, Copy)]
enum Grab {
    Joint {
        id: ConstraintId,
    },
    #[cfg(feature = "box3d")]
    Box3d,
}

pub struct Toy {
    pub rig: Rig,
    pub iterations: u32,
    pub friction: f32,
    pub world: PhysicsWorld,
    /// In order of creation, like everything else here.
    pub bodies: Vec<BodyId>,
    visuals: Vec<Option<Visual>>,
    constraints: Vec<(ConstraintId, SceneConstraint)>,
    /// Shift of everything that is built next.
    offset: Vec3,
    /// Descriptions without the shift.
    local: Vec<BodyDesc>,
    trigger: Option<ConstraintId>,
    nudged: Option<usize>,
    pub weights: Vec<usize>,
    gears: Vec<usize>,
    gear_links: Vec<ConstraintId>,
    bowl: Vec<BowlPart>,
    gears_connected: bool,
    dropped: usize,
    damping: f32,
    grab: Option<Grab>,
    grab_plane: [Vec3; 2],
    pointer: WorldPointer,
    /// Time that the playground still has to simulate.
    pending: f64,
    rate: f64,
    pub fault: Option<String>,
    pub step_ms: f64,
    use_box3d: bool,
    #[cfg(feature = "box3d")]
    box3d: Option<crate::box3d::Box3dWorld>,
}

impl Toy {
    pub fn new(rig: Rig) -> Self {
        let config = if rig == Rig::Playground {
            WorldConfig {
                timestep: PLAYGROUND_STEP,
                max_substeps: 2,
                max_step_halvings: 4,
                gravity: -4.0,
                damping: 0.4,
                ..WorldConfig::default()
            }
        } else {
            WorldConfig::default()
        };
        let mut toy = Self {
            rig,
            iterations: 12,
            friction: 0.6,
            world: PhysicsWorld::new(config).expect("the configuration is valid"),
            bodies: Vec::new(),
            visuals: Vec::new(),
            constraints: Vec::new(),
            offset: Vec3::ZERO,
            local: Vec::new(),
            trigger: None,
            nudged: None,
            weights: Vec::new(),
            gears: Vec::new(),
            gear_links: Vec::new(),
            bowl: Vec::new(),
            gears_connected: true,
            dropped: 0,
            damping: 0.15,
            grab: None,
            grab_plane: [Vec3::ZERO; 2],
            pointer: WorldPointer::new(),
            pending: 0.0,
            rate: 0.0,
            fault: None,
            step_ms: 0.0,
            use_box3d: false,
            #[cfg(feature = "box3d")]
            box3d: None,
        };
        toy.reset();
        toy
    }

    pub fn reset(&mut self) {
        self.release();
        if let Err(error) = self.build() {
            self.fault = Some(error.to_string());
            return;
        }
        #[cfg(feature = "box3d")]
        {
            self.box3d = None;
            if self.use_box3d && self.rig.is_elastic() {
                let text =
                    "Box3D supports rigid scenes only. Choose a rigid toy or the AVBD backend.";
                self.fault = Some(text.into());
            } else if self.use_box3d {
                match self.scene().map_err(|e| e.to_string()).and_then(|scene| {
                    crate::box3d::Box3dWorld::new(&scene, true).map_err(str::to_owned)
                }) {
                    Ok(world) => self.box3d = Some(world),
                    Err(error) => self.fault = Some(format!("Box3D: {error}")),
                }
            }
        }
    }

    /// Let Box3D move the bodies. This starts over.
    pub fn set_box3d(&mut self, enabled: bool) {
        if self.use_box3d != enabled {
            self.use_box3d = enabled;
            self.reset();
        }
    }

    pub fn uses_box3d(&self) -> bool {
        self.use_box3d
    }

    pub fn set_policy(&mut self, policy: CpuPolicy) {
        if let Err(error) = self.world.set_policy(policy) {
            self.fault = Some(error.to_string());
        }
    }

    // Building.

    fn build(&mut self) -> Result<(), Error> {
        self.world.clear();
        self.world.set_coupling_iterations(32, 1.0e-6)?;
        self.fault = None;
        self.bodies.clear();
        self.visuals.clear();
        self.constraints.clear();
        self.local.clear();
        self.offset = Vec3::ZERO;
        self.trigger = None;
        self.nudged = None;
        self.weights.clear();
        self.gears.clear();
        self.gear_links.clear();
        self.bowl.clear();
        self.gears_connected = true;
        self.dropped = 0;
        self.damping = 0.15;
        self.pending = 0.0;
        self.rate = 0.0;
        if self.rig == Rig::Playground {
            return self.playground();
        }
        self.plain(v(9.0, 5.0, 0.4), 0.0, v(0.0, 0.0, -0.2))?;
        for x in [-4.4, 4.4] {
            self.plain(v(0.18, 5.0, 0.32), 0.0, v(x, 0.0, 0.16))?;
        }
        for y in [-2.4, 2.4] {
            self.plain(v(9.0, 0.18, 0.32), 0.0, v(0.0, y, 0.16))?;
        }
        self.mechanism(self.rig)
    }

    fn mechanism(&mut self, rig: Rig) -> Result<(), Error> {
        match rig {
            Rig::ElasticLattice => self.lattice(),
            Rig::ChainCurtain => self.curtain(),
            Rig::SpringPlatform => self.spring_platform(),
            Rig::CollapsingTower => self.tower(),
            Rig::FoldingShapes => self.folding_shapes(),
            Rig::SuspensionBridge => self.bridge(),
            Rig::BallBowlTray => self.bowl(),
            Rig::PendulumSculpture => self.pendulums(),
            Rig::ChainReactionTable => self.chain_reaction(),
            Rig::GearBoard => self.gear_board(),
            Rig::SharedAssemblies => self.shared_assemblies(),
            Rig::CoupledElastic => self.elastic_platform(),
            Rig::ElasticSling => self.elastic_sling(),
            Rig::Playground => Ok(()),
        }
    }

    fn create(&mut self, desc: BodyDesc, visual: Option<Visual>) -> Result<usize, Error> {
        let shifted = BodyDesc { position: desc.position + self.offset, ..desc };
        self.bodies.push(self.world.create_body(&shifted)?);
        self.local.push(desc);
        self.visuals.push(visual);
        Ok(self.bodies.len() - 1)
    }

    fn desc(&self, size: Vec3, density: f32, position: Vec3) -> BodyDesc {
        BodyDesc {
            motion: if density > 0.0 { Motion::Dynamic } else { Motion::Fixed },
            size,
            density,
            friction: self.friction,
            position,
            ..BodyDesc::default()
        }
    }

    fn plain(&mut self, size: Vec3, density: f32, position: Vec3) -> Result<usize, Error> {
        self.create(self.desc(size, density, position), None)
    }

    /// Mesh 1 is a sphere.
    fn body(
        &mut self,
        size: Vec3,
        density: f32,
        position: Vec3,
        mesh: usize,
        color: usize,
    ) -> Result<usize, Error> {
        self.turned(size, density, position, Quat::IDENTITY, mesh, color)
    }

    fn turned(
        &mut self,
        size: Vec3,
        density: f32,
        position: Vec3,
        rotation: Quat,
        mesh: usize,
        color: usize,
    ) -> Result<usize, Error> {
        let shape = if mesh == 1 { Shape::Sphere } else { Shape::Box };
        let desc = BodyDesc { shape, rotation, ..self.desc(size, density, position) };
        self.create(desc, Some(Visual { mesh, color, alpha: 1.0, hidden: false }))
    }

    fn world_end(&self, a: Option<usize>, anchor: Vec3) -> Vec3 {
        if a.is_some() {
            anchor
        } else {
            anchor + self.offset
        }
    }

    fn joint(
        &mut self,
        a: Option<usize>,
        b: usize,
        anchors: [Vec3; 2],
        linear: f32,
        angular: f32,
    ) -> Result<ConstraintId, Error> {
        let desc = JointDesc {
            a: a.map(|a| self.bodies[a]),
            b: self.bodies[b],
            anchor_a: self.world_end(a, anchors[0]),
            anchor_b: anchors[1],
            linear_stiffness: linear,
            angular_stiffness: angular,
        };
        let id = self.world.create_joint(&desc)?;
        let record = SceneConstraint::Joint {
            a: a.map(|a| a as u32),
            b: b as u32,
            anchor_a: desc.anchor_a,
            anchor_b: desc.anchor_b,
            linear_stiffness: linear,
            angular_stiffness: angular,
            gear_ratio: 0.0,
        };
        self.constraints.push((id, record));
        Ok(id)
    }

    fn ball_joint(
        &mut self,
        a: Option<usize>,
        b: usize,
        anchors: [Vec3; 2],
    ) -> Result<ConstraintId, Error> {
        self.joint(a, b, anchors, f32::INFINITY, 0.0)
    }

    fn ignore_collision(&mut self, a: usize, b: usize) -> Result<(), Error> {
        self.joint(Some(a), b, [Vec3::ZERO; 2], 0.0, 0.0).map(|_| ())
    }

    /// A spring. A mount adds shear stiffness and damping.
    fn spring(
        &mut self,
        a: Option<usize>,
        b: usize,
        anchors: [Vec3; 2],
        stiffness: f32,
        rest: Option<f32>,
        mount: Option<[f32; 2]>,
    ) -> Result<(), Error> {
        // Measured before the shift, which would round it.
        let end = |body: usize, anchor| {
            self.local[body].position + rotate(self.local[body].rotation, anchor)
        };
        let from = a.map_or(anchors[0], |a| end(a, anchors[0]));
        let rest = rest.unwrap_or((from - end(b, anchors[1])).length());
        let desc = SpringDesc {
            a: a.map(|a| self.bodies[a]),
            b: self.bodies[b],
            anchor_a: self.world_end(a, anchors[0]),
            anchor_b: anchors[1],
            stiffness,
            rest_length: Some(rest),
        };
        let [shear, damping] = mount.unwrap_or_default();
        let id = match mount {
            Some(_) => self.world.create_mounted_spring(&desc, shear, damping)?,
            None => self.world.create_spring(&desc)?,
        };
        let record = SceneConstraint::Spring {
            a: a.map(|a| a as u32),
            b: b as u32,
            anchor_a: desc.anchor_a,
            anchor_b: desc.anchor_b,
            stiffness,
            rest_length: Some(rest),
            shear_stiffness: shear,
            damping,
        };
        self.constraints.push((id, record));
        Ok(())
    }

    /// Two ball joints along an axis.
    fn hinge(&mut self, a: Option<usize>, b: usize, at: Vec3, axis: Vec3) -> Result<(), Error> {
        for sign in [-0.18, 0.18] {
            let point = at + axis * sign;
            let local = |body: usize| {
                let desc = &self.local[body];
                rotate(desc.rotation.conjugate(), point - desc.position)
            };
            let anchors = [a.map_or(point, local), local(b)];
            self.ball_joint(a, b, anchors)?;
        }
        Ok(())
    }

    /// Any three-by-three-by-three frame of nodes joined by springs.
    fn lattice(&mut self) -> Result<(), Error> {
        self.damping = 1.1;
        let mut nodes = [[[0; 3]; 3]; 3];
        for (z, layer) in nodes.iter_mut().enumerate() {
            for (y, row) in layer.iter_mut().enumerate() {
                for (x, node) in row.iter_mut().enumerate() {
                    let at =
                        v((x as f32 - 1.0) * 0.8, (y as f32 - 1.0) * 0.8, 0.25 + z as f32 * 0.8);
                    *node = self.plain(Vec3::splat(0.18), if z == 0 { 0.0 } else { 4.0 }, at)?;
                    if z > 0 {
                        self.nudged = Some(*node);
                    }
                }
            }
        }
        let mut springs = Vec::new();
        for z in 0..3 {
            for y in 0..3 {
                for x in 0..3 {
                    let node = nodes[z][y][x];
                    if x < 2 {
                        springs.push((node, nodes[z][y][x + 1], 18.0));
                    }
                    if y < 2 {
                        springs.push((node, nodes[z][y + 1][x], 18.0));
                    }
                    if z < 2 {
                        springs.push((node, nodes[z + 1][y][x], 18.0));
                    }
                }
            }
        }
        // Without diagonals the cubes would shear freely.
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..2 {
                    springs.push((nodes[z][y][x], nodes[z + 1][y + 1][x + 1], 9.0));
                    springs.push((nodes[z][y + 1][x], nodes[z + 1][y][x + 1], 9.0));
                    springs.push((nodes[z][y][x + 1], nodes[z + 1][y + 1][x], 9.0));
                    springs.push((nodes[z][y + 1][x + 1], nodes[z + 1][y][x], 9.0));
                }
            }
        }
        for (a, b, stiffness) in springs {
            self.spring(Some(a), b, [Vec3::ZERO; 2], stiffness, None, None)?;
        }
        Ok(())
    }

    fn curtain(&mut self) -> Result<(), Error> {
        self.damping = 0.4;
        self.plain(v(3.3, 0.22, 0.2), 0.0, v(0.0, 0.0, 3.6))?;
        for x in [-1.55, 1.55] {
            self.plain(v(0.18, 0.25, 3.5), 0.0, v(x, 0.0, 1.75))?;
        }
        for column in 0..5 {
            let x = (column as f32 - 2.0) * 0.5;
            let mut previous = None;
            for row in 0..6 {
                let at = v(x, 0.0, 3.25 - row as f32 * 0.46);
                let link = self.plain(v(0.32, 0.3, 0.43), 2.0, at)?;
                let (top, bottom) = (v(0.0, 0.0, 0.23), v(0.0, 0.0, -0.23));
                if previous.is_some() {
                    self.joint(previous, link, [bottom, top], f32::INFINITY, 0.015)?;
                } else {
                    self.ball_joint(None, link, [v(x, 0.0, 3.48), top])?;
                }
                previous = Some(link);
                if column == 0 {
                    self.nudged = Some(link);
                }
            }
        }
        Ok(())
    }

    fn tower(&mut self) -> Result<(), Error> {
        self.damping = 0.1;
        for layer in 0..7 {
            for slot in 0..3 {
                let offset = (slot as f32 - 1.0) * 0.55;
                let height = 0.21 + layer as f32 * 0.405;
                let (size, position) = if layer % 2 == 1 {
                    (v(0.5, 1.65, 0.4), v(offset, 0.0, height))
                } else {
                    (v(1.65, 0.5, 0.4), v(0.0, offset, height))
                };
                let block = self.plain(size, 1.0, position)?;
                if (layer, slot) == (3, 0) {
                    self.nudged = Some(block);
                }
            }
        }
        Ok(())
    }

    fn pendulums(&mut self) -> Result<(), Error> {
        self.damping = 0.035;
        self.plain(v(3.6, 0.25, 0.2), 0.0, v(0.0, 0.0, 3.65))?;
        for x in [-1.8, 1.8] {
            self.plain(v(0.16, 0.2, 3.55), 0.0, v(x, 0.0, 1.775))?;
        }
        for i in 0..5 {
            let x = (i as f32 - 2.0) * 0.65;
            let length = 1.0 + i as f32 * 0.28;
            let rod = self.plain(v(0.07, 0.07, length), 4.0, v(x, 0.0, 3.5 - length * 0.5))?;
            let weight = self.plain(Vec3::splat(0.46), 3.0, v(x, 0.0, 3.5 - length - 0.23))?;
            self.ball_joint(None, rod, [v(x, 0.0, 3.5), v(0.0, 0.0, length * 0.5)])?;
            let anchors = [v(0.0, 0.0, -length * 0.5), v(0.0, 0.0, 0.23)];
            self.joint(Some(rod), weight, anchors, f32::INFINITY, f32::INFINITY)?;
            self.weights.push(weight);
            self.nudged = Some(weight);
        }
        Ok(())
    }

    fn spring_platform(&mut self) -> Result<(), Error> {
        // It starts at rest on its four springs.
        let size = v(2.8, 1.9, 0.22);
        let mass = size.x * size.y * size.z;
        let height = 0.2 + 0.11 + 1.25 - mass * 4.0 / (4.0 * 65.0);
        let platform = self.body(size, 1.0, v(0.0, 0.0, height), 0, 1)?;
        for x in [-1.2, 1.2] {
            for y in [-0.75, 0.75] {
                let foot = self.body(v(0.3, 0.3, 0.2), 0.0, v(x, y, 0.1), 0, 4)?;
                let anchors = [v(0.0, 0.0, 0.1), v(x, y, -0.11)];
                let mount = Some([25.0, 1.6]);
                self.spring(Some(foot), platform, anchors, 65.0, Some(1.25), mount)?;
            }
        }
        self.damping = 0.12;
        self.nudged = Some(platform);
        self.drop_ball_in(Rig::SpringPlatform, 2.0)
    }

    fn folding_shapes(&mut self) -> Result<(), Error> {
        let mut previous = self.body(v(0.16, 1.0, 1.65), 0.0, v(-1.4, 0.0, 0.825), 0, 4)?;
        let mut end = v(-1.4, 0.0, 1.7);
        for i in 0..6 {
            let rotation = pitch(if i % 2 == 1 { -1.05 } else { 1.05 });
            let half = rotate(rotation, v(0.4, 0.0, 0.0));
            let panel = self.turned(v(0.8, 0.85, 0.12), 1.0, end + half, rotation, 0, i)?;
            self.hinge(Some(previous), panel, end, Vec3::Y)?;
            end += half * 2.0;
            previous = panel;
            self.nudged = Some(panel);
        }
        self.damping = 0.6;
        Ok(())
    }

    fn bridge(&mut self) -> Result<(), Error> {
        let mut previous = None;
        for i in 0..11 {
            let x = -2.5 + i as f32 * 0.5;
            let end = i == 0 || i == 10;
            let density = if end { 0.0 } else { 1.0 };
            let plank = self.body(v(0.49, 1.25, 0.14), density, v(x, 0.0, 1.4), 0, i % 3)?;
            if previous.is_some() {
                self.hinge(previous, plank, v(x - 0.25, 0.0, 1.4), Vec3::Y)?;
            }
            if !end {
                for y in [-0.63, 0.63] {
                    let anchors = [v(x, y, 2.5), v(0.0, y, 0.0)];
                    self.spring(None, plank, anchors, 8.0, Some(1.0), None)?;
                }
            }
            previous = Some(plank);
            if i == 5 {
                self.nudged = Some(plank);
            }
        }
        for x in [-2.5, 2.5] {
            for y in [-0.75, 0.75] {
                self.body(v(0.15, 0.15, 2.5), 0.0, v(x, y, 1.25), 2, 4)?;
            }
        }
        for y in [-0.63, 0.63] {
            self.body(v(5.2, 0.065, 0.065), 0.0, v(0.0, y, 2.5), 0, 4)?;
        }
        self.damping = 0.25;
        Ok(())
    }

    fn bowl(&mut self) -> Result<(), Error> {
        let center = v(0.0, 0.0, 0.25);
        // The visible shell collides through a ring of boxes.
        let shell = self.body(Vec3::splat(0.01), 0.0, center, 4, 1)?;
        self.visuals[shell].iter_mut().for_each(|visual| visual.alpha = 0.32);
        self.bowl.push(BowlPart { body: shell, position: Vec3::ZERO, rotation: Quat::IDENTITY });
        let base = self.body(v(2.4, 2.4, 0.12), 0.0, center, 0, 0)?;
        self.bowl.push(BowlPart { body: base, position: Vec3::ZERO, rotation: Quat::IDENTITY });
        let tilt = Quat::from_xyzw(0.0, -0.5_f32.sin(), 0.0, 0.5_f32.cos());
        for i in 0..20 {
            let a = i as f32 * 6.283_185_3 / 20.0;
            let position = v(1.5 * a.cos(), 1.5 * a.sin(), 0.48);
            let spin = Quat::from_xyzw(0.0, 0.0, (a * 0.5).sin(), (a * 0.5).cos());
            let rotation = mul(spin, tilt);
            let wall = self.turned(v(1.3, 0.66, 0.14), 0.0, position + center, rotation, 0, 0)?;
            self.bowl.push(BowlPart { body: wall, position, rotation });
        }
        for part in &self.bowl[1..] {
            self.visuals[part.body].iter_mut().for_each(|visual| visual.hidden = true);
        }
        for i in 0..12 {
            let column = (i % 4) as f32 - 1.5;
            let row = (i / 4) as f32 - 1.0;
            self.body(Vec3::splat(0.36), 2.0, v(column * 0.42, row * 0.42, 1.5), 1, i % 6)?;
        }
        Ok(())
    }

    fn gear_board(&mut self) -> Result<(), Error> {
        self.body(v(4.6, 2.5, 0.18), 0.0, v(0.0, 0.0, 0.15), 0, 4)?;
        self.gears.clear();
        for i in 0..3 {
            let x = (i as f32 - 1.0) * 1.37;
            let (diameter, mesh) = if i == 1 { (1.92, 6) } else { (1.152, 5) };
            let gear = self.body(v(diameter, diameter, 0.3), 1.0, v(x, 0.0, 0.6), mesh, i * 2)?;
            self.hinge(None, gear, v(x, 0.0, 0.6), Vec3::Z)?;
            self.gears.push(gear);
            let axle = self.body(v(0.14, 0.14, 0.7), 0.0, v(x, 0.0, 0.45), 2, 4)?;
            self.ignore_collision(axle, gear)?;
        }
        self.ignore_collision(self.gears[0], self.gears[1])?;
        self.ignore_collision(self.gears[1], self.gears[2])?;
        self.connect_gears()?;
        self.damping = 0.12;
        Ok(())
    }

    fn connect_gears(&mut self) -> Result<(), Error> {
        for (pair, ratio) in [([0, 1], 20.0 / 12.0), ([1, 2], 12.0 / 20.0)] {
            let [a, b] = pair.map(|gear| self.gears[gear]);
            let id = self.world.create_gear(self.bodies[a], self.bodies[b], ratio)?;
            let record = SceneConstraint::Joint {
                a: Some(a as u32),
                b: b as u32,
                anchor_a: Vec3::ZERO,
                anchor_b: Vec3::ZERO,
                linear_stiffness: 0.0,
                angular_stiffness: 0.0,
                gear_ratio: ratio,
            };
            self.constraints.push((id, record));
            self.gear_links.push(id);
        }
        self.gears_connected = true;
        Ok(())
    }

    fn chain_reaction(&mut self) -> Result<(), Error> {
        let slope = Quat::from_xyzw(0.0, 0.16_f32.sin(), 0.0, 0.16_f32.cos());
        self.turned(v(2.2, 0.9, 0.12), 0.0, v(-1.85, 0.0, 1.65), slope, 0, 1)?;
        for y in [-0.47, 0.47] {
            self.turned(v(2.2, 0.09, 0.22), 0.0, v(-1.85, y, 1.76), slope, 0, 4)?;
        }
        let lever = self.body(v(1.8, 0.65, 0.15), 1.0, v(0.1, 0.0, 1.12), 0, 2)?;
        self.hinge(None, lever, v(0.1, 0.0, 1.12), Vec3::Y)?;
        self.body(v(0.18, 0.5, 1.05), 0.0, v(0.1, 0.0, 0.525), 0, 4)?;
        for i in 0..6 {
            self.body(v(0.13, 0.6, 1.6), 1.0, v(1.48 + i as f32 * 0.34, 0.0, 0.81), 0, i)?;
        }
        let bob = self.body(Vec3::splat(0.42), 3.0, v(1.1, 0.0, 1.48), 1, 3)?;
        let rod = self.body(v(0.06, 0.06, 1.2), 2.0, v(1.1, 0.0, 2.27), 2, 4)?;
        self.hinge(None, rod, v(1.1, 0.0, 2.87), Vec3::Y)?;
        let anchors = [v(0.0, 0.0, -0.6), v(0.0, 0.0, 0.19)];
        self.joint(Some(rod), bob, anchors, f32::INFINITY, f32::INFINITY)?;
        self.body(v(2.1, 0.12, 0.12), 0.0, v(1.1, 0.0, 2.96), 0, 4)?;
        let start = v(-2.7, 0.0, 2.35);
        let ball = self.body(Vec3::splat(0.38), 4.0, start, 1, 0)?;
        self.trigger = Some(self.ball_joint(None, ball, [start, Vec3::ZERO])?);
        self.nudged = Some(ball);
        Ok(())
    }

    fn shared_assemblies(&mut self) -> Result<(), Error> {
        for (x, count) in [(-1.5, 3), (1.5, 4)] {
            for i in 0..count {
                let at = v(x, 0.0, 0.3 + 0.6 * i as f32);
                let desc =
                    BodyDesc { size: v(0.85, 0.85, 0.6), position: at, ..BodyDesc::default() };
                self.create(desc, None)?;
            }
        }
        let desc = BodyDesc {
            shape: Shape::Sphere,
            size: Vec3::splat(0.46),
            density: 3.0,
            position: v(0.0, 0.0, 3.0 - 1.2),
            ..BodyDesc::default()
        };
        let bob = self.create(desc, None)?;
        self.ball_joint(None, bob, [v(0.0, 0.0, 3.0), v(0.0, 0.0, 1.2)])?;
        self.nudged = Some(bob);
        self.body(v(0.12, 0.3, 3.0), 0.0, v(0.0, 0.65, 1.5), 0, 4)?;
        self.body(v(0.15, 0.9, 0.15), 0.0, v(0.0, 0.3, 3.0), 0, 4)?;
        Ok(())
    }

    fn elastic_platform(&mut self) -> Result<(), Error> {
        let desc = |size, position, motion| BodyDesc {
            motion,
            size,
            position,
            density: 2.0,
            ..BodyDesc::default()
        };
        let plate =
            self.create(desc(v(2.0, 1.4, 0.18), v(0.0, 0.0, 1.8), Motion::Dynamic), None)?;
        for x in [-0.85, 0.85] {
            for y in [-0.55, 0.55] {
                let node = |i: usize| {
                    let height = 3.2 + (1.89 - 3.2) * i as f32 / 4.0;
                    SoftNodeDesc::new(v(x, y, height), if i == 0 { 0.0 } else { 0.03 })
                };
                let strand = SoftBodyDesc {
                    nodes: (0..5).map(node).collect(),
                    edges: (1..5).map(|i| [i - 1, i]).collect(),
                    edge_compliance: 0.02,
                    ..SoftBodyDesc::default()
                };
                let mesh = self.world.create_mesh(strand)?;
                self.world.attach(mesh, 4, self.bodies[plate], v(x, y, 0.09))?;
            }
        }
        for y in [-0.55, 0.55] {
            self.create(desc(v(2.4, 0.1, 0.1), v(0.0, y, 3.2), Motion::Fixed), None)?;
            for x in [-1.15, 1.15] {
                self.create(desc(v(0.12, 0.12, 3.2), v(x, y, 1.6), Motion::Fixed), None)?;
            }
        }
        self.nudged = Some(plate);
        self.world.set_coupling_iterations(64, 1.0e-6)?;
        self.damping = 0.8;
        Ok(())
    }

    fn elastic_sling(&mut self) -> Result<(), Error> {
        const SIDE: u32 = 5;
        let mut sheet = SoftBodyDesc {
            collision: SoftCollision::FrictionalShapes,
            // Its edges lie inside the rails that hold them.
            filter: CollisionFilter { category: 2, mask: !4, group: 0 },
            edge_compliance: 0.002,
            ..SoftBodyDesc::default()
        };
        for y in 0..SIDE {
            for x in 0..SIDE {
                let (px, py) = ((x as f32 - 2.0) * 0.55, (y as f32 - 2.0) * 0.55);
                let height = 2.0 + 0.15 * (px * px + py * py) / 1.21;
                sheet.nodes.push(SoftNodeDesc::new(v(px, py, height), 0.025));
                let i = y * SIDE + x;
                if x > 0 {
                    sheet.edges.push([i - 1, i]);
                }
                if y > 0 {
                    sheet.edges.push([i - SIDE, i]);
                }
                if x > 0 && y > 0 {
                    sheet.edges.push([i - SIDE - 1, i]);
                    sheet.edges.push([i - SIDE, i - 1]);
                    sheet.surface.push([i - SIDE - 1, i - SIDE, i]);
                    sheet.surface.push([i - SIDE - 1, i, i - 1]);
                }
            }
        }
        let mesh = self.world.create_mesh(sheet)?;
        for (x, column) in [(-1.1, 0), (1.1, SIDE - 1)] {
            let filter = CollisionFilter { category: 4, ..CollisionFilter::default() };
            let rail = self.create(
                BodyDesc {
                    size: v(0.12, 2.6, 0.12),
                    position: v(x, 0.0, 2.3),
                    density: 30.0,
                    filter,
                    ..BodyDesc::default()
                },
                None,
            )?;
            for y in [-1.1, 1.1] {
                self.ball_joint(None, rail, [v(x, y, 3.6), v(0.0, y, 1.3)])?;
            }
            let id = self.bodies[rail];
            self.world.attach(mesh, column, id, v(0.0, -1.1, 0.0))?;
            self.world.attach(mesh, (SIDE - 1) * SIDE + column, id, v(0.0, 1.1, 0.0))?;
            self.nudged.get_or_insert(rail);
        }
        self.create(
            BodyDesc {
                shape: Shape::Sphere,
                size: Vec3::splat(0.48),
                density: 6.0,
                position: v(0.0, 0.0, 3.2),
                ..BodyDesc::default()
            },
            None,
        )?;
        self.sling_frame()?;
        self.world.set_coupling_iterations(96, 1.0e-6)?;
        self.damping = 0.8;
        Ok(())
    }

    fn sling_frame(&mut self) -> Result<(), Error> {
        for y in [-1.1, 1.1] {
            let bar = |size, position| BodyDesc {
                motion: Motion::Fixed,
                size,
                position,
                ..BodyDesc::default()
            };
            self.create(bar(v(3.2, 0.1, 0.1), v(0.0, y, 3.6)), None)?;
            for x in [-1.55, 1.55] {
                self.create(bar(v(0.1, 0.1, 3.6), v(x, y, 1.8)), None)?;
            }
        }
        Ok(())
    }

    fn playground(&mut self) -> Result<(), Error> {
        self.body(v(36.0, 24.0, 0.4), 0.0, v(0.0, 0.0, -0.2), 0, 4)?;
        let stations = [
            Rig::ElasticLattice,
            Rig::ChainCurtain,
            Rig::SpringPlatform,
            Rig::CollapsingTower,
            Rig::FoldingShapes,
            Rig::SuspensionBridge,
            Rig::BallBowlTray,
            Rig::PendulumSculpture,
            Rig::ElasticLattice,
            Rig::ChainReactionTable,
            Rig::GearBoard,
        ];
        for (i, station) in stations.into_iter().enumerate() {
            let offset = v(((i % 4) as f32 - 1.5) * 8.5, ((i / 4) as f32 - 1.0) * 6.5, 0.0);
            self.offset = offset;
            self.dropped = 0;
            self.mechanism(station)?;
            if i == 8 {
                // A platen that weighs on the springs.
                self.nudged = Some(self.body(v(2.0, 2.0, 0.18), 1.0, v(0.0, 0.0, 3.0), 0, 3)?);
            }
            self.offset = Vec3::ZERO;
            let tile = offset + v(0.0, 0.0, -0.025);
            self.body(v(7.6, 5.8, 0.06), 0.0, tile, 0, i % 6)?;
        }
        for i in 0..24 {
            let column = (i % 6) as f32 - 2.5;
            let row = (i / 6) as f32 - 1.5;
            self.world.create_grain(&GrainDesc {
                radius: 0.08,
                density: 100.0,
                position: v(12.75 + column * 0.18, 6.5 + row * 0.18, 0.3),
                material: GrainMaterial {
                    normal_stiffness: 2000.0,
                    tangent_stiffness: 800.0,
                    normal_damping: 5.0,
                    tangent_damping: 1.0,
                    ..GrainMaterial::default()
                },
                ..GrainDesc::default()
            })?;
        }
        let dish = v(0.0, 10.0, 0.0);
        self.body(v(1.2, 1.2, 0.12), 0.0, dish + v(0.0, 0.0, 0.06), 0, 1)?;
        for sign in [-1.0, 1.0] {
            self.body(v(0.08, 1.2, 0.6), 0.0, dish + v(sign * 0.56, 0.0, 0.3), 0, 1)?;
            self.body(v(1.2, 0.08, 0.6), 0.0, dish + v(0.0, sign * 0.56, 0.3), 0, 1)?;
        }
        let grid = MpmGrid { origin: dish + v(-0.48, -0.48, 0.04), size: [25; 3], spacing: 0.04 };
        let mut points = Vec::new();
        let rest_volume = 0.04 * 0.04 * 0.04;
        for z in 0..3 {
            for y in 0..3 {
                for x in 0..3 {
                    let at =
                        v((x as f32 - 1.0) * 0.04, (y as f32 - 1.0) * 0.04, 0.22 + z as f32 * 0.04);
                    points.push(MpmPoint {
                        position: dish + at,
                        rest_volume,
                        mass: 100.0 * rest_volume,
                        material: MpmMaterial {
                            shear_modulus: 8.0,
                            lame_lambda: 45.0,
                            relaxation_rate: 0.65,
                        },
                        ..MpmPoint::default()
                    });
                }
            }
        }
        self.world.create_mpm(grid, points)?;
        self.damping = 0.4;
        Ok(())
    }

    /// The scene that would build this toy, before its first step. Soft bodies
    /// are left out.
    pub fn scene(&self) -> Result<Scene, Error> {
        if self.world.step_count() > 0 {
            return Err(Error::InvalidInput("the toy has already moved"));
        }
        let mut scene = Scene {
            world: WorldConfig { damping: self.damping, ..*self.world.config() },
            coupling_tolerance: Scene::default().coupling_tolerance,
            ..Scene::default()
        };
        for id in &self.bodies {
            let missing = Error::InvalidInput("a body is missing");
            let mut desc = self.world.body_description(*id).ok_or(missing)?;
            if desc.motion == Motion::Fixed {
                desc.density = 1.0;
            }
            scene.bodies.push(("playground body".into(), desc));
        }
        // The solver takes the newest first.
        scene.constraints.extend(self.constraints.iter().rev().map(|(_, record)| *record));
        for id in self.world.grains() {
            if let (Some(grain), Some(material), Some(filter)) =
                (self.world.grain(id), self.world.grain_material(id), self.world.grain_filter(id))
            {
                let volume = 4.0 / 3.0 * std::f32::consts::PI * grain.radius.powi(3);
                let desc = GrainDesc {
                    radius: grain.radius,
                    density: grain.mass / volume,
                    position: grain.position,
                    velocity: grain.velocity,
                    angular_velocity: grain.angular_velocity,
                    rotation: grain.rotation,
                    material,
                    filter,
                };
                scene.grains.push(("playground grain".into(), desc));
            }
        }
        for body in self.world.mpm_bodies().iter().filter_map(|id| self.world.mpm(*id)) {
            scene.materials.push(SceneMaterial {
                name: "playground material".into(),
                grid: *body.grid(),
                points: body.points().to_vec(),
            });
        }
        Ok(scene)
    }

    // Playing.

    /// Whether an engine moves the bodies.
    fn ready(&self) -> bool {
        #[cfg(feature = "box3d")]
        if self.use_box3d {
            return self.box3d.is_some();
        }
        true
    }

    pub fn advance(&mut self, elapsed: f64, paused: bool) {
        if paused
            || self.fault.is_some()
            || !(elapsed > 0.0 && elapsed.is_finite())
            || !self.ready()
        {
            return;
        }
        #[cfg(feature = "box3d")]
        if let Some(world) = &mut self.box3d {
            world.set_friction(self.friction.clamp(0.0, 2.0));
            self.pending += elapsed;
            let start = Instant::now();
            let mut steps = 0;
            while steps < self.world.config().max_substeps && self.pending + 1e-12 >= TIMESTEP {
                world.step();
                self.pending -= TIMESTEP;
                steps += 1;
            }
            if steps > 0 {
                self.step_ms = start.elapsed().as_secs_f64() * 1000.0 / f64::from(steps);
            }
            return;
        }
        if let Err(error) = self.step_avbd(elapsed) {
            self.fault = Some(error.to_string());
        }
    }

    fn step_avbd(&mut self, elapsed: f64) -> Result<(), Error> {
        self.world.set_iterations(self.iterations.clamp(1, 40))?;
        let friction = self.friction.clamp(0.0, 2.0);
        for id in self.world.bodies() {
            self.world.set_body_friction(id, friction)?;
        }
        self.world.set_damping(self.damping)?;
        if self.rig != Rig::Playground {
            return self.world.advance(elapsed, false).map(|_| ());
        }
        // Keep the picture moving even when real time is out of reach.
        let start = Instant::now();
        self.pending += elapsed;
        let mut steps = 0;
        while steps < 34 && self.pending + 1e-13 >= PLAYGROUND_STEP {
            self.pointer.advance(&mut self.world, PLAYGROUND_STEP as f32)?;
            self.world.step()?;
            self.pending = (self.pending - PLAYGROUND_STEP).max(0.0);
            steps += 1;
            if start.elapsed().as_secs_f64() >= 0.013 {
                break;
            }
        }
        let smoothing = 1.0 - (-elapsed * 3.0).exp();
        self.rate += (f64::from(steps) * PLAYGROUND_STEP / elapsed - self.rate) * smoothing;
        Ok(())
    }

    /// Simulated over real time in the playground.
    pub fn simulation_rate(&self) -> f64 {
        self.rate
    }

    /// Simulated time.
    pub fn time(&self) -> f64 {
        self.world.step_count() as f64 * self.world.config().timestep
    }

    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    pub fn pose(&self, body: usize) -> Pose {
        #[cfg(feature = "box3d")]
        if let Some(world) = &self.box3d {
            return world.pose(body);
        }
        let state = self.world.body(self.bodies[body]);
        state.map_or(Pose::default(), |state| Pose {
            position: state.position,
            rotation: state.rotation,
        })
    }

    /// Shape and size of a body, and whether it is fixed.
    pub fn solid(&self, body: usize) -> (Shape, Vec3, bool) {
        let desc = &self.local[body];
        (desc.shape, desc.size, desc.motion == Motion::Fixed)
    }

    pub fn visual(&self, body: usize) -> Option<Visual> {
        self.visuals[body]
    }

    /// Constraints that still exist.
    pub fn constraints(&self) -> impl Iterator<Item = &SceneConstraint> {
        self.constraints.iter().map(|(_, record)| record)
    }

    /// Place of the trigger in the constraints of [`scene`](Self::scene).
    pub fn trigger_constraint(&self) -> Option<usize> {
        let trigger = self.trigger?;
        self.constraints.iter().rev().position(|(id, _)| *id == trigger)
    }

    /// Bodies that a nudge of the playground hits, with their velocity change
    /// and the change of their turning rate.
    pub fn nudges(&self) -> Vec<(usize, Vec3, Vec3)> {
        let gear = self.gears.first().map(|gear| (*gear, Vec3::ZERO, Vec3::Z));
        let weights = self.weights.iter().map(|weight| (*weight, Vec3::Y * 0.5, Vec3::ZERO));
        gear.into_iter().chain(weights).collect()
    }

    fn remove(&mut self, id: ConstraintId) {
        #[cfg(feature = "box3d")]
        if let Some(world) = &mut self.box3d {
            if let Some(index) = self.constraints.iter().rev().position(|(other, _)| *other == id) {
                world.remove_constraint(index);
            }
        }
        self.world.remove_constraint(id);
        self.constraints.retain(|(other, _)| *other != id);
    }

    fn kick(&mut self, body: usize, linear: Vec3, angular: Vec3) {
        #[cfg(feature = "box3d")]
        if let Some(world) = &mut self.box3d {
            world.kick(body, linear, angular);
            return;
        }
        let id = self.bodies[body];
        if let Some(state) = self.world.body(id) {
            let moved = [state.position, state.velocity + linear, state.angular_velocity + angular];
            if let Err(error) = self.world.set_body_state(id, moved, state.rotation) {
                self.fault = Some(error.to_string());
            }
        }
    }

    pub fn nudge(&mut self) {
        if let Some(trigger) = self.trigger.take() {
            self.remove(trigger);
            if self.rig == Rig::ChainReactionTable {
                return;
            }
        }
        match self.rig {
            Rig::Playground => {
                for (body, linear, angular) in self.nudges() {
                    self.kick(body, linear, angular);
                }
            }
            Rig::GearBoard => self.kick(self.gears[0], Vec3::ZERO, Vec3::Z * 3.0),
            Rig::PendulumSculpture => {
                for (i, weight) in self.weights.clone().into_iter().enumerate() {
                    self.kick(weight, v(0.0, 1.4 + i as f32 * 0.15, 0.0), Vec3::ZERO);
                }
            }
            rig => {
                if let Some(body) = self.nudged {
                    let curtain = rig == Rig::ChainCurtain;
                    let push = if curtain { v(3.5, 0.5, 0.0) } else { v(2.0, 0.5, 1.0) };
                    self.kick(body, push, Vec3::ZERO);
                }
            }
        }
    }

    /// Drop a ball of this density, 18 at most.
    pub fn drop_ball(&mut self, density: f32) {
        if let Err(error) = self.drop_ball_in(self.rig, density) {
            self.fault = Some(error.to_string());
        }
    }

    fn drop_ball_in(&mut self, rig: Rig, density: f32) -> Result<(), Error> {
        if self.dropped >= DROPS {
            return Ok(());
        }
        let (position, velocity) = if rig == Rig::SuspensionBridge {
            (v(-2.1, 0.0, 2.1), v(1.8, 0.0, 0.0))
        } else {
            (v(((self.dropped % 3) as f32 - 1.0) * 0.65, 0.0, 3.6), Vec3::ZERO)
        };
        let desc = BodyDesc {
            shape: Shape::Sphere,
            velocity,
            ..self.desc(Vec3::splat(0.44), density, position)
        };
        self.drop_body(desc, 1)
    }

    /// Drop a heavy block into the sling.
    pub fn drop_block(&mut self) {
        if self.rig != Rig::ElasticSling || self.dropped >= DROPS {
            return;
        }
        let position = v(((self.dropped % 3) as f32 - 1.0) * 0.4, 0.0, 3.3);
        let desc = BodyDesc {
            rotation: Quat::from_xyzw(0.08, 0.12, 0.05, 1.0),
            ..self.desc(v(0.55, 0.32, 0.25), 5.0, position)
        };
        if let Err(error) = self.drop_body(desc, 0) {
            self.fault = Some(error.to_string());
        }
    }

    fn drop_body(&mut self, desc: BodyDesc, mesh: usize) -> Result<(), Error> {
        let visual = Visual { mesh, color: self.dropped % 6, alpha: 1.0, hidden: false };
        self.nudged = Some(self.create(desc, Some(visual))?);
        self.dropped += 1;
        #[cfg(feature = "box3d")]
        if let Some(world) = &mut self.box3d {
            world.add_body(&desc).map_err(Error::InvalidInput)?;
        }
        Ok(())
    }

    /// Tilt the bowl about X, then Y.
    pub fn set_tilt(&mut self, x: f32, y: f32) {
        let tilt = mul(Quat::from_xyzw((x * 0.5).sin(), 0.0, 0.0, (x * 0.5).cos()), pitch(y));
        for part in &self.bowl {
            let position = rotate(tilt, part.position) + v(0.0, 0.0, 0.25);
            let rotation = mul(tilt, part.rotation);
            let state = [position, Vec3::ZERO, Vec3::ZERO];
            if let Err(error) = self.world.set_body_state(self.bodies[part.body], state, rotation) {
                self.fault = Some(error.to_string());
            }
            #[cfg(feature = "box3d")]
            if let Some(world) = &mut self.box3d {
                world.set_pose(part.body, Pose { position, rotation });
            }
        }
    }

    pub fn gears_connected(&self) -> bool {
        self.gears_connected
    }

    pub fn toggle_gears(&mut self) {
        if self.gears_connected {
            for id in std::mem::take(&mut self.gear_links) {
                self.remove(id);
            }
            self.gears_connected = false;
        } else if let Err(error) = self.connect_gears() {
            self.fault = Some(error.to_string());
        }
    }

    pub fn gear_angle(&self) -> f32 {
        self.gears.first().map_or(0.0, |gear| {
            let rotation = self.pose(*gear).rotation;
            2.0 * rotation.z.atan2(rotation.w)
        })
    }

    // Grabbing.

    /// Grab what a ray hits. Fixed bodies don't stop the ray, except in the
    /// playground.
    pub fn grab(&mut self, ray: PointerRay) -> bool {
        self.release();
        if self.rig == Rig::Playground {
            let settings =
                PointerSettings { stiffness: 350.0, node_radius: 0.08, max_target_speed: 2.0 };
            let begun = self.pointer.begin(&mut self.world, ray, settings);
            return begun.is_ok()
                && self.pointer.selection().is_some_and(|hit| {
                    let target = hit.target;
                    matches!(
                        target,
                        PointerTarget::Body(_)
                            | PointerTarget::Grain(_)
                            | PointerTarget::Material(..)
                    )
                });
        }
        if !self.ready() {
            return false;
        }
        let candidates = (0..self.body_count()).rev().filter_map(|body| {
            let (shape, size, fixed) = self.solid(body);
            (!fixed).then(|| (body, shape, size, self.pose(body)))
        });
        let Some((body, local)) = pick_body(ray, candidates) else { return false };
        let pose = self.pose(body);
        let point = rotate(pose.rotation, local) + pose.position;
        self.grab_plane = [point, ray.direction / ray.direction.length()];
        #[cfg(feature = "box3d")]
        if let Some(world) = &mut self.box3d {
            let held = world.begin_grab(body, local, point);
            self.grab = held.then_some(Grab::Box3d);
            return held;
        }
        let joint = JointDesc {
            a: None,
            b: self.bodies[body],
            anchor_a: point,
            anchor_b: local,
            linear_stiffness: 2000.0,
            angular_stiffness: 0.0,
        };
        self.grab = self.world.create_joint(&joint).ok().map(|id| Grab::Joint { id });
        self.grab.is_some()
    }

    pub fn move_grab(&mut self, ray: PointerRay) {
        if self.rig == Rig::Playground {
            // An invalid ray keeps the last target.
            let _ = self.pointer.move_to(ray);
            return;
        }
        let Some(grab) = self.grab else { return };
        let [point, normal] = self.grab_plane;
        let slope = ray.direction.dot(normal);
        let t = (point - ray.origin).dot(normal) / slope;
        let target = ray.origin + ray.direction * t;
        if slope.abs() < 1e-6 || t < 0.0 || !target.is_finite() {
            return;
        }
        let target = target.clamp(REACH[0], REACH[1]);
        match grab {
            Grab::Joint { id } => {
                let _ = self.world.set_joint_world_anchor(id, target);
            }
            #[cfg(feature = "box3d")]
            Grab::Box3d => {
                if let Some(world) = &mut self.box3d {
                    world.move_grab(target);
                }
            }
        }
    }

    pub fn release(&mut self) {
        self.pointer.release(&mut self.world);
        match self.grab.take() {
            Some(Grab::Joint { id }) => {
                self.world.remove_constraint(id);
            }
            #[cfg(feature = "box3d")]
            Some(Grab::Box3d) => {
                if let Some(world) = &mut self.box3d {
                    world.release_grab();
                }
            }
            None => {}
        }
    }

    pub fn is_grabbing(&self) -> bool {
        self.grab.is_some() || (self.rig == Rig::Playground && self.pointer.is_holding())
    }
}
