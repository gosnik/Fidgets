//! The `.fscene` text format, ported from `scene.cpp`.
//!
//! A scene holds initial conditions and timed commands. It is no checkpoint:
//! contact forces and elapsed time are not part of it.

use std::fmt::Write;

use crate::{
    cpu::{
        BodyDesc, BodyId, CollisionFilter, ConstraintId, GrainDesc, GrainId, GrainLimits,
        ImpulseCommand, JointDesc, KinematicCommand, MeshId, Motion, MpmGrid, MpmId, MpmPoint,
        PhysicsWorld, PointSpace, Quat, Shape, SoftBodyDesc, SoftCollision, SoftNodeDesc,
        SpringDesc, Vec3, WorldConfig,
    },
    Error,
};

const MAX_BODIES: usize = 4096;
const MAX_CONSTRAINTS: usize = 65_536;
const MAX_COMMANDS: usize = 65_536;
const MAX_MESHES: usize = 4096;
const MAX_MESH_NODES: usize = 131_072;
const MAX_TOPOLOGY: usize = 262_144;
const MAX_GRAINS: usize = 131_072;
const MAX_MATERIALS: usize = 4096;
const MAX_GRID_NODES: usize = 262_144;
const MAX_POINTS: usize = 65_536;
const MAX_NAME: usize = 256;
/// Largest scene in bytes of text.
pub const MAX_TEXT: usize = 16 << 20;

/// Bodies are indices into [`Scene::bodies`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SceneConstraint {
    Joint {
        /// `None` anchors to the world.
        a: Option<u32>,
        b: u32,
        anchor_a: Vec3,
        anchor_b: Vec3,
        /// Infinite stiffness makes a hard constraint.
        linear_stiffness: f32,
        angular_stiffness: f32,
        /// Any other value than zero couples the turns about Z instead, and the
        /// rest of the joint does nothing.
        gear_ratio: f32,
    },
    Spring {
        a: Option<u32>,
        b: u32,
        anchor_a: Vec3,
        anchor_b: Vec3,
        stiffness: f32,
        /// `None` measures the length at the start.
        rest_length: Option<f32>,
        /// Any shear stiffness or damping mounts the spring on a fixed base.
        shear_stiffness: f32,
        damping: f32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneImpulse {
    pub body: u32,
    pub step: u64,
    pub impulse: Vec3,
    pub point: Vec3,
    pub space: PointSpace,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneVelocity {
    pub body: u32,
    pub step: u64,
    pub velocity: Vec3,
    pub angular_velocity: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneAttachment {
    /// Index into [`Scene::meshes`].
    pub mesh: u32,
    pub node: u32,
    pub body: u32,
    pub local_anchor: Vec3,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SceneMaterial {
    pub name: String,
    pub grid: MpmGrid,
    pub points: Vec<MpmPoint>,
}

/// Everything that a [`PhysicsWorld`] starts with. Bodies, meshes and grains
/// come with a name.
#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
    pub world: WorldConfig,
    pub bodies: Vec<(String, BodyDesc)>,
    pub constraints: Vec<SceneConstraint>,
    pub impulses: Vec<SceneImpulse>,
    pub velocities: Vec<SceneVelocity>,
    pub meshes: Vec<(String, SoftBodyDesc)>,
    pub attachments: Vec<SceneAttachment>,
    pub grains: Vec<(String, GrainDesc)>,
    pub materials: Vec<SceneMaterial>,
    pub coupling_iterations: u32,
    /// Coupling stops early below this error. Zero runs every iteration.
    pub coupling_tolerance: f32,
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            world: WorldConfig::default(),
            bodies: Vec::new(),
            constraints: Vec::new(),
            impulses: Vec::new(),
            velocities: Vec::new(),
            meshes: Vec::new(),
            attachments: Vec::new(),
            grains: Vec::new(),
            materials: Vec::new(),
            coupling_iterations: 32,
            coupling_tolerance: 0.0,
        }
    }
}

/// A new world with the handles of everything in it, in scene order.
pub struct SceneInstance {
    pub world: PhysicsWorld,
    pub bodies: Vec<BodyId>,
    pub constraints: Vec<ConstraintId>,
    pub meshes: Vec<MeshId>,
    pub attachments: Vec<ConstraintId>,
    pub grains: Vec<GrainId>,
    pub materials: Vec<MpmId>,
}

fn invalid<T>(message: &'static str) -> Result<T, Error> {
    Err(Error::InvalidInput(message))
}

impl Scene {
    /// Version that [`write`](Self::write) emits. [`read`](Self::read) accepts
    /// it and all before.
    pub const VERSION: u32 = 9;

    fn check_sizes(&self) -> Result<(), Error> {
        let sum = |sizes: &mut dyn Iterator<Item = usize>| sizes.sum::<usize>();
        let descriptions = || self.meshes.iter().map(|(_, mesh)| mesh);
        let sizes = [
            (self.bodies.len(), MAX_BODIES),
            (self.constraints.len(), MAX_CONSTRAINTS),
            (self.impulses.len() + self.velocities.len(), MAX_COMMANDS),
            (self.meshes.len(), MAX_MESHES),
            (self.attachments.len(), MAX_CONSTRAINTS),
            (self.grains.len(), MAX_GRAINS),
            (self.materials.len(), MAX_MATERIALS),
            (sum(&mut descriptions().map(|mesh| mesh.nodes.len())), MAX_MESH_NODES),
            (
                sum(&mut descriptions().map(|mesh| mesh.edges.len() + mesh.tetrahedra.len())),
                MAX_TOPOLOGY,
            ),
            (sum(&mut descriptions().map(|mesh| mesh.surface.len())), MAX_TOPOLOGY),
            (sum(&mut self.materials.iter().map(|material| material.points.len())), MAX_POINTS),
        ];
        if sizes.iter().any(|(size, limit)| size > limit) {
            return invalid("the scene exceeds a limit of the format");
        }
        let mut grid_nodes = 0;
        for material in &self.materials {
            if !material.grid.size.iter().all(|axis| (3..=128).contains(axis)) {
                return invalid("invalid material grid");
            }
            grid_nodes += material.grid.size.iter().map(|&axis| axis as usize).product::<usize>();
        }
        if grid_nodes > MAX_GRID_NODES {
            return invalid("the scene has too many grid nodes");
        }
        let bodies = self.bodies.iter().map(|(name, _)| name);
        let mut names = bodies
            .chain(self.meshes.iter().map(|(name, _)| name))
            .chain(self.grains.iter().map(|(name, _)| name))
            .chain(self.materials.iter().map(|material| &material.name));
        if names.any(|name| name.len() > MAX_NAME) {
            return invalid("a name in the scene exceeds 256 bytes");
        }
        Ok(())
    }

    /// Build a world. This checks every value and reference.
    pub fn instantiate(&self) -> Result<SceneInstance, Error> {
        self.check_sizes()?;
        let mut world = PhysicsWorld::new(self.world)?;
        world.set_coupling_iterations(self.coupling_iterations, self.coupling_tolerance)?;
        let bodies = self
            .bodies
            .iter()
            .map(|(_, body)| world.create_body(body))
            .collect::<Result<Vec<_>, _>>()?;
        let grains = self
            .grains
            .iter()
            .map(|(_, grain)| world.create_grain(grain))
            .collect::<Result<Vec<_>, _>>()?;
        let materials = self
            .materials
            .iter()
            .map(|material| world.create_mpm(material.grid, material.points.clone()))
            .collect::<Result<Vec<_>, _>>()?;
        let body = |index: u32| {
            let missing = Error::InvalidInput("the scene refers to a missing body");
            bodies.get(index as usize).copied().ok_or(missing)
        };
        let mut constraints = Vec::with_capacity(self.constraints.len());
        for constraint in &self.constraints {
            constraints.push(match *constraint {
                SceneConstraint::Joint {
                    a,
                    b,
                    anchor_a,
                    anchor_b,
                    linear_stiffness,
                    angular_stiffness,
                    gear_ratio,
                } => {
                    let (a, b) = (a.map(body).transpose()?, body(b)?);
                    if gear_ratio == 0.0 {
                        world.create_joint(&JointDesc {
                            a,
                            b,
                            anchor_a,
                            anchor_b,
                            linear_stiffness,
                            angular_stiffness,
                        })?
                    } else {
                        let a = a.ok_or(Error::InvalidInput("a gear needs two bodies"))?;
                        world.create_gear(a, b, gear_ratio)?
                    }
                }
                SceneConstraint::Spring {
                    a,
                    b,
                    anchor_a,
                    anchor_b,
                    stiffness,
                    rest_length,
                    shear_stiffness,
                    damping,
                } => {
                    let (a, b) = (a.map(body).transpose()?, body(b)?);
                    let spring = SpringDesc { a, b, anchor_a, anchor_b, stiffness, rest_length };
                    if shear_stiffness == 0.0 && damping == 0.0 {
                        world.create_spring(&spring)?
                    } else {
                        world.create_mounted_spring(&spring, shear_stiffness, damping)?
                    }
                }
            });
        }
        let meshes = self
            .meshes
            .iter()
            .map(|(_, mesh)| world.create_mesh(mesh.clone()))
            .collect::<Result<Vec<_>, _>>()?;
        let mut attachments = Vec::with_capacity(self.attachments.len());
        for attachment in &self.attachments {
            let missing = Error::InvalidInput("the scene refers to a missing mesh");
            let mesh = *meshes.get(attachment.mesh as usize).ok_or(missing)?;
            let body = body(attachment.body)?;
            let anchor = attachment.local_anchor;
            attachments.push(world.attach(mesh, attachment.node, body, anchor)?);
        }
        for command in &self.impulses {
            let SceneImpulse { step, impulse, point, space, .. } = *command;
            let body = body(command.body)?;
            world.enqueue_impulse(ImpulseCommand { body, impulse, point, step, space })?;
        }
        for command in &self.velocities {
            let SceneVelocity { step, velocity, angular_velocity, .. } = *command;
            let body = body(command.body)?;
            world.enqueue_velocity(KinematicCommand { body, velocity, angular_velocity, step })?;
        }
        Ok(SceneInstance { world, bodies, constraints, meshes, attachments, grains, materials })
    }

    /// The scene as text, with enough digits to restore every number.
    pub fn write(&self) -> Result<String, Error> {
        self.instantiate()?;
        let mut out = Writer(String::new());
        let WorldConfig {
            timestep,
            max_substeps,
            gravity,
            iterations,
            damping,
            max_step_halvings,
            max_interface_residual,
            grains: limits,
        } = self.world;
        out.word("FIDGETS_SCENE").int(Self::VERSION).line();
        out.word("world").double(timestep).int(max_substeps).float(gravity).int(iterations);
        out.float(damping).int(max_step_halvings).float(max_interface_residual).line();
        out.section("bodies", self.bodies.len());
        for (name, body) in &self.bodies {
            out.word("body").quoted(name).int(body.motion as u32).int(body.shape as u32);
            out.vector(body.size).float(body.density).float(body.friction);
            out.vector(body.position).vector(body.velocity).vector(body.angular_velocity);
            out.quaternion(body.rotation).filter(body.filter).line();
        }
        out.section("constraints", self.constraints.len());
        for constraint in &self.constraints {
            let end = |a: Option<u32>| a.map_or(-1, i64::from);
            match *constraint {
                SceneConstraint::Joint {
                    a,
                    b,
                    anchor_a,
                    anchor_b,
                    linear_stiffness,
                    angular_stiffness,
                    gear_ratio,
                } => {
                    out.word("joint").int(end(a)).int(b).vector(anchor_a).vector(anchor_b);
                    out.stiffness(linear_stiffness).stiffness(angular_stiffness);
                    out.float(gear_ratio).line();
                }
                SceneConstraint::Spring {
                    a,
                    b,
                    anchor_a,
                    anchor_b,
                    stiffness,
                    rest_length,
                    shear_stiffness,
                    damping,
                } => {
                    out.word("spring").int(end(a)).int(b).vector(anchor_a).vector(anchor_b);
                    out.float(stiffness).float(rest_length.unwrap_or(-1.0));
                    out.float(shear_stiffness).float(damping).line();
                }
            }
        }
        out.section("impulses", self.impulses.len());
        for command in &self.impulses {
            out.word("impulse").int(command.body).int(command.step);
            out.vector(command.impulse).vector(command.point);
            out.word(if command.space == PointSpace::Local { "local" } else { "world" }).line();
        }
        out.word("coupling").int(self.coupling_iterations).float(self.coupling_tolerance).line();
        out.section("deformables", self.meshes.len());
        for (name, mesh) in &self.meshes {
            out.word("deformable").quoted(name).int(match mesh.collision {
                SoftCollision::Disabled => 0,
                SoftCollision::FrictionlessSpheres => 1,
                SoftCollision::FrictionalSpheres => 2,
                SoftCollision::FrictionalShapes => 4,
            });
            out.float(mesh.edge_compliance).float(mesh.volume_compliance).float(mesh.friction);
            out.filter(mesh.filter).line();
            out.section("nodes", mesh.nodes.len());
            for node in &mesh.nodes {
                out.word("node").vector(node.position).vector(node.velocity).float(node.mass);
                out.line();
            }
            out.indices("edges", &mesh.edges);
            out.indices("tetrahedra", &mesh.tetrahedra);
            out.indices("surface", &mesh.surface);
            out.values("edge_materials", &mesh.edge_compliances);
            out.values("volume_materials", &mesh.volume_compliances);
        }
        out.section("attachments", self.attachments.len());
        for attachment in &self.attachments {
            out.word("attachment").int(attachment.mesh).int(attachment.node).int(attachment.body);
            out.vector(attachment.local_anchor).line();
        }
        out.word("granular").int(limits.grains).int(limits.neighbors).int(limits.contacts);
        out.int(limits.boundary_visits).float(limits.stability).float(limits.overlap);
        out.float(limits.travel).line();
        out.section("grains", self.grains.len());
        for (name, grain) in &self.grains {
            out.word("grain").quoted(name).vector(grain.position).vector(grain.velocity);
            out.vector(grain.angular_velocity).quaternion(grain.rotation);
            let material = &grain.material;
            for value in [
                grain.radius,
                grain.density,
                material.normal_stiffness,
                material.tangent_stiffness,
                material.normal_damping,
                material.tangent_damping,
                material.friction,
            ] {
                out.float(value);
            }
            out.filter(grain.filter).line();
        }
        out.section("mpm_domains", self.materials.len());
        for SceneMaterial { name, grid, points } in &self.materials {
            out.word("mpm").quoted(name).vector(grid.origin).float(grid.spacing);
            for axis in grid.size {
                out.int(axis);
            }
            out.line();
            out.section("points", points.len());
            for point in points {
                out.word("point").vector(point.position).vector(point.velocity);
                for row in point.affine.0.iter().chain(&point.strain.0) {
                    out.vector(*row);
                }
                out.float(point.mass).float(point.rest_volume).float(point.volume_ratio);
                out.float(point.material.shear_modulus).float(point.material.lame_lambda);
                out.float(point.material.relaxation_rate).line();
            }
        }
        out.section("kinematic_velocities", self.velocities.len());
        for command in &self.velocities {
            out.word("velocity").int(command.body).int(command.step);
            out.vector(command.velocity).vector(command.angular_velocity).line();
        }
        out.word("end").line();
        if out.0.len() > MAX_TEXT {
            return invalid("the text of the scene exceeds 16 MiB");
        }
        Ok(out.0)
    }

    /// Parse a scene of any version. Checks it like
    /// [`instantiate`](Self::instantiate).
    pub fn read(text: &str) -> Result<Self, Error> {
        if text.len() > MAX_TEXT {
            return invalid("the text of the scene exceeds 16 MiB");
        }
        let mut input = Reader(text);
        input.expect("FIDGETS_SCENE", "not a Fidgets scene")?;
        let version: u32 = input.number("invalid scene version")?;
        if !(1..=Self::VERSION).contains(&version) {
            return invalid("unsupported scene version");
        }
        let mut scene = Self::default();
        input.expect("world", "expected the world of the scene")?;
        let world = "invalid world in the scene";
        scene.world.timestep = input.number(world)?;
        scene.world.max_substeps = input.number(world)?;
        scene.world.gravity = input.number(world)?;
        scene.world.iterations = input.number(world)?;
        scene.world.damping = input.number(world)?;
        // The first versions had no retries.
        scene.world.max_step_halvings = 0;
        if version >= 3 {
            scene.world.max_step_halvings = input.number(world)?;
            scene.world.max_interface_residual = input.number(world)?;
        }

        for _ in 0..input.section("bodies", MAX_BODIES)? {
            input.expect("body", "expected a body in the scene")?;
            let body = "invalid body in the scene";
            let name = input.quoted()?;
            let motion = match input.token() {
                "0" => Motion::Dynamic,
                "1" => Motion::Fixed,
                "2" => Motion::Kinematic,
                _ => return invalid(body),
            };
            let shape = match input.token() {
                "0" => Shape::Box,
                "1" => Shape::Sphere,
                _ => return invalid(body),
            };
            let desc = BodyDesc {
                motion,
                shape,
                size: input.vector()?,
                density: input.number(body)?,
                friction: input.number(body)?,
                position: input.vector()?,
                velocity: input.vector()?,
                angular_velocity: input.vector()?,
                rotation: input.quaternion()?,
                filter: if version >= 2 { input.filter()? } else { CollisionFilter::default() },
            };
            scene.bodies.push((name, desc));
        }

        for _ in 0..input.section("constraints", MAX_CONSTRAINTS)? {
            let message = "invalid constraint in the scene";
            let kind = input.token();
            let a = match input.number(message)? {
                -1 => None,
                index => Some(u32::try_from(index).or(invalid(message))?),
            };
            let b = input.number(message)?;
            let (anchor_a, anchor_b) = (input.vector()?, input.vector()?);
            scene.constraints.push(match kind {
                "joint" => SceneConstraint::Joint {
                    a,
                    b,
                    anchor_a,
                    anchor_b,
                    linear_stiffness: input.stiffness()?,
                    angular_stiffness: input.stiffness()?,
                    gear_ratio: if version >= 8 { input.number(message)? } else { 0.0 },
                },
                "spring" => {
                    let stiffness = input.number(message)?;
                    let rest = input.number::<f32>(message)?;
                    let mut mount = [0.0; 2];
                    if version >= 8 {
                        mount = [input.number(message)?, input.number(message)?];
                    }
                    SceneConstraint::Spring {
                        a,
                        b,
                        anchor_a,
                        anchor_b,
                        stiffness,
                        rest_length: (rest != -1.0).then_some(rest),
                        shear_stiffness: mount[0],
                        damping: mount[1],
                    }
                }
                _ => return invalid("unknown kind of constraint in the scene"),
            });
        }

        for _ in 0..input.section("impulses", MAX_COMMANDS)? {
            input.expect("impulse", "expected an impulse in the scene")?;
            let message = "invalid impulse in the scene";
            scene.impulses.push(SceneImpulse {
                body: input.number(message)?,
                step: input.step()?,
                impulse: input.vector()?,
                point: input.vector()?,
                space: match (version >= 9).then(|| input.token()) {
                    None | Some("world") => PointSpace::World,
                    Some("local") => PointSpace::Local,
                    _ => return invalid(message),
                },
            });
        }
        if version >= 4 {
            input.meshes(&mut scene)?;
        } else {
            scene.coupling_tolerance = 1.0e-6;
        }
        if version >= 5 {
            input.grains(&mut scene)?;
        }
        if version >= 6 {
            input.materials(&mut scene)?;
        }
        if version >= 7 {
            let limit = MAX_COMMANDS - scene.impulses.len();
            for _ in 0..input.section("kinematic_velocities", limit)? {
                input.expect("velocity", "expected a velocity in the scene")?;
                scene.velocities.push(SceneVelocity {
                    body: input.number("invalid velocity in the scene")?,
                    step: input.step()?,
                    velocity: input.vector()?,
                    angular_velocity: input.vector()?,
                });
            }
        }
        input.expect("end", "expected the end of the scene")?;
        if !input.token().is_empty() {
            return invalid("the scene continues after its end");
        }
        scene.instantiate()?;
        Ok(scene)
    }
}

/// Like `%.{digits}g` in C.
#[doc(hidden)]
pub fn format_general(value: f64, digits: usize) -> String {
    if !value.is_finite() {
        return value.to_string().to_lowercase();
    }
    let text = format!("{value:.*e}", digits - 1);
    let (mantissa, exponent) = text.split_once('e').expect("scientific notation has an exponent");
    let exponent: i32 = exponent.parse().expect("the exponent is a number");
    let strip = |text: &str| match text.contains('.') {
        true => text.trim_end_matches('0').trim_end_matches('.').to_owned(),
        false => text.to_owned(),
    };
    if exponent < -4 || exponent >= digits as i32 {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", strip(mantissa), exponent.abs())
    } else {
        strip(&format!("{value:.*}", (digits as i32 - 1 - exponent) as usize))
    }
}

/// Appends words with a space between those of one line.
struct Writer(String);

impl Writer {
    fn word(&mut self, word: &str) -> &mut Self {
        if !(self.0.is_empty() || self.0.ends_with('\n')) {
            self.0.push(' ');
        }
        self.0.push_str(word);
        self
    }

    fn line(&mut self) {
        self.0.push('\n');
    }

    fn int(&mut self, value: impl std::fmt::Display) -> &mut Self {
        self.word("");
        write!(self.0, "{value}").expect("strings grow");
        self
    }

    fn double(&mut self, value: f64) -> &mut Self {
        self.word(&format_general(value, 17))
    }

    fn float(&mut self, value: f32) -> &mut Self {
        self.double(value.into())
    }

    fn vector(&mut self, v: Vec3) -> &mut Self {
        self.float(v.x).float(v.y).float(v.z)
    }

    fn quaternion(&mut self, q: Quat) -> &mut Self {
        self.float(q.x).float(q.y).float(q.z).float(q.w)
    }

    fn filter(&mut self, filter: CollisionFilter) -> &mut Self {
        self.int(filter.category).int(filter.mask).int(filter.group)
    }

    fn stiffness(&mut self, value: f32) -> &mut Self {
        if value == f32::INFINITY {
            self.word("hard")
        } else {
            self.float(value)
        }
    }

    fn quoted(&mut self, name: &str) -> &mut Self {
        self.word(&format!("\"{}\"", name.replace('\\', "\\\\").replace('"', "\\\"")))
    }

    fn section(&mut self, name: &str, size: usize) {
        self.word(name).int(size).line();
    }

    fn indices<const N: usize>(&mut self, name: &str, elements: &[[u32; N]]) {
        self.section(name, elements.len());
        for element in elements {
            for index in element {
                self.int(index);
            }
            self.line();
        }
    }

    fn values(&mut self, name: &str, values: &[f32]) {
        self.word(name).int(values.len());
        for value in values {
            self.float(*value);
        }
        self.line();
    }
}

/// Numbers that the format holds. NaN and infinity are not among them.
trait Number: std::str::FromStr {
    fn is_valid(&self) -> bool {
        true
    }
}

impl Number for f32 {
    fn is_valid(&self) -> bool {
        self.is_finite()
    }
}

impl Number for f64 {
    fn is_valid(&self) -> bool {
        self.is_finite()
    }
}

impl Number for u32 {}
impl Number for i32 {}
impl Number for i64 {}

/// The rest of the text.
struct Reader<'a>(&'a str);

impl<'a> Reader<'a> {
    fn skip_space(&mut self) {
        // Rust does not count the vertical tab.
        let space = |c: char| c.is_ascii_whitespace() || c == '\u{b}';
        self.0 = self.0.trim_start_matches(space);
    }

    /// The next word, or nothing at the end.
    fn token(&mut self) -> &'a str {
        self.skip_space();
        let space = |c: char| c.is_ascii_whitespace() || c == '\u{b}';
        let (token, rest) = self.0.split_at(self.0.find(space).unwrap_or(self.0.len()));
        self.0 = rest;
        token
    }

    fn expect(&mut self, word: &str, message: &'static str) -> Result<(), Error> {
        if self.token() == word {
            Ok(())
        } else {
            invalid(message)
        }
    }

    fn number<T: Number>(&mut self, message: &'static str) -> Result<T, Error> {
        self.token().parse().ok().filter(T::is_valid).ok_or(Error::InvalidInput(message))
    }

    /// The name and size of a list.
    fn section(&mut self, name: &str, limit: usize) -> Result<usize, Error> {
        self.expect(name, "a section of the scene is missing")?;
        self.count(limit)
    }

    fn count(&mut self, limit: usize) -> Result<usize, Error> {
        let message = "invalid size of a list in the scene";
        match self.number::<u32>(message)? as usize {
            count if count <= limit => Ok(count),
            _ => invalid(message),
        }
    }

    fn step(&mut self) -> Result<u64, Error> {
        let token = self.token();
        let digits = token.bytes().all(|byte| byte.is_ascii_digit());
        let step = token.parse().ok().filter(|_| digits);
        step.ok_or(Error::InvalidInput("invalid step of a command in the scene"))
    }

    fn vector(&mut self) -> Result<Vec3, Error> {
        let mut next = || self.number("invalid vector in the scene");
        Ok(Vec3::new(next()?, next()?, next()?))
    }

    fn quaternion(&mut self) -> Result<Quat, Error> {
        let mut next = || self.number("invalid rotation in the scene");
        Ok(Quat::from_xyzw(next()?, next()?, next()?, next()?))
    }

    fn filter(&mut self) -> Result<CollisionFilter, Error> {
        let message = "invalid collision filter in the scene";
        Ok(CollisionFilter {
            category: self.number(message)?,
            mask: self.number(message)?,
            group: self.number(message)?,
        })
    }

    fn stiffness(&mut self) -> Result<f32, Error> {
        let mut ahead = Reader(self.0);
        if ahead.token() == "hard" {
            *self = ahead;
            return Ok(f32::INFINITY);
        }
        let message = "invalid stiffness in the scene";
        match self.number(message)? {
            value if value >= 0.0 => Ok(value),
            _ => invalid(message),
        }
    }

    /// A name in quotes, or one word without them.
    fn quoted(&mut self) -> Result<String, Error> {
        self.skip_space();
        let Some(rest) = self.0.strip_prefix('"') else {
            return match self.token() {
                "" => invalid("a name in the scene is missing"),
                word => Ok(word.to_owned()),
            };
        };
        let mut name = String::new();
        let mut characters = rest.char_indices();
        while let Some((at, character)) = characters.next() {
            match character {
                '"' => {
                    self.0 = &rest[at + 1..];
                    return Ok(name);
                }
                '\\' => name.extend(characters.next().map(|(_, escaped)| escaped)),
                _ => name.push(character),
            }
        }
        invalid("a name in the scene does not end")
    }

    fn indices<const N: usize>(
        &mut self,
        name: &str,
        limit: usize,
    ) -> Result<Vec<[u32; N]>, Error> {
        let count = self.section(name, limit)?;
        let mut elements = Vec::with_capacity(count);
        for _ in 0..count {
            let mut element = [0; N];
            for index in &mut element {
                *index = self.number("invalid index in a mesh of the scene")?;
            }
            elements.push(element);
        }
        Ok(elements)
    }

    fn values(&mut self, name: &str, size: usize) -> Result<Vec<f32>, Error> {
        let count = self.section(name, size)?;
        let message = "invalid compliances in the scene";
        if count != 0 && count != size {
            return invalid(message);
        }
        (0..count).map(|_| self.number(message)).collect()
    }

    fn meshes(&mut self, scene: &mut Scene) -> Result<(), Error> {
        self.expect("coupling", "expected the coupling of the scene")?;
        scene.coupling_iterations = self.number("invalid coupling in the scene")?;
        scene.coupling_tolerance = self.number("invalid coupling in the scene")?;
        let [mut nodes, mut topology, mut faces] = [MAX_MESH_NODES, MAX_TOPOLOGY, MAX_TOPOLOGY];
        for _ in 0..self.section("deformables", MAX_MESHES)? {
            self.expect("deformable", "expected a mesh in the scene")?;
            let message = "invalid mesh in the scene";
            let name = self.quoted()?;
            let mut mesh = SoftBodyDesc {
                collision: match self.token() {
                    "0" => SoftCollision::Disabled,
                    "1" => SoftCollision::FrictionlessSpheres,
                    "2" => SoftCollision::FrictionalSpheres,
                    "4" => SoftCollision::FrictionalShapes,
                    _ => return invalid("unsupported collision of a mesh in the scene"),
                },
                edge_compliance: self.number(message)?,
                volume_compliance: self.number(message)?,
                friction: self.number(message)?,
                filter: self.filter()?,
                ..SoftBodyDesc::default()
            };
            for _ in 0..self.section("nodes", nodes)? {
                self.expect("node", "expected a mesh node in the scene")?;
                mesh.nodes.push(SoftNodeDesc {
                    position: self.vector()?,
                    velocity: self.vector()?,
                    mass: self.number(message)?,
                });
            }
            nodes -= mesh.nodes.len();
            mesh.edges = self.indices("edges", topology)?;
            topology -= mesh.edges.len();
            mesh.tetrahedra = self.indices("tetrahedra", topology)?;
            topology -= mesh.tetrahedra.len();
            mesh.surface = self.indices("surface", faces)?;
            faces -= mesh.surface.len();
            mesh.edge_compliances = self.values("edge_materials", mesh.edges.len())?;
            mesh.volume_compliances = self.values("volume_materials", mesh.tetrahedra.len())?;
            scene.meshes.push((name, mesh));
        }
        for _ in 0..self.section("attachments", MAX_CONSTRAINTS)? {
            self.expect("attachment", "expected an attachment in the scene")?;
            let message = "invalid attachment in the scene";
            scene.attachments.push(SceneAttachment {
                mesh: self.number(message)?,
                node: self.number(message)?,
                body: self.number(message)?,
                local_anchor: self.vector()?,
            });
        }
        Ok(())
    }

    fn grains(&mut self, scene: &mut Scene) -> Result<(), Error> {
        self.expect("granular", "expected the limits of the grains in the scene")?;
        let message = "invalid limits of the grains in the scene";
        scene.world.grains = GrainLimits {
            grains: self.number(message)?,
            neighbors: self.number(message)?,
            contacts: self.number(message)?,
            boundary_visits: self.number(message)?,
            stability: self.number(message)?,
            overlap: self.number(message)?,
            travel: self.number(message)?,
        };
        for _ in 0..self.section("grains", MAX_GRAINS)? {
            self.expect("grain", "expected a grain in the scene")?;
            let message = "invalid grain in the scene";
            let name = self.quoted()?;
            let mut grain = GrainDesc {
                position: self.vector()?,
                velocity: self.vector()?,
                angular_velocity: self.vector()?,
                rotation: self.quaternion()?,
                radius: self.number(message)?,
                density: self.number(message)?,
                ..GrainDesc::default()
            };
            grain.material.normal_stiffness = self.number(message)?;
            grain.material.tangent_stiffness = self.number(message)?;
            grain.material.normal_damping = self.number(message)?;
            grain.material.tangent_damping = self.number(message)?;
            grain.material.friction = self.number(message)?;
            grain.filter = self.filter()?;
            scene.grains.push((name, grain));
        }
        Ok(())
    }

    fn materials(&mut self, scene: &mut Scene) -> Result<(), Error> {
        let mut rest = MAX_POINTS;
        for _ in 0..self.section("mpm_domains", MAX_MATERIALS)? {
            self.expect("mpm", "expected a material in the scene")?;
            let message = "invalid material in the scene";
            let name = self.quoted()?;
            let grid = MpmGrid {
                origin: self.vector()?,
                spacing: self.number(message)?,
                size: [self.number(message)?, self.number(message)?, self.number(message)?],
            };
            let count = self.section("points", rest)?;
            rest -= count;
            let mut points = Vec::with_capacity(count);
            for _ in 0..count {
                self.expect("point", "expected a material point in the scene")?;
                let mut point = MpmPoint {
                    position: self.vector()?,
                    velocity: self.vector()?,
                    ..MpmPoint::default()
                };
                for row in point.affine.0.iter_mut().chain(&mut point.strain.0) {
                    *row = self.vector()?;
                }
                point.mass = self.number(message)?;
                point.rest_volume = self.number(message)?;
                point.volume_ratio = self.number(message)?;
                point.material.shear_modulus = self.number(message)?;
                point.material.lame_lambda = self.number(message)?;
                point.material.relaxation_rate = self.number(message)?;
                points.push(point);
            }
            scene.materials.push(SceneMaterial { name, grid, points });
        }
        Ok(())
    }
}
