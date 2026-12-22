//! Runs a [`Scene`] on the GPU, after `compute/rigid_world.cpp`.

use crate::{
    coupled_pointer::into_hit,
    cpu::{
        BodyDesc, GrainLimits, Motion, Nearest, PointSpace, PointerRay, PointerSettings, Quat,
        Shape, Vec3,
    },
    scene::{Scene, SceneConstraint, SceneImpulse, SceneVelocity},
    Body, Collider, ColliderShape, Constraint, CoupledHit, CoupledMaterial, CoupledScene,
    CoupledSoftBody, CoupledTarget, CoupledView, CoupledWorld, DistanceSpring, Error, GearJoint,
    GrainSettings, Impulse, ImpulsePoint, MaterialSettings, MountedSpring, PointJoint,
    RobotGpuContext, RobotScene, Settings, SoftAttachment, SoftSettings, StepReport,
};

enum Command {
    Impulse(SceneImpulse),
    Velocity(SceneVelocity),
}

impl Command {
    fn step(&self) -> u64 {
        match self {
            Self::Impulse(command) => command.step,
            Self::Velocity(command) => command.step,
        }
    }
}

/// A [`CoupledWorld`] with the timed commands of its scene.
///
/// It takes one material at most, and none together with soft bodies. Bodies,
/// soft bodies and grains keep the order of the scene. There is no room for
/// further grains.
pub struct SceneWorld {
    /// Step it only through the `SceneWorld`, which would miss commands
    /// otherwise.
    pub world: CoupledWorld,
    shapes: Vec<(Motion, Shape, Vec3)>,
    /// Constraints of the world that stand for those of the scene.
    constraints: Vec<Option<usize>>,
    /// Latest first.
    commands: Vec<Command>,
    step: u64,
}

/// The body and collider that stand for a scene body.
fn rigid_body(desc: &BodyDesc) -> (Body, ColliderShape) {
    let half = desc.size * 0.5;
    let (mass, moments, shape) = match desc.shape {
        Shape::Box => (
            desc.size.x * desc.size.y * desc.size.z * desc.density,
            Vec3::new(
                desc.size.y * desc.size.y + desc.size.z * desc.size.z,
                desc.size.x * desc.size.x + desc.size.z * desc.size.z,
                desc.size.x * desc.size.x + desc.size.y * desc.size.y,
            ) / 12.0,
            ColliderShape::Box { half_extents: half.to_array() },
        ),
        Shape::Sphere => (
            4.0 / 3.0 * std::f32::consts::PI * half.x.powi(3) * desc.density,
            Vec3::splat(0.4 * half.x * half.x),
            ColliderShape::Capsule { radius: half.x, half_length: 0.0 },
        ),
    };
    let mass = if desc.motion == Motion::Dynamic { mass } else { 0.0 };
    let body = Body {
        orientation: desc.rotation.normalize().to_array(),
        linear_velocity: desc.velocity.to_array(),
        angular_velocity: desc.angular_velocity.to_array(),
        principal_inertia: (moments * mass).to_array(),
        radius: half.length(),
        ..Body::sphere(desc.position.to_array(), 1.0, mass)
    };
    (body, shape)
}

/// Appends to the constraints, or to the pairs that never touch.
fn add_constraint(
    scene: &Scene,
    constraint: &SceneConstraint,
    constraints: &mut Vec<Constraint>,
    disabled: &mut Vec<[usize; 2]>,
) {
    // The scene has been checked, so every body exists.
    let body = |index: u32| &scene.bodies[index as usize].1;
    match *constraint {
        SceneConstraint::Joint { a: Some(a), b, gear_ratio, .. } if gear_ratio != 0.0 => {
            let axis = |index| (body(index).rotation.normalize().conjugate() * Vec3::Z).to_array();
            constraints.push(Constraint::Gear(GearJoint {
                bodies: [a as usize, b as usize],
                axes: [axis(a), axis(b)],
                ratio: gear_ratio,
            }));
        }
        SceneConstraint::Joint {
            a,
            b,
            anchor_a,
            anchor_b,
            linear_stiffness,
            angular_stiffness,
            ..
        } => {
            let bodies = [a.map(|a| a as usize), Some(b as usize)];
            if linear_stiffness == 0.0 && angular_stiffness == 0.0 {
                // It only keeps the two from colliding.
                disabled.extend(a.map(|a| [a as usize, b as usize]));
                return;
            }
            let size = a.map_or(Vec3::ZERO, |a| body(a).size) + body(b).size;
            constraints.push(Constraint::Point(PointJoint {
                linear_stiffness,
                angular_stiffness,
                torque_arm: size.length_squared(),
                ..PointJoint::ball(bodies, [anchor_a.to_array(), anchor_b.to_array()])
            }));
        }
        SceneConstraint::Spring {
            a: Some(a),
            b,
            anchor_a,
            anchor_b,
            stiffness,
            rest_length,
            shear_stiffness,
            damping,
        } if shear_stiffness != 0.0 || damping != 0.0 => {
            constraints.push(Constraint::Mounted(MountedSpring {
                bodies: [a as usize, b as usize],
                anchors: [anchor_a.to_array(), anchor_b.to_array()],
                axis: [0.0, 0.0, 1.0],
                stiffness,
                rest_length,
                shear_stiffness,
                damping,
            }));
        }
        SceneConstraint::Spring { a, b, anchor_a, anchor_b, stiffness, rest_length, .. } => {
            constraints.push(Constraint::Spring(DistanceSpring {
                bodies: [a.map(|a| a as usize), Some(b as usize)],
                anchors: [anchor_a.to_array(), anchor_b.to_array()],
                stiffness,
                rest_length,
            }));
        }
    }
}

impl SceneWorld {
    pub fn new(context: &RobotGpuContext, scene: &Scene) -> Result<Self, Error> {
        // This finds everything invalid in it.
        scene.instantiate()?;
        if scene.materials.len() > 1 {
            return Err(Error::InvalidInput("a GPU scene holds one material at most"));
        }
        let config = &scene.world;
        let settings = Settings {
            dt: config.timestep as f32,
            gravity: [0.0, 0.0, config.gravity],
            iterations: config.iterations,
        };
        let mut bodies = Vec::new();
        let mut colliders = Vec::new();
        let mut kinematic = Vec::new();
        let mut groups = Vec::new();
        for (index, (_, desc)) in scene.bodies.iter().enumerate() {
            let (body, shape) = rigid_body(desc);
            bodies.push(body);
            colliders.push(Collider {
                friction: desc.friction,
                membership: desc.filter.category,
                collision_mask: desc.filter.mask,
                ..Collider::new(Some(index), shape)
            });
            groups.push(desc.filter.group);
            if desc.motion == Motion::Kinematic {
                kinematic.push(index);
            }
        }
        let (mut constraints, mut disabled) = (Vec::new(), Vec::new());
        let mut places = Vec::new();
        for constraint in &scene.constraints {
            let place = constraints.len();
            add_constraint(scene, constraint, &mut constraints, &mut disabled);
            places.push((constraints.len() > place).then_some(place));
        }
        let mut attachments = vec![Vec::new(); scene.meshes.len()];
        for attachment in &scene.attachments {
            attachments[attachment.mesh as usize].push(SoftAttachment {
                node: attachment.node,
                body: attachment.body as usize,
                local_anchor: attachment.local_anchor,
            });
        }
        let soft: Vec<_> = scene
            .meshes
            .iter()
            .zip(&attachments)
            .map(|((_, mesh), attachments)| CoupledSoftBody {
                attachments,
                ..CoupledSoftBody::new(mesh)
            })
            .collect();
        let mut world = CoupledWorld::new(
            context,
            &CoupledScene {
                soft: &soft,
                soft_settings: SoftSettings {
                    step: settings,
                    damping: config.damping,
                    ..SoftSettings::default()
                },
                grains: (!scene.grains.is_empty()).then(|| GrainSettings {
                    damping: config.damping,
                    limits: GrainLimits { grains: scene.grains.len() as u32, ..config.grains },
                    ..GrainSettings::default()
                }),
                material: scene.materials.first().map(|material| CoupledMaterial {
                    settings: MaterialSettings {
                        damping: config.damping,
                        ..MaterialSettings::default()
                    },
                    grid: material.grid,
                    points: &material.points,
                }),
                coupling_iterations: scene.coupling_iterations.min(128),
                max_interface_residual: config.max_interface_residual,
                ..CoupledScene::new(RobotScene {
                    settings,
                    bodies: &bodies,
                    colliders: &colliders,
                    constraints: &constraints,
                    disabled_body_pairs: &disabled,
                    kinematic_bodies: &kinematic,
                    collision_groups: &groups,
                    damping: config.damping,
                    ..RobotScene::default()
                })
            },
        )?;
        for (_, grain) in &scene.grains {
            if let Some(grains) = world.grains() {
                grains.create_grain(grain)?;
            }
        }
        let impulses = scene.impulses.iter().copied().map(Command::Impulse);
        let velocities = scene.velocities.iter().copied().map(Command::Velocity);
        let mut commands: Vec<_> = impulses.chain(velocities).collect();
        commands.reverse();
        commands.sort_by_key(|command| std::cmp::Reverse(command.step()));
        let shapes = scene.bodies.iter().map(|(_, desc)| (desc.motion, desc.shape, desc.size));
        Ok(Self { world, shapes: shapes.collect(), constraints: places, commands, step: 0 })
    }

    /// Find the first thing on a ray in a view of this world. Unlike
    /// [`CoupledWorld::pick`] this does not wait for the GPU.
    pub fn pick(
        &self,
        view: &CoupledView,
        ray: PointerRay,
        node_radius: f32,
    ) -> Result<Option<CoupledHit>, Error> {
        let ray = ray.validated()?;
        PointerSettings { node_radius, ..Default::default() }.validate()?;
        let mut nearest = Nearest::new(&ray);
        for (index, (pose, &(motion, shape, size))) in
            view.bodies.iter().zip(&self.shapes).enumerate()
        {
            let target = if motion == Motion::Dynamic {
                CoupledTarget::Body(index)
            } else {
                CoupledTarget::FixedBody(Some(index))
            };
            let rotation = Quat::from_array(pose.orientation);
            nearest.solid(target, shape, size, pose.position.into(), rotation);
        }
        let soft: Vec<_> = view.soft.iter().map(|nodes| &nodes[..]).collect();
        self.world.add_deformable(&mut nearest, &soft, &view.grains, &view.material, node_radius);
        Ok(into_hit(nearest))
    }

    /// Let go of the two ends of a joint of the scene for good.
    pub fn release_constraint(&mut self, index: usize) -> Result<(), Error> {
        let place = self.constraints.get(index).copied().flatten();
        self.world.rigid().release_constraint(place.ok_or(Error::InvalidConstraint(index))?)
    }

    /// Number of steps so far, however they were divided.
    pub fn step_count(&self) -> u64 {
        self.step
    }

    fn apply_commands(&mut self) -> Result<(), Error> {
        while self.commands.last().is_some_and(|command| command.step() <= self.step) {
            match self.commands.pop() {
                Some(Command::Impulse(SceneImpulse { body, impulse, point, space, .. })) => {
                    let point = point.to_array();
                    let impulse = Impulse {
                        linear: impulse.to_array(),
                        point: match space {
                            PointSpace::Local => ImpulsePoint::Local(point),
                            PointSpace::World => ImpulsePoint::World(point),
                        },
                        ..Impulse::default()
                    };
                    self.world.apply_impulse(body as usize, impulse)?;
                }
                Some(Command::Velocity(SceneVelocity {
                    body, velocity, angular_velocity, ..
                })) => self.world.set_kinematic_velocity(
                    body as usize,
                    velocity.to_array(),
                    angular_velocity.to_array(),
                )?,
                None => {}
            }
        }
        Ok(())
    }

    /// Queue steps of the scene's size.
    pub fn advance(&mut self, steps: u32) -> Result<(), Error> {
        self.advance_divided(steps, 0)
    }

    /// Queue steps of the scene's size that are divided into `2^level` parts.
    pub fn advance_divided(&mut self, steps: u32, level: u32) -> Result<(), Error> {
        let end = self.step + u64::from(steps);
        while self.step < end {
            self.apply_commands()?;
            let next = self.commands.last().map_or(end, |command| command.step().min(end));
            self.world.advance_divided((next - self.step) as u32, level)?;
            self.step = next;
        }
        Ok(())
    }

    /// Take one step, divided up to `2^levels` times after rejections. Waits for
    /// the GPU.
    pub fn step(&mut self, levels: u32) -> Result<StepReport, Error> {
        self.apply_commands()?;
        let report = self.world.step(levels)?;
        self.step += 1;
        Ok(report)
    }
}
