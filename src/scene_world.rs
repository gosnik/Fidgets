//! Runs a [`Scene`] on the GPU, after `compute/rigid_world.cpp`.

use crate::{
    coupled_pointer::into_hit,
    cpu::{
        BodyDesc, GrainLimits, Motion, Nearest, PointSpace, PointerRay, PointerSettings, Quat,
        Shape, Vec3,
    },
    kernel::{part_level, part_units, WHOLE},
    scene::{Scene, SceneConstraint, SceneImpulse, SceneVelocity},
    Body, Collider, ColliderShape, Constraint, CoupledHit, CoupledMaterial, CoupledScene,
    CoupledSoftBody, CoupledTarget, CoupledView, CoupledWorld, DistanceSpring, Error, GearJoint,
    GrainSettings, Impulse, ImpulsePoint, MaterialSettings, MountedSpring, PointJoint,
    RobotGpuContext, RobotScene, Settings, SoftAttachment, SoftSettings, StepError, StepReport,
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
    /// Step and resume it only through the `SceneWorld`, which would miss
    /// commands otherwise.
    pub world: CoupledWorld,
    shapes: Vec<(Motion, Shape, Vec3)>,
    /// Constraints of the world that stand for those of the scene.
    constraints: Vec<Option<usize>>,
    /// In the order of their steps.
    commands: Vec<Command>,
    /// First command that has not been given to the world.
    next: usize,
    /// Velocities of the bodies at the start.
    velocities: Vec<[Vec3; 2]>,
    /// The step that comes next if the GPU accepts all that is queued.
    step: u64,
    /// What `advance` has queued since the last known state.
    queued: Vec<Batch>,
}

/// Equally divided steps on their way to the GPU.
struct Batch {
    /// First of these steps.
    step: u64,
    /// Steps of the GPU before it.
    first: u32,
    steps: u32,
    /// Units and parts of each step, and the level of the parts.
    units: u32,
    parts: u32,
    level: u32,
}

impl Batch {
    fn continues_with(&self, next: &Self) -> bool {
        self.units == WHOLE
            && next.units == WHOLE
            && self.level == next.level
            && self.first + self.steps * self.parts == next.first
    }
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
        commands.sort_by_key(Command::step);
        let shapes = scene.bodies.iter().map(|(_, desc)| (desc.motion, desc.shape, desc.size));
        let velocities =
            scene.bodies.iter().map(|(_, desc)| [desc.velocity, desc.angular_velocity]);
        Ok(Self {
            world,
            shapes: shapes.collect(),
            constraints: places,
            commands,
            next: 0,
            velocities: velocities.collect(),
            step: 0,
            queued: Vec::new(),
        })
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

    /// Number of steps that the world has covered, however they were divided. A
    /// rejected step does not count until the rest of it is accepted. Waits for
    /// the GPU after `advance`.
    pub fn step_count(&self) -> Result<u64, Error> {
        if self.queued.is_empty() {
            return Ok(self.step);
        }
        let [_, completed] = self.world.progress_now()?;
        Ok(self.place(completed).map_or(self.step, |(step, _)| step))
    }

    /// The step in which the world stands after `completed` steps of the GPU, and
    /// what is left of it. `None` stands for the end of the queue.
    fn place(&self, completed: u32) -> Option<(u64, u32)> {
        let batch = self.queued.iter().rev().find(|batch| batch.first <= completed)?;
        let done = completed - batch.first;
        let whole = done / batch.parts;
        let left = batch.units - done % batch.parts * part_units(batch.level);
        (whole < batch.steps).then_some((batch.step + u64::from(whole), left))
    }

    /// Continue from the last accepted step after a rejection. Steps that were
    /// queued behind it are lost, but not their timed commands, which wait for the
    /// same steps again. Waits for the GPU.
    pub fn resume(&mut self) -> Result<(), Error> {
        let [fault, completed] = self.world.progress_now()?;
        if fault != 0 {
            self.world.resume()?;
            self.rewind(completed)?;
        }
        Ok(())
    }

    /// Like [`resume`](Self::resume) after the rejection that a view shows, but
    /// without waiting for the GPU. A view without a failure changes nothing.
    pub fn resume_in_view(&mut self, view: &CoupledView) -> Result<(), Error> {
        self.world.resume_in_view(view);
        if view.failure.is_some() {
            self.rewind(view.completed_steps)?;
        }
        Ok(())
    }

    fn rewind(&mut self, completed: u32) -> Result<(), Error> {
        let place = self.place(completed);
        self.queued.clear();
        let Some((step, left)) = place else { return Ok(()) };
        self.step = step;
        *self.world.unfinished() = (left < WHOLE).then_some(left);
        // The commands of this step came before the rejection. Later impulses
        // spared the frozen world, but velocities have to change back.
        let end = self.next;
        self.next = self.commands.partition_point(|command| command.step() <= step);
        let (kept, again) = self.commands[..end].split_at(self.next.min(end));
        for command in again {
            let Command::Velocity(SceneVelocity { body, .. }) = *command else { continue };
            let before = kept.iter().rev().find_map(|command| match *command {
                Command::Velocity(v) if v.body == body => Some([v.velocity, v.angular_velocity]),
                _ => None,
            });
            let [linear, angular] = before.unwrap_or(self.velocities[body as usize]);
            let body = body as usize;
            self.world.set_kinematic_velocity(body, linear.to_array(), angular.to_array())?;
        }
        Ok(())
    }

    fn apply_commands(&mut self) -> Result<(), Error> {
        while let Some(command) = self.commands.get(self.next).filter(|c| c.step() <= self.step) {
            match *command {
                Command::Impulse(SceneImpulse { body, impulse, point, space, .. }) => {
                    let point = point.to_array();
                    let impulse = Impulse {
                        linear: impulse.to_array(),
                        point: match space {
                            PointSpace::Local => ImpulsePoint::Local(point),
                            PointSpace::World => ImpulsePoint::World(point),
                        },
                        ..Impulse::default()
                    };
                    self.world.queue_impulse(body as usize, impulse, true)?;
                }
                Command::Velocity(SceneVelocity { body, velocity, angular_velocity, .. }) => {
                    self.world.set_kinematic_velocity(
                        body as usize,
                        velocity.to_array(),
                        angular_velocity.to_array(),
                    )?;
                }
            }
            self.next += 1;
        }
        Ok(())
    }

    /// Queue steps of the scene's size.
    pub fn advance(&mut self, steps: u32) -> Result<(), Error> {
        self.advance_divided(steps, 0)
    }

    /// Queue steps of the scene's size that are divided into `2^level` parts. The
    /// first one covers the rest of a step that was broken off.
    pub fn advance_divided(&mut self, steps: u32, level: u32) -> Result<(), Error> {
        // This checks the level.
        self.world.check_level(level)?;
        let end = self.step + u64::from(steps);
        while self.step < end {
            self.apply_commands()?;
            let next = self.commands.get(self.next).map_or(end, |command| command.step().min(end));
            let mut batch = Batch {
                step: self.step,
                first: self.world.queued_steps(),
                steps: (next - self.step) as u32,
                units: WHOLE,
                level,
                parts: 1 << level,
            };
            if let Some(left) = *self.world.unfinished() {
                let level = level.max(part_level(left));
                let parts = left / part_units(level);
                batch = Batch { steps: 1, units: left, level, parts, ..batch };
            }
            let too_many = Error::InvalidInput("too many steps");
            let parts = batch.steps.checked_mul(batch.parts).ok_or(too_many)?;
            self.world.queue_parts(parts, batch.level)?;
            *self.world.unfinished() = None;
            self.step += u64::from(batch.steps);
            match self.queued.last_mut() {
                Some(last) if last.continues_with(&batch) => last.steps += batch.steps,
                _ => self.queued.push(batch),
            }
        }
        Ok(())
    }

    /// Take one step, divided up to `2^levels` times after rejections. Waits for
    /// the GPU. [`StepError::Rejected`] tells that even this did not help. The
    /// step does not count then, and the next call tries the rest of it again.
    pub fn step(&mut self, levels: u32) -> Result<StepReport, StepError> {
        if !self.queued.is_empty() {
            self.resume()?;
            self.queued.clear();
        }
        self.apply_commands()?;
        let report = self.world.step(levels)?;
        self.step += 1;
        Ok(report)
    }
}
