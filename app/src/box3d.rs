//! The rigid part of a scene in Box3D instead of the crate's own solvers.

use std::ffi::c_int;
use std::ptr;
use std::sync::{Mutex, PoisonError};

use box3d_sys::*;
use fidgets_physics::{
    cpu::{BodyDesc, Motion, PointSpace, Quat, Shape, Vec3},
    scene::{Scene, SceneConstraint, SceneImpulse, SceneVelocity},
};

use crate::geometry::Pose;

const SUBSTEPS: c_int = 4;
/// Box3D keeps all worlds in one table without a lock of its own.
static WORLDS: Mutex<()> = Mutex::new(());

fn vec(v: Vec3) -> b3Vec3 {
    b3Vec3 { x: v.x, y: v.y, z: v.z }
}
fn from_vec(v: b3Vec3) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}
fn quat(q: Quat) -> b3Quat {
    // As Box3D does it, to the last bit.
    let s = 1.0 / (q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w).sqrt();
    b3Quat { v: b3Vec3 { x: s * q.x, y: s * q.y, z: s * q.z }, s: s * q.w }
}
fn frame(p: Vec3) -> b3Transform {
    b3Transform { p: vec(p), q: b3Quat { v: vec(Vec3::ZERO), s: 1.0 } }
}
fn hertz(stiffness: f32, mass: f32) -> f32 {
    if stiffness == 0.0 {
        0.0
    } else {
        (stiffness / mass).sqrt() / (2.0 * std::f32::consts::PI)
    }
}

fn check_body(desc: &BodyDesc) -> Result<(), &'static str> {
    let norm = desc.rotation.length_squared();
    let positive = |x: f32| x.is_finite() && x >= 0.0;
    if !desc.size.is_finite()
        || desc.size.min_element() <= 0.0
        || !desc.position.is_finite()
        || !desc.velocity.is_finite()
        || !desc.angular_velocity.is_finite()
        || !norm.is_finite()
        || norm < 1e-12
        || !positive(desc.density)
        || !positive(desc.friction)
    {
        return Err("invalid Box3D body description");
    }
    if desc.shape == Shape::Sphere && (desc.size.x != desc.size.y || desc.size.x != desc.size.z) {
        return Err("Box3D sphere dimensions must be equal diameters");
    }
    if desc.motion == Motion::Dynamic && desc.density == 0.0 {
        return Err("Box3D dynamic bodies require positive density");
    }
    let moves = desc.velocity != Vec3::ZERO || desc.angular_velocity != Vec3::ZERO;
    if desc.motion == Motion::Fixed && moves {
        return Err("Box3D fixed bodies cannot have velocity");
    }
    Ok(())
}

/// Position and motion of a body.
#[derive(Clone, Copy, Debug)]
pub struct State {
    pub pose: Pose,
    pub velocity: Vec3,
    pub angular_velocity: Vec3,
}

struct Grab {
    body: usize,
    local: Vec3,
    joint: b3JointId,
}

/// Bodies and constraints keep the numbers that they have in the scene.
pub struct Box3dWorld {
    world: b3WorldId,
    anchor: b3BodyId,
    bodies: Vec<b3BodyId>,
    shapes: Vec<b3ShapeId>,
    /// `None` for a constraint that has nothing to do or is gone.
    constraints: Vec<Option<b3JointId>>,
    /// Commands in reverse order of their steps.
    impulses: Vec<SceneImpulse>,
    velocities: Vec<SceneVelocity>,
    timestep: f32,
    damping: f32,
    clock: u64,
    grab: Option<Grab>,
}

impl Box3dWorld {
    /// Whether Box3D can play a scene, or why not.
    pub fn supported(scene: &Scene) -> Result<(), &'static str> {
        if !scene.grains.is_empty()
            || !scene.meshes.is_empty()
            || !scene.attachments.is_empty()
            || !scene.materials.is_empty()
        {
            return Err("Box3D supports rigid bodies only; grains, deformables, attachments, and MPM are unsupported");
        }
        let world = &scene.world;
        let step = world.timestep as f32;
        if !(step.is_finite() && step > 0.0)
            || !world.gravity.is_finite()
            || !(world.damping.is_finite() && world.damping >= 0.0)
        {
            return Err("invalid Box3D world configuration");
        }
        for (_, desc) in &scene.bodies {
            check_body(desc)?;
        }
        let count = scene.bodies.len();
        for constraint in &scene.constraints {
            let (SceneConstraint::Joint { a, b, anchor_a, anchor_b, .. }
            | SceneConstraint::Spring { a, b, anchor_a, anchor_b, .. }) = *constraint;
            if b as usize >= count || a.is_some_and(|a| a as usize >= count) {
                return Err("Box3D constraint references a missing body");
            }
            let joined = a == Some(b);
            let anchored = anchor_a.is_finite() && anchor_b.is_finite();
            match *constraint {
                SceneConstraint::Joint { .. } if joined => {
                    return Err("Box3D joint endpoints must be distinct");
                }
                SceneConstraint::Joint {
                    linear_stiffness: linear,
                    angular_stiffness: angular,
                    gear_ratio,
                    ..
                } => {
                    if gear_ratio != 0.0 {
                        return Err("Box3D adapter does not support SceneJoint gear ratios");
                    }
                    if !(anchored && linear >= 0.0 && angular >= 0.0) {
                        return Err("invalid Box3D joint");
                    }
                    let soft_ball = linear != 0.0 && linear.is_finite() && angular == 0.0;
                    if soft_ball || (linear == 0.0 && angular != 0.0) {
                        return Err(
                            "Box3D cannot represent the requested partially-soft SceneJoint",
                        );
                    }
                }
                SceneConstraint::Spring { .. } if joined => {
                    return Err("Box3D spring endpoints must be distinct");
                }
                SceneConstraint::Spring {
                    stiffness,
                    rest_length,
                    shear_stiffness,
                    damping,
                    ..
                } => {
                    let length = rest_length.unwrap_or(0.0);
                    if !anchored
                        || !(stiffness.is_finite() && stiffness >= 0.0)
                        || !(length.is_finite() && length >= 0.0)
                        || shear_stiffness != 0.0
                        || damping != 0.0
                    {
                        return Err("Box3D supports only undamped axial SceneSpring constraints");
                    }
                }
            }
        }
        for command in &scene.impulses {
            let finite = command.impulse.is_finite() && command.point.is_finite();
            if command.body as usize >= count || !finite {
                return Err("invalid Box3D impulse command");
            }
        }
        for command in &scene.velocities {
            let finite = command.velocity.is_finite() && command.angular_velocity.is_finite();
            let body = scene.bodies.get(command.body as usize);
            if !finite || body.is_none_or(|(_, desc)| desc.motion != Motion::Kinematic) {
                return Err("invalid Box3D kinematic velocity command");
            }
        }
        Ok(())
    }

    pub fn new(scene: &Scene, sleep: bool) -> Result<Self, &'static str> {
        Self::supported(scene)?;
        // SAFETY: the definitions are complete, and `supported` has checked
        // what Box3D asserts. Every id below comes from this world.
        let mut result = unsafe {
            let mut def = b3DefaultWorldDef();
            def.gravity = vec(Vec3::Z * scene.world.gravity);
            def.enableSleep = sleep;
            let world = {
                let _table = WORLDS.lock().unwrap_or_else(PoisonError::into_inner);
                b3CreateWorld(&def)
            };
            if world.index1 == 0 {
                return Err("Box3D has no room for another world");
            }
            let mut fixed = b3DefaultBodyDef();
            fixed.type_ = b3BodyType_b3_staticBody;
            Self {
                world,
                anchor: b3CreateBody(world, &fixed),
                bodies: Vec::new(),
                shapes: Vec::new(),
                constraints: Vec::new(),
                impulses: scene.impulses.clone(),
                velocities: scene.velocities.clone(),
                timestep: scene.world.timestep as f32,
                damping: scene.world.damping,
                clock: 0,
                grab: None,
            }
        };
        for (_, desc) in &scene.bodies {
            result.add(desc);
        }
        for constraint in &scene.constraints {
            let joint = result.constrain(scene, constraint);
            result.constraints.push(joint);
        }
        // Popped from the back. Commands of one step keep their order.
        result.impulses.reverse();
        result.impulses.sort_by_key(|command| std::cmp::Reverse(command.step));
        result.velocities.reverse();
        result.velocities.sort_by_key(|command| std::cmp::Reverse(command.step));
        Ok(result)
    }

    fn add(&mut self, desc: &BodyDesc) {
        // SAFETY: `check_body` accepted the description, and Box3D copies the
        // definitions and the hull.
        unsafe {
            let mut def = b3DefaultBodyDef();
            def.type_ = match desc.motion {
                Motion::Dynamic => b3BodyType_b3_dynamicBody,
                Motion::Kinematic => b3BodyType_b3_kinematicBody,
                Motion::Fixed => b3BodyType_b3_staticBody,
            };
            def.position = vec(desc.position);
            def.rotation = quat(desc.rotation);
            def.linearVelocity = vec(desc.velocity);
            def.angularVelocity = vec(desc.angular_velocity);
            def.linearDamping = self.damping;
            def.angularDamping = self.damping;
            let body = b3CreateBody(self.world, &def);
            let mut shape = b3DefaultShapeDef();
            shape.density = if desc.motion == Motion::Dynamic { desc.density } else { 0.0 };
            shape.baseMaterial.friction = desc.friction;
            shape.filter.categoryBits = desc.filter.category.into();
            shape.filter.maskBits = desc.filter.mask.into();
            shape.filter.groupIndex = desc.filter.group;
            let half = desc.size * 0.5;
            let id = match desc.shape {
                Shape::Sphere => {
                    let sphere = b3Sphere { center: vec(Vec3::ZERO), radius: half.x };
                    b3CreateSphereShape(body, &shape, &sphere)
                }
                Shape::Box => {
                    let hull = b3MakeBoxHull(half.x, half.y, half.z);
                    // The hull refers to the arrays behind it by offset.
                    b3CreateHullShape(body, &shape, ptr::from_ref(&hull).cast())
                }
            };
            self.bodies.push(body);
            self.shapes.push(id);
        }
    }

    fn ball(&self, a: b3BodyId, b: b3BodyId, on_a: Vec3, on_b: Vec3) -> b3JointId {
        // SAFETY: both bodies live in this world.
        unsafe {
            let mut def = b3DefaultSphericalJointDef();
            def.base.bodyIdA = a;
            def.base.bodyIdB = b;
            def.base.localFrameA = frame(on_a);
            def.base.localFrameB = frame(on_b);
            b3CreateSphericalJoint(self.world, &def)
        }
    }

    fn constrain(&self, scene: &Scene, constraint: &SceneConstraint) -> Option<b3JointId> {
        let (SceneConstraint::Joint { a, b, anchor_a, anchor_b, .. }
        | SceneConstraint::Spring { a, b, anchor_a, anchor_b, .. }) = *constraint;
        let dynamic = |i: u32| scene.bodies[i as usize].1.motion == Motion::Dynamic;
        if !a.is_some_and(dynamic) && !dynamic(b) {
            return None;
        }
        let body_a = a.map_or(self.anchor, |a| self.bodies[a as usize]);
        let body_b = self.bodies[b as usize];
        // SAFETY: both bodies live in this world.
        unsafe {
            match *constraint {
                SceneConstraint::Spring { stiffness, rest_length, .. } => {
                    let mut def = b3DefaultDistanceJointDef();
                    def.base.bodyIdA = body_a;
                    def.base.bodyIdB = body_b;
                    def.base.localFrameA = frame(anchor_a);
                    def.base.localFrameB = frame(anchor_b);
                    let from = from_vec(b3Body_GetWorldPoint(body_a, vec(anchor_a)));
                    let to = from_vec(b3Body_GetWorldPoint(body_b, vec(anchor_b)));
                    def.length = rest_length.unwrap_or_else(|| from.distance(to));
                    def.enableSpring = true;
                    let inverse = b3Body_GetInverseMass(body_a) + b3Body_GetInverseMass(body_b);
                    def.hertz = hertz(stiffness, if inverse > 0.0 { 1.0 / inverse } else { 1.0 });
                    def.dampingRatio = 0.0;
                    Some(b3CreateDistanceJoint(self.world, &def))
                }
                // Only keeps a pair of bodies from colliding.
                SceneConstraint::Joint { linear_stiffness, angular_stiffness, .. }
                    if linear_stiffness == 0.0 && angular_stiffness == 0.0 =>
                {
                    a?;
                    let mut def = b3DefaultFilterJointDef();
                    def.base.bodyIdA = body_a;
                    def.base.bodyIdB = body_b;
                    Some(b3CreateFilterJoint(self.world, &def))
                }
                SceneConstraint::Joint { linear_stiffness, angular_stiffness, .. }
                    if linear_stiffness.is_infinite() && angular_stiffness == 0.0 =>
                {
                    Some(self.ball(body_a, body_b, anchor_a, anchor_b))
                }
                SceneConstraint::Joint { linear_stiffness, angular_stiffness, .. } => {
                    let mut def = b3DefaultWeldJointDef();
                    def.base.bodyIdA = body_a;
                    def.base.bodyIdB = body_b;
                    def.base.localFrameA = frame(anchor_a);
                    def.base.localFrameB = frame(anchor_b);
                    let masses = [b3Body_GetMass(body_a), b3Body_GetMass(body_b)];
                    let mass = match masses {
                        [0.0, mass] | [mass, 0.0] => mass,
                        [a, b] => a * b / (a + b),
                    };
                    // Box3D takes one frequency for all turns, so this uses the
                    // mean moment of inertia of the pair.
                    let trace = |body| {
                        let inertia = b3Body_GetMassData(body).inertia;
                        inertia.cx.x + inertia.cy.y + inertia.cz.z
                    };
                    let inertia = (trace(body_a) + trace(body_b)) / 3.0;
                    let rate = |stiffness: f32, mass| {
                        if stiffness.is_infinite() {
                            0.0
                        } else {
                            hertz(stiffness, mass)
                        }
                    };
                    def.linearHertz = rate(linear_stiffness, mass);
                    def.angularHertz = rate(angular_stiffness, inertia.max(1e-6));
                    def.linearDampingRatio = 0.0;
                    def.angularDampingRatio = 0.0;
                    Some(b3CreateWeldJoint(self.world, &def))
                }
            }
        }
    }

    pub fn step(&mut self) {
        while let Some(command) = self.velocities.pop_if(|command| command.step == self.clock) {
            let body = self.bodies[command.body as usize];
            // SAFETY: the body lives in this world.
            unsafe {
                b3Body_SetLinearVelocity(body, vec(command.velocity));
                b3Body_SetAngularVelocity(body, vec(command.angular_velocity));
            }
        }
        while let Some(command) = self.impulses.pop_if(|command| command.step == self.clock) {
            let body = self.bodies[command.body as usize];
            // SAFETY: as above.
            unsafe {
                let point = match command.space {
                    PointSpace::World => vec(command.point),
                    PointSpace::Local => {
                        let center = from_vec(b3Body_GetMassData(body).center);
                        b3Body_GetWorldPoint(body, vec(center + command.point))
                    }
                };
                b3Body_ApplyLinearImpulse(body, vec(command.impulse), point, true);
            }
        }
        // SAFETY: the world lives until `drop`.
        unsafe { b3World_Step(self.world, self.timestep, SUBSTEPS) };
        self.clock += 1;
    }

    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    pub fn awake_count(&self) -> usize {
        // SAFETY: the world lives until `drop`.
        unsafe { b3World_GetAwakeBodyCount(self.world) as usize }
    }

    pub fn state(&self, body: usize) -> State {
        let body = self.bodies[body];
        // SAFETY: the body lives in this world.
        unsafe {
            let q = b3Body_GetRotation(body);
            State {
                pose: Pose {
                    position: from_vec(b3Body_GetPosition(body)),
                    rotation: Quat::from_xyzw(q.v.x, q.v.y, q.v.z, q.s),
                },
                velocity: from_vec(b3Body_GetLinearVelocity(body)),
                angular_velocity: from_vec(b3Body_GetAngularVelocity(body)),
            }
        }
    }

    pub fn pose(&self, body: usize) -> Pose {
        self.state(body).pose
    }

    /// Change the velocities of a body and wake it.
    pub fn kick(&mut self, body: usize, linear: Vec3, angular: Vec3) {
        if !(linear.is_finite() && angular.is_finite()) {
            return;
        }
        let state = self.state(body);
        let body = self.bodies[body];
        // SAFETY: the body lives in this world.
        unsafe {
            if linear != Vec3::ZERO {
                let impulse = vec(linear * b3Body_GetMass(body));
                b3Body_ApplyLinearImpulse(body, impulse, vec(state.pose.position), true);
            }
            if angular != Vec3::ZERO {
                b3Body_SetAngularVelocity(body, vec(state.angular_velocity + angular));
            }
        }
    }

    pub fn set_pose(&mut self, body: usize, pose: Pose) {
        let norm = pose.rotation.length_squared();
        if pose.position.is_finite() && norm.is_finite() && norm >= 1e-12 {
            let position = vec(pose.position);
            // SAFETY: the body lives in this world.
            unsafe { b3Body_SetTransform(self.bodies[body], position, quat(pose.rotation)) };
        }
    }

    pub fn add_body(&mut self, desc: &BodyDesc) -> Result<usize, &'static str> {
        check_body(desc)?;
        self.add(desc);
        Ok(self.bodies.len() - 1)
    }

    pub fn set_friction(&mut self, friction: f32) {
        if friction.is_finite() && friction >= 0.0 {
            for shape in &self.shapes {
                // SAFETY: the shape lives in this world.
                unsafe { b3Shape_SetFriction(*shape, friction) };
            }
        }
    }

    pub fn remove_constraint(&mut self, index: usize) {
        if let Some(joint) = self.constraints.get_mut(index).and_then(Option::take) {
            // SAFETY: the joint was still in this world.
            unsafe { b3DestroyJoint(joint, true) };
        }
    }

    /// Hold `local` on a body at `point` with a hard joint. Fixed bodies can't
    /// be held.
    pub fn begin_grab(&mut self, body: usize, local: Vec3, point: Vec3) -> bool {
        // SAFETY: the body lives in this world.
        let fixed = |id| unsafe { b3Body_GetType(id) } == b3BodyType_b3_staticBody;
        if !local.is_finite()
            || !point.is_finite()
            || self.bodies.get(body).is_none_or(|b| fixed(*b))
        {
            return false;
        }
        self.release_grab();
        let joint = self.ball(self.anchor, self.bodies[body], point, local);
        self.grab = Some(Grab { body, local, joint });
        true
    }

    pub fn move_grab(&mut self, point: Vec3) {
        if !point.is_finite() {
            return;
        }
        if let Some(Grab { body, local, .. }) = self.grab {
            self.begin_grab(body, local, point);
        }
    }

    pub fn release_grab(&mut self) {
        if let Some(grab) = self.grab.take() {
            // SAFETY: the joint was still in this world.
            unsafe { b3DestroyJoint(grab.joint, true) };
        }
    }
}

impl Drop for Box3dWorld {
    fn drop(&mut self) {
        let _table = WORLDS.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: nothing uses the world afterwards.
        unsafe { b3DestroyWorld(self.world) };
    }
}

/// Box3D's allocator in a browser, where no C library comes with one.
#[cfg(target_arch = "wasm32")]
mod memory {
    use std::alloc::{alloc, dealloc, Layout};

    /// Room ahead of each block for its layout.
    const HEADER: usize = 32;

    fn layout(align: usize, size: usize) -> Option<Layout> {
        Layout::from_size_align(size.checked_add(HEADER.max(align))?, align.max(16)).ok()
    }

    #[no_mangle]
    extern "C" fn aligned_alloc(align: usize, size: usize) -> *mut u8 {
        let Some(layout) = layout(align, size) else { return std::ptr::null_mut() };
        // SAFETY: the block holds the header, then `size` aligned bytes.
        unsafe {
            let start = alloc(layout);
            if start.is_null() {
                return start;
            }
            let block = start.add(HEADER.max(align));
            block.cast::<Layout>().sub(1).write(layout);
            block
        }
    }

    #[no_mangle]
    unsafe extern "C" fn free(block: *mut u8) {
        if !block.is_null() {
            // SAFETY: `aligned_alloc` made the block and wrote its layout.
            unsafe {
                let layout = block.cast::<Layout>().sub(1).read();
                dealloc(block.sub(HEADER.max(layout.align())), layout);
            }
        }
    }
}
