//! The engine for C. `include/fidgets.h` says what everything does.
//!
//! What C passes as a pointer has to be null or valid, for as many elements as
//! it says. Nothing else can go wrong: names of things that are gone, numbers
//! that make no sense and even panics come back as errors.
#![allow(clippy::missing_safety_doc)]

use fidgets::{
    Body, BodyHandle, BodyKind, Character, CharacterSettings, Collider, ColliderHandle, Error,
    Event, Filter, Grains, Home, Joint, JointHandle, JointKind, MatterHandle, Motor, Pose, Quat,
    QueryFilter, Settings, Shape, Sleep, Slime, Soft, Spring, Vec3, World,
};
use std::cell::RefCell;
use std::ffi::{CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::default();
}

fn complain(message: &str) {
    let message = CString::new(message.replace('\0', " ")).unwrap_or_default();
    LAST_ERROR.with(|last| *last.borrow_mut() = message);
}

/// Do something, and keep the reason if it fails.
fn attempt<T>(or: T, work: impl FnOnce() -> Result<T, Error>) -> T {
    match catch_unwind(AssertUnwindSafe(work)) {
        Ok(Ok(value)) => value,
        Ok(Err(error)) => {
            complain(&error.to_string());
            or
        }
        Err(panic) => {
            let text = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied())
                .unwrap_or("no reason");
            complain(&format!("a bug in the engine: {text}"));
            or
        }
    }
}

fn wrong<T>(why: &'static str) -> Result<T, Error> {
    Err(Error::InvalidInput(why))
}

unsafe fn seen<'a, T>(pointer: *const T) -> Result<&'a T, Error> {
    unsafe { pointer.as_ref() }.ok_or(Error::InvalidInput("a pointer is null"))
}

unsafe fn changed<'a, T>(pointer: *mut T) -> Result<&'a mut T, Error> {
    unsafe { pointer.as_mut() }.ok_or(Error::InvalidInput("a pointer is null"))
}

unsafe fn list<'a, T>(pointer: *const T, count: usize) -> Result<&'a [T], Error> {
    if count == 0 {
        return Ok(&[]);
    }
    if count > isize::MAX as usize / size_of::<T>().max(1) {
        return wrong("a list is too long");
    }
    unsafe { seen(pointer)? };
    Ok(unsafe { std::slice::from_raw_parts(pointer, count) })
}

/// Hand something over, if C wants it.
unsafe fn hand<T>(pointer: *mut T, value: T) {
    if !pointer.is_null() {
        unsafe { pointer.write(value) };
    }
}

unsafe fn free<T>(pointer: *mut T) {
    if !pointer.is_null() {
        // Whatever goes wrong here, C can't do anything about it.
        attempt((), || {
            drop(unsafe { Box::from_raw(pointer) });
            Ok(())
        });
    }
}

fn boxed<T>(value: T) -> *mut T {
    Box::into_raw(Box::new(value))
}

#[unsafe(no_mangle)]
pub extern "C" fn fidgets_version() -> u32 {
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn fidgets_error() -> *const c_char {
    LAST_ERROR.with(|last| last.borrow().as_ptr())
}

// Three floats, like those of the header.
const _: () = assert!(size_of::<Vec3>() == 12 && align_of::<Vec3>() == 4);

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct FidgetsQuat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct FidgetsPose {
    pub position: Vec3,
    pub rotation: FidgetsQuat,
}

impl From<Pose> for FidgetsPose {
    fn from(pose: Pose) -> Self {
        let [x, y, z, w] = pose.rotation.to_array();
        Self { position: pose.translation, rotation: FidgetsQuat { x, y, z, w } }
    }
}

impl FidgetsPose {
    fn read(self) -> Result<Pose, Error> {
        let FidgetsQuat { x, y, z, w } = self.rotation;
        let length = Quat::from_xyzw(x, y, z, w).length();
        if !(length.is_finite() && length > 1.0e-6) {
            return wrong("a rotation is not one; the one that does nothing has w = 1");
        }
        Ok(Pose::from_parts(self.position, Quat::from_xyzw(x, y, z, w).normalize()))
    }
}

// ---- The world ----

pub struct FidgetsWorld {
    world: World,
    events: Vec<FidgetsEvent>,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct FidgetsSettings {
    pub gravity: Vec3,
    pub substeps: u32,
    pub threads: u32,
    pub can_sleep: bool,
    pub sleep_speed: f32,
    pub sleep_spin: f32,
    pub sleep_delay: f32,
    pub push_speed: f32,
    pub bounce_speed: f32,
}

#[unsafe(no_mangle)]
pub extern "C" fn fidgets_default_settings() -> FidgetsSettings {
    let settings = Settings::default();
    let sleep = settings.sleep.unwrap_or_default();
    FidgetsSettings {
        gravity: settings.gravity,
        substeps: settings.substeps,
        threads: settings.threads as u32,
        can_sleep: settings.sleep.is_some(),
        sleep_speed: sleep.speed,
        sleep_spin: sleep.spin,
        sleep_delay: sleep.delay,
        push_speed: settings.push_speed,
        bounce_speed: settings.bounce_speed,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_world_new(settings: *const FidgetsSettings) -> *mut FidgetsWorld {
    attempt(std::ptr::null_mut(), || {
        let from =
            unsafe { settings.as_ref() }.copied().unwrap_or_else(|| fidgets_default_settings());
        let sleep =
            Sleep { speed: from.sleep_speed, spin: from.sleep_spin, delay: from.sleep_delay };
        let world = World::new(Settings {
            gravity: from.gravity,
            substeps: from.substeps,
            sleep: from.can_sleep.then_some(sleep),
            threads: from.threads as usize,
            push_speed: from.push_speed,
            bounce_speed: from.bounce_speed,
        })?;
        Ok(boxed(FidgetsWorld { world, events: Vec::new() }))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_world_free(world: *mut FidgetsWorld) {
    unsafe { free(world) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_world_step(world: *mut FidgetsWorld, seconds: f32) -> bool {
    attempt(false, || {
        let FidgetsWorld { world, events } = unsafe { changed(world)? };
        events.clear();
        world.step(seconds)?;
        events.extend(world.events().iter().filter_map(|event| FidgetsEvent::new(world, event)));
        Ok(true)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_world_use_gpu(world: *mut FidgetsWorld, processor: i32) -> bool {
    attempt(false, || {
        let world = &mut unsafe { changed(world)? }.world;
        #[cfg(feature = "gpu")]
        {
            use fidgets::{GpuOptions, Processor, gpu};
            let processor = match processor {
                0 => Processor::Auto,
                1 => Processor::Cpu,
                2 => Processor::Gpu,
                _ => return wrong("there is no such processor"),
            };
            let (device, queue) = pollster::block_on(gpu::request_device())?;
            let pipelines = std::sync::Arc::new(gpu::Pipelines::new(&device));
            let options = GpuOptions { processor, ..GpuOptions::default() };
            world.use_gpu(&device, &queue, &pipelines, options)?;
            Ok(true)
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = (world, processor);
            wrong("this library was built without the feature `gpu`")
        }
    })
}

#[cfg(feature = "gpu")]
unsafe fn gpu_info(world: *const FidgetsWorld) -> fidgets::GpuInfo {
    let info = || Ok(unsafe { seen(world)? }.world.gpu_info().copied().unwrap_or_default());
    attempt(fidgets::GpuInfo::default(), info)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_world_gpu_bodies(world: *const FidgetsWorld) -> u32 {
    #[cfg(feature = "gpu")]
    return unsafe { gpu_info(world) }.bodies as u32;
    #[cfg(not(feature = "gpu"))]
    return (world, 0).1;
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_world_gpu_delay(world: *const FidgetsWorld) -> u32 {
    #[cfg(feature = "gpu")]
    return unsafe { gpu_info(world) }.delay as u32;
    #[cfg(not(feature = "gpu"))]
    return (world, 0).1;
}

// ---- Shapes ----

pub struct FidgetsShape(Shape);

fn new_shape(make: impl FnOnce() -> Result<Shape, Error>) -> *mut FidgetsShape {
    attempt(std::ptr::null_mut(), || Ok(boxed(FidgetsShape(make()?))))
}

#[unsafe(no_mangle)]
pub extern "C" fn fidgets_ball(radius: f32) -> *mut FidgetsShape {
    new_shape(|| Shape::ball(radius))
}

#[unsafe(no_mangle)]
pub extern "C" fn fidgets_cuboid(half_size: Vec3) -> *mut FidgetsShape {
    new_shape(|| Shape::cuboid(half_size))
}

#[unsafe(no_mangle)]
pub extern "C" fn fidgets_capsule(half_length: f32, radius: f32) -> *mut FidgetsShape {
    new_shape(|| Shape::capsule(half_length, radius))
}

#[unsafe(no_mangle)]
pub extern "C" fn fidgets_cylinder(half_height: f32, radius: f32) -> *mut FidgetsShape {
    new_shape(|| Shape::cylinder(half_height, radius))
}

#[unsafe(no_mangle)]
pub extern "C" fn fidgets_cone(half_height: f32, radius: f32) -> *mut FidgetsShape {
    new_shape(|| Shape::cone(half_height, radius))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_hull(points: *const Vec3, count: usize) -> *mut FidgetsShape {
    new_shape(|| Shape::convex_hull(unsafe { list(points, count)? }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_compound(
    shapes: *const *const FidgetsShape,
    poses: *const FidgetsPose,
    count: usize,
) -> *mut FidgetsShape {
    new_shape(|| {
        let (shapes, poses) = unsafe { (list(shapes, count)?, list(poses, count)?) };
        let parts = shapes.iter().zip(poses);
        let parts =
            parts.map(|(shape, pose)| Ok((pose.read()?, unsafe { seen(*shape)? }.0.clone())));
        Shape::compound(&parts.collect::<Result<Vec<_>, Error>>()?)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn fidgets_half_space(up: Vec3) -> *mut FidgetsShape {
    new_shape(|| Shape::half_space(up))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_mesh(
    vertices: *const Vec3,
    vertex_count: usize,
    indices: *const u32,
    triangle_count: usize,
) -> *mut FidgetsShape {
    new_shape(|| {
        let vertices = unsafe { list(vertices, vertex_count)? }.to_vec();
        let triangles = unsafe { list(indices.cast::<[u32; 3]>(), triangle_count)? }.to_vec();
        Shape::mesh(vertices, triangles)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_height_field(
    heights: *const f32,
    rows: usize,
    columns: usize,
    size_x: f32,
    size_z: f32,
) -> *mut FidgetsShape {
    new_shape(|| {
        let count = rows.checked_mul(columns).ok_or(Error::InvalidInput("too many heights"))?;
        Shape::height_field(rows, unsafe { list(heights, count)? }, [size_x, size_z])
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_shape_free(shape: *mut FidgetsShape) {
    unsafe { free(shape) };
}

// ---- Bodies ----

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct FidgetsBody {
    pub kind: i32,
    pub home: i32,
    pub pose: FidgetsPose,
    pub velocity: Vec3,
    pub spin: Vec3,
    pub damping: f32,
    pub spin_damping: f32,
    pub gravity_scale: f32,
    pub mass: f32,
    pub lock_movement: [bool; 3],
    pub lock_turning: [bool; 3],
    pub can_sleep: bool,
    pub continuous: bool,
    pub user_data: u64,
}

fn body_kind(kind: i32) -> Result<BodyKind, Error> {
    match kind {
        0 => Ok(BodyKind::Dynamic),
        1 => Ok(BodyKind::Kinematic),
        2 => Ok(BodyKind::Fixed),
        _ => wrong("there is no such kind of body"),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn fidgets_default_body(kind: i32) -> FidgetsBody {
    let body = Body::default();
    FidgetsBody {
        // A wrong one shows when the body is added.
        kind,
        home: 0,
        pose: body.pose.into(),
        velocity: body.velocity,
        spin: body.spin,
        damping: body.damping,
        spin_damping: body.spin_damping,
        gravity_scale: body.gravity_scale,
        mass: 0.0,
        lock_movement: body.lock_movement,
        lock_turning: body.lock_turning,
        can_sleep: body.can_sleep,
        continuous: body.continuous,
        user_data: body.user_data,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_add_body(
    world: *mut FidgetsWorld,
    body: *const FidgetsBody,
) -> u64 {
    attempt(0, || {
        let (world, from) = unsafe { (changed(world)?, seen(body)?) };
        let body = Body {
            kind: body_kind(from.kind)?,
            pose: from.pose.read()?,
            velocity: from.velocity,
            spin: from.spin,
            damping: from.damping,
            spin_damping: from.spin_damping,
            gravity_scale: from.gravity_scale,
            lock_movement: from.lock_movement,
            lock_turning: from.lock_turning,
            mass: (from.mass != 0.0).then_some(from.mass),
            can_sleep: from.can_sleep,
            continuous: from.continuous,
            home: match from.home {
                0 => Home::Any,
                1 => Home::Cpu,
                2 => Home::Gpu,
                _ => return wrong("there is no such home"),
            },
            user_data: from.user_data,
        };
        Ok(world.world.add_body(body)?.to_bits())
    })
}

/// Change something in a world.
unsafe fn change(
    world: *mut FidgetsWorld,
    work: impl FnOnce(&mut World) -> Result<(), Error>,
) -> bool {
    attempt(false, || {
        work(&mut unsafe { changed(world)? }.world)?;
        Ok(true)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_remove_body(world: *mut FidgetsWorld, body: u64) -> bool {
    unsafe { change(world, |world| world.remove_body(BodyHandle::from_bits(body))) }
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct FidgetsBodyState {
    pub pose: FidgetsPose,
    pub velocity: Vec3,
    pub spin: Vec3,
    pub center_of_mass: Vec3,
    pub mass: f32,
    pub sleeping: bool,
    pub user_data: u64,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_body_state(
    world: *const FidgetsWorld,
    body: u64,
    state: *mut FidgetsBodyState,
) -> bool {
    attempt(false, || {
        let world = &unsafe { seen(world)? }.world;
        let body = world.body(BodyHandle::from_bits(body)).ok_or(Error::Stale)?;
        let found = FidgetsBodyState {
            pose: body.pose().into(),
            velocity: body.velocity(),
            spin: body.spin(),
            center_of_mass: body.center_of_mass(),
            mass: body.mass(),
            sleeping: body.is_sleeping(),
            user_data: body.user_data(),
        };
        unsafe { hand(state, found) };
        Ok(true)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_set_pose(
    world: *mut FidgetsWorld,
    body: u64,
    pose: FidgetsPose,
) -> bool {
    unsafe { change(world, |world| world.set_pose(BodyHandle::from_bits(body), pose.read()?)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_move_to(
    world: *mut FidgetsWorld,
    body: u64,
    pose: FidgetsPose,
    seconds: f32,
) -> bool {
    let body = BodyHandle::from_bits(body);
    unsafe { change(world, |world| world.move_to(body, pose.read()?, seconds)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_set_velocity(
    world: *mut FidgetsWorld,
    body: u64,
    velocity: Vec3,
    spin: Vec3,
) -> bool {
    let body = BodyHandle::from_bits(body);
    unsafe { change(world, |world| world.set_velocity(body, velocity, spin)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_apply_impulse(
    world: *mut FidgetsWorld,
    body: u64,
    impulse: Vec3,
    point: Vec3,
) -> bool {
    let body = BodyHandle::from_bits(body);
    unsafe { change(world, |world| world.apply_impulse(body, impulse, point)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_apply_force(
    world: *mut FidgetsWorld,
    body: u64,
    force: Vec3,
    point: Vec3,
) -> bool {
    let body = BodyHandle::from_bits(body);
    let push = |world: &mut World| {
        let center = world.body(body).ok_or(Error::Stale)?.center_of_mass();
        world.apply_force(body, force, (point - center).cross(force))
    };
    unsafe { change(world, push) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_wake(world: *mut FidgetsWorld, body: u64) -> bool {
    unsafe { change(world, |world| world.wake(BodyHandle::from_bits(body))) }
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct FidgetsCollider {
    pub pose: FidgetsPose,
    pub density: f32,
    pub friction: f32,
    pub restitution: f32,
    pub groups: u32,
    pub mask: u32,
    pub sensor: bool,
    pub events: bool,
    pub user_data: u64,
}

#[unsafe(no_mangle)]
pub extern "C" fn fidgets_default_collider() -> FidgetsCollider {
    let default = || Ok(Collider::new(Shape::ball(1.0)?));
    let from = default().unwrap_or_else(|_: Error| unreachable!("a ball of 1 m is fine"));
    FidgetsCollider {
        pose: from.pose.into(),
        density: from.density,
        friction: from.friction,
        restitution: from.restitution,
        groups: from.filter.groups,
        mask: from.filter.mask,
        sensor: from.sensor,
        events: from.events,
        user_data: from.user_data,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_add_collider(
    world: *mut FidgetsWorld,
    body: u64,
    shape: *const FidgetsShape,
    collider: *const FidgetsCollider,
) -> u64 {
    attempt(0, || {
        let (world, shape) = unsafe { (changed(world)?, seen(shape)?) };
        let from =
            unsafe { collider.as_ref() }.copied().unwrap_or_else(|| fidgets_default_collider());
        let collider = Collider {
            shape: shape.0.clone(),
            pose: from.pose.read()?,
            density: from.density,
            friction: from.friction,
            restitution: from.restitution,
            sensor: from.sensor,
            filter: Filter { groups: from.groups, mask: from.mask },
            events: from.events,
            user_data: from.user_data,
        };
        Ok(world.world.add_collider(BodyHandle::from_bits(body), collider)?.to_bits())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_remove_collider(world: *mut FidgetsWorld, collider: u64) -> bool {
    unsafe { change(world, |world| world.remove_collider(ColliderHandle::from_bits(collider))) }
}

// ---- Joints ----

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct FidgetsJoint {
    pub kind: i32,
    pub bodies: [u64; 2],
    pub frames: [FidgetsPose; 2],
    pub has_limits: bool,
    pub limits: [f32; 2],
    pub has_motor: bool,
    pub motor_speed: f32,
    pub motor_strength: f32,
    pub has_target: bool,
    pub target: f32,
    pub stiffness: f32,
    pub damping: f32,
    pub rest: f32,
    pub ratio: f32,
    pub collide: bool,
    pub break_force: f32,
    pub break_torque: f32,
}

#[unsafe(no_mangle)]
pub extern "C" fn fidgets_default_joint(kind: i32, a: u64, b: u64) -> FidgetsJoint {
    FidgetsJoint {
        kind,
        bodies: [a, b],
        frames: [Pose::IDENTITY.into(); 2],
        has_limits: false,
        limits: [0.0; 2],
        has_motor: false,
        motor_speed: 0.0,
        motor_strength: 0.0,
        has_target: false,
        target: 0.0,
        stiffness: 0.0,
        damping: 0.0,
        rest: 0.0,
        ratio: 1.0,
        collide: false,
        break_force: f32::INFINITY,
        break_torque: f32::INFINITY,
    }
}

impl FidgetsJoint {
    fn kind(&self) -> Result<JointKind, Error> {
        let limits = self.has_limits.then_some(self.limits);
        let spring = Spring::new(self.stiffness, self.damping);
        let soft = (self.stiffness != 0.0 || self.damping != 0.0).then_some(spring);
        let motor = self.has_motor.then(|| match self.has_target {
            true => {
                let motor = Motor::target(self.target, spring, self.motor_strength);
                Motor { speed: self.motor_speed, ..motor }
            }
            false => Motor::speed(self.motor_speed, self.motor_strength),
        });
        Ok(match self.kind {
            0 => JointKind::Weld { linear: soft, angular: soft },
            1 => JointKind::Ball { swing: None, twist: None, spring: None },
            2 => JointKind::Hinge { limits, motor },
            3 => JointKind::Slider { limits, motor },
            4 => {
                let limits = limits.unwrap_or(match soft {
                    Some(_) => [0.0, f32::INFINITY],
                    None => [self.rest; 2],
                });
                JointKind::Distance { limits, spring: soft.map(|spring| (self.rest, spring)) }
            }
            5 => JointKind::Gear { ratio: self.ratio },
            _ => return wrong("there is no such kind of joint"),
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_add_joint(
    world: *mut FidgetsWorld,
    joint: *const FidgetsJoint,
) -> u64 {
    attempt(0, || {
        let (world, from) = unsafe { (changed(world)?, seen(joint)?) };
        let frames = [from.frames[0].read()?, from.frames[1].read()?];
        let joint = Joint::new(from.kind()?, from.bodies.map(BodyHandle::from_bits), frames);
        let joint = Joint {
            collide: from.collide,
            break_force: from.break_force,
            break_torque: from.break_torque,
            ..joint
        };
        Ok(world.world.add_joint(joint)?.to_bits())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_set_joint(
    world: *mut FidgetsWorld,
    joint: u64,
    changed: *const FidgetsJoint,
) -> bool {
    let joint = JointHandle::from_bits(joint);
    unsafe { change(world, |world| world.set_joint(joint, seen(changed)?.kind()?)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_remove_joint(world: *mut FidgetsWorld, joint: u64) -> bool {
    unsafe { change(world, |world| world.remove_joint(JointHandle::from_bits(joint))) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_joint_position(
    world: *const FidgetsWorld,
    joint: u64,
    position: *mut f32,
) -> bool {
    attempt(false, || {
        let world = &unsafe { seen(world)? }.world;
        let joint = JointHandle::from_bits(joint);
        world.joint(joint).ok_or(Error::Stale)?;
        let none = Error::InvalidInput("this kind of joint has no position");
        unsafe { hand(position, world.joint_position(joint).ok_or(none)?) };
        Ok(true)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_joint_load(
    world: *const FidgetsWorld,
    joint: u64,
    force: *mut f32,
    torque: *mut f32,
) -> bool {
    attempt(false, || {
        let load = unsafe { seen(world)? }.world.joint_load(JointHandle::from_bits(joint));
        let [is_force, is_torque] = load.ok_or(Error::Stale)?;
        unsafe {
            hand(force, is_force);
            hand(torque, is_torque);
        }
        Ok(true)
    })
}

// ---- Sand, slime and soft bodies ----

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct FidgetsGrains {
    pub radius: f32,
    pub density: f32,
    pub friction: f32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct FidgetsSlime {
    pub spacing: f32,
    pub density: f32,
    pub shear: f32,
    pub bulk: f32,
    pub flow: f32,
    pub damping: f32,
    pub friction: f32,
}

#[unsafe(no_mangle)]
pub extern "C" fn fidgets_default_grains() -> FidgetsGrains {
    let Grains { radius, density, friction, .. } = Grains::default();
    FidgetsGrains { radius, density, friction }
}

#[unsafe(no_mangle)]
pub extern "C" fn fidgets_default_slime() -> FidgetsSlime {
    let Slime { spacing, density, shear, bulk, flow, damping, friction, .. } = Slime::default();
    FidgetsSlime { spacing, density, shear, bulk, flow, damping, friction }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_add_grains(
    world: *mut FidgetsWorld,
    grains: *const FidgetsGrains,
    points: *const Vec3,
    count: usize,
) -> u64 {
    attempt(0, || {
        let (world, points) = unsafe { (changed(world)?, list(points, count)?) };
        let from = unsafe { grains.as_ref() }.copied().unwrap_or_else(|| fidgets_default_grains());
        let FidgetsGrains { radius, density, friction } = from;
        let grains = Grains { radius, density, friction, ..Grains::default() };
        Ok(world.world.add_grains(grains, points)?.to_bits())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_add_slime(
    world: *mut FidgetsWorld,
    slime: *const FidgetsSlime,
    points: *const Vec3,
    count: usize,
) -> u64 {
    attempt(0, || {
        let (world, points) = unsafe { (changed(world)?, list(points, count)?) };
        let from = unsafe { slime.as_ref() }.copied().unwrap_or_else(|| fidgets_default_slime());
        let FidgetsSlime { spacing, density, shear, bulk, flow, damping, friction } = from;
        let slime =
            Slime { spacing, density, shear, bulk, flow, damping, friction, ..Slime::default() };
        Ok(world.world.add_slime(slime, points)?.to_bits())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_fill_box(
    low: Vec3,
    high: Vec3,
    spacing: f32,
    points: *mut Vec3,
    room: usize,
) -> usize {
    attempt(0, || {
        let found = fidgets::fill_box(low, high, spacing);
        if !points.is_null() {
            let count = room.min(found.len());
            unsafe { points.copy_from_nonoverlapping(found.as_ptr(), count) };
        }
        Ok(found.len())
    })
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct FidgetsSoft {
    pub nodes: *const Vec3,
    pub node_count: usize,
    pub tetrahedra: *const u32,
    pub tetrahedron_count: usize,
    pub density: f32,
    pub young: f32,
    pub poisson: f32,
    pub damping: f32,
    pub radius: f32,
    pub friction: f32,
}

#[unsafe(no_mangle)]
pub extern "C" fn fidgets_default_soft() -> FidgetsSoft {
    let soft = Soft::default();
    FidgetsSoft {
        nodes: std::ptr::null(),
        node_count: 0,
        tetrahedra: std::ptr::null(),
        tetrahedron_count: 0,
        density: soft.density,
        young: soft.young,
        poisson: soft.poisson,
        damping: soft.damping,
        radius: soft.radius,
        friction: soft.friction,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_add_soft(
    world: *mut FidgetsWorld,
    soft: *const FidgetsSoft,
) -> u64 {
    attempt(0, || {
        let (world, from) = unsafe { (changed(world)?, seen(soft)?) };
        let tetrahedra = from.tetrahedra.cast::<[u32; 4]>();
        let soft = Soft {
            nodes: unsafe { list(from.nodes, from.node_count)? }.to_vec(),
            tetrahedra: unsafe { list(tetrahedra, from.tetrahedron_count)? }.to_vec(),
            density: from.density,
            young: from.young,
            poisson: from.poisson,
            damping: from.damping,
            radius: from.radius,
            friction: from.friction,
            ..Soft::default()
        };
        Ok(world.world.add_soft(&soft)?.to_bits())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_add_soft_box(
    world: *mut FidgetsWorld,
    center: Vec3,
    size: Vec3,
    cells: *const u32,
    density: f32,
    young: f32,
) -> u64 {
    attempt(0, || {
        let (world, cells) = unsafe { (changed(world)?, seen(cells.cast::<[u32; 3]>())?) };
        let soft = Soft { density, young, ..Soft::block(center, size, *cells)? };
        Ok(world.world.add_soft(&soft)?.to_bits())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_remove_matter(world: *mut FidgetsWorld, matter: u64) -> bool {
    unsafe { change(world, |world| world.remove_matter(MatterHandle::from_bits(matter))) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_points(
    world: *const FidgetsWorld,
    matter: u64,
    count: *mut usize,
) -> *const Vec3 {
    unsafe { hand(count, 0) };
    attempt(std::ptr::null(), || {
        let world = &unsafe { seen(world)? }.world;
        let points = world.points(MatterHandle::from_bits(matter)).ok_or(Error::Stale)?;
        unsafe { hand(count, points.positions.len()) };
        Ok(points.positions.as_ptr())
    })
}

// ---- Events ----

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct FidgetsEvent {
    pub kind: i32,
    pub colliders: [u64; 2],
    pub bodies: [u64; 2],
    pub point: Vec3,
    pub normal: Vec3,
    pub impulse: f32,
    pub joint: u64,
    pub force: f32,
    pub torque: f32,
}

impl FidgetsEvent {
    fn new(world: &World, event: &Event) -> Option<Self> {
        let names = |colliders: [ColliderHandle; 2], bodies: [BodyHandle; 2]| Self {
            colliders: colliders.map(ColliderHandle::to_bits),
            bodies: bodies.map(BodyHandle::to_bits),
            ..Self::default()
        };
        let sensed = |kind, sensor, other, body: BodyHandle| {
            let own = world.collider_body(sensor).map_or(0, BodyHandle::to_bits);
            let event = names([sensor, other], [body; 2]);
            Self { kind, bodies: [own, body.to_bits()], ..event }
        };
        Some(match *event {
            Event::ContactBegan(contact) | Event::ContactStayed(contact) => Self {
                kind: i32::from(matches!(event, Event::ContactStayed(_))),
                point: contact.point,
                normal: contact.normal,
                impulse: contact.impulse,
                ..names(contact.colliders, contact.bodies)
            },
            Event::ContactEnded { colliders, bodies } => {
                Self { kind: 2, ..names(colliders, bodies) }
            }
            Event::SensorEntered { sensor, other, body } => sensed(3, sensor, other, body),
            Event::SensorLeft { sensor, other, body } => sensed(4, sensor, other, body),
            Event::JointBroke { joint, bodies, force, torque } => Self {
                kind: 5,
                bodies: bodies.map(BodyHandle::to_bits),
                joint: joint.to_bits(),
                force,
                torque,
                ..Self::default()
            },
            _ => return None,
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_events(
    world: *const FidgetsWorld,
    count: *mut usize,
) -> *const FidgetsEvent {
    unsafe { hand(count, 0) };
    attempt(std::ptr::null(), || {
        let events = &unsafe { seen(world)? }.events;
        unsafe { hand(count, events.len()) };
        Ok(events.as_ptr())
    })
}

// ---- Questions ----

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct FidgetsFilter {
    pub groups: u32,
    pub mask: u32,
    pub sensors: bool,
    pub without: u64,
}

#[unsafe(no_mangle)]
pub extern "C" fn fidgets_default_filter() -> FidgetsFilter {
    let QueryFilter { filter, sensors, .. } = QueryFilter::default();
    FidgetsFilter { groups: filter.groups, mask: filter.mask, sensors, without: 0 }
}

unsafe fn filter<'a>(from: *const FidgetsFilter) -> QueryFilter<'a> {
    let from = unsafe { from.as_ref() }.copied().unwrap_or_else(|| fidgets_default_filter());
    QueryFilter {
        filter: Filter { groups: from.groups, mask: from.mask },
        sensors: from.sensors,
        exclude: (from.without != 0).then(|| BodyHandle::from_bits(from.without)),
        accept: None,
    }
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct FidgetsHit {
    pub collider: u64,
    pub body: u64,
    pub distance: f32,
    pub point: Vec3,
    pub normal: Vec3,
}

/// Ask a world something, and hand over what it found.
unsafe fn ask(
    world: *const FidgetsWorld,
    from: *const FidgetsFilter,
    hit: *mut FidgetsHit,
    question: impl FnOnce(&World, &QueryFilter) -> Result<Option<FidgetsHit>, Error>,
) -> bool {
    attempt(false, || {
        let found = question(&unsafe { seen(world)? }.world, &unsafe { filter(from) })?;
        if let Some(found) = found {
            unsafe { hand(hit, found) };
        }
        Ok(found.is_some())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_cast_ray(
    world: *const FidgetsWorld,
    origin: Vec3,
    direction: Vec3,
    length: f32,
    filter: *const FidgetsFilter,
    hit: *mut FidgetsHit,
) -> bool {
    let question = |world: &World, filter: &QueryFilter| {
        let hit = world.cast_ray(origin, direction, length, filter)?;
        Ok(hit.map(|hit| FidgetsHit {
            collider: hit.collider.to_bits(),
            body: hit.body.to_bits(),
            distance: hit.distance,
            point: hit.point,
            normal: hit.normal,
        }))
    };
    unsafe { ask(world, filter, hit, question) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_cast_shape(
    world: *const FidgetsWorld,
    shape: *const FidgetsShape,
    pose: FidgetsPose,
    direction: Vec3,
    length: f32,
    filter: *const FidgetsFilter,
    hit: *mut FidgetsHit,
) -> bool {
    let question = |world: &World, filter: &QueryFilter| {
        let shape = &unsafe { seen(shape)? }.0;
        let hit = world.cast_shape(shape, pose.read()?, direction, length, filter)?;
        Ok(hit.map(|hit| FidgetsHit {
            collider: hit.collider.to_bits(),
            body: hit.body.to_bits(),
            distance: hit.distance,
            point: hit.point,
            normal: hit.normal,
        }))
    };
    unsafe { ask(world, filter, hit, question) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_closest_point(
    world: *const FidgetsWorld,
    point: Vec3,
    within: f32,
    filter: *const FidgetsFilter,
    hit: *mut FidgetsHit,
) -> bool {
    let question = |world: &World, filter: &QueryFilter| {
        let hit = world.closest_point(point, within, filter)?;
        Ok(hit.map(|hit| FidgetsHit {
            collider: hit.collider.to_bits(),
            body: hit.body.to_bits(),
            distance: hit.distance,
            point: hit.point,
            normal: Vec3::ZERO,
        }))
    };
    unsafe { ask(world, filter, hit, question) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_overlap(
    world: *const FidgetsWorld,
    shape: *const FidgetsShape,
    pose: FidgetsPose,
    from: *const FidgetsFilter,
    colliders: *mut u64,
    room: usize,
) -> usize {
    attempt(0, || {
        let (world, shape) = unsafe { (&seen(world)?.world, &seen(shape)?.0) };
        let found = world.overlap(shape, pose.read()?, &unsafe { filter(from) })?;
        if !colliders.is_null() {
            for (at, name) in found.iter().take(room).enumerate() {
                unsafe { colliders.add(at).write(name.to_bits()) };
            }
        }
        Ok(found.len())
    })
}

// ---- Characters ----

pub struct FidgetsCharacter(Character);

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct FidgetsCharacterSettings {
    pub half_length: f32,
    pub radius: f32,
    pub up: Vec3,
    pub steepest: f32,
    pub step_height: f32,
    pub skin: f32,
    pub mass: f32,
    pub strength: f32,
}

#[unsafe(no_mangle)]
pub extern "C" fn fidgets_default_character() -> FidgetsCharacterSettings {
    let from = CharacterSettings::default();
    FidgetsCharacterSettings {
        half_length: from.half_length,
        radius: from.radius,
        up: from.up,
        steepest: from.steepest,
        step_height: from.step_height,
        skin: from.skin,
        mass: from.mass,
        strength: from.strength,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_character_new(
    settings: *const FidgetsCharacterSettings,
    position: Vec3,
) -> *mut FidgetsCharacter {
    attempt(std::ptr::null_mut(), || {
        let from =
            unsafe { settings.as_ref() }.copied().unwrap_or_else(|| fidgets_default_character());
        let settings = CharacterSettings {
            half_length: from.half_length,
            radius: from.radius,
            up: from.up,
            steepest: from.steepest,
            step_height: from.step_height,
            skin: from.skin,
            mass: from.mass,
            strength: from.strength,
        };
        Ok(boxed(FidgetsCharacter(Character::new(settings, position)?)))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_character_free(character: *mut FidgetsCharacter) {
    unsafe { free(character) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_character_step(
    character: *mut FidgetsCharacter,
    world: *mut FidgetsWorld,
    walk: Vec3,
    seconds: f32,
    from: *const FidgetsFilter,
) -> bool {
    let step = |world: &mut World| {
        let character = &mut unsafe { changed(character)? }.0;
        character.step(world, walk, seconds, &unsafe { filter(from) })
    };
    unsafe { change(world, step) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_character_jump(character: *mut FidgetsCharacter, speed: f32) {
    attempt((), || {
        unsafe { changed(character)? }.0.jump(speed);
        Ok(())
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_character_attach(character: *mut FidgetsCharacter, body: u64) {
    attempt((), || {
        let body = (body != 0).then(|| BodyHandle::from_bits(body));
        unsafe { changed(character)? }.0.attach(body);
        Ok(())
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_character_position(character: *const FidgetsCharacter) -> Vec3 {
    attempt(Vec3::ZERO, || Ok(unsafe { seen(character)? }.0.position()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_character_velocity(character: *const FidgetsCharacter) -> Vec3 {
    attempt(Vec3::ZERO, || Ok(unsafe { seen(character)? }.0.velocity()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn fidgets_character_ground(character: *const FidgetsCharacter) -> u64 {
    let ground = || Ok(unsafe { seen(character)? }.0.ground().map_or(0, |on| on.body.to_bits()));
    attempt(0, ground)
}
