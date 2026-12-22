//! Carries changes of entities into the world, steps it, and carries back what
//! moved.

use crate::{
    BodyOptions, Character, CharacterGround, CharacterState, Collider, Joint, Matter, Motion,
    NoInterpolation, Physics, RigidBody, Unwatched, Velocity, events::*,
};
use bevy::{
    ecs::{entity::EntityIndexSet, system::SystemParam},
    prelude::*,
    transform::helper::TransformHelper,
};
use fidgets::{Body, BodyKind, Event, Pose, Shape};

fn pose(transform: &GlobalTransform) -> Pose {
    let (_, rotation, translation) = transform.to_scale_rotation_translation();
    Pose::from_parts(translation, rotation)
}

fn complain(what: &str, entity: Entity, error: fidgets::Error) {
    warn!("the physics can't take the {what} of {entity}: {error}");
}

impl Physics {
    fn forget_body(&mut self, entity: Entity) {
        self.lone.remove(&entity);
        if let Some(body) = self.bodies.remove(&entity) {
            let _ = self.world.remove_body(body);
        }
    }

    fn forget_collider(&mut self, entity: Entity) {
        if let Some(collider) = self.colliders.remove(&entity) {
            // It may have gone with its body.
            let _ = self.world.remove_collider(collider);
        }
        if self.lone.contains_key(&entity) {
            self.forget_body(entity);
        }
    }

    /// Drop the names of what went, once its last events were told.
    fn forget_names(&mut self) {
        let world = &self.world;
        if self.body_names.len() > self.bodies.len() {
            self.body_names.retain(|&body, _| world.body(body).is_some());
        }
        if self.collider_names.len() > self.colliders.len() {
            self.collider_names.retain(|&collider, _| world.collider(collider).is_some());
        }
        if self.joint_names.len() > self.joints.len() {
            self.joint_names.retain(|&joint, _| world.joint(joint).is_some());
        }
    }
}

#[derive(SystemParam)]
pub(crate) struct Gone<'w, 's> {
    bodies: RemovedComponents<'w, 's, RigidBody>,
    colliders: RemovedComponents<'w, 's, Collider>,
    joints: RemovedComponents<'w, 's, Joint>,
    matter: RemovedComponents<'w, 's, Matter>,
    characters: RemovedComponents<'w, 's, Character>,
    options: RemovedComponents<'w, 's, BodyOptions>,
    parents: RemovedComponents<'w, 's, ChildOf>,
}

type NewCollider = Or<(Changed<Collider>, Changed<ChildOf>)>;

/// The entities on which something changed.
#[derive(SystemParam)]
pub(crate) struct Fresh<'w, 's> {
    kinds: Query<'w, 's, (Entity, &'static RigidBody), Changed<RigidBody>>,
    options: Query<'w, 's, (Entity, &'static BodyOptions), Changed<BodyOptions>>,
    colliders: Query<'w, 's, Entity, (With<Collider>, NewCollider)>,
    /// Parts of a body that moved on it.
    parts: Query<
        'w,
        's,
        Entity,
        (With<Collider>, Changed<Transform>, Without<RigidBody>, Without<Character>),
    >,
    joints: Query<'w, 's, (Entity, &'static Joint), Changed<Joint>>,
    matter: Query<'w, 's, (Entity, &'static Matter, Has<Unwatched>), Changed<Matter>>,
}

/// What there is.
#[derive(SystemParam)]
pub(crate) struct All<'w, 's> {
    bodies: Query<
        'w,
        's,
        (&'static RigidBody, Option<&'static BodyOptions>, Option<&'static Velocity>),
        Without<Character>,
    >,
    colliders: Query<'w, 's, &'static Collider>,
    children: Query<'w, 's, &'static Children>,
    parents: Query<'w, 's, &'static ChildOf>,
    places: TransformHelper<'w, 's>,
}

impl All<'_, '_> {
    /// The entity whose body a collider belongs to.
    fn owner(&self, collider: Entity) -> Option<Entity> {
        std::iter::once(collider)
            .chain(self.parents.iter_ancestors(collider))
            .find(|&entity| self.bodies.contains(entity))
    }

    fn place(&self, entity: Entity) -> GlobalTransform {
        self.places.compute_global_transform(entity).unwrap_or_default()
    }
}

/// Enter what is new or changed.
pub(crate) fn enter(
    mut physics: ResMut<Physics>,
    mut gone: Gone,
    fresh: Fresh,
    all: All,
    mut motions: Query<&mut Motion>,
) {
    let physics = &mut *physics;
    // Colliders that need another body, or their first one. Always in the same
    // order, so that a game that runs again does the same.
    let mut again = EntityIndexSet::default();
    for entity in gone.joints.read() {
        if let Some(joint) = physics.joints.remove(&entity) {
            let _ = physics.world.remove_joint(joint);
        }
    }
    for entity in gone.matter.read() {
        if let Some(matter) = physics.matter.remove(&entity) {
            let _ = physics.world.remove_matter(matter);
        }
    }
    for entity in gone.colliders.read() {
        if !all.colliders.contains(entity) {
            physics.forget_collider(entity);
        }
    }
    for entity in gone.characters.read() {
        if physics.characters.remove(&entity).is_some() {
            physics.forget_body(entity);
        }
    }
    let parts = |entity| std::iter::once(entity).chain(all.children.iter_descendants(entity));
    for entity in gone.bodies.read() {
        if !all.bodies.contains(entity) && !physics.characters.contains_key(&entity) {
            physics.forget_body(entity);
            again.extend(parts(entity));
        }
    }
    again.extend(gone.parents.read());

    // Bodies.
    for (entity, kind) in &fresh.kinds {
        let Ok((_, options, velocity)) = all.bodies.get(entity) else { continue };
        if let Some(body) =
            physics.bodies.get(&entity).filter(|_| !physics.lone.contains_key(&entity))
        {
            if let Err(error) = physics.world.set_kind(*body, (*kind).into()) {
                complain("body", entity, error);
            }
            continue;
        }
        // What stood alone or on a body further up may be a part of this one.
        physics.forget_body(entity);
        again.extend(parts(entity));
        let global = all.place(entity);
        let velocity = velocity.copied().unwrap_or_default();
        let mut desc = Body { kind: (*kind).into(), ..Body::default() }
            .pose(pose(&global))
            .velocity(velocity.linear)
            .spin(velocity.angular)
            .user_data(entity.to_bits());
        options.copied().unwrap_or_default().apply(&mut desc);
        let start = desc.pose;
        match physics.world.add_body(desc) {
            Ok(body) => {
                physics.bodies.insert(entity, body);
                physics.body_names.insert(body, entity);
                if let Ok(mut motion) = motions.get_mut(entity) {
                    *motion = Motion {
                        last: start,
                        now: start,
                        velocity,
                        scale: global.scale(),
                        body: Some(body),
                        ..Motion::default()
                    };
                }
            }
            Err(error) => complain("body", entity, error),
        }
    }
    let unset = gone.options.read().filter(|&entity| !fresh.options.contains(entity));
    let unset = unset.map(|entity| (entity, BodyOptions::default()));
    let set = fresh.options.iter().map(|(entity, options)| (entity, *options));
    for (entity, options) in unset.chain(set) {
        let Some(body) = physics.body_handle(entity) else { continue };
        let mut wanted = Body::default();
        options.apply(&mut wanted);
        if let Err(error) = physics.world.edit_body(body, |body| options.apply(body)) {
            complain("options", entity, error);
        }
    }

    // Colliders.
    again.extend(&fresh.colliders);
    again.extend(fresh.parts.iter().filter(|entity| {
        // Alone, it moves as a body does.
        !physics.lone.contains_key(entity)
    }));
    for entity in again {
        let Ok(collider) = all.colliders.get(entity) else { continue };
        physics.forget_collider(entity);
        let global = all.place(entity);
        let mut base = global;
        let owner = all.owner(entity);
        let body = match owner {
            Some(owner) => {
                base = all.place(owner);
                physics.body_handle(owner)
            }
            None => {
                let desc = Body::fixed().pose(pose(&global)).user_data(entity.to_bits());
                let body = physics.world.add_body(desc).ok();
                if let Some(body) = body {
                    physics.bodies.insert(entity, body);
                    physics.body_names.insert(body, entity);
                    physics.lone.insert(entity, global.scale());
                }
                body
            }
        };
        let Some(body) = body else { continue };
        let shape: Result<Shape, _> = collider.shape.scaled(global.scale());
        let added = shape.and_then(|shape| {
            let place = pose(&base).inverse() * pose(&global);
            physics.world.add_collider(body, collider.describe(shape, place, entity))
        });
        match added {
            Ok(collider) => {
                physics.colliders.insert(entity, collider);
                physics.collider_names.insert(collider, entity);
            }
            Err(error) => complain("collider", entity, error),
        }
    }

    for (entity, joint) in &fresh.joints {
        let same = |old: &fidgets::Joint| {
            old.bodies.map(|body| physics.body_name(body)) == joint.bodies
                && old.frames == joint.frames
                && old.collide == joint.collide
                && (old.break_force, old.break_torque) == (joint.break_force, joint.break_torque)
                && std::mem::discriminant(&old.kind) == std::mem::discriminant(&joint.kind)
        };
        let old = physics.joints.get(&entity).copied();
        if let Some(old) = old
            && physics.world.joint(old).is_some_and(same)
        {
            // It goes on as it is, only with another motor or other limits.
            if let Err(error) = physics.world.set_joint(old, joint.kind) {
                complain("joint", entity, error);
            }
            continue;
        }
        if let Some(old) = physics.joints.remove(&entity) {
            let _ = physics.world.remove_joint(old);
        }
        let [Some(a), Some(b)] = joint.bodies.map(|body| physics.body_handle(body)) else {
            warn!("the joint {entity} is between entities that have no bodies");
            continue;
        };
        let mut desc = fidgets::Joint::new(joint.kind, [a, b], joint.frames).collide(joint.collide);
        (desc.break_force, desc.break_torque) = (joint.break_force, joint.break_torque);
        match physics.world.add_joint(desc) {
            Ok(joint) => {
                physics.joints.insert(entity, joint);
                physics.joint_names.insert(joint, entity);
            }
            Err(error) => complain("joint", entity, error),
        }
    }

    for (entity, matter, unwatched) in &fresh.matter {
        if let Some(old) = physics.matter.remove(&entity) {
            let _ = physics.world.remove_matter(old);
        }
        let global = all.place(entity);
        let place = |points: &[Vec3]| -> Vec<Vec3> {
            points.iter().map(|&point| global.transform_point(point)).collect()
        };
        let added = match matter {
            Matter::Grains(grains, points) => physics.world.add_grains(*grains, &place(points)),
            Matter::Slime(slime, points) => physics.world.add_slime(*slime, &place(points)),
            Matter::Soft(soft) => {
                let soft = fidgets::Soft { nodes: place(&soft.nodes), ..(**soft).clone() };
                physics.world.add_soft(&soft)
            }
        };
        match added {
            Ok(matter) => {
                physics.matter.insert(entity, matter);
                #[cfg(not(feature = "render"))]
                let _ = unwatched;
                #[cfg(feature = "render")]
                if unwatched {
                    let _ = physics.world.watch_points(matter, false);
                }
            }
            Err(error) => complain("matter", entity, error),
        }
    }
}

type MaybeMoved = Or<(Changed<Transform>, With<ChildOf>)>;

/// Take over the poses and velocities that somebody changed.
pub(crate) fn follow_transforms(
    mut physics: ResMut<Physics>,
    time: Res<Time>,
    mut bodies: Query<
        (Entity, &Transform, &mut Motion, &RigidBody, Has<ChildOf>),
        (MaybeMoved, Without<Character>),
    >,
    lone: Query<Entity, (With<Collider>, Changed<Transform>, Without<RigidBody>)>,
    places: TransformHelper,
    parts: Query<&Children>,
    mut colliders: Query<&mut Collider>,
) {
    let physics = &mut *physics;
    for (entity, transform, mut motion, kind, child) in &mut bodies {
        let Some(body) = motion.body else { continue };
        let written = motion.written.is_none_or(|written| written == *transform);
        // What hangs on something else may move along with it. Bodies that
        // move by forces don't.
        let carried = child && *kind != RigidBody::Dynamic;
        if written && !motion.moved && !carried {
            continue;
        }
        let Ok(global) = places.compute_global_transform(entity) else { continue };
        let there = pose(&global);
        (motion.moved, motion.written) = (false, Some(*transform));
        if global.scale().distance(motion.scale) > 1.0e-5 * motion.scale.length() {
            motion.scale = global.scale();
            // The shapes have to be made anew.
            for part in std::iter::once(entity).chain(parts.iter_descendants(entity)) {
                if let Ok(mut collider) = colliders.get_mut(part) {
                    collider.set_changed();
                }
            }
        }
        let old = physics.world.body(body).map_or(motion.now, |body| body.pose());
        let still = there.translation.distance(old.translation) < 1.0e-6
            && there.rotation.dot(old.rotation).abs() > 1.0 - 1.0e-7;
        if still {
            continue;
        }
        let done = if *kind == RigidBody::Kinematic {
            motion.led = true;
            physics.world.move_to(body, there, time.delta_secs())
        } else {
            (motion.last, motion.now) = (there, there);
            motion.jumped = physics.steps + 1;
            physics.world.set_pose(body, there)
        };
        if let Err(error) = done {
            complain("transform", entity, error);
        }
    }
    for entity in &lone {
        if let Some(&scale) = physics.lone.get(&entity)
            && let Some(body) = physics.body_handle(entity)
            && let Ok(global) = places.compute_global_transform(entity)
        {
            if global.scale().distance(scale) > 1.0e-5 * scale.length()
                && let Ok(mut collider) = colliders.get_mut(entity)
            {
                collider.set_changed();
            }
            let _ = physics.world.set_pose(body, pose(&global));
        }
    }
}

pub(crate) fn follow_velocities(
    mut physics: ResMut<Physics>,
    mut bodies: Query<(&Velocity, &mut Motion), Changed<Velocity>>,
) {
    for (velocity, mut motion) in &mut bodies {
        if *velocity == motion.velocity {
            continue;
        }
        if let Some(body) = motion.body
            && physics.world.set_velocity(body, velocity.linear, velocity.angular).is_ok()
        {
            motion.velocity = *velocity;
            motion.led = false;
        }
    }
}

/// Move the characters, before the rest of the world.
pub(crate) fn walk(
    mut physics: ResMut<Physics>,
    time: Res<Time>,
    mut characters: Query<(
        Entity,
        Ref<Transform>,
        &mut Character,
        &mut CharacterState,
        &mut Motion,
    )>,
    places: TransformHelper,
) {
    let physics = &mut *physics;
    for (entity, transform, mut character, mut state, mut motion) in &mut characters {
        let there = || places.compute_global_transform(entity).map(|global| pose(&global));
        if !physics.characters.contains_key(&entity) {
            let Ok(there) = there() else { continue };
            match add_character(physics, entity, &character, there) {
                Ok(body) => {
                    let there = Pose::from_translation(there.translation);
                    let body = Some(body);
                    *motion = Motion { last: there, now: there, body, ..Motion::default() };
                }
                Err(error) => {
                    complain("character", entity, error);
                    continue;
                }
            }
        }
        let Some(mover) = physics.characters.get_mut(&entity) else { continue };
        let jumped = motion.written.is_some_and(|old| old.translation != transform.translation);
        if (jumped || motion.moved)
            && let Ok(there) = there()
        {
            (motion.moved, motion.written) = (false, Some(*transform));
            let there = Pose::from_translation(there.translation);
            (motion.last, motion.now) = (there, there);
            let _ = mover.set_position(there.translation);
            if let Some(body) = motion.body {
                let turn = physics.world.body(body).map_or(Quat::IDENTITY, |b| b.pose().rotation);
                let _ = physics.world.set_pose(body, Pose::from_parts(there.translation, turn));
            }
        }
        if let Some(speed) = character.bypass_change_detection().jump.take() {
            mover.jump(speed);
        }
        let seen = fidgets::QueryFilter { filter: character.filter, ..default() };
        let walk = character.walk;
        if let Err(error) = mover.step(&mut physics.world, walk, time.delta_secs(), &seen) {
            complain("character", entity, error);
        }
        let mover = &physics.characters[&entity];
        let ground = mover.ground().map(|ground| CharacterGround {
            body: physics.body_name(ground.body),
            normal: ground.normal,
            point: ground.point,
            velocity: ground.velocity,
        });
        let new = CharacterState { velocity: mover.velocity(), ground };
        state.set_if_neq(new);
        motion.last = motion.now;
        motion.now = Pose::from_translation(mover.position());
    }
}

/// With a kinematic body, so that others notice it.
fn add_character(
    physics: &mut Physics,
    entity: Entity,
    character: &Character,
    there: Pose,
) -> Result<fidgets::BodyHandle, fidgets::Error> {
    let mut mover = fidgets::Character::new(character.settings.clone(), there.translation)?;
    let settings = mover.settings();
    let turn = Quat::from_rotation_arc(Vec3::Y, settings.up);
    let shape = Shape::capsule(settings.half_length, settings.radius)?;
    let pose = Pose::from_parts(there.translation, turn);
    let body = Body::kinematic().pose(pose).user_data(entity.to_bits());
    let body = physics.world.add_body(body)?;
    let collider = fidgets::Collider::new(shape).filter(character.filter);
    let collider = physics.world.add_collider(body, collider.user_data(entity.to_bits()))?;
    mover.attach(Some(body));
    physics.characters.insert(entity, mover);
    physics.bodies.insert(entity, body);
    physics.body_names.insert(body, entity);
    physics.collider_names.insert(collider, entity);
    Ok(body)
}

#[derive(SystemParam)]
pub(crate) struct Told<'w> {
    began: MessageWriter<'w, ContactBegan>,
    stayed: MessageWriter<'w, ContactStayed>,
    ended: MessageWriter<'w, ContactEnded>,
    entered: MessageWriter<'w, SensorEntered>,
    left: MessageWriter<'w, SensorLeft>,
    broke: MessageWriter<'w, JointBroke>,
}

/// Move the world on, and tell what happened.
pub(crate) fn step(
    mut commands: Commands,
    mut physics: ResMut<Physics>,
    time: Res<Time>,
    mut told: Told,
) {
    let physics = &mut *physics;
    if let Err(error) = physics.world.step(time.delta_secs()) {
        error!("the physics didn't step: {error}");
        return;
    }
    physics.steps = physics.steps.wrapping_add(1);
    let bodies = |bodies: [_; 2]| bodies.map(|body| physics.body_name(body));
    let colliders = |colliders: [_; 2]| colliders.map(|collider| physics.collider_name(collider));
    let contact = |report: &fidgets::ContactReport| Contact {
        colliders: colliders(report.colliders),
        bodies: bodies(report.bodies),
        point: report.point,
        normal: report.normal,
        impulse: report.impulse,
    };
    let mut broken = Vec::new();
    for event in physics.world.events() {
        match event {
            Event::ContactBegan(report) => _ = told.began.write(ContactBegan(contact(report))),
            Event::ContactStayed(report) => _ = told.stayed.write(ContactStayed(contact(report))),
            Event::ContactEnded { colliders: them, bodies: whose } => {
                let (colliders, bodies) = (colliders(*them), bodies(*whose));
                told.ended.write(ContactEnded { colliders, bodies });
            }
            Event::SensorEntered { sensor, other, body } => {
                let [sensor, other] = colliders([*sensor, *other]);
                let body = physics.body_name(*body);
                told.entered.write(SensorEntered { sensor, other, body });
            }
            Event::SensorLeft { sensor, other, body } => {
                let [sensor, other] = colliders([*sensor, *other]);
                let body = physics.body_name(*body);
                told.left.write(SensorLeft { sensor, other, body });
            }
            Event::JointBroke { joint, bodies: whose, force, torque } => {
                let Some(&entity) = physics.joint_names.get(joint) else { continue };
                broken.push(entity);
                let bodies = bodies(*whose);
                let (force, torque) = (*force, *torque);
                told.broke.write(JointBroke { joint: entity, bodies, force, torque });
            }
            _ => {}
        }
    }
    for entity in broken {
        physics.joints.remove(&entity);
        commands.entity(entity).try_despawn();
    }
    physics.forget_names();
}

/// Take over where the bodies are now.
pub(crate) fn follow_bodies(
    physics: Res<Physics>,
    mut bodies: Query<(&mut Motion, Option<&mut Velocity>), Without<Character>>,
) {
    let world = &physics.world;
    bodies.par_iter_mut().for_each(|(mut motion, velocity)| {
        let motion = motion.bypass_change_detection();
        let Some(body) = motion.body.and_then(|body| world.body(body)) else { return };
        if body.kind() != BodyKind::Fixed {
            (motion.last, motion.now) = (motion.now, body.pose());
        }
        if let Some(mut velocity) = velocity {
            let now = Velocity { linear: body.velocity(), angular: body.spin() };
            motion.velocity = now;
            velocity.set_if_neq(now);
        }
    });
}

/// A kinematic body that was led somewhere stays there.
pub(crate) fn stop_led_bodies(mut physics: ResMut<Physics>, mut bodies: Query<&mut Motion>) {
    for mut motion in &mut bodies {
        if motion.led
            && let Some(body) = motion.body
        {
            motion.led = false;
            let _ = physics.world.set_velocity(body, Vec3::ZERO, Vec3::ZERO);
        }
    }
}

type Drawn = (
    Entity,
    &'static mut Transform,
    &'static mut Motion,
    Has<ChildOf>,
    Has<NoInterpolation>,
    Has<Character>,
);

/// Before the fixed steps of a frame, put everything where the last one left
/// it, so that they don't see the poses in between.
pub(crate) fn restore(
    fixed: Res<Time<Fixed>>,
    time: Res<Time<Virtual>>,
    bodies: Query<Drawn>,
    parents: Query<&ChildOf>,
    places: Query<&GlobalTransform>,
) {
    if fixed.overstep() + time.delta() >= fixed.timestep() {
        write(bodies, &parents, &places, 1.0);
    }
}

/// After them, draw everything between the last two.
pub(crate) fn interpolate(
    fixed: Res<Time<Fixed>>,
    bodies: Query<Drawn>,
    parents: Query<&ChildOf>,
    places: Query<&GlobalTransform>,
) {
    write(bodies, &parents, &places, fixed.overstep_fraction());
}

fn write(
    mut bodies: Query<Drawn>,
    parents: &Query<&ChildOf>,
    places: &Query<&GlobalTransform>,
    part: f32,
) {
    bodies.par_iter_mut().for_each(|(entity, mut transform, mut motion, child, sharp, walks)| {
        let motion = motion.bypass_change_detection();
        if motion.body.is_none() || motion.moved {
            return;
        }
        if motion.written.is_some_and(|written| {
            written.translation != transform.translation
                || !walks && written.rotation != transform.rotation
                || written.scale != transform.scale
        }) {
            // This was somebody else, and counts from the next step on.
            motion.moved = true;
            return;
        }
        // Nearly everything rests, in most games.
        let rests = !child
            && motion.last == motion.now
            && motion.written.is_some_and(|written| {
                written.translation == motion.now.translation
                    && (walks || written.rotation == motion.now.rotation)
            });
        if rests {
            return;
        }
        let mut pose = if sharp { motion.now } else { motion.between(part) };
        if child
            && let Ok(parent) = parents.get(entity)
            && let Ok(place) = places.get(parent.parent())
        {
            let (scale, rotation, translation) = place.to_scale_rotation_translation();
            let turned = rotation.inverse() * (pose.translation - translation);
            pose = Pose::from_parts(turned / scale, rotation.inverse() * pose.rotation);
        }
        let rotation = if walks { transform.rotation } else { pose.rotation };
        let new = Transform { translation: pose.translation, rotation, ..*transform };
        if new != *transform {
            *transform = new;
        }
        motion.written = Some(new);
    });
}
