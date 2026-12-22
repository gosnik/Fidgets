//! Moves a character through a world.

use crate::{
    BodyHandle, BodyKind, BodyRef, Error, Mat3, Pose, QueryFilter, Shape, ShapeHit, Vec3, World,
};

/// Moves shorter than this are done, in m.
const TINY: f32 = 1.0e-5;

/// How fast loose ground can change the speed of who stands on it, in m/s².
const GRIP: f32 = 30.0;

/// How fast it leans on what doesn't yield, per second.
const LEAN: f32 = 10.0;

/// How often a move may change its direction.
const TURNS: usize = 6;

/// How a [`Character`] moves.
#[derive(Clone, Debug)]
pub struct CharacterSettings {
    /// The capsule: half the length between the centers of its ends, and its
    /// radius.
    pub half_length: f32,
    pub radius: f32,
    /// Away from the ground. Gravity pulls along it.
    pub up: Vec3,
    /// The steepest slope to walk on, in radians.
    pub steepest: f32,
    /// The highest step to climb, and to walk down without falling.
    pub step_height: f32,
    /// The gap that the character keeps to everything.
    pub skin: f32,
    /// In kg. It rests on bodies with this, and hits them with it.
    pub mass: f32,
    /// The strongest push against bodies in the way, in N.
    pub strength: f32,
}

impl Default for CharacterSettings {
    fn default() -> Self {
        Self {
            half_length: 0.55,
            radius: 0.35,
            up: Vec3::Y,
            steepest: 50.0f32.to_radians(),
            step_height: 0.35,
            skin: 0.02,
            mass: 80.0,
            strength: 800.0,
        }
    }
}

/// What a character stands on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ground {
    pub body: BodyHandle,
    pub normal: Vec3,
    pub point: Vec3,
    /// How the ground moves there.
    pub velocity: Vec3,
}

/// A capsule that walks, climbs steps, falls and jumps. It is not a body, and
/// only what you tell it and the world around it move it.
///
/// ```
/// use fidgets::{Body, Character, CharacterSettings, Collider, Settings, Shape, Vec3, World};
///
/// let mut world = World::new(Settings::default())?;
/// let ground = world.add_body(Body::fixed())?;
/// world.add_collider(ground, Collider::new(Shape::half_space(Vec3::Y)?))?;
/// let mut character = Character::new(CharacterSettings::default(), Vec3::new(0.0, 1.0, 0.0))?;
/// for _ in 0..60 {
///     character.step(&mut world, Vec3::new(2.0, 0.0, 0.0), 1.0 / 60.0, &Default::default())?;
///     world.step(1.0 / 60.0)?;
/// }
/// assert!(character.ground().is_some());
/// assert!((character.position().x - 2.0).abs() < 0.01);
/// # Ok::<(), fidgets::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Character {
    settings: CharacterSettings,
    shape: Shape,
    position: Vec3,
    /// Speed along `up` in the air.
    rise: f32,
    /// The velocity of the ground it left, in the air.
    drift: Vec3,
    ground: Option<Ground>,
    /// Where the ground's body should be after the step.
    ground_pose: Pose,
    /// Where on the ground it stands, as seen from the body.
    foot: Vec3,
    jump: Option<f32>,
    velocity: Vec3,
    body: Option<BodyHandle>,
    /// How hard it leaned on what was in the way in the last step.
    leaned: Vec<(BodyHandle, f32)>,
    /// How fast the ground takes it along.
    riding: Vec3,
    /// What share of its weight was on the ground, and which one.
    weighed: Option<(BodyHandle, f32)>,
}

impl Character {
    /// `position` is the center of the capsule.
    pub fn new(settings: CharacterSettings, position: Vec3) -> Result<Self, Error> {
        let up = settings.up.try_normalize().filter(|_| position.is_finite());
        let up = up.ok_or(Error::InvalidInput("a character needs a direction and a place"))?;
        let settings = CharacterSettings { up, ..settings };
        let nonnegative = |value: f32| value.is_finite() && value >= 0.0;
        let valid = [settings.step_height, settings.strength].into_iter().all(nonnegative)
            && settings.mass.is_finite()
            && settings.mass > 0.0
            && (0.0..1.57).contains(&settings.steepest)
            && settings.skin > 0.0
            && settings.skin < settings.radius;
        if !valid {
            return Err(Error::InvalidInput("invalid character"));
        }
        // Capsules are built along Y.
        let shape = Shape::capsule(settings.half_length, settings.radius)?;
        Ok(Self {
            settings,
            shape,
            position,
            rise: 0.0,
            drift: Vec3::ZERO,
            ground: None,
            ground_pose: Pose::IDENTITY,
            foot: Vec3::ZERO,
            jump: None,
            velocity: Vec3::ZERO,
            body: None,
            leaned: Vec::new(),
            riding: Vec3::ZERO,
            weighed: None,
        })
    }

    pub fn settings(&self) -> &CharacterSettings {
        &self.settings
    }

    pub fn position(&self) -> Vec3 {
        self.position
    }

    /// How much of a way the ground takes it along, with `more` in addition to
    /// what it already did in this step. Loose bodies that tumble below its
    /// feet can't fling it, since friction only gives it so much speed.
    fn ride(&mut self, way: Vec3, more: bool, ground: &BodyRef, dt: f32) -> Vec3 {
        let wanted = way / dt + if more { self.riding } else { Vec3::ZERO };
        let mut speed = wanted;
        if ground.kind() == BodyKind::Dynamic {
            // What is heavy enough takes anyone along.
            let grip = GRIP * (ground.mass() / self.settings.mass).max(1.0);
            speed = self.riding + (wanted - self.riding).clamp_length_max(grip * dt);
        }
        let way = (speed - if more { self.riding } else { Vec3::ZERO }) * dt;
        self.riding = speed;
        way
    }

    /// Put the character somewhere else.
    pub fn set_position(&mut self, position: Vec3) -> Result<(), Error> {
        if !position.is_finite() {
            return Err(Error::InvalidInput("a position is not finite"));
        }
        (self.position, self.ground, self.rise, self.drift) = (position, None, 0.0, Vec3::ZERO);
        Ok(())
    }

    /// How far it really got in the last step, per second.
    pub fn velocity(&self) -> Vec3 {
        self.velocity
    }

    /// What it stands on, unless it is in the air or on a slope that is too
    /// steep.
    pub fn ground(&self) -> Option<&Ground> {
        self.ground.as_ref()
    }

    /// Leave the ground in the next step, with this speed. Does nothing in
    /// the air.
    pub fn jump(&mut self, speed: f32) {
        if self.ground.is_some() && speed.is_finite() && speed > 0.0 {
            self.jump = Some(speed);
        }
    }

    /// Let a kinematic body follow the character, so that others bump into
    /// it. The character doesn't see this body.
    pub fn attach(&mut self, body: Option<BodyHandle>) {
        self.body = body;
    }

    fn pose(&self, position: Vec3) -> Pose {
        let turn = crate::Quat::from_rotation_arc(Vec3::Y, self.settings.up);
        Pose::from_parts(position, turn)
    }

    fn is_walkable(&self, normal: Vec3) -> bool {
        normal.dot(self.settings.up) >= self.settings.steepest.cos() - 1.0e-4
    }

    /// The first thing in the way, and how far it is until the gap is left.
    /// What the character only passes along is not in the way, and must not
    /// hide what is.
    fn cast(&self, world: &World, from: Vec3, way: Vec3, filter: &QueryFilter) -> Option<ShapeHit> {
        let length = way.length();
        if length < TINY {
            return None;
        }
        // Look ahead as far as it takes to stop with a gap on a slanted wall.
        let ahead = length + 4.0 * self.settings.skin;
        let direction = way / length;
        let mut first: Option<ShapeHit> = None;
        world.cast_at_parts(&self.shape, self.pose(from), direction, ahead, filter, |hit| {
            let toward = -hit.normal.dot(direction);
            let distance = hit.distance - self.settings.skin / toward.max(0.25);
            let limit = first.map_or(length, |first| first.distance);
            if toward > 1.0e-4 && distance < limit {
                first = Some(ShapeHit { distance, ..hit });
            }
        });
        first
    }

    /// The normal to walk by. At the edge of a step the capsule touches with
    /// its round side, though the step itself is flat.
    fn foothold(&self, world: &World, hit: &ShapeHit, filter: &QueryFilter) -> Option<Vec3> {
        if self.is_walkable(hit.normal) {
            return Some(hit.normal);
        }
        let up = self.settings.up;
        let inward = -hit.normal.reject_from_normalized(up).normalize_or_zero();
        let above = hit.point + 0.02 * inward + 0.05 * up;
        let found = world.cast_ray(above, -up, 0.1, filter).ok()??;
        (found.distance > 0.0 && found.body == hit.body && self.is_walkable(found.normal))
            .then_some(found.normal)
    }

    /// Get out of whatever came into the capsule.
    fn escape(&mut self, world: &World, filter: &QueryFilter) {
        for _ in 0..8 {
            let mut hits = Vec::new();
            let skin = self.settings.skin;
            world.nearby(&self.shape, self.pose(self.position), skin, filter, |hit| hits.push(hit));
            let mut shift = Vec3::ZERO;
            for hit in hits {
                // What an earlier one moved counts for the later ones.
                let missing = 0.5 * skin - hit.distance - shift.dot(hit.normal);
                if missing > 0.0 {
                    shift += missing * hit.normal;
                }
            }
            if shift.length() < TINY {
                break;
            }
            self.position += shift;
        }
    }

    /// Move the character by `walk`, a velocity across `up`, and by gravity.
    /// Call it once before each step of the world, with the same `dt`.
    pub fn step(
        &mut self,
        world: &mut World,
        walk: Vec3,
        dt: f32,
        filter: &QueryFilter,
    ) -> Result<(), Error> {
        if !(walk.is_finite() && dt.is_finite() && dt > 0.0 && dt <= 1.0) {
            return Err(Error::InvalidInput("invalid walk"));
        }
        let up = self.settings.up;
        let walk = walk.reject_from_normalized(up);
        let own = self.body;
        let accept = |name| {
            filter.accept.is_none_or(|accept| accept(name))
                && (own.is_none() || world.collider_body(name) != own)
        };
        let filter = QueryFilter { accept: Some(&accept), ..*filter };
        let start = self.position;
        let mut pushes = Vec::new();

        // The ground may not have moved as foreseen.
        let old_ground = self.ground.take();
        if let Some(ground) = old_ground
            && let Some(body) = world.body(ground.body)
        {
            let carried = body.pose() * self.foot - self.ground_pose * self.foot;
            let carried = self.ride(carried, true, &body, dt);
            if carried.length() > TINY {
                self.slide(world, carried, false, &filter, &mut Vec::new())?;
            }
        }

        let gravity = world.settings().gravity.dot(up);
        let jump = self.jump.take().filter(|_| old_ground.is_some());
        let walks = old_ground.is_some() && jump.is_none();
        let way = match old_ground {
            Some(ground) if walks => {
                // As fast across a slope as on flat ground.
                let along = walk * dt;
                along - up * (along.dot(ground.normal) / ground.normal.dot(up).max(0.1))
            }
            _ => {
                if let Some(speed) = jump {
                    let ground = self.riding;
                    self.rise = speed + ground.dot(up).max(0.0);
                    self.drift = ground.reject_from_normalized(up);
                }
                let before = self.rise;
                self.rise += gravity * dt;
                (walk + self.drift) * dt + up * (0.5 * (before + self.rise) * dt)
            }
        };
        let rising = way.dot(up) > 0.0 && !walks;
        let blocked = self.slide(world, way, walks, &filter, &mut pushes)?;
        if rising && blocked.iter().any(|normal| normal.dot(up) < -0.1) {
            self.rise = self.rise.min(0.0);
        }

        let flown = !walks && self.drift != Vec3::ZERO;
        // Find the ground, and stay on it down steps and slopes.
        if self.rise <= 0.0 || walks {
            let skin = self.settings.skin;
            let far = if walks { self.settings.step_height } else { 0.0 } + 2.0 * skin;
            if let Some(hit) = self.cast(world, self.position, -far * up, &filter)
                && let Some(normal) = self.foothold(world, &hit, &filter)
            {
                // Also up again, or rounding would let it sink bit by bit.
                self.position -= hit.distance.max(-skin) * up;
                let body = world.body(hit.body).ok_or(Error::Stale)?;
                let velocity = body.velocity_at(hit.point);

                self.ground = Some(Ground { body: hit.body, normal, point: hit.point, velocity });
                (self.rise, self.drift) = (0.0, Vec3::ZERO);
            } else if walks && old_ground.is_some() {
                // Over an edge it keeps what the ground gave it.
                (self.rise, self.drift) = (0.0, self.riding.reject_from_normalized(up));
            }
        }

        // Casts can miss what they only just graze.
        self.escape(world, &filter);
        if let Some(ground) = self.ground
            && let Some(body) = world.body(ground.body)
        {
            // Along with the ground to where the step brings it, though not
            // against the ground itself, which is still there.
            self.ground_pose = pose_after(&body, dt);
            // It stands upright on ground that tilts, and goes where its foot
            // does.
            self.foot = body.pose().inverse() * ground.point;
            let carried = self.ground_pose * self.foot - ground.point;
            // One that just landed already flew as far sideways.
            let carried = if flown { carried.dot(up) * up } else { carried };
            let carried = self.ride(carried, false, &body, dt);
            let accept = |name| accept(name) && world.collider_body(name) != Some(ground.body);
            let others = QueryFilter { accept: Some(&accept), ..filter };
            self.slide(world, carried, false, &others, &mut Vec::new())?;
        }
        self.velocity = (self.position - start) / dt;
        let position = self.position;
        let leaned = std::mem::take(&mut self.leaned);
        for push in pushes {
            self.push(world, walk, dt, &push, &leaned)?;
        }
        if let Some(ground) = self.ground {
            // It weighs on what it stands on.
            let weight = self.settings.mass * gravity * up;
            let held = self.weighed.filter(|(body, _)| *body == ground.body);
            let share = share_of(world, weight, dt, &ground, held.map_or(0.0, |(_, share)| share));
            self.weighed = Some((ground.body, share));
            press(world, ground.body, share * weight, ground.point)?;
        } else {
            (self.weighed, self.riding) = (None, self.drift);
        }
        if let Some(body) = self.body {
            world.move_to(body, self.pose(position), dt)?;
        }
        Ok(())
    }

    /// Push a body that is in the way, up to the speed of the character. If
    /// something holds the body back, lean on it more and more.
    fn push(
        &mut self,
        world: &mut World,
        walk: Vec3,
        dt: f32,
        hit: &ShapeHit,
        leaned: &[(BodyHandle, f32)],
    ) -> Result<(), Error> {
        let Some(body) = world.body(hit.body).filter(|body| body.kind() == BodyKind::Dynamic)
        else {
            return Ok(());
        };
        let Some(into) = (-hit.normal.reject_from_normalized(self.settings.up)).try_normalize()
        else {
            return Ok(());
        };
        let strength = self.settings.strength;
        let faster = (walk - body.velocity_at(hit.point)).dot(into);
        let mass = 1.0 / (1.0 / self.settings.mass + 1.0 / body.mass());
        // What would bring the body alone up to speed at once.
        let needed = faster * mass / dt;
        let before = leaned.iter().find(|(name, _)| *name == hit.body).map_or(0.0, |(_, by)| *by);
        let force = (before + needed).clamp(0.0, strength);
        if self.leaned.iter().all(|(name, _)| *name != hit.body) {
            let by = (before + needed * (LEAN * dt).min(1.0)).clamp(0.0, strength);
            self.leaned.push((hit.body, by));
        }
        if force > 0.0 {
            press(world, hit.body, force * into, hit.point)?;
        }
        Ok(())
    }

    /// Move, and turn along what is in the way. Returns the normals of what
    /// it met.
    fn slide(
        &mut self,
        world: &World,
        way: Vec3,
        walks: bool,
        filter: &QueryFilter,
        pushes: &mut Vec<ShapeHit>,
    ) -> Result<Vec<Vec3>, Error> {
        let up = self.settings.up;
        let mut left = way;
        let mut met: Vec<Vec3> = Vec::new();
        for _ in 0..TURNS {
            if left.length() < TINY {
                break;
            }
            let Some(hit) = self.cast(world, self.position, left, filter) else {
                self.position += left;
                break;
            };
            let direction = left.normalize();
            let free = hit.distance.max(0.0);
            self.position += free * direction;
            left -= free * direction;
            let walkable = self.is_walkable(hit.normal);
            if walks && !walkable && self.climb(world, left, filter)? {
                break;
            }
            pushes.push(hit);
            let mut normal = hit.normal;
            if walks && !walkable && normal.dot(up) > 0.0 {
                // A steep slope is a wall to those who walk.
                normal = normal.reject_from_normalized(up).normalize_or(normal);
            }
            met.push(normal);
            // The way that is left must not lead into anything it met.
            let blocked = |way: Vec3| met.iter().any(|normal| way.dot(*normal) < -TINY * 0.1);
            let mut next = left - left.dot(normal) * normal;
            if walks && walkable {
                // Uphill at the same speed.
                let flat = left.reject_from_normalized(up);
                next = flat - up * (flat.dot(normal) / normal.dot(up));
            }
            if blocked(next) {
                next = met
                    .iter()
                    .filter_map(|other| normal.cross(*other).try_normalize())
                    .map(|crease| left.dot(crease) * crease)
                    .find(|way| !blocked(*way))
                    .unwrap_or(Vec3::ZERO);
            }
            // Never back, or it would tremble in corners.
            if next.dot(way) <= 0.0 {
                break;
            }
            left = next;
        }
        Ok(met)
    }

    /// Go up a step, forward, and down onto it.
    fn climb(&mut self, world: &World, left: Vec3, filter: &QueryFilter) -> Result<bool, Error> {
        let up = self.settings.up;
        let height = self.settings.step_height;
        let flat = left.reject_from_normalized(up);
        if height <= 0.0 || flat.length() < TINY {
            return Ok(false);
        }
        let rise = self.cast(world, self.position, height * up, filter);
        let rise = rise.map_or(height, |hit| hit.distance.max(0.0));
        let raised = self.position + rise * up;
        if self.cast(world, raised, flat, filter).is_some() {
            return Ok(false);
        }
        let ahead = raised + flat;
        let Some(floor) = self.cast(world, ahead, -rise * up, filter) else { return Ok(false) };
        if floor.distance >= rise - TINY || self.foothold(world, &floor, filter).is_none() {
            return Ok(false);
        }
        self.position = ahead - floor.distance.max(0.0) * up;
        Ok(true)
    }
}

/// A force for the whole of the next step. A sudden impulse instead would move
/// heavy bodies a little before friction stops them.
fn press(world: &mut World, body: BodyHandle, force: Vec3, point: Vec3) -> Result<(), Error> {
    let Some(state) = world.body(body).filter(|body| body.kind() == BodyKind::Dynamic) else {
        return Ok(());
    };
    let arm = point - state.center_of_mass();
    world.apply_force(body, force, arm.cross(force))
}

/// How much of a weight the ground can take. A light body with nothing below it
/// would shoot away, whereas a foot can't press on what falls faster than
/// itself. So this starts with what lets the point fall along with it, and
/// more than doubles in each step that holds.
fn share_of(world: &World, weight: Vec3, dt: f32, ground: &Ground, before: f32) -> f32 {
    let force = weight.length();
    let Some(body) = world.body(ground.body).filter(|body| body.kind() == BodyKind::Dynamic) else {
        return 1.0;
    };
    let Some(down) = weight.try_normalize() else { return 1.0 };
    let arm = (ground.point - body.center_of_mass()).cross(down);
    let turn = Mat3::from_quat(body.pose().rotation);
    let spin = turn * (body.inertia().inverse() * (turn.transpose() * arm));
    let mass = 1.0 / (1.0 / body.mass() + arm.dot(spin)).max(f32::MIN_POSITIVE);
    // As fast as it falls itself in this step and the last one.
    let fall = world.settings().gravity.length() * dt;
    let left = 2.0 * fall - body.velocity_at(ground.point).dot(down);
    if left <= 0.0 {
        return 0.0;
    }
    (2.0 * before + left * mass / (force * dt)).min(1.0)
}

/// Where a body gets if nothing changes its velocity.
fn pose_after(body: &BodyRef, dt: f32) -> Pose {
    let pose = body.pose();
    let center = body.center_of_mass();
    let turn = crate::Quat::from_scaled_axis(dt * body.spin());
    let arm = pose.translation - center;
    Pose::from_parts(center + dt * body.velocity() + turn * arm, (turn * pose.rotation).normalize())
}
