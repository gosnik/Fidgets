//! Lines that show what the physics sees.

use crate::{Collider, Motion, Physics};
use bevy::{color::palettes::css, prelude::*};
use fidgets::{BodyHandle, BodyKind, JointKind, Pose, parry3d::shape::TypedShape};

/// Draws colliders, joints and contacts as lines, once you enable it:
///
/// ```no_run
/// # use bevy::prelude::*;
/// # use bevy_fidgets::PhysicsGizmos;
/// fn show(mut gizmos: ResMut<GizmoConfigStore>) {
///     gizmos.config_mut::<PhysicsGizmos>().0.enabled = true;
/// }
/// ```
///
/// Bodies on the GPU are shown where the CPU knows them, some steps late.
#[derive(Reflect, Clone, Debug, GizmoConfigGroup)]
#[reflect(Default)]
pub struct PhysicsGizmos {
    /// Bodies that move, by their processor.
    pub on_cpu: Option<Color>,
    pub on_gpu: Option<Color>,
    pub sleeping: Option<Color>,
    pub kinematic: Option<Color>,
    /// What stands still.
    pub fixed: Option<Color>,
    pub sensors: Option<Color>,
    /// From the center of mass of each body to its anchor, and the axis.
    pub joints: Option<Color>,
    /// Where bodies touch.
    pub contacts: Option<Color>,
    /// In meters for each N·s, along the normal of a contact.
    pub push: f32,
}

impl Default for PhysicsGizmos {
    fn default() -> Self {
        let color = |color: Srgba| Some(color.into());
        Self {
            on_cpu: color(css::LIMEGREEN),
            on_gpu: color(css::MEDIUM_ORCHID),
            sleeping: color(css::GRAY),
            kinematic: color(css::DEEP_SKY_BLUE),
            fixed: color(css::SLATE_GRAY),
            sensors: color(css::GOLD),
            joints: color(css::ORANGE),
            contacts: color(css::RED),
            push: 0.02,
        }
    }
}

pub(crate) fn build(app: &mut App) {
    let off = GizmoConfig { enabled: false, depth_bias: -0.02, ..default() };
    app.insert_gizmo_config(PhysicsGizmos::default(), off).add_systems(
        PostUpdate,
        draw.after(TransformSystems::Propagate)
            .run_if(|store: Res<GizmoConfigStore>| store.config::<PhysicsGizmos>().0.enabled),
    );
}

fn draw(
    mut gizmos: Gizmos<PhysicsGizmos>,
    store: Res<GizmoConfigStore>,
    physics: Res<Physics>,
    colliders: Query<(Entity, &GlobalTransform), With<Collider>>,
    characters: Query<(&crate::Character, &Transform)>,
    bodies: Query<(&Motion, &GlobalTransform)>,
) {
    let look = store.config::<PhysicsGizmos>().1;
    let world = &physics.world;
    for (entity, place) in &colliders {
        let Some(handle) = physics.collider_handle(entity) else { continue };
        let (Some(collider), Some(body)) = (
            world.collider(handle),
            world.collider_body(handle).and_then(|body| world.body(body).map(|b| (body, b))),
        ) else {
            continue;
        };
        let color = match body.1.kind() {
            _ if collider.sensor => look.sensors,
            BodyKind::Fixed => look.fixed,
            BodyKind::Kinematic => look.kinematic,
            BodyKind::Dynamic if body.1.is_sleeping() => look.sleeping,
            BodyKind::Dynamic if on_gpu(&physics, body.0) => look.on_gpu,
            BodyKind::Dynamic => look.on_cpu,
        };
        let Some(color) = color else { continue };
        let (_, rotation, translation) = place.to_scale_rotation_translation();
        let place = Pose::from_parts(translation, rotation);
        outline(&mut gizmos, collider.shape.as_parry().as_typed_shape(), place, color);
    }
    if let Some(color) = look.kinematic {
        for (character, place) in &characters {
            let settings = &character.settings;
            let turn = Quat::from_rotation_arc(Vec3::Y, settings.up.normalize_or(Vec3::Y));
            let shape = Capsule3d::new(settings.radius, 2.0 * settings.half_length);
            gizmos.primitive_3d(&shape, Isometry3d::new(place.translation, turn), color);
        }
    }
    if let Some(color) = look.joints {
        for (_, joint) in world.joints() {
            let places = joint.bodies.map(|body| {
                let shown = physics.body_names.get(&body).and_then(|&body| bodies.get(body).ok());
                shown.map_or_else(
                    || world.body(body).map(|body| (body.pose(), body.center_of_mass())),
                    |(_, place)| {
                        let (_, turn, place) = place.to_scale_rotation_translation();
                        let pose = Pose::from_parts(place, turn);
                        let body = world.body(body)?;
                        let center = body.pose().inverse() * body.center_of_mass();
                        Some((pose, pose * center))
                    },
                )
            });
            let mut anchors = [None; 2];
            for ((place, frame), anchor) in places.iter().zip(joint.frames).zip(&mut anchors) {
                let Some((pose, center)) = place else { continue };
                let frame = *pose * frame;
                gizmos.line(*center, frame.translation, color);
                *anchor = Some(frame);
            }
            let [Some(a), Some(b)] = anchors else { continue };
            gizmos.line(a.translation, b.translation, color);
            if matches!(joint.kind, JointKind::Hinge { .. } | JointKind::Slider { .. }) {
                let axis = a.rotation * Vec3::X * 0.25;
                gizmos.arrow(a.translation - axis, a.translation + axis, color);
            }
        }
    }
    if let Some(color) = look.contacts {
        for contact in world.contacts() {
            let there = Isometry3d::from_translation(contact.point);
            gizmos.cross(there, 0.05, color);
            let push = look.push * contact.impulse;
            gizmos.line(contact.point, contact.point + push * contact.normal, color);
        }
    }
}

fn on_gpu(physics: &Physics, body: BodyHandle) -> bool {
    #[cfg(feature = "render")]
    return physics.world.is_on_gpu(body);
    #[cfg(not(feature = "render"))]
    {
        let _ = (physics, body);
        false
    }
}

fn outline(gizmos: &mut Gizmos<PhysicsGizmos>, shape: TypedShape, place: Pose, color: Color) {
    let there = Isometry3d::new(place.translation, place.rotation);
    let mut triangles = |corners: &mut dyn Iterator<Item = [Vec3; 3]>| {
        for [a, b, c] in corners {
            gizmos.linestrip([a, b, c, a].map(|corner| place * corner), color);
        }
    };
    match shape {
        TypedShape::Ball(ball) => _ = gizmos.sphere(there, ball.radius, color),
        TypedShape::Cuboid(cuboid) => {
            gizmos.primitive_3d(&Cuboid { half_size: cuboid.half_extents }, there, color);
        }
        TypedShape::Capsule(capsule) => {
            let (a, b) = (capsule.segment.a, capsule.segment.b);
            let turn = Quat::from_rotation_arc(Vec3::Y, (b - a).normalize_or(Vec3::Y));
            let there = place * Pose::from_parts(0.5 * (a + b), turn);
            let shape = Capsule3d::new(capsule.radius, a.distance(b));
            let there = Isometry3d::new(there.translation, there.rotation);
            gizmos.primitive_3d(&shape, there, color);
        }
        TypedShape::Cylinder(cylinder) => {
            let shape = Cylinder::new(cylinder.radius, 2.0 * cylinder.half_height);
            gizmos.primitive_3d(&shape, there, color);
        }
        TypedShape::Cone(cone) => {
            let shape = Cone::new(cone.radius, 2.0 * cone.half_height);
            gizmos.primitive_3d(&shape, there, color);
        }
        TypedShape::ConvexPolyhedron(hull) => {
            for edge in hull.edges() {
                let [a, b] = edge.vertices.map(|corner| place * hull.points()[corner as usize]);
                gizmos.line(a, b, color);
            }
        }
        TypedShape::HalfSpace(plane) => {
            let turn = Quat::from_rotation_arc(Vec3::Z, place.rotation * plane.normal);
            let there = Isometry3d::new(place.translation, turn);
            gizmos.grid(there, UVec2::splat(20), Vec2::ONE, color).outer_edges();
        }
        TypedShape::TriMesh(mesh) => triangles(&mut mesh.triangles().map(|t| [t.a, t.b, t.c])),
        TypedShape::HeightField(field) => {
            triangles(&mut field.triangles().map(|t| [t.a, t.b, t.c]));
        }
        TypedShape::Compound(compound) => {
            for (part, shape) in compound.shapes() {
                outline(gizmos, shape.as_typed_shape(), place * *part, color);
            }
        }
        // Nothing else makes a collider.
        _ => {}
    }
}
