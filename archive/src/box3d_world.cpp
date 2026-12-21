#include "box3d_world.hpp"

#include <algorithm>
#include <box3d/box3d.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <variant>
#include <vector>

namespace fidgets {
namespace {
using physics::BodyDesc;
using physics::Motion;
using physics::SceneDescription;

b3Vec3 vec(avbd::float3 v) { return {v.x, v.y, v.z}; }
b3Pos pos(avbd::float3 v) { return {v.x, v.y, v.z}; }
avbd::float3 vec(b3Vec3 v) { return {v.x, v.y, v.z}; }
avbd::float3 from_pos(b3Pos v) { return {float(v.x), float(v.y), float(v.z)}; }
b3Quat quat(avbd::quat q) { return b3NormalizeQuat({{q.x, q.y, q.z}, q.w}); }
avbd::quat quat(b3Quat q) { return {q.v.x, q.v.y, q.v.z, q.s}; }
b3Transform frame(avbd::float3 p) { return {vec(p), {{0, 0, 0}, 1}}; }
bool finite(avbd::float3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
bool finite(avbd::quat q) {
    return std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z) && std::isfinite(q.w);
}
float hertz(float stiffness, float mass) {
    return stiffness == 0 ? 0 : std::sqrt(stiffness / mass) / (2.f * B3_PI);
}

std::string body_error(const BodyDesc &d) {
    const float q = d.rotation.x * d.rotation.x + d.rotation.y * d.rotation.y + d.rotation.z * d.rotation.z +
                    d.rotation.w * d.rotation.w;
    if (!finite(d.size) || std::min({d.size.x, d.size.y, d.size.z}) <= 0 || !finite(d.position) ||
        !finite(d.velocity) || !finite(d.angular_velocity) || !finite(d.rotation) || !std::isfinite(q) ||
        q < 1e-12f || !std::isfinite(d.density) || d.density < 0 || !std::isfinite(d.friction) ||
        d.friction < 0)
        return "invalid Box3D body description";
    if (d.shape == physics::Shape::sphere && (d.size.x != d.size.y || d.size.x != d.size.z))
        return "Box3D sphere dimensions must be equal diameters";
    if (d.motion == Motion::dynamic && d.density == 0)
        return "Box3D dynamic bodies require positive density";
    if (d.motion == Motion::fixed && (avbd::length(d.velocity) != 0 || avbd::length(d.angular_velocity) != 0))
        return "Box3D fixed bodies cannot have velocity";
    return {};
}
} // namespace

struct Box3dWorld::Impl {
    b3WorldId world{};
    b3BodyId anchor{};
    std::vector<b3BodyId> bodies;
    std::vector<b3ShapeId> shapes;
    std::vector<b3JointId> constraints;
    std::vector<physics::SceneImpulse> impulses;
    std::vector<physics::SceneKinematicVelocity> kinematics;
    double timestep = 0;
    float damping = 0;
    std::uint64_t clock = 0;
    std::size_t impulse_cursor = 0, kinematic_cursor = 0;
    struct Grab {
        std::size_t body;
        avbd::float3 local, target;
        b3JointId joint{};
    } grab;

    b3BodyId add(const BodyDesc &d) {
        b3BodyDef def = b3DefaultBodyDef();
        def.type = d.motion == Motion::dynamic     ? b3_dynamicBody
                   : d.motion == Motion::kinematic ? b3_kinematicBody
                                                   : b3_staticBody;
        def.position = pos(d.position);
        def.rotation = quat(d.rotation);
        def.linearVelocity = vec(d.velocity);
        def.angularVelocity = vec(d.angular_velocity);
        def.linearDamping = def.angularDamping = damping;
        auto body = b3CreateBody(world, &def);
        b3ShapeDef shape = b3DefaultShapeDef();
        shape.density = d.motion == Motion::dynamic ? d.density : 0;
        shape.baseMaterial.friction = d.friction;
        shape.filter.categoryBits = d.filter.category;
        shape.filter.maskBits = d.filter.mask;
        shape.filter.groupIndex = d.filter.group;
        b3ShapeId id{};
        if (d.shape == physics::Shape::sphere) {
            b3Sphere sphere{{0, 0, 0}, d.size.x * .5f};
            id = b3CreateSphereShape(body, &shape, &sphere);
        } else {
            b3BoxHull hull = b3MakeBoxHull(d.size.x * .5f, d.size.y * .5f, d.size.z * .5f);
            id = b3CreateHullShape(body, &shape, &hull.base);
        }
        bodies.push_back(body);
        shapes.push_back(id);
        return body;
    }
    b3JointId ball(b3BodyId a, b3BodyId b, avbd::float3 pa, avbd::float3 pb) {
        auto d = b3DefaultSphericalJointDef();
        d.base.bodyIdA = a;
        d.base.bodyIdB = b;
        d.base.localFrameA = frame(pa);
        d.base.localFrameB = frame(pb);
        return b3CreateSphericalJoint(world, &d);
    }
};

std::string Box3dWorld::supported(const SceneDescription &scene) {
    if (!scene.grains.empty() || !scene.deformables.empty() || !scene.attachments.empty() ||
        !scene.mpm.empty())
        return "Box3D supports rigid bodies only; grains, deformables, attachments, and MPM are unsupported";
    if (!std::isfinite(scene.world.timestep) || scene.world.timestep <= 0 ||
        !std::isfinite(static_cast<float>(scene.world.timestep)) ||
        static_cast<float>(scene.world.timestep) == 0 || !std::isfinite(scene.world.gravity_z) ||
        !std::isfinite(scene.world.damping) || scene.world.damping < 0)
        return "invalid Box3D world configuration";
    for (const auto &b : scene.bodies)
        if (auto error = body_error(b.description); !error.empty())
            return error;
    const auto endpoint = [&](int i, bool allow_world) {
        return (i == -1 && allow_world) || (i >= 0 && std::size_t(i) < scene.bodies.size());
    };
    for (const auto &entry : scene.constraints) {
        if (const auto *j = std::get_if<physics::SceneJoint>(&entry)) {
            if (!endpoint(j->a, true) || !endpoint(j->b, false))
                return "Box3D constraint references a missing body";
            if (j->a == j->b)
                return "Box3D joint endpoints must be distinct";
            if (j->gear_ratio != 0)
                return "Box3D adapter does not support SceneJoint gear ratios";
            if (!finite(j->anchor_a) || !finite(j->anchor_b) || std::isnan(j->linear_stiffness) ||
                std::isnan(j->angular_stiffness) || j->linear_stiffness < 0 || j->angular_stiffness < 0)
                return "invalid Box3D joint";
            if ((j->linear_stiffness != 0 && std::isfinite(j->linear_stiffness) &&
                 j->angular_stiffness == 0) ||
                (j->linear_stiffness == 0 && j->angular_stiffness != 0))
                return "Box3D cannot represent the requested partially-soft SceneJoint";
        } else {
            const auto &s = std::get<physics::SceneSpring>(entry);
            if (!endpoint(s.a, true) || !endpoint(s.b, false))
                return "Box3D constraint references a missing body";
            if (s.a == s.b)
                return "Box3D spring endpoints must be distinct";
            if (!finite(s.anchor_a) || !finite(s.anchor_b) || !std::isfinite(s.stiffness) ||
                s.stiffness < 0 || !std::isfinite(s.rest_length) || s.rest_length < -1 ||
                s.shear_stiffness != 0 || s.damping != 0)
                return "Box3D supports only undamped axial SceneSpring constraints";
        }
    }
    for (const auto &i : scene.impulses)
        if (i.body >= scene.bodies.size() || !finite(i.impulse) || !finite(i.point))
            return "invalid Box3D impulse command";
    for (const auto &v : scene.kinematic_velocities)
        if (v.body >= scene.bodies.size() || scene.bodies[v.body].description.motion != Motion::kinematic ||
            !finite(v.velocity) || !finite(v.angular_velocity))
            return "invalid Box3D kinematic velocity command";
    return {};
}

Box3dWorld::Box3dWorld(const SceneDescription &scene, bool enable_sleep) : impl_(std::make_unique<Impl>()) {
    if (auto error = supported(scene); !error.empty())
        throw std::invalid_argument(error);
    auto d = b3DefaultWorldDef();
    d.gravity = {0, 0, scene.world.gravity_z};
    d.enableSleep = enable_sleep;
    impl_->world = b3CreateWorld(&d);
    impl_->timestep = scene.world.timestep;
    impl_->damping = scene.world.damping;
    b3BodyDef fixed = b3DefaultBodyDef();
    fixed.type = b3_staticBody;
    impl_->anchor = b3CreateBody(impl_->world, &fixed);
    for (const auto &entry : scene.bodies) {
        impl_->add(entry.description);
    }
    const auto body = [&](int i) { return i < 0 ? impl_->anchor : impl_->bodies[std::size_t(i)]; };
    for (const auto &entry : scene.constraints)
        std::visit(
            [&](const auto &c) {
                // A constraint cannot change either prescribed endpoint; retaining a
                // null slot keeps SceneDescription constraint numbering stable.
                if ((c.a < 0 || scene.bodies[std::size_t(c.a)].description.motion != Motion::dynamic) &&
                    scene.bodies[std::size_t(c.b)].description.motion != Motion::dynamic) {
                    impl_->constraints.push_back({});
                    return;
                }
                if constexpr (std::is_same_v<std::decay_t<decltype(c)>, physics::SceneSpring>) {
                    auto d = b3DefaultDistanceJointDef();
                    d.base.bodyIdA = body(c.a);
                    d.base.bodyIdB = body(c.b);
                    d.base.localFrameA = frame(c.anchor_a);
                    d.base.localFrameB = frame(c.anchor_b);
                    const auto pa =
                        c.a < 0 ? c.anchor_a : vec(b3Body_GetWorldPoint(body(c.a), vec(c.anchor_a)));
                    const auto pb = vec(b3Body_GetWorldPoint(body(c.b), vec(c.anchor_b)));
                    d.length = c.rest_length < 0
                                   ? avbd::length(avbd::float3{pa.x - pb.x, pa.y - pb.y, pa.z - pb.z})
                                   : c.rest_length;
                    d.enableSpring = true;
                    const float inv =
                        (c.a < 0 ? 0 : b3Body_GetInverseMass(body(c.a))) + b3Body_GetInverseMass(body(c.b));
                    d.hertz = hertz(c.stiffness, inv > 0 ? 1.f / inv : 1.f);
                    d.dampingRatio = 0;
                    impl_->constraints.push_back(b3CreateDistanceJoint(impl_->world, &d));
                } else if (c.linear_stiffness == 0 && c.angular_stiffness == 0) {
                    // Scene serialization represents AVBD IgnoreCollision as a zero
                    // stiffness joint.  FilterJoint changes collision only.
                    if (c.a < 0)
                        impl_->constraints.push_back({});
                    else {
                        auto d = b3DefaultFilterJointDef();
                        d.base.bodyIdA = body(c.a);
                        d.base.bodyIdB = body(c.b);
                        impl_->constraints.push_back(b3CreateFilterJoint(impl_->world, &d));
                    }
                } else if (c.linear_stiffness == INFINITY && c.angular_stiffness == 0) {
                    impl_->constraints.push_back(impl_->ball(body(c.a), body(c.b), c.anchor_a, c.anchor_b));
                } else {
                    auto d = b3DefaultWeldJointDef();
                    d.base.bodyIdA = body(c.a);
                    d.base.bodyIdB = body(c.b);
                    d.base.localFrameA = frame(c.anchor_a);
                    d.base.localFrameB = frame(c.anchor_b);
                    const float ma = (c.a < 0 ? 0 : b3Body_GetMass(body(c.a))),
                                mb = b3Body_GetMass(body(c.b));
                    const float effective = (ma == 0 ? mb : mb == 0 ? ma : ma * mb / (ma + mb));
                    d.linearHertz = std::isinf(c.linear_stiffness) ? 0 : hertz(c.linear_stiffness, effective);
                    // Box3D uses a scalar rotational frequency; trace inertia is the documented approximation
                    // here.
                    const auto ia = b3Body_GetMassData(body(c.a)).inertia,
                               ib = b3Body_GetMassData(body(c.b)).inertia;
                    const float inertia = (ia.cx.x + ia.cy.y + ia.cz.z + ib.cx.x + ib.cy.y + ib.cz.z) / 3.f;
                    d.angularHertz = std::isinf(c.angular_stiffness)
                                         ? 0
                                         : hertz(c.angular_stiffness, std::max(inertia, 1e-6f));
                    d.linearDampingRatio = d.angularDampingRatio = 0;
                    impl_->constraints.push_back(b3CreateWeldJoint(impl_->world, &d));
                }
            },
            entry);
    impl_->impulses = scene.impulses;
    impl_->kinematics = scene.kinematic_velocities;
    const auto by_step = [](const auto &a, const auto &b) { return a.step < b.step; };
    std::stable_sort(impl_->impulses.begin(), impl_->impulses.end(), by_step);
    std::stable_sort(impl_->kinematics.begin(), impl_->kinematics.end(), by_step);
}

Box3dWorld::~Box3dWorld() {
    if (impl_ && B3_IS_NON_NULL(impl_->world))
        b3DestroyWorld(impl_->world);
}
void Box3dWorld::step() {
    while (impl_->kinematic_cursor < impl_->kinematics.size() &&
           impl_->kinematics[impl_->kinematic_cursor].step == impl_->clock) {
        const auto &v = impl_->kinematics[impl_->kinematic_cursor++];
        velocity(v.body, v.velocity, v.angular_velocity);
    }
    while (impl_->impulse_cursor < impl_->impulses.size() &&
           impl_->impulses[impl_->impulse_cursor].step == impl_->clock) {
        const auto &i = impl_->impulses[impl_->impulse_cursor++];
        impulse(i.body, i.impulse,
                i.point_space == physics::PointSpace::local
                    ? from_pos(b3Body_GetWorldPoint(impl_->bodies[i.body],
                          b3Add(b3Body_GetMassData(impl_->bodies[i.body]).center, vec(i.point))))
                    : i.point);
    }
    b3World_Step(impl_->world, float(impl_->timestep), 4);
    ++impl_->clock;
}
Box3dStepProfile Box3dWorld::last_step_profile() const {
    const b3Profile p = b3World_GetProfile(impl_->world);
    return {p.step, p.pairs, p.collide, p.solve, p.constraints};
}
physics::BodyState Box3dWorld::state(std::size_t i) const {
    if (i >= impl_->bodies.size())
        throw std::out_of_range("Box3D body index");
    auto b = impl_->bodies[i];
    const auto m = b3Body_GetMassData(b);
    return {from_pos(b3Body_GetPosition(b)),
            vec(b3Body_GetLinearVelocity(b)),
            vec(b3Body_GetAngularVelocity(b)),
            quat(b3Body_GetRotation(b)),
            m.mass,
            {m.inertia.cx.x, m.inertia.cy.y, m.inertia.cz.z}};
}
void Box3dWorld::impulse(std::size_t i, avbd::float3 x, avbd::float3 p) {
    if (i >= impl_->bodies.size())
        throw std::out_of_range("Box3D body index");
    if (!finite(x) || !finite(p))
        throw std::invalid_argument("invalid Box3D impulse");
    b3Body_ApplyLinearImpulse(impl_->bodies[i], vec(x), pos(p), true);
}
void Box3dWorld::angular_impulse(std::size_t i, avbd::float3 x) {
    if (i >= impl_->bodies.size())
        throw std::out_of_range("Box3D body index");
    if (!finite(x))
        throw std::invalid_argument("invalid Box3D angular impulse");
    b3Body_ApplyAngularImpulse(impl_->bodies[i], vec(x), true);
}
void Box3dWorld::transform(std::size_t i, avbd::float3 p, avbd::quat q) {
    const float norm = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    if (i >= impl_->bodies.size() || !finite(p) || !finite(q) || !std::isfinite(norm) || norm < 1e-12f)
        throw std::invalid_argument("invalid Box3D transform");
    b3Body_SetTransform(impl_->bodies[i], pos(p), quat(q));
}
void Box3dWorld::velocity(std::size_t i, avbd::float3 l, avbd::float3 a) {
    if (i >= impl_->bodies.size() || !finite(l) || !finite(a))
        throw std::invalid_argument("invalid Box3D velocity");
    b3Body_SetLinearVelocity(impl_->bodies[i], vec(l));
    b3Body_SetAngularVelocity(impl_->bodies[i], vec(a));
}
bool Box3dWorld::begin_grab(std::size_t i, avbd::float3 local, avbd::float3 target) {
    if (i >= impl_->bodies.size() || !finite(local) || !finite(target) ||
        b3Body_GetType(impl_->bodies[i]) == b3_staticBody)
        return false;
    release_grab(); /* Recreated hard ball joint is a deterministic positional-grab approximation. */
    impl_->grab = {i, local, target, impl_->ball(impl_->anchor, impl_->bodies[i], target, local)};
    return true;
}
void Box3dWorld::move_grab(avbd::float3 target) {
    if (B3_IS_NULL(impl_->grab.joint))
        return;
    if (!finite(target))
        throw std::invalid_argument("invalid Box3D grab target");
    b3DestroyJoint(impl_->grab.joint, true);
    impl_->grab.target = target;
    impl_->grab.joint =
        impl_->ball(impl_->anchor, impl_->bodies[impl_->grab.body], target, impl_->grab.local);
}
void Box3dWorld::release_grab() {
    if (B3_IS_NON_NULL(impl_->grab.joint))
        b3DestroyJoint(impl_->grab.joint, true);
    impl_->grab = {};
}
void Box3dWorld::remove_constraint(std::size_t i) {
    if (i >= impl_->constraints.size())
        throw std::out_of_range("Box3D constraint index");
    if (B3_IS_NON_NULL(impl_->constraints[i]))
        b3DestroyJoint(impl_->constraints[i], true);
    impl_->constraints[i] = {};
}
int Box3dWorld::awake_count() const { return b3World_GetAwakeBodyCount(impl_->world); }
std::size_t Box3dWorld::body_count() const { return impl_->bodies.size(); }
std::size_t Box3dWorld::add_body(const BodyDesc &d) {
    if (auto error = body_error(d); !error.empty())
        throw std::invalid_argument(error);
    impl_->add(d);
    return impl_->bodies.size() - 1;
}
void Box3dWorld::set_friction(float f) {
    if (!std::isfinite(f) || f < 0)
        throw std::invalid_argument("invalid Box3D friction");
    for (auto s : impl_->shapes)
        b3Shape_SetFriction(s, f);
}

} // namespace fidgets
