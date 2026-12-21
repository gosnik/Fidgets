#include "world.hpp"
#include "../gear_constraint.hpp"
#include "../mounted_spring.hpp"
#include "collision/box_triangle.hpp"
#include "collision/sphere_sweep.hpp"
#include "collision/triangle.hpp"
#include "coupling/attachment.hpp"
#include "coupling/surface_contact.hpp"
#include "interaction_graph.hpp"
#include "rigid_activity.hpp"
#include "scheduler.hpp"
#include "solvers/avbd_stages.hpp"
#include "solvers/rotation.hpp"
#include "world_step.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <limits>
#include <stdexcept>

namespace fidgets::physics {
namespace {
bool finite(avbd::float3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
// Lever arm from the centre of mass to the command's application point.
avbd::float3 impulse_arm(const avbd::Rigid &body, const ImpulseCommand &command) {
    return command.point_space == PointSpace::local ? avbd::rotate(body.positionAng, command.point)
                                                    : command.point - body.positionLin;
}
std::uint32_t next_identity() {
    static std::atomic<std::uint64_t> next{1};
    auto result = next.fetch_add(1);
    if (result > std::numeric_limits<std::uint32_t>::max())
        throw std::overflow_error("Physics world handle space exhausted");
    return static_cast<std::uint32_t>(result);
}
void validate(const BodyDesc &d) {
    if ((d.motion != Motion::dynamic && d.motion != Motion::fixed && d.motion != Motion::kinematic) ||
        (d.shape != Shape::box && d.shape != Shape::sphere))
        throw std::invalid_argument("Unknown body motion or shape");
    const float norm = d.rotation.x * d.rotation.x + d.rotation.y * d.rotation.y +
                       d.rotation.z * d.rotation.z + d.rotation.w * d.rotation.w;
    if (!finite(d.size) || std::min({d.size.x, d.size.y, d.size.z}) <= 0 || !std::isfinite(d.density) ||
        d.density < 0 || (d.motion == Motion::dynamic && d.density == 0) || !std::isfinite(d.friction) ||
        d.friction < 0 || !finite(d.position) || !finite(d.velocity) || !finite(d.angular_velocity) ||
        !std::isfinite(norm) || norm < 1e-12f)
        throw std::invalid_argument("Invalid rigid body description");
    if (d.shape == Shape::sphere && (d.size.x != d.size.y || d.size.x != d.size.z))
        throw std::invalid_argument("Sphere dimensions must be equal diameters");
    if (d.motion == Motion::dynamic) {
        const float volume = d.shape == Shape::sphere ? .5235987756f * d.size.x * d.size.x * d.size.x
                                                      : d.size.x * d.size.y * d.size.z;
        const float mass = volume * d.density;
        const float min_size = std::min({d.size.x, d.size.y, d.size.z});
        const float max_size = std::max({d.size.x, d.size.y, d.size.z});
        if (!std::isfinite(mass) || mass <= 0 || !std::isfinite(max_size * max_size * mass) ||
            min_size * min_size * mass / 12 <= 0)
            throw std::invalid_argument("Rigid mass/inertia exceeds supported floating-point range");
    }
    if (d.motion == Motion::fixed &&
        (avbd::lengthSq(d.velocity) > 0 || avbd::lengthSq(d.angular_velocity) > 0))
        throw std::invalid_argument("Fixed bodies cannot have prescribed velocity; use kinematic motion");
}
} // namespace

PhysicsWorld::PhysicsWorld(WorldConfig config) : config_(config), identity_(next_identity()) {
    if (config.backend != Backend::cpu)
        throw std::invalid_argument("General GPU physics world is not implemented; select CPU explicitly");
    if (!std::isfinite(config.timestep) || config.timestep <= 0 ||
        !std::isfinite(static_cast<float>(config.timestep)) || static_cast<float>(config.timestep) == 0 ||
        config.max_substeps == 0 || !std::isfinite(config.gravity_z) || config.iterations < 1 ||
        config.max_step_halvings > 8 || !std::isfinite(config.max_interface_residual) ||
        config.max_interface_residual < 0)
        throw std::invalid_argument("Invalid physics world configuration");
    const float smallest_dt = static_cast<float>(std::ldexp(config.timestep, -int(config.max_step_halvings)));
    if (!std::isfinite(smallest_dt * smallest_dt) || smallest_dt * smallest_dt == 0)
        throw std::invalid_argument("Retry timestep exceeds supported floating-point range");
    validate_granular_config(config.granular);
    set_damping(config.damping);
    solver_.dt = static_cast<float>(config.timestep);
    solver_.gravity = config.gravity_z;
    solver_.iterations = config.iterations;
    solver_.alpha = .85f;
    histories_.add<avbd::Joint>(joint_history, [](const auto &f) {
        return finite_histories(f.rA, f.rB, f.C0Lin, f.C0Ang, f.penaltyLin, f.penaltyAng, f.lambdaLin,
                                f.lambdaAng);
    });
    histories_.add<AttachmentPenalty>([](auto &f) { return joint_history(f); },
                                      [](const auto &f) {
                                          return finite_histories(f.rA, f.rB, f.penaltyLin, f.penaltyAng,
                                                                  f.lambdaLin, f.lambdaAng);
                                      });
    histories_.add<avbd::Spring>(
        spring_history, [](const auto &f) { return finite_histories(f.rA, f.rB, f.rest, f.stiffness); });
    histories_.add<avbd::IgnoreCollision>([](auto &) { return ForceHistories::Restore([] {}); },
                                          [](const auto &) { return true; });
    histories_.add<avbd::Manifold>(
        [](auto &f) { return save_fields(f.contacts, f.basis, f.numContacts, f.friction); },
        [](const auto &f) {
            if (f.numContacts < 0 || f.numContacts > 8 || !finite_history(f.friction))
                return false;
            for (int i = 0; i < 3; ++i)
                if (!finite_history(f.basis[i]))
                    return false;
            for (int i = 0; i < f.numContacts; ++i) {
                const auto &c = f.contacts[i];
                if (!finite_histories(c.rA, c.rB, c.C0, c.penalty, c.lambda))
                    return false;
            }
            return true;
        });
    histories_.add<SurfaceContactPenalty>(
        [](auto &f) {
            return save_fields(f.normal, f.surface, f.radius, f.penalty, f.dual, f.initial_surface,
                               f.local_point, f.tangent_dual, f.prescribed_displacement, f.friction);
        },
        [](const auto &f) {
            return finite_histories(f.normal, f.surface, f.radius, f.penalty, f.dual, f.initial_surface,
                                    f.local_point, f.tangent_dual, f.prescribed_displacement, f.friction);
        });
    rigid_broadphase_.set_filter_lookup([this](const avbd::Rigid *body) {
        const auto id = id_of(body);
        if (!contains(id))
            throw std::logic_error("Unmanaged rigid body in physics world");
        return slots_[id.slot].filter;
    });
}

BodyId PhysicsWorld::create_body(const BodyDesc &d) {
    require_idle();
    validate(d);
    std::size_t index = 0;
    while (index < slots_.size() &&
           (slots_[index].body || slots_[index].generation == std::numeric_limits<std::uint32_t>::max()))
        ++index;
    if (index == slots_.size()) {
        if (index == std::numeric_limits<std::uint32_t>::max())
            throw std::overflow_error("Physics body capacity exhausted");
        slots_.push_back({});
    }
    const float density = d.motion == Motion::dynamic ? d.density : 0;
    auto *body = new avbd::Rigid(&solver_, d.size, density, d.friction, d.position, d.velocity);
    try {
        body_slots_.emplace(body, static_cast<std::uint32_t>(index));
    } catch (...) {
        delete body;
        throw;
    }
    if (d.shape == Shape::sphere)
        body->makeSphere(density);
    body->positionAng = avbd::normalize(d.rotation);
    body->velocityAng = d.angular_velocity;
    auto &slot = slots_[index];
    slot.body = body;
    slot.motion = d.motion;
    slot.filter = d.filter;
    return {identity_, static_cast<std::uint32_t>(index), slot.generation};
}

bool PhysicsWorld::contains(BodyId id) const {
    return id.world == identity_ && id.slot < slots_.size() && slots_[id.slot].body &&
           slots_[id.slot].generation == id.generation;
}
avbd::Rigid &PhysicsWorld::reference_body(BodyId id) {
    if (!contains(id))
        throw std::out_of_range("Stale or foreign physics body handle");
    return *slots_[id.slot].body;
}
const avbd::Rigid &PhysicsWorld::reference_body(BodyId id) const {
    if (!contains(id))
        throw std::out_of_range("Stale or foreign physics body handle");
    return *slots_[id.slot].body;
}
BodyId PhysicsWorld::id_of(const avbd::Rigid *body) const {
    const auto found = body_slots_.find(body);
    if (found != body_slots_.end()) {
        const auto i = found->second;
        return {identity_, i, slots_[i].generation};
    }
    return {};
}
BodyState PhysicsWorld::state(BodyId id) const {
    const auto &b = reference_body(id);
    return {b.positionLin, b.velocityLin, b.velocityAng, b.positionAng, b.mass, b.moment};
}
CollisionFilter PhysicsWorld::collision_filter(BodyId id) const {
    reference_body(id); // Validate ownership and generation before reading the slot.
    return slots_[id.slot].filter;
}
CollisionFilter PhysicsWorld::collision_filter(DeformableId id) const {
    return deformable(id).description().filter;
}
void PhysicsWorld::set_collision_filter(BodyId id, CollisionFilter filter) {
    require_idle();
    reference_body(id);
    slots_[id.slot].filter = filter;
    if (rigid_activity_) rigid_activity_->clear();
    prune_filtered_contacts();
}
void PhysicsWorld::set_collision_filter(DeformableId id, CollisionFilter filter) {
    require_idle();
    deformable(id);
    deformables_[id.slot].domain->set_collision_filter(filter);
    prune_filtered_contacts();
}
void PhysicsWorld::prune_filtered_contacts() {
    prune_granular_contacts();
    prune_mpm_contacts();
    for (auto *force = solver_.forces; force;) {
        auto *next = force->next;
        if (dynamic_cast<avbd::Manifold *>(force) &&
            !allows_collision(collision_filter(id_of(force->bodyA)), collision_filter(id_of(force->bodyB))))
            delete force;
        force = next;
    }
    surface_contacts_.erase(std::remove_if(surface_contacts_.begin(), surface_contacts_.end(),
                                           [&](const auto &c) {
                                               return !allows_collision(collision_filter(c.body),
                                                                        collision_filter(c.mesh));
                                           }),
                            surface_contacts_.end());
}
std::vector<InteractionGroup> PhysicsWorld::interaction_groups() const {
    if (slots_.size() + deformables_.size() + granular_.slots.size() + mpm_.size() >= InteractionGraph::world)
        throw std::length_error("World interaction graph capacity exceeded");
    const auto mesh_offset = static_cast<std::uint32_t>(slots_.size());
    const auto grain_offset = mesh_offset + static_cast<std::uint32_t>(deformables_.size());
    const auto mpm_offset = grain_offset + static_cast<std::uint32_t>(granular_.slots.size());
    std::vector<bool> responsive(mpm_offset + mpm_.size());
    for (unsigned i=0;i<mpm_.size();++i)responsive[mpm_offset+i]=bool(mpm_[i].domain);
    for (unsigned i = 0; i < granular_.slots.size(); ++i)
        responsive[grain_offset + i] = granular_.slots[i].alive;
    for (std::size_t i = 0; i < slots_.size(); ++i)
        responsive[i] = slots_[i].body && slots_[i].motion == Motion::dynamic;
    for (std::size_t i = 0; i < deformables_.size(); ++i)
        if (const auto &domain = deformables_[i].domain)
            responsive[mesh_offset + i] = std::any_of(domain->nodes().begin(), domain->nodes().end(),
                                                      [](const auto &node) { return node.inverse_mass > 0; });
    InteractionGraph graph(std::move(responsive));
    for (std::size_t i = 0; i < deformables_.size(); ++i)
        if (const auto &domain = deformables_[i].domain)
            if (std::any_of(domain->nodes().begin(), domain->nodes().end(),
                            [](const auto &node) { return node.inverse_mass == 0; }))
                graph.connect(mesh_offset + static_cast<std::uint32_t>(i), InteractionGraph::world);
    const auto body_node = [&](const avbd::Rigid *body) {
        if (!body)
            return InteractionGraph::world;
        const auto id = id_of(body);
        if (!contains(id))
            throw std::logic_error("Unmanaged body in interaction graph");
        return id.slot;
    };
    for (auto *force = solver_.forces; force; force = force->next) {
        if (dynamic_cast<avbd::IgnoreCollision *>(force) || dynamic_cast<AttachmentPenalty *>(force) ||
            dynamic_cast<SurfaceContactPenalty *>(force))
            continue;
        if (auto *joint = dynamic_cast<avbd::Joint *>(force); joint && joint->broken)
            continue;
        if (auto *contact = dynamic_cast<avbd::Manifold *>(force); contact && contact->numContacts == 0)
            continue;
        graph.connect(body_node(force->bodyA), body_node(force->bodyB));
    }
    for (const auto &a : attachments_)
        if (contains(a.constraint) && contains(a.deformable))
            graph.connect(body_node(constraints_[a.constraint.slot].force->bodyB),
                          mesh_offset + a.deformable.slot);
    for (const auto &contact : surface_contacts_)
        if (contact.force->dual < 0)
            graph.connect(contact.body.slot, mesh_offset + contact.mesh.slot);
    for (const auto &target : node_targets_)
        if (target.stiffness > 0)
            graph.connect(body_node(nullptr), mesh_offset + target.mesh.slot);
    for (const auto &target : grain_targets_)
        if (target.stiffness > 0 || target.damping > 0)
            graph.connect(body_node(nullptr), grain_offset + target.grain.slot);
    for (const auto &c : granular_.contacts) {
        const auto &k = c.key;
        graph.connect(grain_offset + k[0], k[2] == 0   ? grain_offset + k[3]
                                           : k[2] == 1 ? k[3]
                                                       : mesh_offset + k[3]);
    }
    for(const auto &c:mpm_contacts_)
        if (contains(c.material)) {
            if (c.grain.world && contains(c.grain)) graph.connect(mpm_offset+c.material.slot,grain_offset+c.grain.slot);
            else if (!c.grain.world && contains(c.body)) graph.connect(mpm_offset+c.material.slot,c.body.slot);
        }
    std::vector<InteractionGroup> result;
    for (const auto &component : graph.components()) {
        InteractionGroup group;
        group.world_anchor = component.world_anchor;
        const auto append = [&](std::uint32_t node, bool boundary) {
            if (node < mesh_offset) {
                auto &target = boundary ? group.boundary_bodies : group.bodies;
                target.push_back({identity_, node, slots_[node].generation});
            } else if (node < grain_offset) {
                auto &target = boundary ? group.boundary_deformables : group.deformables;
                const auto slot = node - mesh_offset;
                target.push_back({identity_, slot, deformables_[slot].generation});
            } else if (node < mpm_offset) {
                const auto slot = node - grain_offset;
                group.grains.push_back({identity_, slot, granular_.slots[slot].generation});
            } else {
                const auto slot=node-mpm_offset;
                group.mpm.push_back({identity_,slot,mpm_[slot].generation});
            }
        };
        for (auto node : component.participants)
            append(node, false);
        for (auto node : component.boundaries)
            append(node, true);
        result.push_back(std::move(group));
    }
    return result;
}
std::vector<BodyId> PhysicsWorld::bodies() const {
    std::vector<BodyId> result;
    for (std::size_t i = 0; i < slots_.size(); ++i)
        if (slots_[i].body)
            result.push_back({identity_, static_cast<std::uint32_t>(i), slots_[i].generation});
    return result;
}
bool PhysicsWorld::remove_body(BodyId id) {
    require_idle();
    if (!contains(id))
        return false;
    auto &slot = slots_[id.slot];
    surface_contacts_.erase(std::remove_if(surface_contacts_.begin(), surface_contacts_.end(),
                                           [&](const auto &c) { return c.body == id; }),
                            surface_contacts_.end());
    // The reference body's destructor does not own its incident forces.
    while (slot.body->forces) {
        invalidate_constraint(slot.body->forces);
        delete slot.body->forces;
    }
    body_slots_.erase(slot.body);
    delete slot.body;
    slot.body = nullptr;
    if (slot.generation != std::numeric_limits<std::uint32_t>::max())
        ++slot.generation;
    prune_granular_contacts();
    prune_mpm_contacts();
    return true;
}
void PhysicsWorld::clear() {
    require_idle();
    if (rigid_activity_) rigid_activity_->clear();
    rigid_stages_.reset();
    cpu_profile_ = {};
    granular_.contacts.clear();
    mpm_contacts_.clear();
    mpm_statistics_ = {};
    granular_.statistics = {};
    for (auto &slot : granular_.slots) {
        slot.alive = false;
        if (slot.generation != UINT32_MAX)
            ++slot.generation;
    }
    surface_contacts_.clear(); // Unlink cached forces while their bodies still exist.
    solver_.clear();
    body_slots_.clear();
    rigid_broadphase_.clear();
    surface_triangles_ = surface_candidates_ = surface_node_visits_ = 0;
    attachments_.clear();
    coupling_error_ = 0;
    coupling_update_error_ = 0;
    step_report_ = {};
    surface_contact_count_ = 0;
    warmstarted_surface_contacts_ = 0;
    swept_surface_hits_ = 0;
    coupling_iterations_used_ = 0;
    coupling_converged_ = true;
    for (auto &slot : deformables_) {
        slot.domain.reset();
        if (slot.generation != std::numeric_limits<std::uint32_t>::max())
            ++slot.generation;
    }
    for (auto &slot : constraints_) {
        slot.force = nullptr;
        if (slot.generation != std::numeric_limits<std::uint32_t>::max())
            ++slot.generation;
    }
    for (auto &slot : mpm_) {
        slot.domain.reset();
        if (slot.generation != UINT32_MAX)
            ++slot.generation;
    }
    for (auto &slot : slots_) {
        slot.body = nullptr;
        if (slot.generation != std::numeric_limits<std::uint32_t>::max())
            ++slot.generation;
    }
    commands_.clear();
    kinematic_commands_.clear();
    command_log_.clear();
    node_targets_.clear();
    grain_targets_.clear();
    mpm_targets_.clear();
    pending_ = 0;
    step_ = rejected_commands_ = 0;
}
avbd::Rigid *PhysicsWorld::anchor_body(BodyId id) { return id == BodyId{} ? nullptr : &reference_body(id); }
ConstraintId PhysicsWorld::register_constraint(avbd::Force *force) {
    std::size_t index = 0;
    while (index < constraints_.size() &&
           (constraints_[index].force ||
            constraints_[index].generation == std::numeric_limits<std::uint32_t>::max()))
        ++index;
    try {
        if (index == constraints_.size()) {
            if (index >= std::numeric_limits<std::uint32_t>::max())
                throw std::overflow_error("Constraint handle space exhausted");
            constraints_.push_back({});
        }
    } catch (...) {
        delete force;
        throw;
    }
    constraints_[index].force = force;
    return {identity_, static_cast<std::uint32_t>(index), constraints_[index].generation};
}
void PhysicsWorld::invalidate_constraint(avbd::Force *force) {
    for (auto &slot : constraints_)
        if (slot.force == force) {
            slot.force = nullptr;
            if (slot.generation != std::numeric_limits<std::uint32_t>::max())
                ++slot.generation;
            return;
        }
}
bool PhysicsWorld::contains(ConstraintId id) const {
    return id.world == identity_ && id.slot < constraints_.size() && constraints_[id.slot].force &&
           constraints_[id.slot].generation == id.generation;
}
bool PhysicsWorld::remove_constraint(ConstraintId id) {
    require_idle();
    if (!contains(id))
        return false;
    auto *force = constraints_[id.slot].force;
    invalidate_constraint(force);
    delete force;
    return true;
}
void PhysicsWorld::set_joint_world_anchor(ConstraintId id, avbd::float3 point) {
    require_idle();
    if (!contains(id) || !finite(point) ||
        std::max({std::abs(point.x), std::abs(point.y), std::abs(point.z)}) > 1024)
        throw std::invalid_argument("Invalid world joint anchor");
    auto *joint = dynamic_cast<avbd::Joint *>(constraints_[id.slot].force);
    if (!joint || joint->bodyA || dynamic_cast<AttachmentPenalty *>(joint))
        throw std::invalid_argument("Constraint is not a world joint");
    joint->rA = point;
}
void PhysicsWorld::set_node_targets(const std::vector<WorldNodeTarget> &targets) {
    require_idle();
    if (targets.size() > 131072)
        throw std::invalid_argument("Too many external node targets");
    std::vector<std::pair<unsigned, unsigned>> keys;
    for (const auto &target : targets) {
        if (!contains(target.mesh) || target.node >= deformable(target.mesh).nodes().size() ||
            deformable(target.mesh).nodes()[target.node].inverse_mass == 0 || !finite(target.position) ||
            std::max({std::abs(target.position.x), std::abs(target.position.y),
                      std::abs(target.position.z)}) > 1024 ||
            !std::isfinite(target.stiffness) || target.stiffness < 0 || target.stiffness > 1e10f)
            throw std::invalid_argument("Invalid external node target");
        keys.emplace_back(target.mesh.slot, target.node);
    }
    std::sort(keys.begin(), keys.end());
    if (std::adjacent_find(keys.begin(), keys.end()) != keys.end())
        throw std::invalid_argument("Repeated external node target");
    node_targets_ = targets;
}
void PhysicsWorld::set_grain_targets(const std::vector<WorldGrainTarget> &targets) {
    require_idle();
    if (targets.size() > config_.granular.max_grains)
        throw std::invalid_argument("Too many external grain targets");
    std::vector<unsigned> keys;
    for (const auto &target : targets) {
        if (!contains(target.grain) || !finite(target.position) || !finite(target.local_anchor) ||
            std::max({std::abs(target.position.x), std::abs(target.position.y),
                      std::abs(target.position.z)}) > 1024 ||
            avbd::length(target.local_anchor) > state(target.grain).radius * 1.00001f ||
            !std::isfinite(target.stiffness) || target.stiffness < 0 || target.stiffness > 1e10f ||
            !std::isfinite(target.damping) || target.damping < 0 || target.damping > 1e10f)
            throw std::invalid_argument("Invalid external grain target");
        keys.push_back(target.grain.slot);
    }
    std::sort(keys.begin(), keys.end());
    if (std::adjacent_find(keys.begin(), keys.end()) != keys.end())
        throw std::invalid_argument("Repeated external grain target");
    grain_targets_ = targets;
}
ConstraintId PhysicsWorld::create_joint(const JointDesc &d) {
    require_idle();
    if (!finite(d.anchor_a) || !finite(d.anchor_b) || std::isnan(d.linear_stiffness) ||
        std::isnan(d.angular_stiffness) || d.linear_stiffness < 0 || d.angular_stiffness < 0 || d.a == d.b)
        throw std::invalid_argument("Invalid joint description");
    auto *a = anchor_body(d.a);
    auto *b = &reference_body(d.b);
    return register_constraint(
        new avbd::Joint(&solver_, a, b, d.anchor_a, d.anchor_b, d.linear_stiffness, d.angular_stiffness));
}
ConstraintId PhysicsWorld::create_spring(const SpringDesc &d) {
    require_idle();
    if (!finite(d.anchor_a) || !finite(d.anchor_b) || !std::isfinite(d.stiffness) || d.stiffness <= 0 ||
        !std::isfinite(d.rest_length) || (d.rest_length < 0 && d.rest_length != -1) || d.a == d.b)
        throw std::invalid_argument("Invalid spring description");
    auto *a = anchor_body(d.a);
    auto *b = &reference_body(d.b);
    return register_constraint(
        new avbd::Spring(&solver_, a, b, d.anchor_a, d.anchor_b, d.stiffness, d.rest_length));
}
ConstraintId PhysicsWorld::create_mounted_spring(const SpringDesc &d, float shear, float damping) {
    require_idle();
    if (!contains(d.a) || slots_[d.a.slot].motion != Motion::fixed || !contains(d.b) || d.a == d.b ||
        !finite(d.anchor_a) || !finite(d.anchor_b) || !std::isfinite(d.stiffness) || d.stiffness <= 0 ||
        !std::isfinite(d.rest_length) || (d.rest_length < 0 && d.rest_length != -1) ||
        !std::isfinite(shear) || shear < 0 || !std::isfinite(damping) || damping < 0)
        throw std::invalid_argument("Invalid mounted spring");
    register_reference_history<MountedSpring>([](auto &f) { return spring_history(f); },
        [](const auto &f) { return finite_histories(f.rA,f.rB,f.rest,f.stiffness); });
    return register_constraint(new MountedSpring(&solver_, &reference_body(d.a), &reference_body(d.b),
        d.anchor_a,d.anchor_b,d.stiffness,d.rest_length,shear,damping));
}
ConstraintId PhysicsWorld::create_gear(BodyId a, BodyId b, float ratio) {
    require_idle();
    if (!contains(a) || !contains(b) || a == b || !std::isfinite(ratio) || ratio <= 0 || ratio > 1024)
        throw std::invalid_argument("Invalid gear ratio/endpoints");
    register_reference_history<GearConstraint>([](auto &f) {
        return save_fields(f.ratio,f.lambda,f.penalty,f.initial,f.angleA,f.angleB,f.lastA,f.lastB,f.phase);
    }, [](const auto &f) {
        return finite_histories(f.ratio,f.lambda,f.penalty,f.initial,f.angleA,f.angleB,f.lastA,f.lastB,f.phase);
    });
    return register_constraint(new GearConstraint(&solver_, &reference_body(a), &reference_body(b), ratio));
}
void PhysicsWorld::set_damping(float value) {
    require_idle();
    if (!std::isfinite(value) || value < 0)
        throw std::invalid_argument("Damping must be finite and nonnegative");
    if (config_.damping != value && rigid_activity_) rigid_activity_->clear();
    config_.damping = value;
}
void PhysicsWorld::enqueue(const ImpulseCommand &command) {
    require_idle();
    if (!contains(command.body) || !finite(command.impulse) || !finite(command.point) ||
        command.step < step_)
        throw std::invalid_argument("Invalid impulse command or past timestep");
    if (slots_[command.body.slot].motion != Motion::dynamic)
        throw std::invalid_argument("Impulses require a dynamic body");
    const auto where = std::upper_bound(commands_.begin(), commands_.end(), command.step,
                                        [](auto step, const auto &c) { return step < c.step; });
    commands_.insert(where, command);
    command_log_.push_back(command);
}
void PhysicsWorld::enqueue_kinematic_velocity(const KinematicVelocityCommand &command) {
    require_idle();
    if (!contains(command.body) || slots_[command.body.slot].motion != Motion::kinematic ||
        !finite(command.velocity) || !finite(command.angular_velocity) || command.step < step_)
        throw std::invalid_argument("Invalid prescribed velocity command or past timestep");
    const auto where = std::upper_bound(kinematic_commands_.begin(), kinematic_commands_.end(), command.step,
        [](auto step, const auto &c) { return step < c.step; });
    kinematic_commands_.insert(where, command);
}
void PhysicsWorld::set_cpu_policy(const CpuPolicy &policy) {
    require_idle();
    if (policy.minimum_iterations == 0 || policy.minimum_iterations > 40 ||
        policy.converged_iterations == 0 || policy.converged_iterations > 40 ||
        !std::isfinite(policy.linear_tolerance) || policy.linear_tolerance < 0 ||
        !std::isfinite(policy.angular_tolerance) || policy.angular_tolerance < 0 ||
        !std::isfinite(policy.sleep_linear_velocity) || policy.sleep_linear_velocity < 0 ||
        !std::isfinite(policy.sleep_angular_velocity) || policy.sleep_angular_velocity < 0 ||
        !std::isfinite(policy.sleep_delay) || policy.sleep_delay <= 0)
        throw std::invalid_argument("Invalid CPU execution policy");
    if (rigid_activity_ && (cpu_policy_.sleeping != policy.sleeping ||
        cpu_policy_.adaptive_iterations != policy.adaptive_iterations ||
        cpu_policy_.linear_tolerance != policy.linear_tolerance || cpu_policy_.angular_tolerance != policy.angular_tolerance ||
        cpu_policy_.sleep_linear_velocity != policy.sleep_linear_velocity ||
        cpu_policy_.sleep_angular_velocity != policy.sleep_angular_velocity || cpu_policy_.sleep_delay != policy.sleep_delay))
        rigid_activity_->clear();
    cpu_policy_ = policy;
}

unsigned PhysicsWorld::preflight_level() {
    if (!cpu_policy_.preflight) return 0;
    preflight_angular_.resize(slots_.size());
    for (unsigned i = 0; i < slots_.size(); ++i)
        preflight_angular_[i] = slots_[i].body ? slots_[i].body->velocityAng : avbd::float3{};
    // Inspect commands without consuming them or changing physical state.
    for (const auto &command : commands_) {
        if (command.step > step_) break;
        if (command.step != step_ || !contains(command.body)) continue;
        const auto &body = *slots_[command.body.slot].body;
        preflight_angular_[command.body.slot] += inverse_inertia_multiply(body.moment, body.positionAng,
            avbd::cross(impulse_arm(body, command), command.impulse));
    }
    unsigned level = 0;
    const auto needs_smaller = [&](double dt) {
        for (unsigned i = 0; i < slots_.size(); ++i) {
            if (!slots_[i].body || slots_[i].motion != Motion::dynamic) continue;
            const auto omega = preflight_angular_[i];
            const double speed = std::sqrt(double(omega.x)*omega.x + double(omega.y)*omega.y + double(omega.z)*omega.z);
            if (std::isfinite(speed) && dt * speed > .5) return true;
        }
        for (const auto &g : granular_.slots) if (g.alive) {
            const double travel = dt * (avbd::length(g.state.velocity) + std::abs(solver_.gravity) * dt);
            if (std::isfinite(travel) && travel > config_.granular.max_travel_fraction * g.state.radius) return true;
        }
        return false;
    };
    while (level < config_.max_step_halvings && needs_smaller(std::ldexp(config_.timestep, -int(level)))) ++level;
    return level;
}

void PhysicsWorld::step() {
    require_idle();
    step_report_ = {};
    cpu_profile_ = {};
    using Clock = std::chrono::steady_clock;
    const auto started = cpu_policy_.profiling ? Clock::now() : Clock::time_point{};
    const auto growths_before = checkpoint_statistics().buffer_growths;
    const auto first_level = preflight_level();
    cpu_profile_.preflight_level = first_level;
    for (std::uint32_t level = first_level; level <= config_.max_step_halvings; ++level) {
        ++step_report_.attempts;
        step_report_.subdivision_level = level;
        const auto count = std::uint32_t{1} << level;
        try {
            const auto capture_start = cpu_policy_.profiling ? Clock::now() : Clock::time_point{};
            WorldStep transaction(*this);
            if (cpu_policy_.profiling) cpu_profile_.checkpoint_ms += std::chrono::duration<double, std::milli>(Clock::now()-capture_start).count();
            solver_.dt = static_cast<float>(std::ldexp(config_.timestep, -int(level)));
            const auto command_start = cpu_policy_.profiling ? Clock::now() : Clock::time_point{};
            apply_commands();
            if (cpu_policy_.profiling) cpu_profile_.commands_ms += std::chrono::duration<double, std::milli>(Clock::now()-command_start).count();
            for (std::uint32_t i = 0; i < count; ++i) {
                ++step_report_.attempted_substeps;
                integrate_substep();
            }
            ++step_;
            transaction.commit();
            step_report_.committed_substeps = count;
            step_report_.accepted = true;
            if (rigid_activity_) rigid_activity_->accepted(solver_, config_.timestep);
            cpu_profile_.attempts = step_report_.attempts;
            cpu_profile_.rejected_attempts = step_report_.attempts-1;
            const auto checkpoint = checkpoint_statistics();
            cpu_profile_.checkpoint_bytes = checkpoint.bytes;
            cpu_profile_.buffer_growths += checkpoint.buffer_growths - growths_before;
            if (rigid_activity_ && rigid_activity_->enabled()) cpu_profile_.awake_bodies = rigid_activity_->awake_count();
            else for (const auto &slot : slots_)
                if (slot.body && slot.motion == Motion::dynamic) ++cpu_profile_.awake_bodies;
            if (cpu_policy_.profiling) cpu_profile_.total_ms = std::chrono::duration<double,std::milli>(Clock::now()-started).count();
            return;
        } catch (const StepRejected &error) {
            step_report_.last_rejection = error.reason;
            if (level == config_.max_step_halvings) throw;
        }
    }
}

void PhysicsWorld::apply_commands() {
    while (!kinematic_commands_.empty() && kinematic_commands_.front().step == step_) {
        const auto command = kinematic_commands_.front();
        kinematic_commands_.pop_front();
        if (!contains(command.body)) { ++rejected_commands_; continue; }
        auto &body = reference_body(command.body);
        body.velocityLin = command.velocity;
        body.velocityAng = command.angular_velocity;
    }
    while (!commands_.empty() && commands_.front().step == step_) {
        const auto command = commands_.front();
        commands_.pop_front();
        if (!contains(command.body)) {
            ++rejected_commands_;
            continue;
        }
        auto &b = reference_body(command.body);
        b.velocityLin += command.impulse / b.mass;
        b.velocityAng += inverse_inertia_multiply(
            b.moment, b.positionAng, avbd::cross(impulse_arm(b, command), command.impulse));
    }
}
void PhysicsWorld::integrate_substep() {
    for (auto &slot : slots_)
        if (slot.body && slot.motion == Motion::kinematic) {
            slot.body->positionLin += slot.body->velocityLin * solver_.dt;
            slot.body->positionAng = slot.body->positionAng + slot.body->velocityAng * solver_.dt;
        }
    using Clock = std::chrono::steady_clock;
    auto phase_start = cpu_policy_.profiling ? Clock::now() : Clock::time_point{};
    prepare_granular();
    prepare_mpm();
    if (cpu_policy_.profiling) cpu_profile_.domains_ms += std::chrono::duration<double,std::milli>(Clock::now()-phase_start).count();
    const auto rigid_time_before = cpu_profile_.broadphase_ms + cpu_profile_.preparation_ms +
        cpu_profile_.primal_ms + cpu_profile_.dual_ms + cpu_profile_.finish_ms;
    phase_start = cpu_policy_.profiling ? Clock::now() : Clock::time_point{};
    solve_domains();
    if (cpu_policy_.profiling) {
        const auto rigid_time_after = cpu_profile_.broadphase_ms + cpu_profile_.preparation_ms +
            cpu_profile_.primal_ms + cpu_profile_.dual_ms + cpu_profile_.finish_ms;
        cpu_profile_.domains_ms += std::max(0.0, std::chrono::duration<double,std::milli>(Clock::now()-phase_start).count() -
            (rigid_time_after-rigid_time_before));
    }
    phase_start = cpu_policy_.profiling ? Clock::now() : Clock::time_point{};
    finish_granular();
    const float decay = std::exp(-config_.damping * solver_.dt);
    for (auto &slot : slots_)
        if (slot.body && slot.motion == Motion::dynamic && (!rigid_activity_ || rigid_activity_->active(slot.body))) {
            slot.body->velocityLin = slot.body->velocityLin * decay;
            slot.body->velocityAng = slot.body->velocityAng * decay;
        }
    finish_mpm();
    if (cpu_policy_.profiling) cpu_profile_.domains_ms += std::chrono::duration<double,std::milli>(Clock::now()-phase_start).count();
    phase_start = cpu_policy_.profiling ? Clock::now() : Clock::time_point{};
    validate_step();
    if (cpu_policy_.profiling) cpu_profile_.validation_ms += std::chrono::duration<double,std::milli>(Clock::now()-phase_start).count();
}
void PhysicsWorld::require_idle() const {
    if (active_step_)
        throw std::logic_error("World edits and recursive stepping require a simulation boundary");
}
bool PhysicsWorld::retire_force(avbd::Force *force) {
    if (!active_step_)
        throw std::logic_error("Force retirement requires an active world step");
    active_step_->retire(force);
    invalidate_constraint(force);
    return true;
}
void PhysicsWorld::validate_step() const {
    for (auto *b = solver_.bodies; b; b = b->next) {
        if (!finite_histories(b->positionLin, b->positionAng, b->initialLin, b->initialAng, b->inertialLin,
                              b->inertialAng, b->velocityLin, b->velocityAng, b->prevVelocityLin, b->mass,
                              b->moment))
            throw StepRejected(StepFailure::nonfinite, "Rejected non-finite rigid step");
    }
    for (const auto &slot : deformables_)
        if (slot.domain && !slot.domain->finite_state())
            throw StepRejected(StepFailure::nonfinite, "Rejected non-finite deformable step");
    for (auto *f = solver_.forces; f; f = f->next)
        if (!histories_.valid(*f))
            throw StepRejected(StepFailure::nonfinite, "Rejected non-finite force history");
    if (config_.max_interface_residual > 0 &&
        std::max(coupling_error_, coupling_update_error_) > config_.max_interface_residual)
        throw StepRejected(StepFailure::interface_residual,
                           "Interface residual exceeds the acceptance limit");
}
DeformableId PhysicsWorld::create_deformable(const DeformableDesc &desc) {
    require_idle();
    if (!mpm_domains().empty())
        throw std::invalid_argument("XPBD–MPM interaction is not implemented");
    auto domain = std::make_unique<DeformableDomain>(desc);
    std::size_t i = 0;
    while (
        i < deformables_.size() &&
        (deformables_[i].domain || deformables_[i].generation == std::numeric_limits<std::uint32_t>::max()))
        ++i;
    if (i == deformables_.size()) {
        if (i >= std::numeric_limits<std::uint32_t>::max())
            throw std::overflow_error("Deformable handle capacity exhausted");
        deformables_.push_back({});
    }
    deformables_[i].domain = std::move(domain);
    deformables_[i].rebuild_age = 0;
    return {identity_, static_cast<std::uint32_t>(i), deformables_[i].generation};
}
bool PhysicsWorld::contains(DeformableId id) const {
    return id.world == identity_ && id.slot < deformables_.size() && deformables_[id.slot].domain &&
           deformables_[id.slot].generation == id.generation;
}
const DeformableDomain &PhysicsWorld::deformable(DeformableId id) const {
    if (!contains(id))
        throw std::out_of_range("Stale or foreign deformable handle");
    return *deformables_[id.slot].domain;
}
std::vector<DeformableId> PhysicsWorld::deformables() const {
    std::vector<DeformableId> ids;
    for (std::size_t i = 0; i < deformables_.size(); ++i)
        if (deformables_[i].domain)
            ids.push_back({identity_, static_cast<std::uint32_t>(i), deformables_[i].generation});
    return ids;
}
bool PhysicsWorld::remove_deformable(DeformableId id) {
    require_idle();
    if (!contains(id))
        return false;
    surface_contacts_.erase(std::remove_if(surface_contacts_.begin(), surface_contacts_.end(),
                                           [&](const auto &c) { return c.mesh == id; }),
                            surface_contacts_.end());
    for (auto &a : attachments_)
        if (a.deformable.world == id.world && a.deformable.slot == id.slot &&
            a.deformable.generation == id.generation)
            remove_constraint(a.constraint);
    node_targets_.erase(std::remove_if(node_targets_.begin(), node_targets_.end(),
                                       [&](const auto &target) { return target.mesh == id; }),
                        node_targets_.end());
    deformables_[id.slot].domain.reset();
    if (deformables_[id.slot].generation != std::numeric_limits<std::uint32_t>::max())
        ++deformables_[id.slot].generation;
    prune_granular_contacts();
    prune_mpm_contacts();
    return true;
}
ConstraintId PhysicsWorld::attach(DeformableId mesh, std::uint32_t node, BodyId rigid, avbd::float3 local) {
    require_idle();
    const auto &domain = deformable(mesh);
    auto &body = reference_body(rigid);
    if (node >= domain.nodes().size() || domain.nodes()[node].inverse_mass <= 0 || !finite(local))
        throw std::invalid_argument("Attachment needs a dynamic vertex and a finite local anchor");
    float node_mass = 1 / domain.nodes()[node].inverse_mass;
    float penalty = (body.mass > 0 ? std::sqrt(node_mass * body.mass) : node_mass) /
                    float(config_.timestep * config_.timestep);
    if (!std::isfinite(penalty) || penalty <= 0)
        throw std::invalid_argument("Attachment penalty exceeds numeric range");
    auto id = register_constraint(new AttachmentPenalty(&solver_, &body, local, penalty));
    try {
        attachments_.push_back({id, mesh, node, {}, penalty});
    } catch (...) {
        remove_constraint(id);
        throw;
    }
    return id;
}
void PhysicsWorld::set_coupling_iterations(int iterations, float early_exit_tolerance) {
    require_idle();
    if (iterations < 1 || iterations > 256)
        throw std::invalid_argument("Coupling iteration budget must be 1 to 256");
    if (!std::isfinite(early_exit_tolerance) || early_exit_tolerance < 0)
        throw std::invalid_argument("Coupling stopping tolerance must be finite and nonnegative");
    coupling_iterations_ = iterations;
    coupling_early_exit_tolerance_ = early_exit_tolerance;
}
void PhysicsWorld::record_rigid_profile(const AvbdStages &rigid) {
    const auto &s = rigid.statistics();
    cpu_profile_.bodies = s.bodies; cpu_profile_.forces = s.forces; cpu_profile_.contacts = s.contacts;
    cpu_profile_.broadphase_ms += s.broadphase_milliseconds;
    cpu_profile_.preparation_ms += s.initialize_milliseconds;
    cpu_profile_.primal_ms += s.primal_milliseconds;
    cpu_profile_.dual_ms += s.dual_milliseconds;
    cpu_profile_.finish_ms += s.finish_milliseconds;
    cpu_profile_.buffer_growths += s.buffer_growths;
    const auto broadphase = rigid_broadphase_.statistics();
    cpu_profile_.moved_proxies += broadphase.moved_proxies;
    cpu_profile_.broadphase_rebuilds += broadphase.rebuilds;
    cpu_profile_.manifold_allocations += broadphase.manifold_allocations;
}

void PhysicsWorld::solve_domains() {
    surface_contact_count_ = 0;
    warmstarted_surface_contacts_ = 0;
    swept_surface_hits_ = 0;
    surface_triangles_ = surface_candidates_ = surface_node_visits_ = 0;
    bool has_domains = false, has_attachments = false;
    for (auto &s : deformables_)
        if (s.domain) {
            has_domains = true;
            s.domain->predict(solver_.dt, solver_.gravity);
        }
    coupling_error_ = 0;
    coupling_update_error_ = 0;
    coupling_iterations_used_ = 0;
    coupling_converged_ = true;
    if (!rigid_stages_) rigid_stages_ = std::make_unique<AvbdStages>(solver_);
    auto &rigid = *rigid_stages_;
    rigid.set_profiling(cpu_policy_.profiling);
    if (!rigid_activity_) rigid_activity_ = std::make_unique<RigidActivity>();
    const bool has_mpm = std::any_of(mpm_.begin(), mpm_.end(), [](const auto &s) { return bool(s.domain); });
    const bool has_grains = std::any_of(granular_.slots.begin(), granular_.slots.end(), [](const auto &s) { return s.alive; });
    const bool rigid_only = !has_domains && !has_mpm && !has_grains;
    rigid_activity_->prepare(solver_, cpu_policy_.sleeping && rigid_only, solver_.dt,
                             cpu_policy_.sleep_linear_velocity, cpu_policy_.sleep_angular_velocity,
                             cpu_policy_.sleep_delay);
    rigid_broadphase_.set_activity([this](const auto *b) { return rigid_activity_->active(b); },
                                  [this](auto *b) { rigid_activity_->wake(b); });
    if (!has_domains) {
        rigid.begin(&rigid_broadphase_, [this](auto *force) { return retire_force(force); },
                    rigid_activity_->enabled() ? AvbdStages::Activity([this](const auto *body) { return rigid_activity_->active(body); }) : AvbdStages::Activity{});
        unsigned converged = 0;
        for (int iteration = 0; iteration < solver_.iterations; ++iteration) {
            rigid.primal();
            rigid.dual();
            ++cpu_profile_.iterations;
            if (cpu_policy_.adaptive_iterations && rigid_only && unsigned(iteration+1) >= cpu_policy_.minimum_iterations) {
                converged = rigid.converged(cpu_policy_.linear_tolerance,cpu_policy_.angular_tolerance) ? converged+1 : 0;
                if (converged >= cpu_policy_.converged_iterations) break;
            }
        }
        rigid.finish();
        record_rigid_profile(rigid);
        return;
    }
    for (auto &a : attachments_)
        if (contains(a.constraint)) {
            a.dual = {};
            const auto &nodes = deformable(a.deformable).nodes();
            auto *joint = static_cast<AttachmentPenalty *>(constraints_[a.constraint.slot].force);
            const float node_mass = 1 / nodes[a.node].inverse_mass;
            a.penalty = (joint->bodyB->mass > 0 ? std::sqrt(node_mass * joint->bodyB->mass) : node_mass) /
                        (solver_.dt * solver_.dt);
            if (!std::isfinite(a.penalty) || a.penalty <= 0)
                throw std::runtime_error("Attachment penalty exceeds numeric range");
            joint->stiffnessLin = a.penalty;
            has_attachments = true;
        }
    rigid.begin(&rigid_broadphase_, [this](auto *force) { return retire_force(force); });
    auto &contacts = surface_contacts_;
    for (auto &c : contacts)
        c.seen = false;
    auto surface_point = [&](const SurfaceContact &c) {
        avbd::float3 p{};
        for (int i = 0; i < 3; ++i)
            p += deformables_[c.mesh.slot].domain->nodes()[c.nodes[i]].position * c.weights[i];
        return p;
    };
    // CPU narrowphase: persistent near contacts plus swept candidates for initially
    // separated pairs. Response patches are still linearised for the common step.
    std::vector<std::uint32_t> face_candidates;
    for (std::size_t index = 0; index < deformables_.size(); ++index) {
        auto &mesh_slot = deformables_[index];
        const auto &domain = mesh_slot.domain;
        if (!domain || domain->description().collision == DeformableDesc::Collision::disabled)
            continue;
        auto &bounds = mesh_slot.surface_bounds;
        bounds.clear();
        for (const auto &face : domain->description().surface) {
            const auto &first = domain->nodes()[face[0]];
            Bounds box = sphere_motion_bounds(first.initial, first.predicted, 0);
            for (int i = 1; i < 3; ++i) {
                const auto &node = domain->nodes()[face[i]];
                box = merge_bounds(box, sphere_motion_bounds(node.initial, node.predicted, 0));
            }
            bounds.push_back(box);
        }
        auto &tree = mesh_slot.surface_tree;
        if (tree.size() != bounds.size() || mesh_slot.rebuild_age++ % 64 == 0)
            tree.build(bounds);
        else
            tree.refit(bounds);
        surface_triangles_ += bounds.size();
        for (auto &slot : slots_) {
            auto *body = slot.body;
            if (!body ||
                (body->shape != avbd::Rigid::Shape::sphere &&
                 domain->description().collision != DeformableDesc::Collision::frictional_shapes) ||
                !allows_collision(slot.filter, domain->description().filter))
                continue;
            auto centre = body->mass > 0 ? body->inertialLin : body->positionLin;
            auto start = body->initialLin;
            if (slot.motion == Motion::kinematic)
                start -= body->velocityLin * solver_.dt;
            auto body_id = id_of(body);
            DeformableId mesh_id{identity_, static_cast<std::uint32_t>(index),
                                 deformables_[index].generation};
            face_candidates.clear();
            surface_node_visits_ += tree.query(sphere_motion_bounds(start, centre, body->radius + .01f),
                                               [&](auto face) { face_candidates.push_back(face); });
            std::sort(face_candidates.begin(), face_candidates.end());
            surface_candidates_ += face_candidates.size();
            for (auto face_index : face_candidates) {
                const auto &face = domain->description().surface[face_index];
                std::array<avbd::float3, 3> positions, initial;
                for (int i = 0; i < 3; ++i) {
                    positions[i] = domain->nodes()[face[i]].predicted;
                    initial[i] = domain->nodes()[face[i]].initial;
                }
                if (!swept_bounds_overlap(start, centre, body->radius + .01f, initial, positions))
                    continue;
                std::vector<BoxTriangleContact> patches;
                const bool sphere = body->shape == avbd::Rigid::Shape::sphere;
                if (!sphere) {
                    auto manifold =
                        box_triangle(centre, body->mass > 0 ? body->inertialAng : body->positionAng,
                                     body->size * .5f, positions);
                    if (manifold.unresolved)
                        throw StepRejected(StepFailure::collision_search,
                                           "Box/triangle feature query unresolved");
                    patches = std::move(manifold.contacts);
                } else {
                    auto hit = closest_triangle(centre, positions);
                    auto old = closest_triangle(start, initial);
                    auto delta = centre - hit.point;
                    auto old_delta = start - old.point;
                    float distance = avbd::length(delta);
                    bool swept = false;
                    avbd::float3 swept_normal{};
                    if (avbd::length(old_delta) > body->radius + .01f) {
                        auto trace = sweep_sphere_triangle(start, centre, initial, positions, body->radius);
                        if (trace.status == SweepStatus::unresolved)
                            throw StepRejected(StepFailure::collision_search,
                                               "Sphere/triangle sweep exhausted its numerical budget");
                        if (trace.status == SweepStatus::hit) {
                            swept = true;
                            swept_normal = trace.normal;
                            hit.weights = trace.surface.weights;
                            hit.point = {};
                            for (int i = 0; i < 3; ++i)
                                hit.point += positions[i] * hit.weights[i];
                            ++swept_surface_hits_;
                        } else if (distance > body->radius + .01f)
                            continue;
                    }
                    auto normal = swept ? swept_normal
                                  : distance > 1e-7f
                                      ? delta / distance
                                      : avbd::cross(positions[1] - positions[0], positions[2] - positions[0]);
                    float normal_length = avbd::length(normal);
                    if (normal_length < 1e-7f)
                        continue;
                    normal = normal / normal_length;
                    if (!swept && avbd::dot(normal, old_delta) < 0)
                        normal = -normal;
                    patches.push_back(
                        {avbd::rotate(avbd::conjugate(body->initialAng), -normal * body->radius), normal, hit,
                         0, 0});
                }
                for (const auto &patch : patches) {
                    const auto &hit = patch.surface;
                    const auto normal = patch.normal;
                    float inverse_mass = 0;
                    for (int i = 0; i < 3; ++i)
                        inverse_mass +=
                            domain->nodes()[face[i]].inverse_mass * hit.weights[i] * hit.weights[i];
                    if (inverse_mass == 0 && body->mass == 0)
                        continue;
                    std::array<std::uint32_t, 3> feature{UINT32_MAX, UINT32_MAX, UINT32_MAX};
                    int feature_size = 0;
                    for (int i = 0; i < 3; ++i)
                        if (hit.weights[i] > 1e-6f)
                            feature[feature_size++] = face[i];
                    std::sort(feature.begin(), feature.end());
                    std::uint32_t side = 0;
                    if (feature_size == 3) {
                        const auto &nodes = domain->nodes();
                        auto canonical_normal =
                            avbd::cross(nodes[feature[1]].predicted - nodes[feature[0]].predicted,
                                        nodes[feature[2]].predicted - nodes[feature[0]].predicted);
                        side = avbd::dot(canonical_normal, normal) < 0 ? 1 : 0;
                    }
                    // Adjacent triangles sharing the same closest point represent
                    // one contact, rather than two independent applications.
                    bool duplicate = false;
                    for (const auto &c : contacts)
                        if (c.seen && c.mesh == mesh_id && c.body == body_id &&
                            avbd::lengthSq(c.force->surface - hit.point) < 1e-12f &&
                            avbd::dot(c.force->normal, normal) > .99999f)
                            duplicate = true;
                    if (duplicate)
                        continue;
                    float mass = inverse_mass > 0 ? 1 / inverse_mass : body->mass;
                    if (body->mass > 0 && inverse_mass > 0)
                        mass = std::sqrt(mass * body->mass);
                    const float penalty = mass / (solver_.dt * solver_.dt);
                    if (!std::isfinite(penalty) || penalty <= 0)
                        throw std::runtime_error("Surface contact penalty exceeds numeric range");
                    auto match = std::find_if(contacts.begin(), contacts.end(), [&](const auto &c) {
                        return c.body == body_id && c.mesh == mesh_id && c.feature == feature &&
                               c.side == side && c.rigid_feature == patch.rigid_feature;
                    });
                    if (match != contacts.end() && match->seen)
                        continue;
                    if (match == contacts.end()) {
                        if (next_surface_contact_ == UINT64_MAX)
                            throw std::overflow_error("Surface contact identity space exhausted");
                        contacts.push_back({{identity_, next_surface_contact_++},
                                            body_id,
                                            mesh_id,
                                            feature,
                                            face,
                                            side,
                                            hit.weights,
                                            std::make_unique<SurfaceContactPenalty>(&solver_, body)});
                        match = contacts.end() - 1;
                    }
                    auto &c = *match;
                    auto *force = c.force.get();
                    const auto old_normal = force->normal;
                    const float cosine = avbd::dot(old_normal, normal);
                    const bool warmstart =
                        surface_warmstarting_ && c.age > 0 && force->dual < 0 && cosine > .5f &&
                        avbd::lengthSq(force->surface - hit.point) < body->radius * body->radius * .25f;
                    float normal_dual = 0;
                    avbd::float3 tangent_dual{};
                    if (warmstart) {
                        const float scale = .8f * force->penalty / penalty;
                        normal_dual = force->dual * scale;
                        // Minimal rotation transports the tangential force into the
                        // new contact plane; normal reversal invalidates history.
                        auto axis = avbd::cross(old_normal, normal);
                        auto old_tangent = force->tangent_dual;
                        tangent_dual = (old_tangent + avbd::cross(axis, old_tangent) +
                                        avbd::cross(axis, avbd::cross(axis, old_tangent)) / (1 + cosine)) *
                                       scale;
                        ++warmstarted_surface_contacts_;
                    }
                    force->normal = normal;
                    force->surface = hit.point;
                    force->radius = sphere ? body->radius : 0;
                    force->penalty = penalty;
                    force->dual = normal_dual;
                    force->friction = 0;
                    if (domain->description().collision == DeformableDesc::Collision::frictional_spheres ||
                        domain->description().collision == DeformableDesc::Collision::frictional_shapes)
                        force->friction =
                            std::sqrt(domain->description().friction) * std::sqrt(body->friction);
                    force->tangent_dual =
                        friction_disk(tangent(tangent_dual, normal), force->friction_bound());
                    force->local_point = patch.local_point;
                    force->initial_surface = {};
                    force->prescribed_displacement = {};
                    for (int i = 0; i < 3; ++i)
                        force->initial_surface += initial[i] * hit.weights[i];
                    if (slot.motion == Motion::kinematic)
                        force->prescribed_displacement =
                            (body->velocityLin +
                             avbd::cross(body->velocityAng,
                                         sphere ? -normal * body->radius
                                                : avbd::rotate(body->positionAng, force->local_point))) *
                            solver_.dt;
                    c.rigid_feature = patch.rigid_feature;
                    c.nodes = face;
                    c.weights = hit.weights;
                    c.seen = true;
                    ++c.age;
                }
            }
        }
    }
    for (auto &contact : contacts)
        if (!contact.seen) {
            retire_force(contact.force.get());
            contact.force.release();
        }
    contacts.erase(std::remove_if(contacts.begin(), contacts.end(), [](const auto &c) { return !c.seen; }),
                   contacts.end());
    rigid.refresh_constraints();
    const bool coupled = has_attachments || !contacts.empty();
    const int outer_count = coupled ? coupling_iterations_ : 1;
    coupling_converged_ = !coupled;
    std::vector<std::vector<NodeTarget>> targets(deformables_.size());
    std::vector<std::vector<SurfaceTarget>> contact_targets(deformables_.size());
    for (int iteration = 0; iteration < outer_count; ++iteration) {
        for (auto &a : attachments_)
            if (contains(a.constraint)) {
                auto *joint = static_cast<AttachmentPenalty *>(constraints_[a.constraint.slot].force);
                joint->rA = deformable(a.deformable).nodes()[a.node].position - a.dual;
            }
        for (auto &c : contacts) {
            c.before = surface_point(c);
            c.force->surface = c.before;
        }
        for (int i = 0; i < solver_.iterations; ++i) {
            ++cpu_profile_.iterations;
            rigid.primal();
            rigid.dual();
        }
        for (auto &t : targets)
            t.clear();
        for (auto &t : contact_targets)
            t.clear();
        for (const auto &c : contacts) {
            const auto &f = *c.force;
            contact_targets[c.mesh.slot].push_back(
                {c.nodes,
                 c.weights,
                 f.normal,
                 f.plane_limit() + f.dual,
                 f.penalty,
                 0,
                 f.initial_surface + f.rigid_displacement() + f.tangent_dual,
                 f.friction_bound() * f.penalty * solver_.dt * solver_.dt,
                 {}});
        }
        for (auto &a : attachments_)
            if (contains(a.constraint)) {
                auto *joint = static_cast<AttachmentPenalty *>(constraints_[a.constraint.slot].force);
                const auto point =
                    avbd::transform(joint->bodyB->positionLin, joint->bodyB->positionAng, joint->rB);
                targets[a.deformable.slot].push_back({a.node, point + a.dual, a.penalty, {}});
            }
        for (const auto &target : node_targets_)
            if (target.stiffness > 0)
                targets[target.mesh.slot].push_back({target.node, target.position, target.stiffness, {}});
        std::vector<avbd::float3> before;
        for (const auto &a : attachments_)
            if (contains(a.constraint))
                before.push_back(deformable(a.deformable).nodes()[a.node].position);
        for (std::size_t i = 0; i < deformables_.size(); ++i)
            if (deformables_[i].domain)
                deformables_[i].domain->solve(solver_.dt, solver_.iterations, targets[i], contact_targets[i]);
        coupling_error_ = 0;
        float dual_error = 0;
        std::size_t index = 0;
        for (auto &c : contacts) {
            auto &f = *c.force;
            auto point = surface_point(c);
            float gap = f.gap(point);
            if (!std::isfinite(gap) || !finite(point))
                throw StepRejected(StepFailure::nonfinite, "Non-finite surface contact iterate");
            f.dual = std::min(0.f, f.dual + gap);
            auto next_tangent = friction_disk(f.tangent_dual + f.slip(point), f.friction_bound());
            if (!finite(next_tangent))
                throw StepRejected(StepFailure::nonfinite, "Non-finite friction iterate");
            coupling_error_ = std::max(coupling_error_, avbd::length(next_tangent - f.tangent_dual));
            f.tangent_dual = next_tangent;
            coupling_error_ = std::max(coupling_error_, std::abs(std::min(gap, -f.dual)));
            dual_error = std::max(dual_error, avbd::length(point - c.before));
        }
        for (auto &a : attachments_)
            if (contains(a.constraint)) {
                auto *joint = static_cast<AttachmentPenalty *>(constraints_[a.constraint.slot].force);
                const auto point =
                    avbd::transform(joint->bodyB->positionLin, joint->bodyB->positionAng, joint->rB);
                const auto node = deformable(a.deformable).nodes()[a.node].position;
                const auto error = point - node;
                if (!finite(error) || !finite(node))
                    throw StepRejected(StepFailure::nonfinite, "Non-finite attachment iterate");
                a.dual += error;
                coupling_error_ = std::max(coupling_error_, avbd::length(error));
                dual_error = std::max(dual_error, avbd::length(node - before[index++]));
            }
        coupling_iterations_used_ = iteration + 1;
        coupling_update_error_ = dual_error;
        if (iteration > 0 && coupling_error_ < coupling_early_exit_tolerance_ &&
            dual_error < coupling_early_exit_tolerance_) {
            coupling_converged_ = true;
            break;
        }
    }
    if (coupled && coupling_early_exit_tolerance_ == 0)
        coupling_converged_ = coupling_error_ < 1e-6f && coupling_update_error_ < 1e-6f;
    for (auto &c : contacts) {
        c.force->surface = surface_point(c);
        if (c.force->dual < 0)
            ++surface_contact_count_;
    }
    rigid.finish();
    record_rigid_profile(rigid);
    for (auto &s : deformables_)
        if (s.domain)
            s.domain->finish(solver_.dt, config_.damping);
}
std::vector<SurfaceContactState> PhysicsWorld::surface_contacts() const {
    std::vector<SurfaceContactState> result;
    for (const auto &c : surface_contacts_) {
        const auto &f = *c.force;
        result.push_back({c.id, c.body, c.mesh, c.feature, c.side, c.age, f.surface, f.normal,
                          f.tangent_dual * -f.penalty, -f.dual * f.penalty, f.dual < 0, c.rigid_feature});
    }
    return result;
}
AdvanceResult PhysicsWorld::advance(double elapsed, bool paused) {
    require_idle();
    const auto count = submit_intervals(pending_, elapsed, config_.timestep, config_.max_substeps, paused,
                                        [this] { step(); });
    return {count, time(), pending_};
}
} // namespace fidgets::physics
