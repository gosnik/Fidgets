#include "coupling/mpm_rigid_contact.hpp"
#include "solvers/rotation.hpp"
#include "world.hpp"
#include <algorithm>
#include <cmath>

namespace fidgets::physics {
MpmId PhysicsWorld::create_mpm(MpmGridDescription grid, std::vector<MpmPoint> points) {
    require_idle();
    if (!deformables().empty())
        throw std::invalid_argument("XPBD–MPM interaction is not implemented");
    for (const auto &grain : granular_.slots)
        if (grain.alive && grain.state.radius < grid.spacing)
            throw std::invalid_argument("DEM–MPM requires grain radius at least grid spacing");
    auto domain = std::make_unique<MpmDomain>(grid, std::move(points));
    unsigned i = 0;
    while (i < mpm_.size() && (mpm_[i].domain || mpm_[i].generation == UINT32_MAX))
        ++i;
    if (i == mpm_.size()) {
        if (i >= 4096)
            throw std::length_error("MPM domain capacity exhausted");
        mpm_.push_back({});
    }
    mpm_[i].domain = std::move(domain);
    return {identity_, i, mpm_[i].generation};
}
bool PhysicsWorld::contains(MpmId id) const {
    return id.world == identity_ && id.slot < mpm_.size() && mpm_[id.slot].domain &&
           mpm_[id.slot].generation == id.generation;
}
const MpmDomain &PhysicsWorld::mpm(MpmId id) const {
    if (!contains(id))
        throw std::out_of_range("Stale or foreign MPM handle");
    return *mpm_[id.slot].domain;
}
std::vector<MpmId> PhysicsWorld::mpm_domains() const {
    std::vector<MpmId> ids;
    for (unsigned i = 0; i < mpm_.size(); ++i)
        if (mpm_[i].domain)
            ids.push_back({identity_, i, mpm_[i].generation});
    return ids;
}
bool PhysicsWorld::remove_mpm(MpmId id) {
    require_idle();
    if (!contains(id))
        return false;
    mpm_targets_.erase(std::remove_if(mpm_targets_.begin(),mpm_targets_.end(),[&](const auto &t){return t.material==id;}),mpm_targets_.end());
    auto &slot = mpm_[id.slot];
    slot.domain.reset();
    if (slot.generation != UINT32_MAX)
        ++slot.generation;
    prune_mpm_contacts();
    return true;
}
namespace {
std::pair<float, avbd::float3> mpm_distance(const avbd::Rigid &body, avbd::float3 point) {
    using namespace avbd;
    const auto p = rotate(conjugate(body.positionAng), point - body.positionLin);
    float distance = 0;
    float3 normal{};
    if (body.shape == Rigid::Shape::sphere) {
        const float radius = length(p);
        distance = radius - body.size.x * .5f;
        normal = radius > 1e-8f ? p / radius : float3{0, 0, 1};
    } else {
        const auto half = body.size * .5f;
        float3 nearest{};
        for (unsigned i = 0; i < 3; ++i)
            nearest[i] = std::clamp(p[i], -half[i], half[i]);
        const auto delta = p - nearest;
        distance = length(delta);
        if (distance > 0)
            normal = delta / distance;
        else {
            unsigned axis = 0;
            for (unsigned i = 1; i < 3; ++i)
                if (half[i] - std::abs(p[i]) < half[axis] - std::abs(p[axis]))
                    axis = i;
            distance = std::abs(p[axis]) - half[axis];
            normal[axis] = p[axis] >= 0 ? 1.f : -1.f;
        }
    }
    return {distance, rotate(body.positionAng, normal)};
}
} // namespace
void PhysicsWorld::prune_mpm_contacts() {
    mpm_contacts_.erase(std::remove_if(mpm_contacts_.begin(), mpm_contacts_.end(),
                                       [&](const auto &c) {
                                           return !contains(c.material) ||
                                                  (c.grain.world ? !contains(c.grain) ||
                                                   !allows_collision(CollisionFilter{}, collision_filter(c.grain)) :
                                                   !contains(c.body) || !allows_collision(CollisionFilter{}, collision_filter(c.body)));
                                       }),
                        mpm_contacts_.end());
}
void PhysicsWorld::set_mpm_targets(const std::vector<WorldMpmTarget> &targets) {
    require_idle();
    if(targets.size()>131072)throw std::invalid_argument("Too many material targets");
    std::vector<std::pair<unsigned,unsigned>> keys;
    for(const auto &t:targets){
        if(!contains(t.material)||t.point>=mpm(t.material).points().size()||
           !std::isfinite(t.position.x)||!std::isfinite(t.position.y)||!std::isfinite(t.position.z)||
           std::max({std::abs(t.position.x),std::abs(t.position.y),std::abs(t.position.z)})>1024||
           !std::isfinite(t.frequency)||t.frequency<=0||t.frequency>100||
           !std::isfinite(t.max_acceleration)||t.max_acceleration<=0||t.max_acceleration>100)
            throw std::invalid_argument("Invalid material target");
        keys.emplace_back(t.material.slot,t.point);
    }
    std::sort(keys.begin(),keys.end());
    if(std::adjacent_find(keys.begin(),keys.end())!=keys.end())throw std::invalid_argument("Repeated material target");
    mpm_targets_=targets;
}
void PhysicsWorld::prepare_mpm() {
    mpm_contacts_.clear();
    mpm_statistics_ = {};
    mpm_statistics_.timestep = solver_.dt;
    try {
        for (unsigned material = 0; material < mpm_.size(); ++material)
            if (auto &domain = mpm_[material].domain) {
                domain->particle_to_grid(solver_.dt);
                domain->update_grid({0, 0, config_.gravity_z});
                for(const auto &target:mpm_targets_)if(target.material.slot==material){
                    const auto &p=domain->points()[target.point];
                    auto acceleration=(target.position-p.position)*(target.frequency*target.frequency)-p.velocity*(2*target.frequency);
                    const float magnitude=avbd::length(acceleration);
                    if(magnitude>target.max_acceleration)acceleration=acceleration*(target.max_acceleration/magnitude);
                    domain->apply_particle_impulse(target.point,acceleration*(p.mass*solver_.dt));
                }
                const float spacing = domain->grid_spacing();
                for (unsigned node = 0; node < domain->grid().size(); ++node) {
                    if (domain->grid()[node].mass <= 0)
                        continue;
                    const auto point = domain->grid_position(node);
                    for (unsigned body = 0; body < slots_.size(); ++body)
                        if (auto *b = slots_[body].body) {
                            if (!allows_collision(CollisionFilter{}, slots_[body].filter))
                                continue;
                            if (++mpm_statistics_.visits > 1048576)
                                throw std::length_error("MPM boundary visit capacity exhausted");
                            // Conservative sphere rejection before rotating into each
                            // box frame. A shared playground has many distant bodies.
                            const auto delta=point-b->positionLin;
                            const float reach=b->radius+.5f*spacing;
                            if(avbd::lengthSq(delta)>reach*reach)continue;
                            const auto [distance, normal] = mpm_distance(*b, point);
                            if (distance > .5f * spacing)
                                continue;
                            if (distance < -2 * spacing)
                                throw StepRejected(StepFailure::mpm_stability,
                                                   "MPM grid deeply embedded in rigid boundary");
                            if (mpm_contacts_.size() >= 65536)
                                throw std::length_error("MPM boundary contact capacity exhausted");
                            mpm_contacts_.push_back(
                                {{identity_, material, mpm_[material].generation},
                                 {identity_, body, slots_[body].generation},
                                 node,
                                 point,
                                 normal,
                                 {},
                                 {}});
                        }
                    for (unsigned grain = 0; grain < granular_.slots.size(); ++grain) {
                        const auto &slot = granular_.slots[grain];
                        if (!slot.alive || !allows_collision(CollisionFilter{}, slot.filter)) continue;
                        if (++mpm_statistics_.visits > 1048576)
                            throw std::length_error("MPM boundary visit capacity exhausted");
                        const auto delta = point - slot.state.position;
                        const float radius = avbd::length(delta), distance = radius - slot.state.radius;
                        if (distance > .5f * spacing) continue;
                        if (distance < -2 * spacing)
                            throw StepRejected(StepFailure::mpm_stability, "MPM grid deeply embedded in grain");
                        if (mpm_contacts_.size() >= 65536)
                            throw std::length_error("MPM boundary contact capacity exhausted");
                        MpmBoundaryContact contact;
                        contact.material = {identity_, material, mpm_[material].generation};
                        contact.grain = {identity_, grain, slot.generation};
                        contact.node = node; contact.point = point;
                        contact.normal = radius > 1e-8f ? delta / radius : avbd::float3{0,0,1};
                        mpm_contacts_.push_back(contact);
                    }
                }
            }
        // Fixed geometry, sequential conservative impulses. AVBD sees each
        // accumulated rigid impulse once in its subsequent inertial prediction.
        for (unsigned iteration = 0; iteration < 4; ++iteration)
            for (auto &contact : mpm_contacts_) {
                auto &domain = *mpm_[contact.material.slot].domain;
                if (contact.grain.world) {
                    auto &slot = granular_.slots[contact.grain.slot];
                    auto &grain = slot.state;
                    MpmRigidContact c;
                    c.grid_mass = domain.grid()[contact.node].mass;
                    c.grid_velocity = domain.grid()[contact.node].velocity;
                    c.body_mass = grain.mass; c.body_velocity = grain.velocity;
                    c.body_velocity.z += config_.gravity_z * solver_.dt;
                    c.body_angular_velocity = grain.angular_velocity;
                    c.body_center = grain.position; c.body_rotation = grain.rotation;
                    c.body_inertia = {grain.inertia, grain.inertia, grain.inertia};
                    c.friction = slot.material.friction; c.point = contact.point; c.normal = contact.normal;
                    const auto exchange = exchange_mpm_rigid(c);
                    domain.apply_grid_impulse(contact.node, exchange.grid_impulse);
                    grain.velocity += exchange.body_impulse / grain.mass;
                    grain.angular_velocity += exchange.body_angular_impulse / grain.inertia;
                    contact.grid_impulse += exchange.grid_impulse;
                    contact.body_angular_impulse += exchange.body_angular_impulse;
                    mpm_statistics_.dissipation += exchange.dissipation;
                    continue;
                }
                auto &slot = slots_[contact.body.slot];
                auto &body = *slot.body;
                MpmRigidContact c;
                c.grid_mass = domain.grid()[contact.node].mass;
                c.grid_velocity = domain.grid()[contact.node].velocity;
                c.body_mass = body.mass;
                c.body_velocity = body.velocityLin;
                if (slot.motion == Motion::dynamic)
                    c.body_velocity.z += config_.gravity_z * solver_.dt;
                c.body_angular_velocity = body.velocityAng;
                c.body_center = body.positionLin;
                c.body_rotation = body.positionAng;
                c.body_inertia = body.moment;
                c.friction = body.friction;
                c.point = contact.point;
                c.normal = contact.normal;
                const auto exchange = exchange_mpm_rigid(c);
                domain.apply_grid_impulse(contact.node, exchange.grid_impulse);
                if (slot.motion == Motion::dynamic) {
                    body.velocityLin += exchange.body_impulse / body.mass;
                    body.velocityAng += inverse_inertia_multiply(body.moment, body.positionAng,
                                                                 exchange.body_angular_impulse);
                }
                contact.grid_impulse += exchange.grid_impulse;
                contact.body_angular_impulse += exchange.body_angular_impulse;
                mpm_statistics_.dissipation += exchange.dissipation;
                mpm_statistics_.boundary_work += exchange.boundary_work;
            }
    } catch (const StepRejected &) {
        throw;
    } catch (const std::runtime_error &error) {
        throw StepRejected(StepFailure::mpm_stability, error.what());
    }
}
void PhysicsWorld::finish_mpm() {
    try {
        for (auto &slot : mpm_)
            if (slot.domain) {
                slot.domain->grid_to_particle(config_.damping);
                slot.domain->commit();
            }
    } catch (const StepRejected &) {
        throw;
    } catch (const std::runtime_error &error) {
        throw StepRejected(StepFailure::mpm_stability, error.what());
    }
}
} // namespace fidgets::physics
