#include "collision/triangle.hpp"
#include "coupling/triangle_kinematics.hpp"
#include "solvers/rotation.hpp"
#include "world.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>

namespace fidgets::physics {
namespace {
using avbd::float3;
constexpr unsigned absent = UINT32_MAX;
bool finite(float3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

} // namespace
GrainId PhysicsWorld::create_grain(const GrainDesc &d) {
    require_idle();
    for (const auto &material : mpm_)
        if (material.domain && d.radius < material.domain->grid_spacing())
            throw std::invalid_argument("DEM–MPM requires grain radius at least grid spacing");
    const auto state = make_grain_state(d);
    unsigned i = 0;
    while (i < granular_.slots.size() &&
           (granular_.slots[i].alive || granular_.slots[i].generation == UINT32_MAX))
        ++i;
    if (i >= config_.granular.max_grains)
        throw std::length_error("Granular object capacity exhausted");
    if (i == granular_.slots.size())
        granular_.slots.push_back({});
    auto &slot = granular_.slots[i];
    slot.state = state;
    slot.material = d.material;
    slot.filter = d.filter;
    slot.alive = true;
    return {identity_, i, slot.generation};
}
bool PhysicsWorld::contains(GrainId id) const {
    return id.world == identity_ && id.slot < granular_.slots.size() && granular_.slots[id.slot].alive &&
           granular_.slots[id.slot].generation == id.generation;
}
GrainState PhysicsWorld::state(GrainId id) const {
    if (!contains(id))
        throw std::out_of_range("Stale grain handle");
    return granular_.slots[id.slot].state;
}
DemMaterial PhysicsWorld::grain_material(GrainId id) const {
    if (!contains(id)) throw std::out_of_range("Stale grain handle");
    return granular_.slots[id.slot].material;
}
std::vector<GrainId> PhysicsWorld::grains() const {
    std::vector<GrainId> out;
    for (unsigned i = 0; i < granular_.slots.size(); ++i)
        if (granular_.slots[i].alive)
            out.push_back({identity_, i, granular_.slots[i].generation});
    return out;
}
bool PhysicsWorld::remove_grain(GrainId id) {
    require_idle();
    if (!contains(id))
        return false;
    auto &s = granular_.slots[id.slot];
    grain_targets_.erase(std::remove_if(grain_targets_.begin(), grain_targets_.end(),
                                        [&](const auto &target) { return target.grain == id; }),
                         grain_targets_.end());
    s.alive = false;
    if (s.generation != UINT32_MAX)
        ++s.generation;
    prune_granular_contacts();
    prune_mpm_contacts();
    return true;
}
CollisionFilter PhysicsWorld::collision_filter(GrainId id) const {
    if (!contains(id))
        throw std::out_of_range("Stale grain handle");
    return granular_.slots[id.slot].filter;
}
void PhysicsWorld::set_collision_filter(GrainId id, CollisionFilter filter) {
    require_idle();
    if (!contains(id))
        throw std::out_of_range("Stale grain handle");
    granular_.slots[id.slot].filter = filter;
    prune_granular_contacts();
    prune_mpm_contacts();
}
void PhysicsWorld::prune_granular_contacts() {
    auto &contacts = granular_.contacts;
    contacts.erase(std::remove_if(contacts.begin(), contacts.end(),
                                  [&](const auto &c) {
                                      const auto &k = c.key;
                                      GrainId a{identity_, k[0], k[1]};
                                      if (!contains(a))
                                          return true;
                                      CollisionFilter filter;
                                      if (k[2] == 0) {
                                          GrainId b{identity_, k[3], k[4]};
                                          if (!contains(b))
                                              return true;
                                          filter = collision_filter(b);
                                      } else if (k[2] == 1) {
                                          BodyId b{identity_, k[3], k[4]};
                                          if (!contains(b))
                                              return true;
                                          filter = collision_filter(b);
                                      } else {
                                          DeformableId b{identity_, k[3], k[4]};
                                          if (!contains(b))
                                              return true;
                                          filter = collision_filter(b);
                                      }
                                      return !allows_collision(collision_filter(a), filter);
                                  }),
                   contacts.end());
    granular_.statistics.contacts = contacts.size();
}
void PhysicsWorld::prepare_granular(bool validate_geometry) {
    auto &g = granular_;
    GranularStatistics validation_statistics;
    auto &statistics = validate_geometry ? validation_statistics : g.statistics;
    statistics = {};
    float largest = 0, smallest = INFINITY;
    for (const auto &s : g.slots)
        if (s.alive) {
            largest = std::max(largest, s.state.radius);
            smallest = std::min(smallest, s.state.radius);
        }
    if (largest == 0) {
        if (!validate_geometry)
            g.contacts.clear();
        return;
    }
    const float dt = solver_.dt;
    const auto cfg = config_.granular;
    statistics.minimum_radius = smallest;
    const auto travel = [&](float length, float radius) {
        if (validate_geometry)
            return;
        if (!std::isfinite(length) || length > cfg.max_travel_fraction * radius)
            throw StepRejected(StepFailure::granular_stability,
                               "Granular boundary/grain travel requires a smaller substep");
    };
    for (const auto &s : g.slots)
        if (s.alive)
            travel(dt * (avbd::length(s.state.velocity) + std::abs(solver_.gravity) * dt), s.state.radius);
    for (const auto &s : slots_) if (s.body) {
        const auto &body=*s.body;
        const float motion=dt*(avbd::length(body.velocityLin)+avbd::length(body.velocityAng)*body.radius);
        if(!std::isfinite(motion)){travel(motion,smallest);continue;}
        // A remote mechanism cannot tunnel into grains if the conservative
        // swept enclosing spheres remain disjoint. Keep the travel guard for
        // every potentially interacting pair, including relative grain motion.
        bool reachable=false;
        for(const auto &grain:g.slots)if(grain.alive&&allows_collision(s.filter,grain.filter)){
            const float grain_motion=dt*(avbd::length(grain.state.velocity)+std::abs(solver_.gravity)*dt);
            const float reach=body.radius+grain.state.radius+motion+grain_motion+std::abs(solver_.gravity)*dt*dt;
            if(avbd::lengthSq(body.positionLin-grain.state.position)<=reach*reach){reachable=true;break;}
        }
        if(reachable)travel(motion,smallest);
    }
    for (const auto &s : deformables_)
        if (s.domain)
            for (const auto &n : s.domain->nodes())
                travel(dt * avbd::length(n.velocity), smallest);
    std::vector<float3> grain_impulse(validate_geometry ? 0 : g.slots.size()),
        grain_torque(grain_impulse.size()), body_impulse(validate_geometry ? 0 : slots_.size()),
        body_torque(body_impulse.size());
    std::vector<unsigned> node_offsets(deformables_.size() + 1);
    for (unsigned i = 0; i < deformables_.size(); ++i)
        node_offsets[i + 1] =
            node_offsets[i] + (deformables_[i].domain ? deformables_[i].domain->nodes().size() : 0);
    std::vector<float3> node_impulse(validate_geometry ? 0 : node_offsets.back());
    const unsigned body_offset = g.slots.size(), node_offset = body_offset + slots_.size();
    std::vector<double> stiffness(validate_geometry ? 0 : node_offset + node_offsets.back()),
        damping(stiffness.size());
    std::vector<GranularContact> next;
    struct Candidate {
        unsigned a, kind, b;
        float3 point, normal;
        float overlap;
        unsigned feature = absent;
        std::array<unsigned, 3> nodes{absent, absent, absent};
        std::array<float, 3> weights{};
    };
    const auto emit = [&](const Candidate &c) {
        if (c.overlap <= 0)
            return;
        const auto &a = g.slots[c.a];
        const auto &sa = a.state;
        auto material = a.material;
        if (c.overlap > cfg.max_overlap_fraction * sa.radius)
            throw StepRejected(StepFailure::granular_stability,
                               "Granular overlap exceeds the configured range");
        if (validate_geometry) {
            if (c.kind == 0 && c.overlap > cfg.max_overlap_fraction * g.slots[c.b].state.radius)
                throw StepRejected(StepFailure::granular_stability, "Small grain overlap exceeds range");
            return;
        }
        GranularContact contact;
        contact.key = {c.a, a.generation, c.kind, c.b, 0, c.feature, absent, absent, 0};
        contact.point = c.point;
        float3 vb{}, omega{};
        double response = 0;
        std::vector<unsigned> dofs{c.a};
        if (c.kind == 0) {
            const auto &b = g.slots[c.b];
            const auto &sb = b.state;
            contact.key[4] = b.generation;
            if (c.overlap > cfg.max_overlap_fraction * sb.radius)
                throw StepRejected(StepFailure::granular_stability, "Small grain overlap exceeds range");
            material = mix_dem_material(material, b.material);
            const auto arm = c.point - sb.position;
            vb = sb.velocity + avbd::cross(sb.angular_velocity, arm);
            omega = sb.angular_velocity;
            response = 1 / double(sb.mass) + avbd::lengthSq(arm) / double(sb.inertia);
            dofs.push_back(c.b);
        } else if (c.kind == 1) {
            const auto &slot = slots_[c.b];
            const auto &b = *slot.body;
            contact.key[4] = slot.generation;
            material.friction = std::sqrt(material.friction * b.friction);
            const auto arm = c.point - b.positionLin;
            vb = b.velocityLin + avbd::cross(b.velocityAng, arm);
            omega = b.velocityAng;
            if (b.mass > 0) {
                response = 1 / double(b.mass) +
                           avbd::lengthSq(arm) / double(std::min({b.moment.x, b.moment.y, b.moment.z}));
                dofs.push_back(body_offset + c.b);
            }
        } else {
            const auto &slot = deformables_[c.b];
            const auto &domain = *slot.domain;
            contact.key[4] = slot.generation;
            material.friction =
                domain.description().collision == DeformableDesc::Collision::frictionless_spheres
                    ? 0
                    : std::sqrt(material.friction * domain.description().friction);
            std::array<float3, 3> positions, velocities;
            unsigned feature = 5;
            for (unsigned k = 0; k < 3; ++k) {
                const auto &n = domain.nodes()[c.nodes[k]];
                positions[k] = n.position;
                velocities[k] = n.velocity;
                vb += n.velocity * c.weights[k];
                response += double(c.weights[k]) * c.weights[k] * n.inverse_mass;
                if (c.weights[k] > 1e-6f)
                    contact.key[feature++] = c.nodes[k];
                if (c.weights[k] > 0 && n.inverse_mass > 0)
                    dofs.push_back(node_offset + node_offsets[c.b] + c.nodes[k]);
            }
            std::sort(contact.key.begin() + 5, contact.key.begin() + 8);
            if (feature == 8) {
                const auto &nodes = domain.nodes();
                const auto normal =
                    avbd::cross(nodes[contact.key[6]].position - nodes[contact.key[5]].position,
                                nodes[contact.key[7]].position - nodes[contact.key[5]].position);
                contact.key[8] = avbd::dot(normal, c.normal) < 0 ? 1 : 0;
            }
            omega = triangle_angular_velocity(positions, velocities);
        }
        // Adjacent faces with a common point/normal represent one physical contact.
        // Keep the first face and its barycentric force map, in authored face order.
        if (c.kind == 2)
            for (const auto &old : next)
                if (old.key[0] == c.a && old.key[2] == 2 && old.key[3] == c.b &&
                    avbd::lengthSq(old.point - c.point) < 1e-12f &&
                    avbd::dot(old.history.normal, c.normal) > .99999f)
                    return;
        if (next.size() >= cfg.max_contacts)
            throw StepRejected(StepFailure::collision_search, "Granular contact capacity exhausted");
        const auto arm = c.point - sa.position;
        response += 1 / double(sa.mass) + avbd::lengthSq(arm) / double(sa.inertia);
        for (auto dof : dofs) {
            stiffness[dof] += response * std::max(material.normal_stiffness, material.tangent_stiffness);
            damping[dof] += response * std::max(material.normal_damping, material.tangent_damping);
        }
        auto found = std::lower_bound(g.contacts.begin(), g.contacts.end(), contact.key,
                                      [](const auto &h, const auto &key) { return h.key < key; });
        DemHistory old;
        if (found != g.contacts.end() && found->key == contact.key) {
            old = found->history;
            ++statistics.retained_histories;
        }
        const auto va = sa.velocity + avbd::cross(sa.angular_velocity, arm);
        const auto result = evaluate_dem_contact(
            material, {c.normal, va - vb, c.overlap, .5f * avbd::dot(sa.angular_velocity + omega, c.normal)},
            old, dt);
        contact.history = result.history;
        contact.impulse = result.force * dt;
        grain_impulse[c.a] += contact.impulse;
        grain_torque[c.a] += avbd::cross(arm, contact.impulse);
        if (c.kind == 0) {
            grain_impulse[c.b] -= contact.impulse;
            grain_torque[c.b] += avbd::cross(c.point - g.slots[c.b].state.position, -contact.impulse);
        } else if (c.kind == 1) {
            const auto &b = *slots_[c.b].body;
            if (b.mass > 0) {
                body_impulse[c.b] -= contact.impulse;
                body_torque[c.b] += avbd::cross(c.point - b.positionLin, -contact.impulse);
            } else {
                statistics.boundary_impulse -= contact.impulse;
                statistics.boundary_angular_impulse += avbd::cross(c.point, -contact.impulse);
            }
        } else
            for (unsigned k = 0; k < 3; ++k) {
                const auto &n = deformables_[c.b].domain->nodes()[c.nodes[k]];
                auto impulse = -contact.impulse * c.weights[k];
                if (n.inverse_mass > 0)
                    node_impulse[node_offsets[c.b] + c.nodes[k]] += impulse;
                else {
                    statistics.boundary_impulse += impulse;
                    statistics.boundary_angular_impulse += avbd::cross(n.position, impulse);
                }
            }
        statistics.elastic_energy += result.elastic_energy;
        statistics.maximum_overlap = std::max(statistics.maximum_overlap, c.overlap);
        next.push_back(contact);
    };
    // Sorted cells have side 2*maximum radius, so all mixed-size overlaps are in
    // the same or one of 26 adjacent cells. Coordinates never clamp at a boundary.
    using Cell = std::array<int, 3>;
    std::map<Cell, std::vector<unsigned>> cells;
    const auto cell = [&](float3 p) {
        return Cell{int(std::floor(double(p.x) / (2 * largest))),
                    int(std::floor(double(p.y) / (2 * largest))),
                    int(std::floor(double(p.z) / (2 * largest)))};
    };
    for (unsigned i = 0; i < g.slots.size(); ++i)
        if (g.slots[i].alive)
            cells[cell(g.slots[i].state.position)].push_back(i);
    for (unsigned i = 0; i < g.slots.size(); ++i)
        if (g.slots[i].alive) {
            const auto &a = g.slots[i];
            const auto &sa = a.state;
            const auto at = cell(sa.position);
            unsigned visits = 0;
            for (int z = -1; z <= 1; ++z)
                for (int y = -1; y <= 1; ++y)
                    for (int x = -1; x <= 1; ++x) {
                        auto found = cells.find({at[0] + x, at[1] + y, at[2] + z});
                        if (found == cells.end())
                            continue;
                        for (auto j : found->second)
                            if (j > i) {
                                if (++visits > cfg.max_neighbors)
                                    throw StepRejected(StepFailure::collision_search,
                                                       "Granular neighbour budget exhausted");
                                ++statistics.candidate_visits;
                                const auto &b = g.slots[j];
                                if (!allows_collision(a.filter, b.filter))
                                    continue;
                                auto delta = sa.position - b.state.position;
                                float distance = avbd::length(delta),
                                      overlap = sa.radius + b.state.radius - distance;
                                if (overlap > 0) {
                                    auto normal = distance > 1e-8f ? delta / distance : float3{1, 0, 0};
                                    emit({i, 0, j, sa.position - normal * (sa.radius - .5f * overlap), normal,
                                          overlap});
                                }
                            }
                    }
            for (unsigned j = 0; j < slots_.size(); ++j)
                if (const auto *b = slots_[j].body) {
                    if (++statistics.boundary_visits > cfg.max_boundary_visits)
                        throw StepRejected(StepFailure::collision_search,
                                           "Granular boundary budget exhausted");
                    if (!allows_collision(a.filter, slots_[j].filter))
                        continue;
                    // Avoid a rotated shape query for distant stations in a
                    // shared world. The rigid bounding sphere encloses its box.
                    const auto delta = sa.position - b->positionLin;
                    const float reach = sa.radius + b->radius + COLLISION_MARGIN;
                    if (avbd::lengthSq(delta) > reach * reach)
                        continue;
                    const auto local =
                        avbd::rotate(avbd::conjugate(b->positionAng), sa.position - b->positionLin);
                    float3 normal{}, point{};
                    float overlap = 0;
                    unsigned feature = absent;
                    if (b->shape == avbd::Rigid::Shape::sphere) {
                        const float distance = avbd::length(local);
                        normal = distance > 1e-8f ? local / distance : float3{1, 0, 0};
                        overlap = sa.radius + b->size.x * .5f - distance;
                        point = normal * (b->size.x * .5f - .5f * overlap);
                    } else {
                        const auto half = b->size * .5f;
                        for (unsigned k = 0; k < 3; ++k)
                            point[k] = std::clamp(local[k], -half[k], half[k]);
                        auto delta = local - point;
                        const float distance = avbd::length(delta);
                        if (distance > 1e-8f) {
                            normal = delta / distance;
                            overlap = sa.radius - distance;
                            feature = 0;
                            for (unsigned k = 0; k < 3; ++k)
                                if (local[k] < -half[k] || local[k] > half[k])
                                    feature |= 1u << (2 * k + (local[k] > 0));
                            point -= normal * (.5f * overlap);
                        } else {
                            unsigned axis = 0;
                            for (unsigned k = 1; k < 3; ++k)
                                if (half[k] - std::abs(local[k]) < half[axis] - std::abs(local[axis]))
                                    axis = k;
                            normal[axis] = local[axis] >= 0 ? 1.f : -1.f;
                            overlap = sa.radius + half[axis] - std::abs(local[axis]);
                            point = local;
                            point[axis] = normal[axis] * half[axis];
                            feature = 1u << (2 * axis + (local[axis] >= 0));
                        }
                    }
                    if (overlap > 0)
                        emit({i, 1, j, b->positionLin + avbd::rotate(b->positionAng, point),
                              avbd::rotate(b->positionAng, normal), overlap, feature});
                }
            for (unsigned mesh = 0; mesh < deformables_.size(); ++mesh)
                if (const auto &domain = deformables_[mesh].domain) {
                    if (domain->description().collision == DeformableDesc::Collision::disabled ||
                        !allows_collision(a.filter, domain->description().filter))
                        continue;
                    for (auto face : domain->description().surface) {
                        if (++statistics.boundary_visits > cfg.max_boundary_visits)
                            throw StepRejected(StepFailure::collision_search,
                                               "Granular triangle budget exhausted");
                        const std::array<float3, 3> vertices{domain->nodes()[face[0]].position,
                                                             domain->nodes()[face[1]].position,
                                                             domain->nodes()[face[2]].position};
                        const auto closest = closest_triangle(sa.position, vertices);
                        const auto delta = sa.position - closest.point;
                        const float distance = avbd::length(delta);
                        if (distance < sa.radius) {
                            auto normal = distance > 1e-8f ? delta / distance
                                                           : avbd::cross(vertices[1] - vertices[0],
                                                                         vertices[2] - vertices[0]);
                            const float length = avbd::length(normal);
                            if (length < 1e-8f)
                                throw StepRejected(StepFailure::collision_search,
                                                   "Degenerate granular surface normal");
                            normal = normal / length;
                            emit({i, 2, mesh, closest.point, normal, sa.radius - distance, absent, face,
                                  closest.weights});
                        }
                    }
                }
        }
    if (validate_geometry)
        return;
    for (const auto &target : grain_targets_) {
        const auto &s = g.slots[target.grain.slot].state;
        const auto arm = avbd::rotate(s.rotation, target.local_anchor);
        const auto point = s.position + arm;
        const auto delta = target.position - point;
        const auto velocity = s.velocity + avbd::cross(s.angular_velocity, arm);
        const auto impulse = (delta * target.stiffness - velocity * target.damping) * dt;
        const double response = 1 / double(s.mass) + avbd::lengthSq(arm) / double(s.inertia);
        stiffness[target.grain.slot] += response * target.stiffness;
        damping[target.grain.slot] += response * target.damping;
        grain_impulse[target.grain.slot] += impulse;
        grain_torque[target.grain.slot] += avbd::cross(arm, impulse);
        statistics.boundary_impulse -= impulse;
        statistics.boundary_angular_impulse += avbd::cross(point, -impulse);
        statistics.elastic_energy += .5f * target.stiffness * avbd::lengthSq(delta);
    }
    for (unsigned i = 0; i < stiffness.size(); ++i)
        if (double(dt) * std::sqrt(2 * stiffness[i]) > cfg.stability_fraction ||
            double(dt) * 2 * damping[i] > cfg.stability_fraction)
            throw StepRejected(StepFailure::granular_stability,
                               "DEM stiffness/damping requires a smaller common substep");
    for (unsigned i = 0; i < g.slots.size(); ++i)
        if (g.slots[i].alive) {
            auto &s = g.slots[i].state;
            s.velocity += grain_impulse[i] / s.mass;
            s.angular_velocity += grain_torque[i] / s.inertia;
        }
    for (unsigned i = 0; i < slots_.size(); ++i)
        if (auto *b = slots_[i].body)
            if (b->mass > 0) {
                b->velocityLin += body_impulse[i] / b->mass;
                b->velocityAng += inverse_inertia_multiply(b->moment, b->positionAng, body_torque[i]);
            }
    for (unsigned i = 0; i < deformables_.size(); ++i)
        if (auto &domain = deformables_[i].domain)
            for (unsigned n = 0; n < domain->nodes_.size(); ++n)
                domain->nodes_[n].velocity +=
                    node_impulse[node_offsets[i] + n] * domain->nodes_[n].inverse_mass;
    if (!std::isfinite(statistics.elastic_energy))
        throw StepRejected(StepFailure::nonfinite, "DEM energy diagnostic overflow");
    std::sort(next.begin(), next.end(), [](const auto &a, const auto &b) { return a.key < b.key; });
    g.contacts.swap(next);
    statistics.contacts = g.contacts.size();
}
void PhysicsWorld::finish_granular() {
    const float dt = solver_.dt, decay = std::exp(-config_.damping * dt),
                minimum = granular_.statistics.minimum_radius;
    if (minimum == 0)
        return;
    const auto travel = [&](float3 delta, float radius) {
        if (!finite(delta) || avbd::length(delta) > config_.granular.max_travel_fraction * radius)
            throw StepRejected(StepFailure::granular_stability,
                               "Accepted granular motion exceeds travel range");
    };
    for (auto &slot : granular_.slots)
        if (slot.alive) {
            auto &s = slot.state;
            s.velocity.z += solver_.gravity * dt;
            travel(s.velocity * dt, s.radius);
            s.position += s.velocity * dt;
            s.rotation =
                predict_rotation({s.inertia, s.inertia, s.inertia}, s.rotation, s.angular_velocity, dt);
            s.velocity = s.velocity * decay;
            s.angular_velocity = s.angular_velocity * decay;
            if (!finite(s.position) || !finite(s.velocity) || !finite(s.angular_velocity) ||
                std::max({std::abs(s.position.x), std::abs(s.position.y), std::abs(s.position.z)}) > 1024)
                throw StepRejected(StepFailure::nonfinite, "Invalid granular state");
        }
    for (const auto &s : slots_) if (s.body && s.motion == Motion::dynamic) {
        const auto delta=s.body->positionLin-s.body->initialLin;
        if(!finite(delta)){travel(delta,minimum);continue;}
        const float motion=avbd::length(delta);
        bool reachable=false;
        for(const auto &grain:granular_.slots)if(grain.alive&&allows_collision(s.filter,grain.filter)){
            // Grain travel was validated above before damping. Use its accepted
            // upper bound around the endpoint to enclose the entire grain path.
            const float reach=s.body->radius+grain.state.radius+motion+
                              config_.granular.max_travel_fraction*grain.state.radius;
            if(avbd::lengthSq(s.body->initialLin-grain.state.position)<=reach*reach){reachable=true;break;}
        }
        if(reachable)travel(delta,minimum);
    }
    for (const auto &s : deformables_)
        if (s.domain)
            for (const auto &n : s.domain->nodes())
                travel(n.position - n.initial, minimum);
    // Reject the interval that creates excessive penetration. Waiting until the
    // next prepare would leave retries starting from an already invalid state.
    // This pass uses the same filtered geometry search without changing loads,
    // velocities, accepted contact history or the interval's diagnostics.
    prepare_granular(true);
}
} // namespace fidgets::physics
