#pragma once
#include "contact_cache_fixture.hpp"
#include "physics_engine/compute/rigid_contacts.hpp"
#include "rigid_integration_fixture.hpp"
#include "schedule_fixture.hpp"
namespace fidgets::tests {
constexpr unsigned contacts_case_count = 35;
struct ContactsCase {
    IntegrationCase bodies;
    ScheduleCase graph;
    std::vector<Record> cache;
    Record settings;
    unsigned iterations = 1, error = 0, steps = 1;
    bool pipeline = false, sphere_floor = false;
};
inline ContactsCase contacts_case(unsigned c, unsigned op) {
    ContactsCase f;
    auto &b = f.bodies;
    auto &s = f.graph;
    b = integration_case(1, 0);
    b.count = c == 0                                                             ? 0
              : c == 15                                                          ? 17
              : (c == 14 || c == 16 || c == 24 || c == 26 || c == 27 || c == 33) ? 130
                                                                                 : 2;
    b.capacity = std::max(1u, b.count);
    b.pose.assign(2 * b.capacity, {});
    b.velocity.assign(3 * b.capacity, {});
    b.properties.assign(b.capacity, pack({1, .1f, .1f, .1f}));
    s.count = b.count;
    s.config = {b.capacity, 1, 4, 64};
    s.vertices.assign(b.capacity, {});
    const bool chain = c == 15 || c == 16 || c == 24;
    for (unsigned i = 0; i < b.count; ++i) {
        b.pose[i] = pack({chain ? 0 : float(i / 2) * 3, 0, chain ? float(i) * .98f : float(i % 2) * .98f, 0});
        b.pose[i].w = 0x12345678u ^ i;
        b.pose[b.capacity + i] = pack({0, 0, 0, 1});
        b.velocity[i].w = 1;
        s.vertices[i].x = 1;
        const bool fixed = chain ? i == 0
                                 : (i % 2 == 0 && c != 1 && c != 7 && c != 8 && c != 9 && c != 12 &&
                                    c != 13 && c != 29 && c != 30);
        if (fixed || c == 11) {
            b.properties[i].x = 0;
            b.velocity[i].w = 0;
            s.vertices[i].x = 0;
        }
    }
    if (chain)
        for (unsigned i = 1; i < b.count; ++i)
            s.edges.push_back({i - 1, i, 0, 0});
    else
        for (unsigned i = 0; i + 1 < b.count; i += 2)
            s.edges.push_back({i, i + 1, 0, 0});
    s.edge_count = s.edges.size();
    s.config.edge_capacity = std::max(1u, s.edge_count);
    s.edges.resize(s.config.edge_capacity);
    f.cache.resize(11 * s.config.edge_capacity);
    for (unsigned i = 0; i < s.edge_count; ++i) {
        auto edge = s.edges[i];
        unsigned a = 11 * i;
        float arm = c == 6 ? .2f : 0;
        f.cache[a] = {edge.x, edge.y, 1, 1};
        f.cache[a + 1] = {edge.x, edge.y, 1, 1};
        f.cache[a + 2] = cache_pack({arm, 0, .5f}, c == 26 || c == 27 || c == 32 || c == 33 ? 0 : 1);
        f.cache[a + 3] = cache_pack({arm, 0, -.5f}, c == 26 || c == 27 || c == 32 || c == 33 ? 0 : 1);
        f.cache[a + 4] = cache_pack({arm, 0, .5f});
        f.cache[a + 5] = cache_pack({arm, 0, -.5f});
        f.cache[a + 6] = cache_pack({0, 0, -1});
        f.cache[a + 7] = cache_pack({0, -1, 0});
        f.cache[a + 10] = pack({c == 1 || c == 3 || c == 6 || c == 10 ? 0.f : .5f, .01f, 0, 0});
        if (c == 5 || c == 10 || c == 25 || c == 28) {
            f.cache[a + 8] = pack({-1, .1f, .2f, 0});
            f.cache[a + 9] = pack({1000, 100, 100, 0});
            f.cache[a + 7].w = 1;
        }
    }
    if (c == 3 || c == 4 || c == 6 || c == 25 || c == 34)
        b.velocity[1].x = pack({c == 25 ? 3.f : .3f, 0, 0, 0}).x;
    if (c == 7) {
        b.velocity[0].x = pack({-.1f, 0, 0, 0}).x;
        b.velocity[1].x = pack({.1f, 0, 0, 0}).x;
    }
    if (c == 8)
        b.pose[1].z = pack({1.1f, 0, 0, 0}).x;
    if (c == 9) {
        b.velocity[0].z = pack({1, 0, 0, 0}).x;
        b.velocity[1].z = pack({-1, 0, 0, 0}).x;
    }
    if (c == 10) {
        f.cache[2].x = f.cache[4].x = pack({.2f, 0, 0, 0}).x;
    }
    if (c == 11)
        for (auto &p : b.properties)
            p.y = p.z = p.w = 0x7fc00000u;
    if (c == 12) {
        b.velocity[b.capacity] = pack({.1f, .2f, .3f, 0});
        b.velocity[b.capacity + 1] = pack({-.2f, .1f, 0, 0});
    }
    if (c == 13)
        b.properties[1] = pack({10, .4f, .8f, 1.6f});
    if (c == 29)
        b.pose[b.capacity + 1] = pack({0, 0, 0, -1});
    if (c == 31) {
        b.velocity[0] = pack({.2f, 0, 0, 0});
        b.velocity[0].w = 2;
    }
    f.settings = pack({.95f, 1e6f, .99f, 1e-5f});
    if (c == 28)
        f.settings = pack({0, 0, 0, 1e-5f});
    if (c == 30)
        f.settings.w = pack({.01f, 0, 0, 0}).x;
    b.settings[0] = pack(
        {.01f, 0, 0,
         c == 0 || c == 1 || c == 7 || c == 8 || c == 9 || c == 12 || c == 13 || c == 29 || c == 30 ? 0.f
                                                                                                    : -1.f});
    b.settings[1] = pack({.5f, 1e-7f, c == 22 || c == 27 ? 1e-6f : 100.f, 100});
    b.primal_step = pack({.01f, 2, .5f, 1e-5f});
    if (c == 17)
        f.settings.x = 0x7fc00000u;
    if (c == 18)
        f.cache[8].x = 0x7fc00000u;
    if (c == 19)
        f.cache[6].z = pack({-2, 0, 0, 0}).x;
    if (c == 20)
        f.cache[1].y = b.count;
    if (c == 21)
        s.vertices[1].x = 0;
    if (c == 24)
        f.cache[11 * (s.edge_count - 1) + 10].x = 0x7fc00000u;
    f.error = c == 20 || c == 21                         ? 4
              : c == 22 || c == 27                       ? 32768
              : c == 23                                  ? 1048576
              : c == 17 || c == 18 || c == 19 || c == 24 ? 8192
                                                         : 0;
    f.pipeline = c == 26 || c == 27 || c == 32 || c == 33 || c == 34;
    f.sphere_floor = c == 34;
    if (c == 34)
        f.cache[3].w = 0;
    f.iterations = c >= 32 ? 16 : op == 0 ? 1 : op == 1 ? 8 : 64;
    f.steps = c >= 32 ? (op == 0 ? 1 : op == 1 ? 4 : 32) : 1;
    return f;
}
// Uses retained force/Jacobian/dual equations. The engine explicitly clears
// stick on open/sliding contacts; the retained class otherwise leaves a stale flag.
struct ContactReferenceForce : avbd::Manifold {
    float offset = 0, threshold = 1e-5f;
    bool sphere_floor = false;
    ContactReferenceForce(avbd::Solver *s, avbd::Rigid *a, avbd::Rigid *b, const Record *data, float stick,
                          bool refresh_floor)
        : Manifold(s, a, b), threshold(stick), sphere_floor(refresh_floor) {
        numContacts = 1;
        contacts[0] = {};
        contacts[0].rA = cache_vec(data[4]);
        contacts[0].rB = cache_vec(data[5]);
        auto n = cache_vec(data[6]), t = cache_vec(data[7]);
        basis = {n, t, avbd::cross(n, t)};
        contacts[0].lambda = cache_vec(data[8]);
        contacts[0].penalty = cache_vec(data[9]);
        contacts[0].stick = data[7].w != 0;
        friction = unpack(data[10])[0];
        offset = unpack(data[10])[1];
    }
    bool initialize() override {
        auto &c = contacts[0];
        if (sphere_floor) {
            // Exact sphere/flat-floor witnesses, refreshed at each interval.
            const auto relative = bodyB->positionLin - bodyA->positionLin;
            c.rA = {relative.x, relative.y, .5f};
            c.rB = avbd::rotate(avbd::inverse(bodyB->positionAng), {0, 0, -.5f});
        }
        c.C0 = basis * ((avbd::rotate(bodyA->positionAng, c.rA) + bodyA->positionLin) -
                        (avbd::rotate(bodyB->positionAng, c.rB) + bodyB->positionLin)) +
               avbd::float3{offset, 0, 0};
        c.lambda = c.lambda * solver->alpha * solver->gamma;
        c.penalty = avbd::clamp(c.penalty * solver->gamma, PENALTY_MIN, PENALTY_MAX);
        return true;
    }
    void updateDual(float alpha) override {
        auto &c = contacts[0];
        auto ra = avbd::rotate(bodyA->positionAng, c.rA), rb = avbd::rotate(bodyB->positionAng, c.rB);
        avbd::float3x3 ja{avbd::cross(ra, basis[0]), avbd::cross(ra, basis[1]), avbd::cross(ra, basis[2])},
            jb{avbd::cross(rb, -basis[0]), avbd::cross(rb, -basis[1]), avbd::cross(rb, -basis[2])};
        auto error = c.C0 * (1 - alpha) + basis * (bodyA->positionLin - bodyA->initialLin) +
                     (-basis) * (bodyB->positionLin - bodyB->initialLin) +
                     ja * (bodyA->positionAng - bodyA->initialAng) +
                     jb * (bodyB->positionAng - bodyB->initialAng);
        auto force = avbd::diagonal(c.penalty.x, c.penalty.y, c.penalty.z) * error + c.lambda;
        force.x = std::min(force.x, 0.f);
        bool stick = avbd::length(avbd::float2{force.y, force.z}) <= -force.x * friction && force.x < 0 &&
                     avbd::length(avbd::float2{error.y, error.z}) < threshold;
        Manifold::updateDual(alpha);
        c.stick = stick;
    }
};
struct ContactsReference {
    std::vector<Record> pose, velocity, cache;
};
inline ContactsReference contacts_reference(const ContactsCase &f) {
    const auto &b = f.bodies;
    ContactsReference out{b.pose, b.velocity, f.cache};
    if (f.error)
        return out;
    avbd::Solver solver;
    auto s = unpack(f.settings);
    solver.alpha = s[0];
    solver.betaLin = s[1];
    solver.gamma = s[2];
    solver.dt = unpack(b.settings[0])[0];
    solver.gravity = unpack(b.settings[0])[3];
    std::vector<avbd::Rigid *> bodies;
    std::vector<ContactReferenceForce *> forces;
    for (unsigned i = 0; i < b.count; ++i) {
        auto p = unpack(b.pose[i]), q = unpack(b.pose[b.capacity + i]), m = unpack(b.properties[i]);
        auto *r = new avbd::Rigid(&solver, {1, 1, 1}, 1, .5f, {p[0], p[1], p[2]});
        r->positionAng = {q[0], q[1], q[2], q[3]};
        r->mass = m[0];
        r->moment = {m[1], m[2], m[3]};
        r->radius = 0;
        r->velocityLin = cache_vec(b.velocity[i]);
        r->velocityAng = cache_vec(b.velocity[b.capacity + i]);
        r->prevVelocityLin = cache_vec(b.velocity[2 * b.capacity + i]);
        bodies.push_back(r);
    }
    for (unsigned i = 0; i < f.graph.edge_count; ++i) {
        auto e = f.cache[11 * i + 1];
        forces.push_back(new ContactReferenceForce(&solver, bodies[e.x], bodies[e.y], &f.cache[11 * i], s[3],
                                                   f.sphere_floor));
    }
    auto schedule = schedule_reference(f.graph);
    std::vector<unsigned> order(b.count);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](auto a, auto bb) { return schedule.colors[a].x < schedule.colors[bb].x; });
    solver.bodies = order.empty() ? nullptr : bodies[order[0]];
    for (unsigned i = 0; i < order.size(); ++i)
        bodies[order[i]]->next = i + 1 < order.size() ? bodies[order[i + 1]] : nullptr;
    physics::AvbdStages stage(solver);
    for (unsigned frame = 0; frame < f.steps; ++frame) {
        stage.begin();
        for (unsigned i = 0; i < b.count; ++i)
            if (b.velocity[i].w == 2) {
                bodies[i]->positionLin = bodies[i]->inertialLin;
                bodies[i]->positionAng = bodies[i]->inertialAng;
            }
        for (unsigned iteration = 0; iteration < f.iterations; ++iteration) {
            stage.primal();
            stage.dual();
        }
        stage.finish();
    }
    for (unsigned i = 0; i < b.count; ++i) {
        auto *r = bodies[i];
        if (b.velocity[i].w == 0)
            continue;
        out.pose[i] = cache_pack(r->positionLin, b.pose[i].w);
        auto q = r->positionAng;
        out.pose[b.capacity + i] = pack({q.x, q.y, q.z, q.w});
        if (b.velocity[i].w == 1) {
            out.velocity[i] = cache_pack(r->velocityLin, b.velocity[i].w);
            out.velocity[b.capacity + i] = cache_pack(r->velocityAng, b.velocity[b.capacity + i].w);
            out.velocity[2 * b.capacity + i] =
                cache_pack(r->prevVelocityLin, b.velocity[2 * b.capacity + i].w);
        }
    }
    for (unsigned i = 0; i < forces.size(); ++i) {
        auto &c = forces[i]->contacts[0];
        out.cache[11 * i + 7].w = c.stick ? 1 : 0;
        out.cache[11 * i + 8] = cache_pack(c.lambda);
        out.cache[11 * i + 9] = cache_pack(c.penalty);
    }
    return out;
}
} // namespace fidgets::tests
