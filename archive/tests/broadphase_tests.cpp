#include "physics_engine/collision/bvh.hpp"
#include "physics_engine/solvers/avbd_stages.hpp"
#include "physics_engine/world.hpp"
#include <cstdlib>
#include <iostream>
#include <random>

using namespace fidgets;
using namespace fidgets::physics;
namespace {
void require(bool condition, const char *message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}
void compare_query(const BoundsTree &tree, const std::vector<Bounds> &bounds, const Bounds &query) {
    std::vector<std::uint32_t> actual, expected;
    tree.query(query, [&](auto i) { actual.push_back(i); });
    for (std::uint32_t i = 0; i < bounds.size(); ++i) {
        bool hit = true;
        for (int axis = 0; axis < 3; ++axis)
            hit &= bounds[i].lower[axis] <= query.upper[axis] && bounds[i].upper[axis] >= query.lower[axis];
        if (hit)
            expected.push_back(i);
    }
    std::sort(actual.begin(), actual.end());
    require(actual == expected, "BVH query differed from exhaustive inclusive box tests");
}
void query_coverage() {
    BoundsTree tree;
    tree.build({});
    require(tree.query({}, [](auto) { require(false, "Empty tree produced a candidate"); }) == 0,
            "Empty tree visited nodes");
    std::mt19937 rng(58121);
    std::uniform_real_distribution<float> position(-50, 50), extent(0, 4);
    std::vector<Bounds> boxes;
    for (int i = 0; i < 513; ++i) {
        avbd::float3 lower{position(rng), position(rng), position(rng)};
        boxes.push_back({lower, lower + avbd::float3{extent(rng), extent(rng), extent(rng)}});
    }
    for (int frame = 0; frame < 8; ++frame) {
        if (frame == 0)
            tree.build(boxes);
        else {
            for (auto &b : boxes) {
                const avbd::float3 movement{position(rng), position(rng), position(rng)};
                b.lower += movement;
                b.upper += movement;
            }
            tree.refit(boxes);
        }
        require(tree.node_count() == boxes.size() * 2 - 1, "BVH lost a primitive during refitting");
        for (int i = 0; i < 100; ++i) {
            const avbd::float3 p{position(rng), position(rng), position(rng)};
            compare_query(tree, boxes, {p, p + avbd::float3{10, 10, 10}});
        }
        for (const auto &b : boxes)
            compare_query(tree, boxes, {b.upper, b.upper}); // Inclusive boundary/zero-volume queries.
    }
    boxes.assign(65, Bounds{{-1, -1, -1}, {1, 1, 1}});
    tree.build(boxes);
    compare_query(tree, boxes, {}); // Identical centroids must terminate and retain every leaf.
    bool rejected = false;
    try {
        tree.build({{{NAN, 0, 0}, {1, 1, 1}}});
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "Non-finite BVH primitive was accepted");
    compare_query(tree, boxes, {}); // Validation must precede mutation.
    rejected = false;
    try {
        tree.refit({});
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "Refit accepted a changed primitive count");
}
void retained_solver_parity() {
    avbd::Solver reference, accelerated;
    auto populate = [](avbd::Solver &solver) {
        solver.dt = 1.f / 120;
        solver.gravity = -4;
        solver.iterations = 12;
        new avbd::Rigid(&solver, {12, 12, .2f}, 0, .6f, {0, 0, -.1f});
        for (int i = 0; i < 18; ++i) {
            auto *body = new avbd::Rigid(&solver, {.5f, .5f, .5f}, 1, .6f,
                                         {float(i % 3) - 1, float(i / 3 % 2) - .5f, .25f + .55f * (i / 6)});
            if (i % 4 == 0)
                body->makeSphere(1);
            body->velocityAng = {.01f * i, .03f, 0};
        }
        auto *weight = new avbd::Rigid(&solver, {.3f, .3f, .3f}, 2, .6f, {2, 0, 2});
        new avbd::Joint(&solver, nullptr, weight, {2, 0, 3}, {0, 0, 1});
        weight->velocityLin = {0, .3f, 0};
    };
    populate(reference);
    populate(accelerated);
    RigidBroadphase broadphase;
    AvbdStages stages(accelerated, AvbdStages::RotationModel::retained_reference);
    for (int step = 0; step < 600; ++step) {
        if (step == 100) {
            for (auto *solver : {&reference, &accelerated}) {
                auto *ball = new avbd::Rigid(solver, {.5f, .5f, .5f}, 2, .7f, {0, 0, 3});
                ball->makeSphere(2);
            }
        }
        if (step == 250) {
            for (auto *solver : {&reference, &accelerated}) {
                auto *body = solver->bodies;
                while (body->forces)
                    delete body->forces;
                delete body;
            }
        }
        reference.step(); // The unchanged vendored all-pairs solver is the oracle.
        stages.begin(&broadphase);
        for (int i = 0; i < accelerated.iterations; ++i) {
            stages.primal();
            stages.dual();
        }
        stages.finish();
        auto *a = reference.bodies, *b = accelerated.bodies;
        while (a && b) {
            require(avbd::length(a->positionLin - b->positionLin) < 1e-6f &&
                        avbd::length(a->velocityLin - b->velocityLin) < 1e-6f &&
                        avbd::length(a->velocityAng - b->velocityAng) < 1e-6f,
                    "BVH changed retained solver translation or spin trajectory");
            for (int axis = 0; axis < 4; ++axis)
                require(std::abs(a->positionAng[axis] - b->positionAng[axis]) < 1e-6f,
                        "BVH changed retained solver orientation");
            a = a->next;
            b = b->next;
        }
        require(!a && !b, "Broadphase solver body count diverged");
    }
}
void sparse_worlds() {
    WorldConfig config;
    config.gravity_z = config.damping = 0;
    PhysicsWorld rigid(config);
    BodyDesc sphere;
    sphere.shape = Shape::sphere;
    for (int i = 0; i < 1024; ++i) {
        sphere.position = {float(i % 32) * 4, float(i / 32) * 4, 0};
        rigid.create_body(sphere);
    }
    rigid.step();
    const auto stats = rigid.collision_statistics();
    std::cout << "sparse rigid proxies " << stats.rigid.bodies << " candidates " << stats.rigid.candidates
              << " node visits " << stats.rigid.node_visits << '\n';
    require(stats.rigid.bodies == 1024 && stats.rigid.candidates == 0 && stats.rigid.node_visits < 1024 * 64,
            "Sparse rigid broadphase retained all-pairs work");
    rigid.clear();
    require(rigid.collision_statistics().rigid.bodies == 0, "Reset retained broadphase diagnostics");
    rigid.step();
    require(rigid.collision_statistics().rigid.node_visits == 0, "Empty world retained stale BVH leaves");

    auto triangles = [](int count) {
        DeformableDesc desc;
        desc.collision = DeformableDesc::Collision::frictionless_spheres;
        for (int i = 0; i < count; ++i) {
            const float x = float(i % 32) * 8, y = float(i / 32) * 8;
            const auto first = static_cast<std::uint32_t>(desc.nodes.size());
            desc.nodes.push_back({{x - 2, y - 1, 0}, {}, 0});
            desc.nodes.push_back({{x + 2, y - 1, 0}, {}, 0});
            desc.nodes.push_back({{x, y + 2, 0}, {}, 0});
            desc.surface.push_back({first, first + 1, first + 2});
        }
        return desc;
    };
    PhysicsWorld sparse(config), single(config);
    const auto mesh = sparse.create_deformable(triangles(1024));
    single.create_deformable(triangles(1));
    sphere.position = {0, 0, 2};
    sphere.velocity = {0, 0, -480};
    const auto a = sparse.create_body(sphere), b = single.create_body(sphere);
    for (int step = 0; step < 80; ++step) {
        sparse.step();
        single.step();
        require(avbd::length(sparse.state(a).position - single.state(b).position) < 1e-6f,
                "Distant surface triangles changed local contact response");
        const auto s = sparse.collision_statistics();
        require(s.surface_triangles == 1024 && s.surface_candidates == 1 && s.surface_node_visits < 64,
                "Swept surface broadphase failed to prune distant triangles");
    }
    const auto s = sparse.collision_statistics();
    std::cout << "sparse surface triangles " << s.surface_triangles << " candidates " << s.surface_candidates
              << " node visits " << s.surface_node_visits << '\n';
    sparse.remove_deformable(mesh);
    sparse.step();
    require(sparse.surface_contacts().empty() && sparse.collision_statistics().surface_triangles == 0,
            "Removed surface retained broadphase/contact entries");
    sparse.create_deformable(triangles(1));
    sparse.step();
    require(sparse.collision_statistics().surface_triangles == 1,
            "Reused deformable slot retained stale BVH topology");
}
} // namespace
int main() {
    query_coverage();
    retained_solver_parity();
    sparse_worlds();
    std::cout << "Broadphase checks passed\n";
}
