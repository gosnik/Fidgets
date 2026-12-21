#include "avbd_toy.hpp"
#ifdef FIDGETS_HAS_BOX3D
#include "box3d_world.hpp"
#endif
#include "gear_constraint.hpp"
#include "physics_engine/scheduler.hpp"
#include "mounted_spring.hpp"
#include "scenes/rigid_recipes.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <chrono>

namespace fidgets {
using avbd::float3;
namespace {
bool finite(float3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
} // namespace

AvbdToy::AvbdToy(physics::WorldConfig config) : world_(config) {
    world_.register_reference_history<GearConstraint>(
        [](auto &f) {
            return physics::save_fields(f.ratio, f.lambda, f.penalty, f.initial, f.angleA, f.angleB, f.lastA,
                                        f.lastB, f.phase);
        },
        [](const auto &f) {
            return physics::finite_histories(f.ratio, f.lambda, f.penalty, f.initial, f.angleA, f.angleB,
                                             f.lastA, f.lastB, f.phase);
        });
    // Mount parameters are immutable; all writable state is in the Spring base.
    world_.register_reference_history<MountedSpring>(
        [](auto &f) { return physics::spring_history(f); },
        [](const auto &f) { return physics::finite_histories(f.rA, f.rB, f.rest, f.stiffness); });
    reset();
}

AvbdToy::~AvbdToy() = default;

void AvbdToy::set_cpu_policy(const physics::CpuPolicy &policy) {
    // PhysicsWorld survives scene rebuilds, so the execution policy does too.
    world_.set_cpu_policy(policy);
}

bool AvbdToy::box3d_ready() const {
#ifdef FIDGETS_HAS_BOX3D
    return bool(box3d_);
#else
    return false;
#endif
}
void AvbdToy::set_box3d(bool enabled) {
    if (enabled == box3d_enabled_) return;
    box3d_enabled_ = enabled;
    reset();
}
void AvbdToy::sync_box3d() {
#ifdef FIDGETS_HAS_BOX3D
    if (!box3d_) return;
    for (std::size_t i = 0; i < box3d_bodies_.size(); ++i) {
        const auto state = box3d_->state(i);
        auto &body = *box3d_bodies_[i];
        body.positionLin = state.position;
        body.positionAng = state.rotation;
        body.velocityLin = state.velocity;
        body.velocityAng = state.angular_velocity;
    }
#endif
}
void AvbdToy::reset() {
    release_grab();
#ifdef FIDGETS_HAS_BOX3D
    box3d_.reset();
    box3d_bodies_.clear();
#endif
    box3d_accumulator_ = physics_step_ms_ = 0;
    build_scene();
    if (!box3d_enabled_) return;
#ifdef FIDGETS_HAS_BOX3D
    if (!world_.deformables().empty() || !world_.grains().empty() || !world_.mpm_domains().empty()) {
        physics_fault_ = "Box3D supports rigid scenes only. Choose a rigid toy or the AVBD backend.";
        return;
    }
    try {
        box3d_ = std::make_unique<Box3dWorld>(authored_scene());
        for (auto id : world_.bodies()) box3d_bodies_.push_back(&world_.reference_body(id));
        sync_box3d();
    } catch (const std::exception &error) {
        physics_fault_ = std::string("Box3D: ") + error.what();
    }
#else
    physics_fault_ = "Box3D was not compiled; configure with FIDGETS_BOX3D=ON.";
#endif
}

void AvbdToy::build_scene() {
    physics_fault_.clear();
    playground_accumulator_=0;playground_rate_=0;
    release_grab();
    world_.clear();
    trigger_ = nullptr;
    solver_.defaultParams();
    solver_.dt = static_cast<float>(timestep);
    solver_.gravity = -4;
    solver_.iterations = iterations;
    solver_.alpha = .85f;
    nudge_body_ = nullptr;
    pendulum_weights_.clear();
    visuals_.clear();
    gear_constraints_.clear();
    gears_.clear();
    bowl_parts_.clear();
    gears_connected_ = true;
    dropped_ = 0;
    damping_ = .15f;
    if (scene_ == Scene::playground) { build_playground(); return; }
    make_body({9, 5, .4f}, 0, friction, {0, 0, -.2f});
    if (scene_ != Scene::articulated_chain && scene_ != Scene::contact_stack) {
        for (float x : {-4.4f, 4.4f})
            make_body({.18f, 5, .32f}, 0, friction, {x, 0, .16f});
        for (float y : {-2.4f, 2.4f})
            make_body({9, .18f, .32f}, 0, friction, {0, y, .16f});
    }
    switch (scene_) {
    case Scene::elastic_sling:
        nudge_body_ = &world_.reference_body(scenes::elastic_sling(world_).supports[0]);
        world_.set_coupling_iterations(96);
        damping_ = .8f;
        return;
    case Scene::coupled_elastic:
        nudge_body_ = &world_.reference_body(scenes::elastic_platform(world_));
        world_.set_coupling_iterations(64);
        damping_ = .8f;
        return;
    case Scene::shared_assemblies: {
        scenes::tower(world_, {-1.5f, 0, 0}, 3);
        scenes::tower(world_, {1.5f, 0, 0}, 4);
        const auto bob = scenes::pendulum(world_, {0, 0, 3}, 1.2f).front();
        nudge_body_ = &world_.reference_body(bob);
        body({.12f, .3f, 3}, 0, {0, .65f, 1.5f}, 0, 4);
        body({.15f, .9f, .15f}, 0, {0, .3f, 3}, 0, 4);
        return;
    }
    case Scene::elastic_lattice:
        build_lattice();
        return;
    case Scene::chain_curtain:
        build_curtain();
        return;
    case Scene::collapsing_tower:
        build_tower();
        return;
    case Scene::pendulum_sculpture:
        build_pendulums();
        return;
    case Scene::spring_platform:
    case Scene::folding_shapes:
    case Scene::suspension_bridge:
    case Scene::ball_bowl_tray:
    case Scene::chain_reaction_table:
    case Scene::gear_board:
        build_mechanism();
        return;
    default:
        break;
    }
    if (scene_ == Scene::articulated_chain) {
        make_body({.2f, .2f, 2.6f}, 0, friction, {-2.6f, 0, 1.3f});
        avbd::Rigid *previous = nullptr;
        for (int i = 0; i < 8; ++i) {
            auto *body =
                make_body({.7f, .35f, .35f}, i == 0 ? 0.0f : 2.0f, friction, {-2.6f + .7f * i, 0, 2.8f});
            if (previous)
                new avbd::Joint(&solver_, previous, body, {.35f, 0, 0}, {-.35f, 0, 0}, INFINITY, .15f);
            previous = body;
            nudge_body_ = body;
        }
    } else {
        for (int i = 0; i < 5; ++i) {
            nudge_body_ = make_body({.85f, .85f, .6f}, 1, friction, {0, 0, .32f + .64f * i});
        }
    }
}

void AvbdToy::build_lattice() {
    damping_ = 1.1f;
    avbd::Rigid *nodes[3][3][3]{};
    for (int z = 0; z < 3; ++z)
        for (int y = 0; y < 3; ++y)
            for (int x = 0; x < 3; ++x) {
                auto *node = make_body({.18f, .18f, .18f}, z == 0 ? 0.0f : 4.0f, friction,
                                       {float(x - 1) * .8f, float(y - 1) * .8f, .25f + z * .8f});
                nodes[z][y][x] = node;
                if (z > 0)
                    nudge_body_ = node;
            }
    const auto spring = [&](avbd::Rigid *a, avbd::Rigid *b, float stiffness) {
        new avbd::Spring(&solver_, a, b, {0, 0, 0}, {0, 0, 0}, stiffness);
    };
    for (int z = 0; z < 3; ++z)
        for (int y = 0; y < 3; ++y)
            for (int x = 0; x < 3; ++x) {
                if (x < 2)
                    spring(nodes[z][y][x], nodes[z][y][x + 1], 18);
                if (y < 2)
                    spring(nodes[z][y][x], nodes[z][y + 1][x], 18);
                if (z < 2)
                    spring(nodes[z][y][x], nodes[z + 1][y][x], 18);
            }
    // Diagonals provide shear recovery; edge-only cubes would have floppy modes.
    for (int z = 0; z < 2; ++z)
        for (int y = 0; y < 2; ++y)
            for (int x = 0; x < 2; ++x) {
                spring(nodes[z][y][x], nodes[z + 1][y + 1][x + 1], 9);
                spring(nodes[z][y + 1][x], nodes[z + 1][y][x + 1], 9);
                spring(nodes[z][y][x + 1], nodes[z + 1][y + 1][x], 9);
                spring(nodes[z][y + 1][x + 1], nodes[z + 1][y][x], 9);
            }
}

void AvbdToy::build_curtain() {
    damping_ = .4f;
    make_body({3.3f, .22f, .2f}, 0, friction, {0, 0, 3.6f});
    for (float x : {-1.55f, 1.55f})
        make_body({.18f, .25f, 3.5f}, 0, friction, {x, 0, 1.75f});
    for (int column = 0; column < 5; ++column) {
        const float x = (column - 2) * .5f;
        avbd::Rigid *previous = nullptr;
        for (int row = 0; row < 6; ++row) {
            auto *link = make_body({.32f, .3f, .43f}, 2, friction, {x, 0, 3.25f - row * .46f});
            if (previous)
                new avbd::Joint(&solver_, previous, link, {0, 0, -.23f}, {0, 0, .23f}, INFINITY, .015f);
            else
                new avbd::Joint(&solver_, nullptr, link, {x, 0, 3.48f}, {0, 0, .23f});
            previous = link;
            if (column == 0)
                nudge_body_ = link;
        }
    }
}

void AvbdToy::build_tower() {
    damping_ = .1f;
    for (int layer = 0; layer < 7; ++layer)
        for (int slot = 0; slot < 3; ++slot) {
            const bool crosswise = layer % 2;
            const float offset = (slot - 1) * .55f;
            const float3 size = crosswise ? float3{.5f, 1.65f, .4f} : float3{1.65f, .5f, .4f};
            const float3 position{crosswise ? offset : 0, crosswise ? 0 : offset, .21f + layer * .405f};
            auto *block = make_body(size, 1, friction, position);
            if (layer == 3 && slot == 0)
                nudge_body_ = block;
        }
}

void AvbdToy::build_pendulums() {
    damping_ = .035f;
    make_body({3.6f, .25f, .2f}, 0, friction, {0, 0, 3.65f});
    for (float x : {-1.8f, 1.8f})
        make_body({.16f, .2f, 3.55f}, 0, friction, {x, 0, 1.775f});
    for (int i = 0; i < 5; ++i) {
        const float x = (i - 2) * .65f, length = 1.0f + i * .28f;
        auto *rod = make_body({.07f, .07f, length}, 4, friction, {x, 0, 3.5f - length * .5f});
        auto *weight = make_body({.46f, .46f, .46f}, 3, friction, {x, 0, 3.5f - length - .23f});
        new avbd::Joint(&solver_, nullptr, rod, {x, 0, 3.5f}, {0, 0, length * .5f});
        new avbd::Joint(&solver_, rod, weight, {0, 0, -length * .5f}, {0, 0, .23f}, INFINITY, INFINITY);
        pendulum_weights_.push_back(weight);
        nudge_body_ = weight;
    }
}

void AvbdToy::set_scene(Scene scene) {
    if (scene_ == scene)
        return;
    scene_ = scene;
    reset();
}

void AvbdToy::advance(double elapsed, bool paused) {
    if (paused || !physics_fault_.empty() || !std::isfinite(elapsed) || elapsed <= 0)
        return;
#ifdef FIDGETS_HAS_BOX3D
    if (box3d_enabled_) {
        if (!box3d_) return;
        box3d_->set_friction(std::clamp(friction, 0.0f, 2.0f));
        box3d_accumulator_ += elapsed;
        unsigned steps = 0;
        const auto start = std::chrono::steady_clock::now();
        while (steps < world_.config().max_substeps && box3d_accumulator_ + 1e-12 >= timestep) {
            box3d_->step();
            box3d_accumulator_ -= timestep;
            ++steps;
        }
        if (steps) physics_step_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / steps;
        sync_box3d();
        return;
    }
#endif
    solver_.iterations = std::clamp(iterations, 1, 40);
    for (auto *body = solver_.bodies; body; body = body->next)
        body->friction = std::clamp(friction, 0.0f, 2.0f);
    world_.set_damping(damping_);
    try {
        if(scene_==Scene::playground) {
            const auto start=std::chrono::steady_clock::now();
            playground_accumulator_+=elapsed;
            unsigned submitted=0;
            while(submitted<16&&playground_accumulator_+1e-13>=.001){
                playground_pointer_.advance(.001f);world_.step();
                playground_accumulator_=std::max(0.0,playground_accumulator_-.001);
                ++submitted;
                if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>=.012)break;
            }
            const double smoothing=1-std::exp(-elapsed*3);
            playground_rate_+=(submitted*.001/elapsed-playground_rate_)*smoothing;
        } else world_.advance(elapsed);
    } catch (const physics::StepRejected &error) {
        physics_fault_ = error.what();
        std::fprintf(stderr, "Physics paused: %s\n", error.what());
    }
}

bool AvbdToy::begin_grab(float3 origin, float3 direction) {
    release_grab();
    if (!finite(origin) || !finite(direction) || avbd::lengthSq(direction) < 1e-8f)
        return false;
    if(scene_==Scene::playground) {
        playground_pointer_.begin(world_,{origin,direction},{350,.08f,2});
        const auto kind=playground_pointer_.selection().kind;
        playground_held_=kind==physics::PointerHit::rigid || kind==physics::PointerHit::grain || kind==physics::PointerHit::material;
        return playground_held_;
    }
    direction = avbd::normalize(direction);
    float3 local{};
    auto *body = solver_.pick(origin, direction, local);
    if (!body)
        return false;
    grab_plane_point_ = avbd::transform(body->positionLin, body->positionAng, local);
    grab_plane_normal_ = direction;
#ifdef FIDGETS_HAS_BOX3D
    if (box3d_enabled_) {
        if (!box3d_) return false;
        auto found = std::find(box3d_bodies_.begin(), box3d_bodies_.end(), body);
        if (found == box3d_bodies_.end()) return false;
        box3d_held_ = box3d_->begin_grab(std::size_t(found - box3d_bodies_.begin()), local, grab_plane_point_);
        return box3d_held_;
    }
#endif
    grab_ = new avbd::Joint(&solver_, nullptr, body, grab_plane_point_, local, 2000, 0);
    return true;
}

void AvbdToy::move_grab(float3 origin, float3 direction) {
    if(scene_==Scene::playground) {playground_pointer_.move({origin,direction});return;}
    if ((!grab_ && !box3d_held_) || !finite(origin) || !finite(direction))
        return;
    const float denominator = avbd::dot(direction, grab_plane_normal_);
    if (std::abs(denominator) < 1e-6f)
        return;
    const float t = avbd::dot(grab_plane_point_ - origin, grab_plane_normal_) / denominator;
    const float3 point = origin + direction * t;
    if (t < 0 || !finite(point))
        return;
    const float3 target{std::clamp(point.x, -3.9f, 3.9f), std::clamp(point.y, -2.1f, 2.1f),
                        std::clamp(point.z, .1f, 5.0f)};
#ifdef FIDGETS_HAS_BOX3D
    if (box3d_held_) { box3d_->move_grab(target); return; }
#endif
    grab_->rA = target;
}

void AvbdToy::release_grab() {
#ifdef FIDGETS_HAS_BOX3D
    if (box3d_) box3d_->release_grab();
#endif
    box3d_held_ = false;
    playground_pointer_.release();playground_held_=false;
    delete grab_;
    grab_ = nullptr;
}

void AvbdToy::nudge() {
#ifdef FIDGETS_HAS_BOX3D
    if (box3d_enabled_) {
        if (!box3d_) return;
        if (scene_ == Scene::chain_reaction_table && trigger_) {
            box3d_->remove_constraint(std::size_t(trigger_constraint()));
            delete trigger_; trigger_ = nullptr;
            return;
        }
        for (std::size_t i = 0; i < box3d_bodies_.size(); ++i) {
            auto *body = box3d_bodies_[i];
            float3 delta{};
            const auto weight = std::find(pendulum_weights_.begin(), pendulum_weights_.end(), body);
            if (scene_ == Scene::pendulum_sculpture && weight != pendulum_weights_.end())
                delta = {0, 1.4f + float(weight - pendulum_weights_.begin()) * .15f, 0};
            else if (body == nudge_body_)
                delta = scene_ == Scene::chain_curtain ? float3{3.5f, .5f, 0} : float3{2, .5f, 1};
            if (avbd::lengthSq(delta) > 0)
                box3d_->impulse(i, delta * body->mass, body->positionLin);
        }
        sync_box3d();
        return;
    }
#endif
    if(scene_==Scene::playground) {
        if(trigger_){delete trigger_;trigger_=nullptr;}
        if(!gears_.empty())gears_[0]->velocityAng.z+=1;
        for(auto *weight:pendulum_weights_)weight->velocityLin.y+=.5f;
        return;
    }
    if (scene_ == Scene::chain_reaction_table && trigger_) {
        delete trigger_;
        trigger_ = nullptr;
        return;
    }
    if (scene_ == Scene::gear_board) {
        if (!gears_.empty())
            gears_[0]->velocityAng.z += 3;
        return;
    }
    if (scene_ == Scene::pendulum_sculpture) {
        for (std::size_t i = 0; i < pendulum_weights_.size(); ++i)
            pendulum_weights_[i]->velocityLin += float3{0, 1.4f + float(i) * .15f, 0};
    } else if (nudge_body_) {
        nudge_body_->velocityLin +=
            scene_ == Scene::chain_curtain ? float3{3.5f, .5f, 0} : float3{2.0f, .5f, 1.0f};
    }
}

avbd::Rigid *AvbdToy::make_body(float3 size, float density, float body_friction, float3 position,
                                float3 velocity) {
    physics::BodyDesc desc;
    desc.size = size;
    desc.density = density;
    desc.friction = body_friction;
    desc.position = position;
    desc.velocity = velocity;
    desc.motion = density > 0 ? physics::Motion::dynamic : physics::Motion::fixed;
    return &world_.reference_body(world_.create_body(desc));
}

avbd::Rigid *AvbdToy::body(float3 size, float density, float3 position, int mesh, int color) {
    auto *b = make_body(size, density, friction, position);
    if (mesh == 1)
        b->makeSphere(density);
    visuals_.push_back({b, mesh, color, 1, false});
    return b;
}
void AvbdToy::hinge(avbd::Rigid *a, avbd::Rigid *b, float3 world, float3 axis) {
    for (float sign : {-.18f, .18f}) {
        const float3 p = world + axis * sign;
        const float3 ra = a ? avbd::rotate(avbd::conjugate(a->positionAng), p - a->positionLin) : p;
        const float3 rb = avbd::rotate(avbd::conjugate(b->positionAng), p - b->positionLin);
        new avbd::Joint(&solver_, a, b, ra, rb);
    }
}
void AvbdToy::drop_ball(float density) {
    if (dropped_ >= 18)
        return;
    float3 p{float(dropped_ % 3 - 1) * .65f, 0, 3.6f};
    if (scene_ == Scene::suspension_bridge)
        p = {-2.1f, 0, 2.1f};
    auto *ball = body({.44f, .44f, .44f}, density, p, 1, dropped_ % 6);
    if (scene_ == Scene::suspension_bridge)
        ball->velocityLin = {1.8f, 0, 0};
    nudge_body_ = ball;
    ++dropped_;
#ifdef FIDGETS_HAS_BOX3D
    if (box3d_) {
        physics::BodyDesc d;
        d.shape = physics::Shape::sphere; d.size = ball->size; d.density = density;
        d.position = ball->positionLin; d.velocity = ball->velocityLin; d.friction = friction;
        box3d_->add_body(d);
        box3d_bodies_.push_back(ball);
    }
#endif
}
void AvbdToy::set_tilt(float x, float y) {
    const avbd::quat qx{std::sin(x * .5f), 0, 0, std::cos(x * .5f)},
        qy{0, std::sin(y * .5f), 0, std::cos(y * .5f)};
    for (auto &p : bowl_parts_) {
        p.body->positionLin = avbd::rotate(qx * qy, p.position) + float3{0, 0, .25f};
        p.body->positionAng = qx * qy * p.rotation;
#ifdef FIDGETS_HAS_BOX3D
        if (box3d_) {
            const auto found = std::find(box3d_bodies_.begin(), box3d_bodies_.end(), p.body);
            box3d_->transform(std::size_t(found - box3d_bodies_.begin()), p.body->positionLin, p.body->positionAng);
        }
#endif
    }
}
void AvbdToy::drop_block() {
    if (scene_ != Scene::elastic_sling || dropped_ >= 18)
        return;
    auto *block = body({.55f, .32f, .25f}, 5, {float(dropped_ % 3 - 1) * .4f, 0, 3.3f}, 0, dropped_ % 6);
    block->positionAng = avbd::normalize(avbd::quat{.08f, .12f, .05f, 1});
    nudge_body_ = block;
    ++dropped_;
}
void AvbdToy::toggle_gears() {
    if (gears_connected_) {
        for (auto *c : gear_constraints_)
            delete c;
        gear_constraints_.clear();
    } else if (gears_.size() == 3) {
        gear_constraints_.push_back(new GearConstraint(&solver_, gears_[0], gears_[1], 20.0f / 12));
        gear_constraints_.push_back(new GearConstraint(&solver_, gears_[1], gears_[2], 12.0f / 20));
    }
    gears_connected_ = !gears_connected_;
}
float AvbdToy::gear_angle() const { return gears_.empty() ? 0 : GearConstraint::angle(gears_[0]); }
void AvbdToy::build_mechanism() {
    using avbd::Spring;
    if (scene_ == Scene::spring_platform) {
        auto *platform = body({2.8f, 1.9f, .22f}, 1, {0, 0, 1.4f}, 0, 1);
        // Start at the four springs' static equilibrium under the deck's weight.
        platform->positionLin.z = .2f + .11f + 1.25f - platform->mass * 4 / (4 * 65);
        for (float x : {-1.2f, 1.2f})
            for (float y : {-.75f, .75f}) {
                auto *foot = body({.3f, .3f, .2f}, 0, {x, y, .1f}, 0, 4);
                new MountedSpring(&solver_, foot, platform, {0, 0, .1f}, {x, y, -.11f}, 65, 1.25f, 25, 1.6f);
            }
        damping_ = .12f;
        nudge_body_ = platform;
        drop_ball();
    } else if (scene_ == Scene::folding_shapes) {
        // Anchor the strip through a hinge so its first panel is movable too.
        auto *previous = body({.16f, 1, 1.65f}, 0, {-1.4f, 0, .825f}, 0, 4);
        float3 end{-1.4f, 0, 1.7f};
        for (int i = 0; i < 6; ++i) {
            const float angle = (i % 2 ? -1.05f : 1.05f);
            const avbd::quat rotation{0, std::sin(angle * .5f), 0, std::cos(angle * .5f)};
            float3 half = avbd::rotate(rotation, {.4f, 0, 0});
            auto *panel = body({.8f, .85f, .12f}, 1, end + half, 0, i);
            panel->positionAng = rotation;
            hinge(previous, panel, end, {0, 1, 0});
            end += half * 2;
            previous = panel;
            nudge_body_ = panel;
        }
        damping_ = .6f;
    } else if (scene_ == Scene::suspension_bridge) {
        avbd::Rigid *previous = nullptr;
        for (int i = 0; i < 11; ++i) {
            const float x = -2.5f + i * .5f;
            auto *plank = body({.49f, 1.25f, .14f}, i == 0 || i == 10 ? 0 : 1, {x, 0, 1.4f}, 0, i % 3);
            if (previous)
                hinge(previous, plank, {x - .25f, 0, 1.4f}, {0, 1, 0});
            if (i > 0 && i < 10)
                for (float y : {-.63f, .63f}) {
                    new Spring(&solver_, nullptr, plank, {x, y, 2.5f}, {0, y, 0}, 8, 1.0f);
                }
            previous = plank;
            if (i == 5)
                nudge_body_ = plank;
        }
        for (float x : {-2.5f, 2.5f})
            for (float y : {-.75f, .75f})
                body({.15f, .15f, 2.5f}, 0, {x, y, 1.25f}, 2, 4);
        for (float y : {-.63f, .63f})
            body({5.2f, .065f, .065f}, 0, {0, y, 2.5f}, 0, 4);
        damping_ = .25f;
    } else if (scene_ == Scene::ball_bowl_tray) {
        auto *display = body({4, 4, 3}, 0, {0, 0, .25f}, 4, 1);
        visuals_.back().alpha = .32f;
        // The visible concave shell has a compound bowl collision proxy.
        display->size = {.01f, .01f, .01f};
        display->radius = .01f;
        bowl_parts_.push_back({display, {0, 0, 0}, {0, 0, 0, 1}});
        auto *base = body({2.4f, 2.4f, .12f}, 0, {0, 0, .25f});
        visuals_.back().hidden = true;
        bowl_parts_.push_back({base, {0, 0, 0}, {0, 0, 0, 1}});
        for (int i = 0; i < 20; ++i) {
            const float a = i * 6.2831853f / 20;
            auto *wall = body({1.3f, .66f, .14f}, 0, {0, 0, 0});
            visuals_.back().hidden = true;
            const avbd::quat tilt{0, -std::sin(.5f), 0, std::cos(.5f)},
                spin{0, 0, std::sin(a * .5f), std::cos(a * .5f)};
            bowl_parts_.push_back({wall, {1.5f * std::cos(a), 1.5f * std::sin(a), .48f}, spin * tilt});
        }
        set_tilt(0, 0);
        for (int i = 0; i < 12; ++i)
            body({.36f, .36f, .36f}, 2, {(i % 4 - 1.5f) * .42f, (i / 4 - 1) * .42f, 1.5f}, 1, i % 6);
    } else if (scene_ == Scene::gear_board) {
        body({4.6f, 2.5f, .18f}, 0, {0, 0, .15f}, 0, 4);
        for (int i = 0; i < 3; ++i) {
            const float x = (i - 1) * 1.37f, d = i == 1 ? 1.92f : 1.152f;
            auto *gear = body({d, d, .3f}, 1, {x, 0, .6f}, i == 1 ? 6 : 5, i * 2);
            hinge(nullptr, gear, {x, 0, .6f}, {0, 0, 1});
            gears_.push_back(gear);
            // Axles are decoration; ignore collisions with their own wheels.
            auto *axle = body({.14f, .14f, .7f}, 0, {x, 0, .45f}, 2, 4);
            new avbd::IgnoreCollision(&solver_, axle, gear);
        }
        new avbd::IgnoreCollision(&solver_, gears_[0], gears_[1]);
        new avbd::IgnoreCollision(&solver_, gears_[1], gears_[2]);
        gears_connected_ = false;
        toggle_gears();
        damping_ = .12f;
    } else if (scene_ == Scene::chain_reaction_table) {
        auto *ramp = body({2.2f, .9f, .12f}, 0, {-1.85f, 0, 1.65f}, 0, 1);
        ramp->positionAng = {0, std::sin(.16f), 0, std::cos(.16f)};
        for (float y : {-.47f, .47f}) {
            auto *rail = body({2.2f, .09f, .22f}, 0, {-1.85f, y, 1.76f}, 0, 4);
            rail->positionAng = ramp->positionAng;
        }
        auto *lever = body({1.8f, .65f, .15f}, 1, {.1f, 0, 1.12f}, 0, 2);
        hinge(nullptr, lever, {.1f, 0, 1.12f}, {0, 1, 0});
        body({.18f, .5f, 1.05f}, 0, {.1f, 0, .525f}, 0, 4);
        for (int i = 0; i < 6; ++i)
            body({.13f, .6f, 1.6f}, 1, {1.48f + i * .34f, 0, .81f}, 0, i);
        auto *bob = body({.42f, .42f, .42f}, 3, {1.1f, 0, 1.48f}, 1, 3);
        auto *rod = body({.06f, .06f, 1.2f}, 2, {1.1f, 0, 2.27f}, 2, 4);
        hinge(nullptr, rod, {1.1f, 0, 2.87f}, {0, 1, 0});
        new avbd::Joint(&solver_, rod, bob, {0, 0, -.6f}, {0, 0, .19f}, INFINITY, INFINITY);
        body({2.1f, .12f, .12f}, 0, {1.1f, 0, 2.96f}, 0, 4);
        auto *ball = body({.38f, .38f, .38f}, 4, {-2.7f, 0, 2.35f}, 1, 0);
        trigger_ = new avbd::Joint(&solver_, nullptr, ball, ball->positionLin, {0, 0, 0});
        nudge_body_ = ball;
    }
}
} // namespace fidgets
