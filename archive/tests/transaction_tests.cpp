#include "physics_engine/world.hpp"
#include <cstdlib>
#include <cstring>
#include <iostream>

using namespace fidgets;
using namespace fidgets::physics;
namespace {
void require(bool value, const char *message) {
    if (!value) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}
enum class Failure { none, initialize, primal, dual, validation, nonfinite, edit };
struct Control {
    Failure failure = Failure::none;
    PhysicsWorld *world = nullptr;
    float threshold = 0;
    float max_dt = INFINITY, reject_after_history = INFINITY;
    int reject_at_substep = 0;
    std::vector<float> attempted_dt; // External fault-injection observations, not simulation history.
    std::vector<std::size_t> observed_surfaces;
};
class Probe final : public avbd::Force {
  public:
    Control &control;
    float history = 0;
    int substeps = 0;
    Probe(PhysicsWorld &world, BodyId body, Control &c)
        : Force(&world.reference_solver(), nullptr, &world.reference_body(body)), control(c) {}
    void check(Failure phase) {
        ++history;
        if (control.failure == phase)
            throw std::runtime_error("Injected tentative-step failure");
    }
    bool initialize() override {
        check(Failure::initialize);
        control.attempted_dt.push_back(solver->dt);
        if (control.world)
            control.observed_surfaces.push_back(control.world->surface_contacts().size());
        ++substeps;
        if (solver->dt > control.max_dt || history >= control.reject_after_history ||
            (control.reject_at_substep && substeps >= control.reject_at_substep))
            throw StepRejected(StepFailure::collision_search, "Injected timestep-dependent rejection");
        return true;
    }
    void updatePrimal(avbd::Rigid *, float, avbd::float3x3 &, avbd::float3x3 &, avbd::float3x3 &,
                      avbd::float3 &rhs, avbd::float3 &) override {
        check(Failure::primal);
        if (control.failure == Failure::nonfinite)
            rhs.x = NAN;
        if (control.failure == Failure::edit)
            control.world->clear();
    }
    void updateDual(float) override { check(Failure::dual); }
};
void register_probe(PhysicsWorld &world) {
    world.register_reference_history<Probe>([](auto &p) { return save_fields(p.history, p.substeps); },
                                            [](const auto &p) {
                                                return std::isfinite(p.history) &&
                                                       (p.control.failure != Failure::validation ||
                                                        p.history < p.control.threshold);
                                            });
}
template <class T> std::vector<unsigned char> bytes(const T &object) {
    std::vector<unsigned char> result(sizeof(T));
    // Read-only identity/field-image assertion, never copied back into a vtable.
    std::memcpy(result.data(), static_cast<const void *>(&object), sizeof(T));
    return result;
}
std::vector<unsigned char> force_bytes(const avbd::Force &force) {
    if (auto *p = dynamic_cast<const Probe *>(&force))
        return bytes(*p);
    if (auto *p = dynamic_cast<const avbd::Joint *>(&force))
        return bytes(*p);
    if (auto *p = dynamic_cast<const avbd::Manifold *>(&force))
        return bytes(*p);
    if (auto *p = dynamic_cast<const SurfaceContactPenalty *>(&force))
        return bytes(*p);
    if (auto *p = dynamic_cast<const avbd::Spring *>(&force))
        return bytes(*p);
    std::abort();
}
struct Image {
    std::vector<std::pair<avbd::Rigid *, std::vector<unsigned char>>> bodies;
    std::vector<std::pair<avbd::Force *, std::vector<unsigned char>>> forces;
    std::vector<std::pair<DeformableId, std::vector<DeformableNode>>> meshes;
    std::vector<SurfaceContactState> contacts;
    double time;
    explicit Image(PhysicsWorld &world) : contacts(world.surface_contacts()), time(world.time()) {
        for (auto *b = world.reference_solver().bodies; b; b = b->next)
            bodies.emplace_back(b, bytes(*b));
        for (auto *f = world.reference_solver().forces; f; f = f->next)
            forces.emplace_back(f, force_bytes(*f));
        for (auto id : world.deformables())
            meshes.emplace_back(id, world.deformable(id).nodes());
    }
    void check(PhysicsWorld &world) const {
        require(world.time() == time, "Rejected step advanced the clock");
        auto *body = world.reference_solver().bodies;
        for (const auto &entry : bodies) {
            require(body == entry.first && bytes(*body) == entry.second,
                    "Rollback changed rigid state or list order");
            body = body->next;
        }
        require(!body, "Rollback retained a new rigid body");
        auto *force = world.reference_solver().forces;
        for (const auto &entry : forces) {
            require(force == entry.first && force_bytes(*force) == entry.second,
                    "Rollback changed force identity, history or linked-list order");
            force = force->next;
        }
        require(!force, "Rollback retained a newly generated force");
        for (const auto &entry : meshes) {
            const auto &nodes = world.deformable(entry.first).nodes();
            require(nodes.size() == entry.second.size() &&
                        std::memcmp(nodes.data(), entry.second.data(),
                                    nodes.size() * sizeof(DeformableNode)) == 0,
                    "Rollback changed deformable prediction or velocity state");
        }
        auto current = world.surface_contacts();
        require(current.size() == contacts.size(), "Rollback changed surface cache size");
        for (std::size_t i = 0; i < current.size(); ++i)
            require(current[i].id == contacts[i].id && current[i].age == contacts[i].age &&
                        current[i].feature == contacts[i].feature && current[i].side == contacts[i].side &&
                        current[i].normal_force == contacts[i].normal_force &&
                        avbd::lengthSq(current[i].tangential_force - contacts[i].tangential_force) == 0,
                    "Rollback changed persistent contact identity or history");
    }
};
struct Fixture {
    PhysicsWorld world;
    Control control;
    BodyId ball, surface_ball;
    ConstraintId joint;
    Probe *probe;
    explicit Fixture(WorldConfig config = {}, int warm_steps = 12) : world(config) {
        control.world = &world;
        register_probe(world);
        world.set_coupling_iterations(64);
        BodyDesc body;
        body.motion = Motion::fixed;
        body.size = {20, 10, .2f};
        body.position.z = -.1f;
        world.create_body(body);
        body = {};
        body.shape = Shape::sphere;
        body.position = {0, 0, .5f};
        ball = world.create_body(body);
        body.position = {3, 0, 2.5f};
        surface_ball = world.create_body(body);
        DeformableDesc surface;
        surface.collision = DeformableDesc::Collision::frictional_spheres;
        surface.nodes = {{{1, -1, 2}, {}, 0}, {{5, -1, 2}, {}, 0}, {{3, 2, 2}, {}, 0}};
        surface.surface = {{0, 1, 2}};
        world.create_deformable(surface);
        DeformableDesc elastic;
        elastic.nodes = {{{6, 0, 3}, {}, 1}, {{7, 0, 3}, {}, 1}};
        elastic.edges = {{0, 1}};
        const auto mesh = world.create_deformable(elastic);
        body.position = {6, 0, 4};
        const auto support = world.create_body(body);
        world.attach(mesh, 0, support, {0, 0, -1});
        joint = world.create_joint({{}, support, {6, 0, 4}, {}});
        for (int i = 0; i < warm_steps; ++i)
            world.step();
        if (warm_steps)
            require(!world.surface_contacts().empty(),
                    "Transaction fixture did not establish a surface cache");
        probe = new Probe(world, ball, control);
    }
    void prepare_retirement() {
        world.reference_body(ball).positionLin = {30, 0, 5};  // Existing rigid manifold will retire.
        world.reference_body(surface_ball).positionLin.z = 6; // Existing surface cache will retire.
        for (auto *f = world.reference_solver().forces; f; f = f->next)
            if (auto *j = dynamic_cast<avbd::Joint *>(f); j && j->bodyA == nullptr && j->rB.z == 0)
                j->broken = true;
        world.enqueue({ball, {1, .2f, 0}, {30, 0, 5}, world.step_count()});
    }
};
void compare_worlds(PhysicsWorld &a, PhysicsWorld &b) {
    auto aa = a.bodies(), bb = b.bodies();
    require(aa.size() == bb.size() && a.time() == b.time(), "Replay changed world size or time");
    for (std::size_t i = 0; i < aa.size(); ++i) {
        const auto x = a.state(aa[i]), y = b.state(bb[i]);
        require(avbd::length(x.position - y.position) < 1e-6f &&
                    avbd::length(x.velocity - y.velocity) < 1e-6f &&
                    avbd::length(x.angular_velocity - y.angular_velocity) < 1e-6f,
                "Successful replay diverged after a rejected attempt");
    }
    auto am = a.deformables(), bm = b.deformables();
    for (std::size_t i = 0; i < am.size(); ++i) {
        const auto &x = a.deformable(am[i]).nodes(), &y = b.deformable(bm[i]).nodes();
        for (std::size_t j = 0; j < x.size(); ++j)
            require(avbd::length(x[j].position - y[j].position) < 1e-6f &&
                        avbd::length(x[j].velocity - y[j].velocity) < 1e-6f,
                    "Deformable replay retained failed-step history");
    }
}
void failure_phases() {
    for (auto phase : {Failure::initialize, Failure::primal, Failure::dual, Failure::validation,
                       Failure::nonfinite, Failure::edit}) {
        Fixture failed, clean;
        failed.prepare_retirement();
        clean.prepare_retirement();
        Image before(failed.world);
        failed.control.failure = phase;
        bool caught = false;
        try {
            failed.world.step();
        } catch (const std::exception &) {
            caught = true;
        }
        require(caught, "Injected step failure was accepted");
        if (phase == Failure::initialize || phase == Failure::primal || phase == Failure::dual ||
            phase == Failure::edit)
            require(failed.world.last_step_report().attempts == 1,
                    "Non-numerical extension error was retried");
        before.check(failed.world);
        require(failed.world.contains(failed.joint), "Rollback lost a retired managed constraint");
        failed.control.failure = Failure::none;
        failed.world.step();
        clean.world.step();
        compare_worlds(failed.world, clean.world);
        require(!failed.world.contains(failed.joint), "Accepted step retained a retired joint");
        require(failed.probe->history == clean.probe->history, "Replay repeated failed custom force history");
    }
}
void new_contacts_and_backlog() {
    Fixture failed, clean;
    // Lift the current ball into the sheet from below to create another patch.
    for (auto *fixture : {&failed, &clean}) {
        fixture->world.reference_body(fixture->ball).positionLin = {3, 0, 1.8f};
        fixture->world.reference_body(fixture->ball).velocityLin = {0, 0, 50};
        fixture->world.enqueue({fixture->ball, {.1f, 0, 0}, {3, 0, 1.8f}, fixture->world.step_count()});
        const auto removed = fixture->world.create_body({});
        fixture->world.enqueue({removed, {1, 0, 0}, {}, fixture->world.step_count()});
        fixture->world.remove_body(removed);
    }
    Image before(failed.world);
    failed.control.failure = Failure::validation;
    bool caught = false;
    try {
        failed.world.advance(3.0 / 120);
    } catch (const std::exception &) {
        caught = true;
    }
    require(caught, "Failed final validation committed the step");
    before.check(failed.world);
    require(failed.world.rejected_commands() == 0, "Failed attempt committed a rejected-command count");
    require(std::abs(failed.world.pending_time() - 3.0 / 120) < 1e-12,
            "Rejected step dropped accumulated simulation time");
    failed.control.failure = Failure::none;
    require(failed.world.advance(0).steps == 3, "Backlog failed to resume after rollback");
    clean.world.advance(3.0 / 120);
    compare_worlds(failed.world, clean.world);
    require(failed.world.rejected_commands() == 1 && failed.world.command_log().size() == 2,
            "Resumed command processing was repeated or lost");
    const auto a = failed.world.surface_contacts(), b = clean.world.surface_contacts();
    require(a.size() == b.size(), "Failed contact generation changed replay cache size");
    for (std::size_t i = 0; i < a.size(); ++i)
        require(a[i].id.sequence == b[i].id.sequence && a[i].age == b[i].age,
                "Aborted contact generation consumed persistent identities");
}
void missing_adapter() {
    PhysicsWorld world;
    Control control;
    auto body = world.create_body({});
    auto *probe = new Probe(world, body, control);
    Image before(world);
    bool caught = false;
    try {
        world.step();
    } catch (const std::logic_error &) {
        caught = true;
    }
    require(caught && probe->history == 0, "Unknown force entered a transaction without a history adapter");
    before.check(world);
    world.register_reference_history<Probe>(
        [&world, body](auto &p) {
            world.enqueue({body, {1, 0, 0}, {}, world.step_count()});
            return save_fields(p.history);
        },
        [](const auto &) { return true; });
    caught = false;
    try {
        world.step();
    } catch (const std::logic_error &) {
        caught = true;
    }
    require(caught && world.command_log().empty(), "Capture callback mutated the command queue");
    before.check(world);
    register_probe(world);
    world.step();
    require(probe->history > 0, "Registered custom history failed to enable stepping");
}
void partial_advance() {
    Fixture failed, clean;
    clean.world.step();
    failed.control.failure = Failure::validation;
    failed.control.threshold = clean.probe->history + .5f;
    bool caught = false;
    try {
        failed.world.advance(3.0 / 120);
    } catch (const std::exception &) {
        caught = true;
    }
    require(caught, "Second-step fault fixture was not rejected");
    compare_worlds(failed.world, clean.world);
    require(failed.probe->history == clean.probe->history &&
                std::abs(failed.world.pending_time() - 2.0 / 120) < 1e-12,
            "Later rejection lost an earlier committed step or its backlog");
    failed.control.failure = Failure::none;
    failed.world.advance(0);
    clean.world.advance(2.0 / 120);
    compare_worlds(failed.world, clean.world);
}
void bounded_retry_replay() {
    WorldConfig coarse;
    coarse.timestep = 1.0 / 60;
    WorldConfig fine = coarse;
    fine.timestep /= 4;
    fine.max_step_halvings = 0;
    Fixture retried(coarse, 0), reference(fine, 0);
    retried.control.max_dt = static_cast<float>(fine.timestep);
    for (auto *f : {&retried, &reference}) {
        BodyDesc driven;
        driven.motion = Motion::kinematic;
        driven.position = {10, 0, 0};
        driven.velocity = {.1f, -.3f, .2f};
        driven.angular_velocity = {.2f, 0, .1f};
        f->world.create_body(driven);
        f->world.enqueue({f->ball, {.2f, 0, 1}, {0, .2f, .5f}, 0});
        const auto removed = f->world.create_body({});
        f->world.enqueue({removed, {1, 0, 0}, {}, 0});
        f->world.remove_body(removed);
        f->world.enqueue({f->surface_ball, {.1f, 0, 0}, {3, 0, 2.5f}, f == &retried ? 1u : 4u});
    }
    for (int interval = 0; interval < 2; ++interval) {
        retried.world.step();
        for (int substep = 0; substep < 4; ++substep)
            reference.world.step();
        compare_worlds(retried.world, reference.world);
        const auto &report = retried.world.last_step_report();
        require(report.accepted && report.attempts == 3 && report.attempted_substeps == 6 &&
                    report.committed_substeps == 4 && report.subdivision_level == 2 &&
                    report.last_rejection == StepFailure::collision_search,
                "Retry schedule did not report two rejected attempts and four committed substeps");
        require(retried.probe->history == reference.probe->history, "Retry accumulated failed force history");
        require(retried.world.rejected_commands() == 1, "Retries repeated invalid command accounting");
        auto a = retried.world.surface_contacts(), b = reference.world.surface_contacts();
        require(a.size() == b.size(), "Retried contact cache differs from small-step reference");
        for (std::size_t i = 0; i < a.size(); ++i)
            require(a[i].id.sequence == b[i].id.sequence && a[i].age == b[i].age &&
                        std::abs(a[i].normal_force - b[i].normal_force) < 1e-5f,
                    "Retried surface identity, age or force differs from small-step reference");
    }
    // Returning to a full timestep must refresh attachment penalties/history
    // with that timestep, rather than retaining the final retry's dt.
    retried.control.max_dt = INFINITY;
    retried.world.step();
    require(retried.world.last_step_report().attempts == 1 &&
                retried.world.reference_solver().dt == static_cast<float>(coarse.timestep),
            "Successful retry permanently changed the configured clock quantum");
}
void late_retry_exhaustion() {
    WorldConfig config;
    config.max_step_halvings = 2;
    Fixture failed(config), clean(config);
    failed.prepare_retirement();
    clean.prepare_retirement();
    Image before(failed.world);
    failed.control.max_dt = static_cast<float>(config.timestep / 2);
    failed.control.reject_after_history = 2; // First small step succeeds; second fails.
    bool caught = false;
    try {
        failed.world.advance(config.timestep);
    } catch (const StepRejected &) {
        caught = true;
    }
    const auto &report = failed.world.last_step_report();
    require(caught && !report.accepted && report.attempts == 3 && report.attempted_substeps == 5 &&
                report.committed_substeps == 0,
            "Late retry exhaustion failed to hold the entire clock interval");
    before.check(failed.world);
    require(failed.world.contains(failed.joint) && failed.world.pending_time() == config.timestep,
            "Exhaustion lost a retired joint or pending time");
    failed.control.max_dt = failed.control.reject_after_history = INFINITY;
    failed.world.advance(0);
    clean.world.advance(config.timestep);
    compare_worlds(failed.world, clean.world);
    require(!failed.world.contains(failed.joint), "Resumed step retained a retired joint");
    failed.world.clear();
    require(failed.world.last_step_report().attempts == 0, "Reset retained failure telemetry");
}
void residual_acceptance() {
    WorldConfig config;
    config.timestep = 1.0 / 60;
    config.gravity_z = config.damping = 0;
    config.max_interface_residual = .012f;
    auto populate = [](PhysicsWorld &world) {
        BodyDesc body;
        body.velocity = {10, 0, 0};
        auto rigid = world.create_body(body);
        DeformableDesc elastic;
        elastic.nodes = {{{}, {}, 1}};
        auto domain = world.create_deformable(elastic);
        world.attach(domain, 0, rigid, {});
        world.set_coupling_iterations(1);
    };
    PhysicsWorld world(config);
    populate(world);
    world.step();
    auto report = world.last_step_report();
    require(report.accepted && report.attempts > 1 &&
                report.last_rejection == StepFailure::interface_residual,
            "Finite but inaccurate interface solve did not trigger smaller timesteps");
    config.timestep /= report.committed_substeps;
    config.max_step_halvings = 0;
    PhysicsWorld reference(config);
    populate(reference);
    for (std::uint32_t i = 0; i < report.committed_substeps; ++i)
        reference.step();
    compare_worlds(world, reference);
    require(world.coupling_error() <= config.max_interface_residual,
            "Accepted interface exceeds its configured residual limit");

    config.max_interface_residual = 1e-8f;
    config.max_step_halvings = 2;
    PhysicsWorld exhausted(config);
    populate(exhausted);
    Image before(exhausted);
    bool caught = false;
    try {
        exhausted.step();
    } catch (const StepRejected &error) {
        caught = error.reason == StepFailure::interface_residual;
    }
    require(caught && exhausted.last_step_report().attempts == 3,
            "An unattainable interface limit was silently accepted");
    before.check(exhausted);
}
void transient_retry_contacts() {
    WorldConfig config;
    config.max_step_halvings = 2;
    Fixture fixture(config, 0);
    fixture.world.reference_body(fixture.ball).velocityLin.z = 4;
    fixture.world.reference_body(fixture.surface_ball).velocityLin.z = 4;
    fixture.control.max_dt = static_cast<float>(config.timestep / 4);
    fixture.control.reject_at_substep = 4;
    Image before(fixture.world);
    bool caught = false;
    try {
        fixture.world.step();
    } catch (const StepRejected &) {
        caught = true;
    }
    require(caught, "Transient-contact fixture did not reject the fourth small substep");
    const auto &observed = fixture.control.observed_surfaces;
    require(observed.size() == 6 && observed[3] == 1 && observed[5] == 0,
            "Fixture did not create and retire a new surface contact within one attempt");
    before.check(fixture.world);
    fixture.control.max_dt = INFINITY;
    fixture.control.reject_at_substep = 0;
    fixture.world.step();
    require(fixture.world.last_step_report().accepted, "Transient contact rollback corrupted later solving");
}
} // namespace
int main() {
    failure_phases();
    new_contacts_and_backlog();
    missing_adapter();
    partial_advance();
    bounded_retry_replay();
    late_retry_exhaustion();
    residual_acceptance();
    transient_retry_contacts();
    std::cout << "Transactional world checks passed\n";
}
