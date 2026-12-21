#include "world_step.hpp"
#include "rigid_activity.hpp"
#include "solvers/avbd_stages.hpp"
#include <algorithm>

namespace fidgets::physics {
namespace {
struct SolverImage {
  avbd::Rigid *bodies = nullptr;
  avbd::Force *forces = nullptr;
  float dt = 0, gravity = 0;
  int iterations = 0;
  float betaLin = 0, betaAng = 0, alpha = 0, gamma = 0;
  SolverImage() = default;
  explicit SolverImage(const avbd::Solver &s)
      : bodies(s.bodies), forces(s.forces), dt(s.dt), gravity(s.gravity),
        iterations(s.iterations), betaLin(s.betaLin), betaAng(s.betaAng),
        alpha(s.alpha), gamma(s.gamma) {}
  void restore(avbd::Solver &s) const noexcept {
    s.bodies = bodies;
    s.forces = forces;
    s.dt = dt;
    s.gravity = gravity;
    s.iterations = iterations;
    s.betaLin = betaLin;
    s.betaAng = betaAng;
    s.alpha = alpha;
    s.gamma = gamma;
  }
};
struct RigidImage {
  avbd::Rigid *body = nullptr;
  FieldImage<avbd::Force *> forces;
  FieldImage<avbd::Rigid *> next;
  FieldImage<avbd::float3> positionLin, initialLin, inertialLin, velocityLin,
      velocityAng, prevVelocityLin, size, moment;
  FieldImage<avbd::quat> positionAng, initialAng, inertialAng;
  FieldImage<avbd::Rigid::Shape> shape;
  FieldImage<float> mass, friction, radius;
  explicit RigidImage(avbd::Rigid &b)
      : body(&b), forces(b.forces), next(b.next), positionLin(b.positionLin),
        initialLin(b.initialLin), inertialLin(b.inertialLin),
        velocityLin(b.velocityLin), velocityAng(b.velocityAng),
        prevVelocityLin(b.prevVelocityLin), size(b.size), moment(b.moment),
        positionAng(b.positionAng), initialAng(b.initialAng),
        inertialAng(b.inertialAng), shape(b.shape), mass(b.mass),
        friction(b.friction), radius(b.radius) {}
  void restore() const noexcept {
    forces.restore(body->forces);
    next.restore(body->next);
    positionLin.restore(body->positionLin);
    positionAng.restore(body->positionAng);
    initialLin.restore(body->initialLin);
    initialAng.restore(body->initialAng);
    inertialLin.restore(body->inertialLin);
    inertialAng.restore(body->inertialAng);
    velocityLin.restore(body->velocityLin);
    velocityAng.restore(body->velocityAng);
    prevVelocityLin.restore(body->prevVelocityLin);
    shape.restore(body->shape);
    size.restore(body->size);
    mass.restore(body->mass);
    moment.restore(body->moment);
    friction.restore(body->friction);
    radius.restore(body->radius);
  }
};
struct ForceImage {
  avbd::Force *force = nullptr;
  avbd::Solver *solver = nullptr;
  avbd::Rigid *bodyA = nullptr, *bodyB = nullptr;
  avbd::Force *next = nullptr, *nextA = nullptr, *nextB = nullptr;
  explicit ForceImage(avbd::Force &f)
      : force(&f), solver(f.solver), bodyA(f.bodyA), bodyB(f.bodyB),
        next(f.next), nextA(f.nextA), nextB(f.nextB) {}
  void restore() const noexcept {
    force->solver = solver;
    force->bodyA = bodyA;
    force->bodyB = bodyB;
    force->next = next;
    force->nextA = nextA;
    force->nextB = nextB;
  }
};
template <class T> void grow(std::vector<T> &v, std::size_t &n) {
  if (v.size() == v.capacity())
    ++n;
}
template <class T, class... A>
void add(std::vector<T> &v, std::size_t &n, A &&...a) {
  grow(v, n);
  v.emplace_back(std::forward<A>(a)...);
}
} // namespace

struct CheckpointWorkspace {
  SolverImage solver;
  std::vector<RigidImage> bodies;
  std::vector<ForceImage> forces;
  std::vector<JointHistoryImage> joints;
  std::vector<SpringHistoryImage> springs;
  std::vector<ManifoldHistoryImage> manifolds;
  std::vector<ForceHistories::Restore> custom_histories;
  std::vector<avbd::Force *> originals;
  std::vector<std::unique_ptr<avbd::Force>> retired;
  std::vector<PhysicsWorld::SurfaceContact> contacts;
  std::vector<SurfaceContactPenalty *> contact_forces;
  std::vector<std::pair<DeformableDomain *, DeformableDomain::History>> domains;
  std::vector<std::pair<MpmDomain *, std::vector<MpmPoint>>> mpm_domains;
  std::vector<PhysicsWorld::ConstraintSlot> constraints;
  std::vector<PhysicsWorld::Attachment> attachments;
  std::vector<ImpulseCommand> commands;
  std::vector<KinematicVelocityCommand> kinematic_commands;
  RigidBroadphaseStats broadphase;
  RigidActivity::History activity;
  bool had_activity = false;
  GranularStorage granular;
  std::vector<MpmBoundaryContact> mpm_contacts;
  MpmBoundaryStatistics mpm_statistics;
  std::uint64_t next_surface_contact = 0, step = 0, rejected_commands = 0;
  std::size_t warmstarted_surface_contacts = 0, swept_surface_hits = 0,
              surface_contact_count = 0, surface_triangles = 0,
              surface_candidates = 0, surface_node_visits = 0;
  int coupling_iterations_used = 0;
  float coupling_error = 0, coupling_update_error = 0;
  bool coupling_converged = false;
  double pending = 0;
  std::size_t bytes = 0, buffer_growths = 0;
  void clear() {
    bodies.clear();
    forces.clear();
    joints.clear();
    springs.clear();
    manifolds.clear();
    custom_histories.clear();
    originals.clear();
    retired.clear();
    contacts.clear();
    contact_forces.clear();
    domains.clear();
    mpm_domains.clear();
    constraints.clear();
    attachments.clear();
    commands.clear();
    kinematic_commands.clear();
    mpm_contacts.clear();
    activity.clear();
    had_activity = false;
    bytes = 0;
  }
  void count_bytes() {
    bytes = sizeof(SolverImage) + bodies.size() * sizeof(RigidImage) +
            forces.size() * sizeof(ForceImage) +
            joints.size() * sizeof(JointHistoryImage) +
            springs.size() * sizeof(SpringHistoryImage) +
            manifolds.size() * sizeof(ManifoldHistoryImage) +
            custom_histories.size() * sizeof(ForceHistories::Restore) +
            originals.size() * sizeof(avbd::Force *) +
            retired.size() * sizeof(std::unique_ptr<avbd::Force>) +
            contacts.size() * sizeof(PhysicsWorld::SurfaceContact) +
            contact_forces.size() * sizeof(SurfaceContactPenalty *) +
            constraints.size() * sizeof(PhysicsWorld::ConstraintSlot) +
            attachments.size() * sizeof(PhysicsWorld::Attachment) +
            mpm_contacts.size() * sizeof(MpmBoundaryContact) +
            commands.size() * sizeof(ImpulseCommand) +
            kinematic_commands.size() * sizeof(KinematicVelocityCommand);
    for (const auto &x : activity.bodies)
      bytes += sizeof(x);
    for (const auto &x : activity.forces)
      bytes += sizeof(x);
    bytes += (activity.body_order.size() + activity.body_scan.size() +
              activity.island.size() + activity.walk.size()) *
             sizeof(avbd::Rigid *);
    bytes += (activity.force_order.size() + activity.force_scan.size()) *
             sizeof(avbd::Force *);
    for (const auto &x : domains)
      bytes += sizeof(x) + x.second.nodes.size() * sizeof(DeformableNode);
    for (const auto &x : mpm_domains)
      bytes += sizeof(x) + x.second.size() * sizeof(MpmPoint);
  }
  bool original(avbd::Force *force) const noexcept {
    return std::binary_search(originals.begin(), originals.end(), force,
                              std::less<avbd::Force *>{});
  }
};

void CheckpointWorkspaceDeleter::operator()(CheckpointWorkspace *p) const {
  delete p;
}
PhysicsWorld::~PhysicsWorld() = default;
CheckpointStatistics PhysicsWorld::checkpoint_statistics() const {
  return checkpoint_workspace_
             ? CheckpointStatistics{checkpoint_workspace_->bytes,
                                    checkpoint_workspace_->buffer_growths}
             : CheckpointStatistics{};
}

PhysicsWorld::SurfaceContact
WorldStep::metadata(const PhysicsWorld::SurfaceContact &c) {
  return {c.id,      c.body,  c.mesh,   c.feature, c.nodes, c.side,
          c.weights, nullptr, c.before, c.age,     c.seen,  c.rigid_feature};
}

WorldStep::WorldStep(PhysicsWorld &w) : world_(w) {
  w.require_idle();
  if (!w.checkpoint_workspace_)
    w.checkpoint_workspace_.reset(new CheckpointWorkspace);
  auto &c = *w.checkpoint_workspace_;
  c.clear();
  w.active_step_ = this;
  try {
    auto &s = w.solver_;
    c.solver = SolverImage(s);
    c.next_surface_contact = w.next_surface_contact_;
    c.warmstarted_surface_contacts = w.warmstarted_surface_contacts_;
    c.swept_surface_hits = w.swept_surface_hits_;
    c.coupling_iterations_used = w.coupling_iterations_used_;
    c.coupling_error = w.coupling_error_;
    c.coupling_update_error = w.coupling_update_error_;
    c.coupling_converged = w.coupling_converged_;
    c.surface_contact_count = w.surface_contact_count_;
    c.surface_triangles = w.surface_triangles_;
    c.surface_candidates = w.surface_candidates_;
    c.surface_node_visits = w.surface_node_visits_;
    c.step = w.step_;
    c.rejected_commands = w.rejected_commands_;
    c.pending = w.pending_;
    for (auto *b = s.bodies; b; b = b->next) {
      if (!w.contains(w.id_of(b)))
        throw std::logic_error("Unmanaged rigid body in transactional world");
      add(c.bodies, c.buffer_growths, *b);
    }
    for (auto *f = s.forces; f; f = f->next) {
      add(c.originals, c.buffer_growths, f);
      add(c.forces, c.buffer_growths, *f);
      if (typeid(*f) == typeid(avbd::Joint))
        add(c.joints, c.buffer_growths, static_cast<avbd::Joint &>(*f));
      else if (typeid(*f) == typeid(avbd::Spring))
        add(c.springs, c.buffer_growths, static_cast<avbd::Spring &>(*f));
      else if (typeid(*f) == typeid(avbd::Manifold))
        add(c.manifolds, c.buffer_growths, static_cast<avbd::Manifold &>(*f));
      else if (typeid(*f) != typeid(avbd::IgnoreCollision)) {
        grow(c.custom_histories, c.buffer_growths);
        c.custom_histories.push_back(w.histories_.capture(*f));
      }
    }
    std::sort(c.originals.begin(), c.originals.end(),
              std::less<avbd::Force *>{});
    for (const auto &slot : w.deformables_)
      if (slot.domain)
        add(c.domains, c.buffer_growths, slot.domain.get(),
            slot.domain->capture_history());
    for (const auto &contact : w.surface_contacts_) {
      add(c.contacts, c.buffer_growths, metadata(contact));
      add(c.contact_forces, c.buffer_growths, contact.force.get());
    }
    for (const auto &slot : w.mpm_)
      if (slot.domain)
        add(c.mpm_domains, c.buffer_growths, slot.domain.get(),
            slot.domain->capture_history());
    if (c.constraints.capacity() < w.constraints_.size())
      ++c.buffer_growths;
    if (c.attachments.capacity() < w.attachments_.size())
      ++c.buffer_growths;
    if (c.mpm_contacts.capacity() < w.mpm_contacts_.size())
      ++c.buffer_growths;
    c.constraints = w.constraints_;
    c.attachments = w.attachments_;
    // Only boundary commands can be consumed during an attempt. Future queues
    // are immutable under require_idle(), so journal the due prefix once.
    for (const auto &command : w.commands_) {
      if (command.step != w.step_)
        break;
      add(c.commands, c.buffer_growths, command);
    }
    for (const auto &command : w.kinematic_commands_) {
      if (command.step != w.step_)
        break;
      add(c.kinematic_commands, c.buffer_growths, command);
    }
    c.broadphase = w.rigid_broadphase_.statistics();
    c.had_activity = bool(w.rigid_activity_);
    if (c.had_activity) {
      const auto capacities =
          c.activity.bodies.capacity() + c.activity.forces.capacity() +
          c.activity.body_order.capacity() + c.activity.body_scan.capacity() +
          c.activity.island.capacity() + c.activity.walk.capacity() +
          c.activity.force_order.capacity() + c.activity.force_scan.capacity();
      w.rigid_activity_->capture(c.activity);
      const auto after =
          c.activity.bodies.capacity() + c.activity.forces.capacity() +
          c.activity.body_order.capacity() + c.activity.body_scan.capacity() +
          c.activity.island.capacity() + c.activity.walk.capacity() +
          c.activity.force_order.capacity() + c.activity.force_scan.capacity();
      if (after > capacities)
        ++c.buffer_growths;
    }
    c.granular = w.granular_;
    c.mpm_contacts = w.mpm_contacts_;
    c.mpm_statistics = w.mpm_statistics_;
    c.count_bytes();
  } catch (...) {
    w.active_step_ = nullptr;
    throw;
  }
}
void WorldStep::unlink(avbd::Force &f) noexcept {
  auto **p = &f.solver->forces;
  while (*p != &f)
    p = &(*p)->next;
  *p = f.next;
  for (auto *body : {f.bodyA, f.bodyB})
    if (body) {
      p = &body->forces;
      while (*p != &f)
        p = (*p)->bodyA == body ? &(*p)->nextA : &(*p)->nextB;
      *p = body == f.bodyA ? f.nextA : f.nextB;
    }
}
void WorldStep::link(avbd::Force &f) noexcept {
  f.next = f.solver->forces;
  f.solver->forces = &f;
  if (f.bodyA) {
    f.nextA = f.bodyA->forces;
    f.bodyA->forces = &f;
  }
  if (f.bodyB) {
    f.nextB = f.bodyB->forces;
    f.bodyB->forces = &f;
  }
}
void WorldStep::retire(avbd::Force *f) {
  auto &c = *world_.checkpoint_workspace_;
  grow(c.retired, c.buffer_growths);
  c.retired.emplace_back();
  c.retired.back().reset(f);
  unlink(*f);
}
void WorldStep::commit() noexcept {
  auto &c = *world_.checkpoint_workspace_;
  for (auto &f : c.retired)
    link(*f);
  while (!c.retired.empty())
    c.retired.pop_back();
  committed_ = true;
  world_.active_step_ = nullptr;
}
void WorldStep::restore() noexcept {
  auto &w = world_;
  auto &c = *w.checkpoint_workspace_;
  for (auto &x : w.surface_contacts_)
    if (c.original(x.force.get()))
      x.force.release();
  w.surface_contacts_.clear();
  for (auto &f : c.retired) {
    link(*f);
    if (c.original(f.get()))
      f.release();
  }
  c.retired.clear();
  for (auto *f = w.solver_.forces; f;) {
    auto *next = f->next;
    if (!c.original(f))
      delete f;
    f = next;
  }
  c.solver.restore(w.solver_);
  for (const auto &x : c.bodies)
    x.restore();
  for (const auto &x : c.forces)
    x.restore();
  if (c.had_activity) {
    if (!w.rigid_activity_)
      w.rigid_activity_ = std::make_unique<RigidActivity>();
    w.rigid_activity_->restore(c.activity);
  } else if (w.rigid_activity_) {
    w.rigid_activity_->clear();
  }
  for (const auto &x : c.joints)
    x.restore();
  for (const auto &x : c.springs)
    x.restore();
  for (const auto &x : c.manifolds)
    x.restore();
  for (const auto &x : c.custom_histories)
    x();
  for (const auto &x : c.domains)
    x.first->restore_history(x.second);
  for (const auto &x : c.mpm_domains)
    x.first->restore_history(x.second);
  for (std::size_t i = 0; i < c.contacts.size(); ++i) {
    auto x = metadata(c.contacts[i]);
    x.force.reset(c.contact_forces[i]);
    w.surface_contacts_.push_back(std::move(x));
  }
  w.constraints_.swap(c.constraints);
  w.attachments_.swap(c.attachments);
  while (!w.commands_.empty() && w.commands_.front().step == c.step)
    w.commands_.pop_front();
  for (auto it = c.commands.rbegin(); it != c.commands.rend(); ++it)
    w.commands_.push_front(*it);
  while (!w.kinematic_commands_.empty() &&
         w.kinematic_commands_.front().step == c.step)
    w.kinematic_commands_.pop_front();
  for (auto it = c.kinematic_commands.rbegin();
       it != c.kinematic_commands.rend(); ++it)
    w.kinematic_commands_.push_front(*it);
  std::swap(w.granular_, c.granular);
  w.mpm_contacts_.swap(c.mpm_contacts);
  w.mpm_statistics_ = c.mpm_statistics;
  w.rigid_broadphase_.invalidate_after_rollback(c.broadphase);
  w.next_surface_contact_ = c.next_surface_contact;
  w.warmstarted_surface_contacts_ = c.warmstarted_surface_contacts;
  w.swept_surface_hits_ = c.swept_surface_hits;
  w.coupling_iterations_used_ = c.coupling_iterations_used;
  w.coupling_error_ = c.coupling_error;
  w.coupling_update_error_ = c.coupling_update_error;
  w.coupling_converged_ = c.coupling_converged;
  w.surface_contact_count_ = c.surface_contact_count;
  w.surface_triangles_ = c.surface_triangles;
  w.surface_candidates_ = c.surface_candidates;
  w.surface_node_visits_ = c.surface_node_visits;
  w.step_ = c.step;
  w.rejected_commands_ = c.rejected_commands;
  w.pending_ = c.pending;
  for (auto &slot : w.deformables_) {
    slot.surface_bounds.clear();
    slot.surface_tree.build(slot.surface_bounds);
    slot.rebuild_age = 0;
  }
  w.active_step_ = nullptr;
}
WorldStep::~WorldStep() {
  if (!committed_)
    restore();
}
} // namespace fidgets::physics
