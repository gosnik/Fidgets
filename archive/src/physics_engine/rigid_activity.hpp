#pragma once
#include "solver.h"
#include <array>
#include <cstdint>
#include <cstring>
#include <typeindex>
#include <unordered_map>
#include <unordered_set>
#include <vector>
namespace fidgets::physics {
class RigidActivity {
private:
  struct BodyState {
    std::array<unsigned char, sizeof(avbd::Rigid::Shape) +
                                  sizeof(avbd::float3) * 5 +
                                  sizeof(avbd::quat) + sizeof(float) * 3>
        bytes{};
    bool operator==(const BodyState &o) const { return bytes == o.bytes; }
    bool operator!=(const BodyState &o) const { return !(*this == o); }
  };
  struct Params {
    float gravity, alpha, beta_lin, beta_ang, gamma, dt;
    float linear_velocity, angular_velocity, delay;
    int iterations;
    bool operator==(const Params &o) const {
      return gravity == o.gravity && alpha == o.alpha &&
             beta_lin == o.beta_lin && beta_ang == o.beta_ang &&
             gamma == o.gamma && iterations == o.iterations && dt == o.dt &&
             linear_velocity == o.linear_velocity && angular_velocity == o.angular_velocity &&
             delay == o.delay;
    }
    bool operator!=(const Params &o) const { return !(*this == o); }
  };
  struct ForceState {
    std::type_index type{typeid(void)};
    avbd::Rigid *a = nullptr, *b = nullptr;
    std::array<unsigned char, sizeof(avbd::float3) * 2 + sizeof(float) * 3>
        input{};
    bool known = false, mechanical = false;
    std::uint64_t seen = 0;
    bool operator==(const ForceState &o) const {
      return type == o.type && a == o.a && b == o.b && input == o.input &&
             known == o.known && mechanical == o.mechanical;
    }
    bool operator!=(const ForceState &o) const { return !(*this == o); }
  };
  struct BodyRecord {
    BodyState state;
    bool dynamic, active;
    double quiet;
    bool moved_static;
    std::uint64_t seen = 0, visit = 0;
  };

public:
  struct History {
    std::vector<std::pair<avbd::Rigid *, BodyRecord>> bodies;
    std::vector<std::pair<avbd::Force *, ForceState>> forces;
    std::vector<avbd::Rigid *> body_order, body_scan, island, walk;
    std::vector<avbd::Force *> force_order, force_scan;
    bool enabled = false, have_params = false;
    std::uint64_t scan_epoch = 0, visit_epoch = 0;
    Params parameters{};
    void clear() {
      bodies.clear();
      forces.clear();
      body_order.clear();
      body_scan.clear();
      island.clear();
      walk.clear();
      force_order.clear();
      force_scan.clear();
    }
  };
  void capture(History &history) const {
    history.clear();
    history.enabled = enabled_;
    history.have_params = have_params_;
    history.scan_epoch = scan_epoch_;
    history.visit_epoch = visit_epoch_;
    history.parameters = parameters_;
    history.bodies.reserve(bodies_.size());
    for (const auto &entry : bodies_)
      history.bodies.push_back(entry);
    history.forces.reserve(forces_.size());
    for (const auto &entry : forces_)
      history.forces.push_back(entry);
    history.body_order = body_order_;
    history.force_order = force_order_;
    history.body_scan = body_scan_;
    history.force_scan = force_scan_;
    history.island = island_;
    history.walk = walk_;
  }
  void restore(const History &history) {
    enabled_ = history.enabled;
    have_params_ = history.have_params;
    scan_epoch_ = history.scan_epoch;
    visit_epoch_ = history.visit_epoch;
    parameters_ = history.parameters;
    bodies_.clear();
    forces_.clear();
    bodies_.reserve(history.bodies.size());
    forces_.reserve(history.forces.size());
    for (const auto &entry : history.bodies)
      bodies_.emplace(entry);
    for (const auto &entry : history.forces)
      forces_.emplace(entry);
    body_order_ = history.body_order;
    force_order_ = history.force_order;
    body_scan_ = history.body_scan;
    force_scan_ = history.force_scan;
    island_ = history.island;
    walk_ = history.walk;
  }
  void prepare(avbd::Solver &solver, bool enabled, double dt,
               float linear_velocity = 1e-3f, float angular_velocity = 1e-3f,
               float delay = .5f) {
    if (!enabled) {
      clear();
      return;
    }
    enabled_ = true;
    solver_ = &solver;
    const auto parameters = params(solver, dt, linear_velocity, angular_velocity, delay);
    bool dynamic_topology = have_params_ && parameters != parameters_;
    ++scan_epoch_;
    body_scan_.clear();
    for (auto *b = solver.bodies; b; b = b->next) {
      body_scan_.push_back(b);
      const auto now = state(*b);
      auto it = bodies_.find(b);
      if (it == bodies_.end()) {
        bodies_.emplace(b, BodyRecord{now, b->mass > 0, b->mass > 0, 0,
                                      b->mass == 0, scan_epoch_});
        dynamic_topology |= b->mass > 0;
      } else {
        it->second.seen = scan_epoch_;
        if (it->second.state != now) {
          it->second.state = now;
          it->second.dynamic = b->mass > 0;
          if (b->mass > 0)
            wake_connected(b, true);
          else {
            it->second.moved_static = true;
            wake_connected(b, true);
          }
        }
      }
    }
    dynamic_topology |= !body_order_.empty() && body_scan_ != body_order_;
    body_order_.swap(body_scan_);
    for (auto it = bodies_.begin(); it != bodies_.end();) {
      if (it->second.seen != scan_epoch_) {
        dynamic_topology |= it->second.dynamic;
        it = bodies_.erase(it);
      } else
        ++it;
    }
    bool unknown = false;
    force_scan_.clear();
    for (auto *f = solver.forces; f; f = f->next) {
      force_scan_.push_back(f);
      auto now = force_state(*f);
      unknown |= !now.known;
      auto it = forces_.find(f);
      if (it == forces_.end()) {
        now.seen = scan_epoch_;
        forces_.emplace(f, now);
        wake_connected(f->bodyA, true);
        wake_connected(f->bodyB, true);
      } else {
        it->second.seen = scan_epoch_;
        if (it->second != now) {
          wake_connected_if_live(it->second.a);
          wake_connected_if_live(it->second.b);
          now.seen = scan_epoch_;
          it->second = now;
          wake_connected(f->bodyA, true);
          wake_connected(f->bodyB, true);
        }
      }
    }
    force_order_.swap(force_scan_);
    for (auto it = forces_.begin(); it != forces_.end();) {
      if (it->second.seen != scan_epoch_) {
        wake_connected_if_live(it->second.a);
        wake_connected_if_live(it->second.b);
        it = forces_.erase(it);
      } else
        ++it;
    }
    if (dynamic_topology || unknown)
      wake_all();
    parameters_ = parameters;
    have_params_ = true;
  }
  void accepted(avbd::Solver &solver, double dt) {
    if (!enabled_)
      return;
    if (unknown_force(solver)) {
      wake_all();
      snapshot(solver, dt);
      return;
    }
    ++visit_epoch_;
    for (const auto &[seed, _] : bodies_) {
      auto seed_record = bodies_.find(seed);
      if (seed->mass <= 0 || seed_record->second.visit == visit_epoch_)
        continue;
      collect_island(seed);
      bool moving = false;
      double quiet = 1e30;
      for (auto *b : island_) {
        const auto &r = bodies_.at(b);
        moving |= avbd::lengthSq(b->velocityLin) > parameters_.linear_velocity * parameters_.linear_velocity ||
                  avbd::lengthSq(b->velocityAng) > parameters_.angular_velocity * parameters_.angular_velocity;
        quiet = std::min(quiet, r.quiet);
      }
      quiet = moving ? 0 : quiet + dt;
      for (auto *b : island_) {
        auto &r = bodies_.at(b);
        r.quiet = quiet;
        r.active = moving || quiet < parameters_.delay;
        r.moved_static = false;
      }
    }
    for (auto &[b, r] : bodies_)
      if (b->mass == 0)
        r.moved_static = false;
    snapshot(solver, dt);
  }
  bool enabled() const { return enabled_; }
  bool active(const avbd::Rigid *body) const {
    if (!enabled_)
      return true;
    auto it = bodies_.find(const_cast<avbd::Rigid *>(body));
    return it != bodies_.end() &&
           (it->second.active || it->second.moved_static);
  }
  void wake(avbd::Rigid *body) { wake_connected(body); }
  std::size_t awake_count() const {
    std::size_t n = 0;
    for (const auto &[b, r] : bodies_)
      n += b->mass > 0 && r.active;
    return n;
  }
  std::size_t sleep_count() const {
    std::size_t n = 0;
    for (const auto &[b, r] : bodies_)
      n += b->mass > 0 && !r.active;
    return n;
  }
  void clear() {
    enabled_ = have_params_ = false;
    solver_ = nullptr;
    bodies_.clear();
    forces_.clear();
    body_order_.clear();
    force_order_.clear();
    body_scan_.clear();
    force_scan_.clear();
    island_.clear();
    walk_.clear();
  }

private:
  template <class T> static void put(unsigned char *&out, const T &x) {
    std::memcpy(out, &x, sizeof(T));
    out += sizeof(T);
  }
  static BodyState state(const avbd::Rigid &b) {
    BodyState r;
    auto *p = r.bytes.data();
    put(p, b.shape);
    put(p, b.positionLin);
    put(p, b.positionAng);
    put(p, b.velocityLin);
    put(p, b.velocityAng);
    put(p, b.size);
    put(p, b.mass);
    put(p, b.moment);
    put(p, b.friction);
    put(p, b.radius);
    return r;
  }
  static Params params(const avbd::Solver &s, double dt, float linear_velocity = 1e-3f,
                       float angular_velocity = 1e-3f, float delay = .5f) {
    return {s.gravity, s.alpha,   s.betaLin,   s.betaAng,
            s.gamma,   float(dt), linear_velocity, angular_velocity, delay, s.iterations};
  }
  static ForceState force_state(const avbd::Force &f) {
    ForceState r;
    r.type = typeid(f);
    r.a = f.bodyA;
    r.b = f.bodyB;
    auto *p = r.input.data();
    if (typeid(f) == typeid(avbd::Joint)) {
      const auto &x = static_cast<const avbd::Joint &>(f);
      put(p, x.rA);
      put(p, x.rB);
      put(p, x.stiffnessLin);
      put(p, x.stiffnessAng);
      put(p, x.fracture);
      r.known = r.mechanical = true;
    } else if (typeid(f) == typeid(avbd::Spring)) {
      const auto &x = static_cast<const avbd::Spring &>(f);
      put(p, x.rA);
      put(p, x.rB);
      put(p, x.rest);
      put(p, x.stiffness);
      r.known = r.mechanical = true;
    } else if (typeid(f) == typeid(avbd::Manifold))
      r.known = r.mechanical = true;
    else if (typeid(f) == typeid(avbd::IgnoreCollision))
      r.known = true;
    return r;
  }
  bool unknown_force(const avbd::Solver &s) const {
    for (auto *f = s.forces; f; f = f->next)
      if (!force_state(*f).known)
        return true;
    return false;
  }
  void collect_island(avbd::Rigid *root) {
    island_.clear();
    walk_.clear();
    walk_.push_back(root);
    while (!walk_.empty()) {
      auto *b = walk_.back();
      walk_.pop_back();
      auto it = bodies_.find(b);
      if (it == bodies_.end() || !it->second.dynamic ||
          it->second.visit == visit_epoch_)
        continue;
      it->second.visit = visit_epoch_;
      island_.push_back(b);
      for (auto *f = b->forces; f; f = f->bodyA == b ? f->nextA : f->nextB) {
        if (!force_state(*f).mechanical)
          continue;
        walk_.push_back(f->bodyA == b ? f->bodyB : f->bodyA);
      }
    }
  }
  void wake_connected_if_live(avbd::Rigid *root) {
    if (root && bodies_.find(root) != bodies_.end())
      wake_connected(root, true);
  }
  void wake_connected(avbd::Rigid *root, bool reset = false) {
    if (!root)
      return;
    auto found = bodies_.find(root);
    if (found == bodies_.end())
      return;
    if (root->mass == 0) {
      // A moving anchor wakes each attached dynamic component, but it
      // never becomes an edge that joins those components together.
      for (auto *f = root->forces; f;
           f = f->bodyA == root ? f->nextA : f->nextB)
        if (force_state(*f).mechanical)
          wake_connected(f->bodyA == root ? f->bodyB : f->bodyA, reset);
      return;
    }
    if (found->second.active && !reset)
      return;
    ++visit_epoch_;
    collect_island(root);
    for (auto *b : island_) {
      auto &r = bodies_[b];
      r.active = true;
      r.quiet = 0;
    }
  }
  void wake_all() {
    for (auto &[b, r] : bodies_)
      if (b->mass > 0) {
        r.active = true;
        r.quiet = 0;
      }
  }
  void snapshot(avbd::Solver &s, double dt) {
    for (auto *b = s.bodies; b; b = b->next)
      bodies_[b].state = state(*b);
    for (auto *f = s.forces; f; f = f->next) {
      auto now = force_state(*f);
      auto it = forces_.find(f);
      if (it != forces_.end()) {
        now.seen = it->second.seen;
        it->second = now;
      }
    }
    parameters_ = params(s, dt, parameters_.linear_velocity,
                         parameters_.angular_velocity, parameters_.delay);
    have_params_ = true;
  }
  bool enabled_ = false, have_params_ = false;
  std::uint64_t scan_epoch_ = 0, visit_epoch_ = 0;
  avbd::Solver *solver_ = nullptr;
  Params parameters_{};
  std::unordered_map<avbd::Rigid *, BodyRecord> bodies_;
  std::unordered_map<avbd::Force *, ForceState> forces_;
  std::vector<avbd::Rigid *> body_order_, body_scan_, island_, walk_;
  std::vector<avbd::Force *> force_order_, force_scan_;
};
} // namespace fidgets::physics
