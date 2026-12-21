/*
 * Copyright (c) 2026 Chris Giles
 *
 * Permission to use, copy, modify, distribute and sell this software
 * and its documentation for any purpose is hereby granted without fee,
 * provided that the above copyright notice appear in all copies.
 * Chris Giles makes no representations about the suitability
 * of this software for any purpose.
 * It is provided "as is" without express or implied warranty.
 */

// Staged Fidgets adaptation of the retained AVBD reference.
#include "avbd_stages.hpp"
#include "rigid_linear_solve.hpp"
#include "rotation.hpp"
#include <chrono>
#include <cstdint>
#include <typeinfo>
namespace fidgets::physics {
using namespace avbd;

namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

AvbdStages::ForceKind force_kind(Force *force) {
  // Exact checks deliberately leave subclasses on their virtual overrides.
  if (typeid(*force) == typeid(Joint))
    return AvbdStages::ForceKind::joint;
  if (typeid(*force) == typeid(Spring))
    return AvbdStages::ForceKind::spring;
  if (typeid(*force) == typeid(Manifold))
    return AvbdStages::ForceKind::manifold;
  if (typeid(*force) == typeid(IgnoreCollision))
    return AvbdStages::ForceKind::ignore_collision;
  return AvbdStages::ForceKind::custom;
}

bool initialize(Force *force, AvbdStages::ForceKind kind) {
  switch (kind) {
  case AvbdStages::ForceKind::joint:
    return static_cast<Joint *>(force)->Joint::initialize();
  case AvbdStages::ForceKind::spring:
    return static_cast<Spring *>(force)->Spring::initialize();
  case AvbdStages::ForceKind::manifold:
    return static_cast<Manifold *>(force)->Manifold::initialize();
  case AvbdStages::ForceKind::ignore_collision:
    return static_cast<IgnoreCollision *>(force)->IgnoreCollision::initialize();
  case AvbdStages::ForceKind::custom:
    return force->initialize();
  }
  return false;
}

void update_primal(Force *force, AvbdStages::ForceKind kind, Rigid *body,
                   float alpha, float3x3 &lhs_lin, float3x3 &lhs_ang,
                   float3x3 &lhs_cross, float3 &rhs_lin, float3 &rhs_ang) {
  switch (kind) {
  case AvbdStages::ForceKind::joint:
    return static_cast<Joint *>(force)->Joint::updatePrimal(
        body, alpha, lhs_lin, lhs_ang, lhs_cross, rhs_lin, rhs_ang);
  case AvbdStages::ForceKind::spring:
    return static_cast<Spring *>(force)->Spring::updatePrimal(
        body, alpha, lhs_lin, lhs_ang, lhs_cross, rhs_lin, rhs_ang);
  case AvbdStages::ForceKind::manifold:
    return static_cast<Manifold *>(force)->Manifold::updatePrimal(
        body, alpha, lhs_lin, lhs_ang, lhs_cross, rhs_lin, rhs_ang);
  case AvbdStages::ForceKind::ignore_collision:
    return static_cast<IgnoreCollision *>(force)->IgnoreCollision::updatePrimal(
        body, alpha, lhs_lin, lhs_ang, lhs_cross, rhs_lin, rhs_ang);
  case AvbdStages::ForceKind::custom:
    return force->updatePrimal(body, alpha, lhs_lin, lhs_ang, lhs_cross,
                               rhs_lin, rhs_ang);
  }
}

void update_dual(Force *force, AvbdStages::ForceKind kind, float alpha) {
  switch (kind) {
  case AvbdStages::ForceKind::joint:
    return static_cast<Joint *>(force)->Joint::updateDual(alpha);
  case AvbdStages::ForceKind::spring:
    return static_cast<Spring *>(force)->Spring::updateDual(alpha);
  case AvbdStages::ForceKind::manifold:
    return static_cast<Manifold *>(force)->Manifold::updateDual(alpha);
  case AvbdStages::ForceKind::ignore_collision:
    return static_cast<IgnoreCollision *>(force)->IgnoreCollision::updateDual(
        alpha);
  case AvbdStages::ForceKind::custom:
    return force->updateDual(alpha);
  }
}
} // namespace

void AvbdStages::begin(RigidBroadphase *broadphase, const Retirement &retired,
                       const Activity &activity) {
  const auto begin_start = profiling_ ? Clock::now() : Clock::time_point{};
  statistics_ = {};
  if (broadphase)
    broadphase->generate(solver_);
  else {
    // Perform broadphase collision detection
    // This is a naive O(n^2) approach, but it is sufficient for small numbers
    // of bodies in this sample.
    for (Rigid *bodyA = solver_.bodies; bodyA != 0; bodyA = bodyA->next) {
      for (Rigid *bodyB = bodyA->next; bodyB != 0; bodyB = bodyB->next) {
        if (bodyA->mass == 0 && bodyB->mass == 0)
          continue;
        float3 dp = bodyA->positionLin - bodyB->positionLin;
        float r = bodyA->radius + bodyB->radius;
        if (dot(dp, dp) <= r * r && !bodyA->constrainedTo(bodyB))
          new Manifold(&solver_, bodyA, bodyB);
      }
    }
  }
  if (profiling_)
    statistics_.broadphase_milliseconds = elapsed(begin_start);
  // Initialize and warmstart forces
  const auto initialization_start =
      profiling_ ? Clock::now() : Clock::time_point{};
  for (Force *force = solver_.forces; force != 0;) {
    // Initialization can including caching anything that is constant over the
    // step
    const bool force_active = !activity ||
                              (force->bodyA && force->bodyA->mass > 0 &&
                               (!activity || activity(force->bodyA))) ||
                              (force->bodyB && force->bodyB->mass > 0 &&
                               (!activity || activity(force->bodyB)));
    if (!force_active) {
      force = force->next;
    } else if (!initialize(force, force_kind(force))) {
      // Force has returned false meaning it is inactive, so remove it from the
      // solver
      Force *next = force->next;
      if (!retired || !retired(force))
        delete force;
      force = next;
    } else
      force = force->next;
  }

  // Initialize and warmstart bodies (ie primal variables)
  for (Rigid *body = solver_.bodies; body != 0; body = body->next) {
    if (body->mass > 0 && activity && !activity(body)) {
      body->initialLin = body->inertialLin = body->positionLin;
      body->initialAng = body->inertialAng = body->positionAng;
      continue;
    }
    // Compute inertial position (Eq 2)
    body->inertialLin = body->positionLin + body->velocityLin * solver_.dt;
    if (body->mass > 0)
      body->inertialLin +=
          float3{0, 0, solver_.gravity} * (solver_.dt * solver_.dt);
    body->inertialAng =
        body->mass > 0 && rotation_model_ == RotationModel::world_inertia
            ? predict_rotation(body->moment, body->positionAng,
                               body->velocityAng, solver_.dt)
            : body->positionAng + body->velocityAng * solver_.dt;

    // Adaptive warmstart (See original VBD paper)
    float3 accel = (body->velocityLin - body->prevVelocityLin) / solver_.dt;
    float accelExt = accel.z * sign(solver_.gravity);
    float accelWeight = clamp(accelExt / abs(solver_.gravity), 0.0f, 1.0f);
    if (!isfinite(accelWeight))
      accelWeight = 0.0f;

    // Save initial position (x-) and compute warmstarted position (See original
    // VBD paper)
    body->initialLin = body->positionLin;
    body->initialAng = body->positionAng;
    if (body->mass > 0 && (!activity || activity(body))) {
      body->positionLin = body->positionLin + body->velocityLin * solver_.dt +
                          float3{0, 0, solver_.gravity} *
                              (accelWeight * solver_.dt * solver_.dt);
      body->positionAng = body->inertialAng;
    }
  }
  rebuild_prepared(activity);
  if (profiling_)
    statistics_.initialize_milliseconds = elapsed(initialization_start);
  if (profiling_)
    statistics_.begin_milliseconds = elapsed(begin_start);
}

void AvbdStages::rebuild_prepared(const Activity &activity) {
  const auto old_body_capacity = bodies_.capacity();
  const auto old_force_capacity = forces_.capacity();
  const auto old_adjacency_capacity = body_forces_.capacity();
  const auto old_index_capacity = force_indices_.capacity();
  bodies_.clear();
  forces_.clear();
  body_forces_.clear();
  statistics_.contacts = 0;
  for (Rigid *body = solver_.bodies; body; body = body->next) {
    PreparedBody prepared;
    prepared.body = body;
    prepared.active = body->mass > 0 && (!activity || activity(body));
    if (prepared.active) {
      prepared.linear_inertia_dt2 =
          diagonal(body->mass, body->mass, body->mass) /
          (solver_.dt * solver_.dt);
      const auto angular_inertia =
          rotation_model_ == RotationModel::world_inertia
              ? world_inertia(body->moment, body->inertialAng)
              : diagonal(body->moment.x, body->moment.y, body->moment.z);
      prepared.angular_inertia_dt2 =
          angular_inertia / (solver_.dt * solver_.dt);
    }
    bodies_.push_back(prepared);
  }
  for (Force *force = solver_.forces; force; force = force->next) {
    const bool active = !activity ||
                        (force->bodyA && force->bodyA->mass > 0 &&
                         (!activity || activity(force->bodyA))) ||
                        (force->bodyB && force->bodyB->mass > 0 &&
                         (!activity || activity(force->bodyB)));
    forces_.push_back({force, force_kind(force), active});
  }
  // Reusable open-address table avoids allocating one hash node per force per
  // step.
  std::size_t table_size = 8;
  while (table_size < forces_.size() * 2)
    table_size *= 2;
  force_indices_.resize(table_size);
  std::fill(force_indices_.begin(), force_indices_.end(), ForceIndex{});
  const auto slot_for = [table_size](Force *force) {
    auto value = reinterpret_cast<std::uintptr_t>(force) >> 3;
    value ^= value >> 17;
    value *= std::uintptr_t(0x9e3779b1u);
    return std::size_t(value) & (table_size - 1);
  };
  for (std::size_t i = 0; i < forces_.size(); ++i) {
    auto slot = slot_for(forces_[i].force);
    while (force_indices_[slot].force)
      slot = (slot + 1) & (table_size - 1);
    force_indices_[slot] = {forces_[i].force, i};
  }
  for (auto &prepared : bodies_) {
    prepared.force_offset = body_forces_.size();
    if (prepared.active)
      for (Force *force = prepared.body->forces; force;
           force = force->bodyA == prepared.body ? force->nextA
                                                 : force->nextB) {
        auto slot = slot_for(force);
        while (force_indices_[slot].force != force)
          slot = (slot + 1) & (table_size - 1);
        body_forces_.push_back(force_indices_[slot].index);
      }
    prepared.force_count = body_forces_.size() - prepared.force_offset;
  }
  if (bodies_.capacity() > old_body_capacity)
    ++statistics_.buffer_growths;
  if (forces_.capacity() > old_force_capacity)
    ++statistics_.buffer_growths;
  if (force_indices_.capacity() > old_index_capacity)
    ++statistics_.buffer_growths;
  if (body_forces_.capacity() > old_adjacency_capacity)
    ++statistics_.buffer_growths;
  statistics_.bodies = bodies_.size();
  statistics_.forces = forces_.size();
  statistics_.body_capacity = bodies_.capacity();
  statistics_.force_capacity = forces_.capacity();
  statistics_.adjacency_capacity = body_forces_.capacity();
  for (const auto &force : forces_)
    if (force.kind == ForceKind::manifold)
      statistics_.contacts += static_cast<Manifold *>(force.force)->numContacts;
}

void AvbdStages::primal() {
  const auto start = profiling_ ? Clock::now() : Clock::time_point{};
  statistics_.last_primal_linear = statistics_.last_primal_angular = 0;
  // Primal update
  for (const auto &prepared : bodies_) {
    Rigid *body = prepared.body;
    // Skip static / kinematic bodies
    if (!prepared.active)
      continue;

    // Initialize left and right hand sides of the linear system (Eqs. 5, 6)
    float3x3 lhsLin = prepared.linear_inertia_dt2;
    float3x3 lhsAng = prepared.angular_inertia_dt2;
    float3x3 lhsCross{};

    float3 rhsLin =
        prepared.linear_inertia_dt2 * (body->positionLin - body->inertialLin);
    const auto angular_error =
        rotation_model_ == RotationModel::world_inertia
            ? rotation_error(body->positionAng, body->inertialAng)
            : body->positionAng - body->inertialAng;
    float3 rhsAng = prepared.angular_inertia_dt2 * angular_error;

    // Iterate over all forces acting on the body
    for (std::size_t i = prepared.force_offset;
         i < prepared.force_offset + prepared.force_count; ++i) {
      const auto &force = forces_[body_forces_[i]];
      if (!force.active)
        continue;
      // Stamp the force and hessian into the linear system
      update_primal(force.force, force.kind, body, solver_.alpha, lhsLin,
                    lhsAng, lhsCross, rhsLin, rhsAng);
    }

    // Solve the SPD linear system using LDL and apply the update (Eq. 4)
    float3 dxLin, dxAng;
    solve_rigid_system(lhsLin, lhsAng, lhsCross, -rhsLin, -rhsAng, dxLin,
                       dxAng);
    statistics_.last_primal_linear =
        max(statistics_.last_primal_linear, lengthSq(dxLin));
    statistics_.last_primal_angular =
        max(statistics_.last_primal_angular, lengthSq(dxAng));
    body->positionLin = body->positionLin + dxLin;
    if (rotation_model_ == RotationModel::retained_reference ||
        lengthSq(dxAng) > 0)
      body->positionAng = body->positionAng + dxAng;
  }
  statistics_.last_primal_linear = std::sqrt(statistics_.last_primal_linear);
  statistics_.last_primal_angular = std::sqrt(statistics_.last_primal_angular);
  if (profiling_)
    statistics_.primal_milliseconds += elapsed(start);
}

void AvbdStages::dual() {
  const auto start = profiling_ ? Clock::now() : Clock::time_point{};
  // Dual update
  for (const auto &force : forces_)
    if (force.active)
      update_dual(force.force, force.kind, solver_.alpha);
  if (profiling_)
    statistics_.dual_milliseconds += elapsed(start);
}

void AvbdStages::finish() {
  const auto start = profiling_ ? Clock::now() : Clock::time_point{};
  // Compute velocities (BDF1) after the final iteration
  for (const auto &prepared : bodies_) {
    Rigid *body = prepared.body;
    if (!prepared.active)
      continue;
    body->prevVelocityLin = body->velocityLin;
    if (body->mass > 0) {
      // Preserve analytic free motion; differencing world positions can
      // erase small impulses at short steps or far from the origin.
      if (rotation_model_ == RotationModel::world_inertia)
        body->velocityLin +=
            float3{0, 0, solver_.gravity} * solver_.dt +
            (body->positionLin - body->inertialLin) / solver_.dt;
      else
        body->velocityLin = (body->positionLin - body->initialLin) / solver_.dt;
      if (rotation_model_ == RotationModel::world_inertia) {
        // The inertial pose already includes free gyroscopic motion.
        // Only its solved correction contributes a new angular impulse.
        const auto initial_momentum =
            inertia_multiply(body->moment, body->initialAng, body->velocityAng);
        const auto impulse =
            world_inertia(body->moment, body->inertialAng) *
            (rotation_error(body->positionAng, body->inertialAng) / solver_.dt);
        body->velocityAng = inverse_inertia_multiply(
            body->moment, body->positionAng, initial_momentum + impulse);
      } else {
        body->velocityAng = (body->positionAng - body->initialAng) / solver_.dt;
      }
    }
  }
  if (profiling_)
    statistics_.finish_milliseconds += elapsed(start);
}

float AvbdStages::max_correction() const {
  return max(statistics_.last_primal_linear, statistics_.last_primal_angular);
}

bool AvbdStages::converged(float linear_tolerance,
                           float angular_tolerance) const {
  if (!(statistics_.last_primal_linear <= linear_tolerance &&
        statistics_.last_primal_angular <= angular_tolerance))
    return false;
  // Small pose corrections alone can hide a slowly accumulating dual error.
  // Check physical hard-constraint residuals after the dual update as well.
  // Unknown force subclasses retain their full iteration budget.
  for (const auto &prepared : forces_) {
    if (!prepared.active)
      continue;
    if (prepared.kind == ForceKind::custom)
      return false;
    if (prepared.kind == ForceKind::joint) {
      const auto &joint = *static_cast<const Joint *>(prepared.force);
      if (joint.broken)
        continue;
      if (std::isinf(joint.stiffnessLin)) {
        const auto error =
            (joint.bodyA ? transform(joint.bodyA->positionLin,
                                     joint.bodyA->positionAng, joint.rA)
                         : joint.rA) -
            transform(joint.bodyB->positionLin, joint.bodyB->positionAng,
                      joint.rB);
        if (!(lengthSq(error) <= linear_tolerance * linear_tolerance))
          return false;
      }
      if (std::isinf(joint.stiffnessAng)) {
        const auto error =
            (joint.bodyA ? joint.bodyA->positionAng : quat{0, 0, 0, 1}) -
            joint.bodyB->positionAng;
        if (!(lengthSq(error) <= angular_tolerance * angular_tolerance))
          return false;
      }
    } else if (prepared.kind == ForceKind::manifold) {
      const auto &m = *static_cast<const Manifold *>(prepared.force);
      for (int i = 0; i < m.numContacts; ++i) {
        const auto &c = m.contacts[i];
        const auto error =
            m.basis *
            (transform(m.bodyA->positionLin, m.bodyA->positionAng, c.rA) -
             transform(m.bodyB->positionLin, m.bodyB->positionAng, c.rB));
        if (!(error.x + COLLISION_MARGIN >= -linear_tolerance))
          return false;
      }
    }
  }
  return true;
}
} // namespace fidgets::physics
