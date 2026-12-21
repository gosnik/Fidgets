#pragma once
#include "bvh.hpp"
#include "filter.hpp"
#include "solver.h"
#include <functional>

namespace fidgets::physics {
struct RigidBroadphaseStats {
    std::size_t bodies = 0, candidates = 0, node_visits = 0, moved_proxies = 0,
                rebuilds = 0, manifold_allocations = 0;
};
class RigidBroadphase {
  public:
    using FilterLookup = std::function<CollisionFilter(const avbd::Rigid *)>;
    using ActivityLookup = std::function<bool(const avbd::Rigid *)>;
    using Wake = std::function<void(avbd::Rigid *)>;
    void set_filter_lookup(FilterLookup lookup) { filter_lookup_ = std::move(lookup); }
    void set_activity(ActivityLookup active, Wake wake) {
        active_ = std::move(active); wake_ = std::move(wake);
    }
    void generate(avbd::Solver &solver, double = 0) {
        stats_ = {};
        next_bodies_.clear(); next_bounds_.clear(); next_filters_.clear();
        for (auto *body = solver.bodies; body; body = body->next) {
            next_bodies_.push_back(body);
            next_filters_.push_back(filter_lookup_ ? filter_lookup_(body) : CollisionFilter{});
            // Keep the reference's bounding-sphere coverage (including boxes).
            // The margin makes broadphase pruning conservative near float ties;
            // the original sphere-distance predicate still decides candidates.
            next_bounds_.push_back(
                sphere_motion_bounds(body->positionLin, body->positionLin, body->radius + COLLISION_MARGIN));
        }
        stats_.bodies = next_bodies_.size();
        const bool topology_changed = next_bodies_ != bodies_;
        if (topology_changed || tree_.size() != next_bounds_.size() || rebuild_age_++ % 64 == 0) {
            bodies_.swap(next_bodies_); bounds_.swap(next_bounds_); filters_.swap(next_filters_);
            tree_.build(bounds_);
            ++stats_.rebuilds;
            stats_.moved_proxies = bounds_.size();
        } else {
            filters_.swap(next_filters_);
            moved_.clear();
            for (std::uint32_t i = 0; i < next_bounds_.size(); ++i)
                if (next_bounds_[i].lower.x != bounds_[i].lower.x || next_bounds_[i].lower.y != bounds_[i].lower.y ||
                    next_bounds_[i].lower.z != bounds_[i].lower.z || next_bounds_[i].upper.x != bounds_[i].upper.x ||
                    next_bounds_[i].upper.y != bounds_[i].upper.y || next_bounds_[i].upper.z != bounds_[i].upper.z)
                    moved_.push_back(i);
            bounds_.swap(next_bounds_);
            tree_.update(bounds_, moved_);
            stats_.moved_proxies = moved_.size();
        }
        if (active_ && std::none_of(bodies_.begin(), bodies_.end(), [&](const auto *b) { return active_(b); })) return;
        for (std::uint32_t a = 0; a < bodies_.size(); ++a) {
            candidates_.clear();
            stats_.node_visits += tree_.query(bounds_[a], [&](std::uint32_t b) {
                if (b > a)
                    candidates_.push_back(b);
            });
            // Preserve reference force insertion order, independent of BVH shape.
            std::sort(candidates_.begin(), candidates_.end());
            for (auto b : candidates_) {
                auto *body_a = bodies_[a], *body_b = bodies_[b];
                if (body_a->mass == 0 && body_b->mass == 0)
                    continue;
                if (!allows_collision(filters_[a], filters_[b]))
                    continue;
                ++stats_.candidates; // Retain BVH/filter candidate diagnostic semantics.
                const bool a_active = !active_ || active_(body_a);
                const bool b_active = !active_ || active_(body_b);
                if (!a_active && !b_active) continue;
                // AABBs are deliberately conservative; wake only after the
                // retained sphere predicate establishes a real contact pair.
                const auto delta = body_a->positionLin - body_b->positionLin;
                const float radius = body_a->radius + body_b->radius;
                const bool potential = avbd::dot(delta, delta) <= radius * radius &&
                                       !body_a->constrainedTo(body_b);
                if (!potential)
                    continue;
                // Test geometry before allocating a transactional manifold. The
                // sphere bound produces many false positives for a large floor.
                avbd::Manifold::Contact contacts[8]{};
                avbd::float3x3 basis{};
                if (avbd::Manifold::collide(body_a, body_b, contacts, basis) == 0)
                    continue;
                auto *sleeping = a_active ? body_b : body_a;
                // Collision with an awake body cannot wake a fixed anchor; doing
                // that would repeatedly traverse all its supported islands.
                if (wake_ && a_active != b_active && sleeping->mass > 0)
                    wake_(sleeping);
                new avbd::Manifold(&solver, body_a, body_b);
                ++stats_.manifold_allocations;
            }
        }
    }
    RigidBroadphaseStats statistics() const { return stats_; }
    void invalidate_after_rollback(RigidBroadphaseStats stats) {
        clear();
        stats_ = stats;
    }
    void clear() {
        bodies_.clear();
        bounds_.clear();
        candidates_.clear();
        filters_.clear();
        next_bodies_.clear();
        next_bounds_.clear();
        next_filters_.clear();
        tree_.build(bounds_);
        stats_ = {};
        moved_.clear();
        rebuild_age_ = 0;
    }

  private:
    BoundsTree tree_;
    std::vector<avbd::Rigid *> bodies_;
    std::vector<Bounds> bounds_;
    std::vector<std::uint32_t> candidates_;
    RigidBroadphaseStats stats_;
    FilterLookup filter_lookup_;
    ActivityLookup active_;
    Wake wake_;
    std::vector<CollisionFilter> filters_;
    std::vector<std::uint32_t> moved_;
    std::vector<avbd::Rigid *> next_bodies_;
    std::vector<Bounds> next_bounds_;
    std::vector<CollisionFilter> next_filters_;
    std::uint64_t rebuild_age_ = 0;
};
} // namespace fidgets::physics
