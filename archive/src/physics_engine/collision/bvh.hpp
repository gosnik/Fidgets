#pragma once
#include "maths.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace fidgets::physics {
struct Bounds {
    avbd::float3 lower{}, upper{};
};
inline bool overlaps(const Bounds &a, const Bounds &b) {
    for (int i = 0; i < 3; ++i)
        if (a.upper[i] < b.lower[i] || b.upper[i] < a.lower[i])
            return false;
    return true;
}
inline Bounds merge_bounds(const Bounds &a, const Bounds &b) {
    Bounds result;
    for (int i = 0; i < 3; ++i) {
        result.lower[i] = std::min(a.lower[i], b.lower[i]);
        result.upper[i] = std::max(a.upper[i], b.upper[i]);
    }
    return result;
}
inline bool valid_bounds(const Bounds &bounds) {
    for (int i = 0; i < 3; ++i)
        if (!std::isfinite(bounds.lower[i]) || !std::isfinite(bounds.upper[i]) ||
            bounds.lower[i] > bounds.upper[i])
            return false;
    return true;
}
inline Bounds sphere_motion_bounds(avbd::float3 start, avbd::float3 end, float radius) {
    if (!std::isfinite(radius) || radius < 0)
        throw std::invalid_argument("Invalid broadphase sphere radius");
    Bounds result;
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(start[i]) || !std::isfinite(end[i]))
            throw std::invalid_argument("Non-finite broadphase trajectory");
        // Round outward so a boundary contact cannot disappear at conversion.
        result.lower[i] = std::nextafter(float(double(std::min(start[i], end[i])) - radius), -INFINITY);
        result.upper[i] = std::nextafter(float(double(std::max(start[i], end[i])) + radius), INFINITY);
    }
    if (!valid_bounds(result))
        throw std::overflow_error("Broadphase bounds exceed the supported coordinate range");
    return result;
}

// CPU reference BVH with indexed preorder nodes and stackless traversal. Payloads
// are input indices, not pointers. This layout is not yet a GPU implementation.
class BoundsTree {
  public:
    void build(const std::vector<Bounds> &bounds) {
        validate(bounds);
        if (bounds.size() > std::numeric_limits<std::uint32_t>::max() / 2)
            throw std::length_error("Broadphase node index capacity exceeded");
        order_.resize(bounds.size());
        std::iota(order_.begin(), order_.end(), 0u);
        nodes_.clear();
        leaves_.assign(bounds.size(), UINT32_MAX);
        nodes_.reserve(bounds.empty() ? 0 : bounds.size() * 2 - 1);
        if (!bounds.empty())
            split(bounds, 0, static_cast<std::uint32_t>(bounds.size()), UINT32_MAX);
    }
    void refit(const std::vector<Bounds> &bounds) {
        if (bounds.size() != order_.size())
            throw std::invalid_argument("Broadphase refit changed the primitive count");
        validate(bounds);
        for (std::size_t i = nodes_.size(); i-- > 0;) {
            auto &node = nodes_[i];
            node.bounds = node.payload != UINT32_MAX
                              ? bounds[node.payload]
                              : merge_bounds(nodes_[i + 1].bounds, nodes_[nodes_[i + 1].escape].bounds);
        }
    }
    // Update only changed leaves, then propagate their enclosing bounds to the
    // root. Payload order never changes until the next topology rebuild.
    void update(const std::vector<Bounds> &bounds, const std::vector<std::uint32_t> &changed) {
        if (bounds.size() != order_.size())
            throw std::invalid_argument("Broadphase update changed the primitive count");
        // When most proxies move, one bottom-up refit is cheaper than updating
        // the same ancestors repeatedly for every leaf.
        if (changed.size() > bounds.size() / 4) { refit(bounds); return; }
        validate(bounds);
        for (auto payload : changed) {
            if (payload >= leaves_.size()) throw std::out_of_range("Invalid broadphase payload");
            nodes_[leaves_[payload]].bounds = bounds[payload];
        }
        for (auto payload : changed) {
            for (auto node = nodes_[leaves_[payload]].parent; node != UINT32_MAX; node = nodes_[node].parent)
                nodes_[node].bounds = merge_bounds(nodes_[node + 1].bounds,
                                                    nodes_[nodes_[node + 1].escape].bounds);
        }
    }
    template <class Visitor> std::size_t query(const Bounds &bounds, Visitor visit) const {
        if (!valid_bounds(bounds))
            throw std::invalid_argument("Invalid broadphase query");
        std::size_t visited = 0;
        for (std::uint32_t i = 0; i < nodes_.size();) {
            const auto &node = nodes_[i];
            ++visited;
            if (!overlaps(bounds, node.bounds))
                i = node.escape;
            else {
                if (node.payload != UINT32_MAX)
                    visit(node.payload);
                ++i;
            }
        }
        return visited;
    }
    std::size_t size() const { return order_.size(); }
    std::size_t node_count() const { return nodes_.size(); }

  private:
    struct Node {
        Bounds bounds;
        std::uint32_t escape, payload, parent;
    };
    static void validate(const std::vector<Bounds> &bounds) {
        for (const auto &b : bounds)
            if (!valid_bounds(b))
                throw std::invalid_argument("Invalid broadphase primitive bounds");
    }
    void split(const std::vector<Bounds> &bounds, std::uint32_t begin, std::uint32_t end,
               std::uint32_t parent) {
        const auto index = static_cast<std::uint32_t>(nodes_.size());
        auto box = bounds[order_[begin]];
        for (auto i = begin + 1; i < end; ++i)
            box = merge_bounds(box, bounds[order_[i]]);
        nodes_.push_back({box, index + 1, end - begin == 1 ? order_[begin] : UINT32_MAX, parent});
        if (end - begin == 1) {
            leaves_[order_[begin]] = index;
            return;
        }
        int axis = 0;
        for (int i = 1; i < 3; ++i)
            if (double(box.upper[i]) - box.lower[i] > double(box.upper[axis]) - box.lower[axis])
                axis = i;
        const auto middle = begin + (end - begin) / 2;
        std::nth_element(order_.begin() + begin, order_.begin() + middle, order_.begin() + end,
                         [&](auto a, auto b) {
                             const double ca = double(bounds[a].lower[axis]) + bounds[a].upper[axis];
                             const double cb = double(bounds[b].lower[axis]) + bounds[b].upper[axis];
                             return ca != cb ? ca < cb : a < b;
                         });
        split(bounds, begin, middle, index);
        split(bounds, middle, end, index);
        nodes_[index].escape = static_cast<std::uint32_t>(nodes_.size());
    }
    std::vector<Node> nodes_;
    std::vector<std::uint32_t> order_;
    std::vector<std::uint32_t> leaves_;
};
} // namespace fidgets::physics
