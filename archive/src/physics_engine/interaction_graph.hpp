#pragma once
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace fidgets::physics {
// Responsive nodes connect components. Prescribed/fixed nodes are boundary
// references: sharing a floor must not merge otherwise independent assemblies.
class InteractionGraph {
  public:
    static constexpr std::uint32_t world = UINT32_MAX;
    struct Component {
        std::vector<std::uint32_t> participants, boundaries;
        bool world_anchor = false;
    };
    explicit InteractionGraph(std::vector<bool> responsive) : responsive_(std::move(responsive)) {
        if (responsive_.size() >= world)
            throw std::length_error("Interaction graph index capacity exceeded");
        parent_.resize(responsive_.size());
        std::iota(parent_.begin(), parent_.end(), 0u);
    }
    void connect(std::uint32_t a, std::uint32_t b) {
        if ((a != world && a >= parent_.size()) || (b != world && b >= parent_.size()))
            throw std::out_of_range("Missing interaction graph participant");
        const bool dynamic_a = a != world && responsive_[a], dynamic_b = b != world && responsive_[b];
        if (dynamic_a && dynamic_b) {
            const auto ra = root(a), rb = root(b);
            parent_[std::max(ra, rb)] = std::min(ra, rb);
        } else if (dynamic_a || dynamic_b)
            boundaries_.push_back(dynamic_a ? Edge{a, b} : Edge{b, a});
    }
    std::vector<Component> components() {
        std::vector<Component> result;
        std::vector<std::uint32_t> group(parent_.size(), world);
        for (std::uint32_t i = 0; i < parent_.size(); ++i)
            if (responsive_[i]) {
                const auto r = root(i);
                if (group[r] == world) {
                    group[r] = static_cast<std::uint32_t>(result.size());
                    result.push_back({});
                }
                result[group[r]].participants.push_back(i);
            }
        for (const auto &edge : boundaries_) {
            auto &component = result[group[root(edge.dynamic)]];
            if (edge.boundary == world)
                component.world_anchor = true;
            else
                component.boundaries.push_back(edge.boundary);
        }
        for (auto &component : result) {
            auto &b = component.boundaries;
            std::sort(b.begin(), b.end());
            b.erase(std::unique(b.begin(), b.end()), b.end());
        }
        return result;
    }

  private:
    std::uint32_t root(std::uint32_t i) {
        while (parent_[i] != i) {
            parent_[i] = parent_[parent_[i]];
            i = parent_[i];
        }
        return i;
    }
    struct Edge {
        std::uint32_t dynamic, boundary;
    };
    std::vector<bool> responsive_;
    std::vector<std::uint32_t> parent_;
    std::vector<Edge> boundaries_;
};
} // namespace fidgets::physics
