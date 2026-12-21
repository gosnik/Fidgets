#include "deformable.hpp"
#include "../coupling/friction.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace fidgets::physics {
using namespace avbd;
namespace {
bool finite(float3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
float volume(float3 a, float3 b, float3 c, float3 d) { return dot(b - a, cross(c - a, d - a)) / 6; }
} // namespace
DeformableDomain::History DeformableDomain::capture_history() const {
    History result;
    result.nodes = nodes_;
    for (const auto &edge : edges_)
        result.edges.push_back(edge.lambda);
    for (const auto &tet : tets_)
        result.tetrahedra.push_back(tet.lambda);
    return result;
}
void DeformableDomain::restore_history(const History &history) noexcept {
    std::copy(history.nodes.begin(), history.nodes.end(), nodes_.begin());
    for (std::size_t i = 0; i < edges_.size(); ++i)
        edges_[i].lambda = history.edges[i];
    for (std::size_t i = 0; i < tets_.size(); ++i)
        tets_[i].lambda = history.tetrahedra[i];
}
bool DeformableDomain::finite_state() const {
    for (const auto &node : nodes_)
        if (!finite(node.position) || !finite(node.velocity) || !finite(node.initial) ||
            !finite(node.predicted) || !finite(node.inertial_velocity))
            return false;
    for (const auto &edge : edges_)
        if (!std::isfinite(edge.lambda))
            return false;
    for (const auto &tet : tets_)
        if (!std::isfinite(tet.lambda))
            return false;
    return true;
}
DeformableDomain::DeformableDomain(const DeformableDesc &d) : description_(d) {
    if (d.collision != DeformableDesc::Collision::disabled &&
        d.collision != DeformableDesc::Collision::frictionless_spheres &&
        d.collision != DeformableDesc::Collision::frictional_spheres &&
        d.collision != DeformableDesc::Collision::frictional_shapes)
        throw std::invalid_argument("General deformable surface contact is not implemented yet");
    if (d.collision != DeformableDesc::Collision::disabled && d.surface.empty())
        throw std::invalid_argument("Surface contact needs collision triangles");
    if (d.nodes.empty() || !std::isfinite(d.edge_compliance) || d.edge_compliance < 0 ||
        !std::isfinite(d.volume_compliance) || d.volume_compliance < 0 || !std::isfinite(d.friction) ||
        d.friction < 0)
        throw std::invalid_argument("Invalid deformable material");
    const auto materials = [](const auto &values, std::size_t size) {
        if (!values.empty() && values.size() != size)
            throw std::invalid_argument("Deformable material count does not match topology");
        for (float value : values)
            if (!std::isfinite(value) || value < 0)
                throw std::invalid_argument("Invalid per-constraint compliance");
    };
    materials(d.edge_compliances, d.edges.size());
    materials(d.volume_compliances, d.tetrahedra.size());
    for (const auto &node : d.nodes) {
        if (!finite(node.position) || !finite(node.velocity) || !std::isfinite(node.mass) || node.mass < 0 ||
            (node.mass == 0 && lengthSq(node.velocity) > 0) ||
            (node.mass > 0 && !std::isfinite(1 / node.mass)))
            throw std::invalid_argument("Invalid deformable node");
        nodes_.push_back(
            {node.position, node.velocity, node.position, node.position, node.mass > 0 ? 1 / node.mass : 0});
    }
    auto indices = [&](const auto &ids) {
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] >= nodes_.size())
                throw std::invalid_argument("Missing deformable node");
            for (std::size_t j = 0; j < i; ++j)
                if (ids[i] == ids[j])
                    throw std::invalid_argument("Repeated deformable node");
        }
    };
    for (const auto &edge : d.edges) {
        indices(edge);
        auto rest = length(nodes_[edge[1]].position - nodes_[edge[0]].position);
        if (!std::isfinite(rest) || rest < 1e-7f)
            throw std::invalid_argument("Degenerate deformable edge");
        const float compliance =
            d.edge_compliances.empty() ? d.edge_compliance : d.edge_compliances[edges_.size()];
        edges_.push_back({edge[0], edge[1], rest, 0, compliance});
    }
    for (const auto &tet : d.tetrahedra) {
        indices(tet);
        auto rest = volume(nodes_[tet[0]].position, nodes_[tet[1]].position, nodes_[tet[2]].position,
                           nodes_[tet[3]].position);
        if (!std::isfinite(rest) || std::abs(rest) < 1e-10f)
            throw std::invalid_argument("Degenerate deformable tetrahedron");
        const float compliance =
            d.volume_compliances.empty() ? d.volume_compliance : d.volume_compliances[tets_.size()];
        tets_.push_back({tet, rest, 0, compliance});
    }
    for (const auto &face : d.surface) {
        indices(face);
        auto a = nodes_[face[0]].position, b = nodes_[face[1]].position, c = nodes_[face[2]].position;
        if (!std::isfinite(lengthSq(cross(b - a, c - a))) || lengthSq(cross(b - a, c - a)) < 1e-16f)
            throw std::invalid_argument("Degenerate deformable surface triangle");
    }
}
void DeformableDomain::predict(float dt, float gravity, const std::vector<float3> *forces) {
    if (!std::isfinite(dt) || dt <= 0 || !std::isfinite(gravity))
        throw std::invalid_argument("Invalid deformable timestep or gravity");
    if (forces) {
        if (forces->size() != nodes_.size())
            throw std::invalid_argument("External elastic force count");
        for (auto force : *forces)
            if (!finite(force))
                throw std::invalid_argument("Nonfinite external elastic force");
    }
    unsigned index = 0;
    for (auto &node : nodes_) {
        auto velocity = node.velocity;
        if (forces && node.inverse_mass > 0)
            velocity += (*forces)[index] * (dt * node.inverse_mass);
        ++index;
        node.initial = node.position;
        node.predicted = node.position;
        node.inertial_velocity = node.inverse_mass > 0 ? velocity + float3{0,0,gravity}*dt : float3{};
        if (node.inverse_mass > 0) {
            node.predicted += velocity * dt;
            node.predicted += float3{0, 0, gravity} * (dt * dt);
        }
        node.position = node.predicted;
    }
}
void DeformableDomain::solve(float dt, int iterations, std::vector<NodeTarget> &targets,
                             std::vector<SurfaceTarget> &contacts) {
    if (!std::isfinite(dt) || dt <= 0 || iterations < 1)
        throw std::invalid_argument("Invalid deformable solve parameters");
    for (const auto &t : targets)
        if (t.node >= nodes_.size() || !finite(t.position) || !std::isfinite(t.stiffness) || t.stiffness <= 0)
            throw std::invalid_argument("Invalid deformable interface target");
    for (auto &c : contacts) {
        float sum = 0;
        for (int i = 0; i < 3; ++i) {
            if (c.nodes[i] >= nodes_.size() || !std::isfinite(c.weights[i]) || c.weights[i] < 0)
                throw std::invalid_argument("Invalid surface contact interpolation");
            sum += c.weights[i];
        }
        if (!finite(c.normal) || std::abs(lengthSq(c.normal) - 1) > 1e-4f || std::abs(sum - 1) > 1e-4f ||
            !std::isfinite(c.limit) || !std::isfinite(c.stiffness) || c.stiffness <= 0 ||
            !finite(c.tangent_position) || !std::isfinite(c.max_tangent_multiplier) ||
            c.max_tangent_multiplier < 0)
            throw std::invalid_argument("Invalid surface contact target");
        c.lambda = 0;
        c.tangent_lambda = {};
    }
    for (auto &n : nodes_)
        n.position = n.predicted;
    for (auto &e : edges_)
        e.lambda = 0;
    for (auto &t : tets_)
        t.lambda = 0;
    for (auto &t : targets)
        t.lambda = {};
    for (int iteration = 0; iteration < iterations; ++iteration) {
        for (auto &e : edges_) {
            auto &a = nodes_[e.a], &b = nodes_[e.b];
            auto delta = b.position - a.position;
            float len = length(delta), alpha = e.compliance / (dt * dt);
            const float denom = a.inverse_mass + b.inverse_mass + alpha;
            if (len < 1e-7f || denom <= 0)
                continue;
            const float dl = (-(len - e.rest) - alpha * e.lambda) / denom;
            e.lambda += dl;
            a.position -= delta * (a.inverse_mass * dl / len);
            b.position += delta * (b.inverse_mass * dl / len);
        }
        for (auto &t : tets_) {
            auto a = nodes_[t.nodes[0]].position, b = nodes_[t.nodes[1]].position,
                 c = nodes_[t.nodes[2]].position, d = nodes_[t.nodes[3]].position;
            float3 g[4];
            g[1] = cross(c - a, d - a) / 6;
            g[2] = cross(d - a, b - a) / 6;
            g[3] = cross(b - a, c - a) / 6;
            g[0] = -g[1] - g[2] - g[3];
            float alpha = t.compliance / (dt * dt), denom = alpha;
            for (int i = 0; i < 4; ++i)
                denom += nodes_[t.nodes[i]].inverse_mass * lengthSq(g[i]);
            if (denom <= 0)
                continue;
            float dl = (-(volume(a, b, c, d) - t.rest) - alpha * t.lambda) / denom;
            t.lambda += dl;
            for (int i = 0; i < 4; ++i)
                nodes_[t.nodes[i]].position += g[i] * (nodes_[t.nodes[i]].inverse_mass * dl);
        }
        for (auto &t : targets) {
            auto &node = nodes_[t.node];
            float alpha = 1 / (t.stiffness * dt * dt);
            auto dl = (-(node.position - t.position) - t.lambda * alpha) / (node.inverse_mass + alpha);
            t.lambda += dl;
            node.position += dl * node.inverse_mass;
        }
        for (auto &c : contacts) {
            float3 point{};
            float alpha = 1 / (c.stiffness * dt * dt), denom = alpha;
            for (int i = 0; i < 3; ++i) {
                const auto &node = nodes_[c.nodes[i]];
                point += node.position * c.weights[i];
                denom += node.inverse_mass * c.weights[i] * c.weights[i];
            }
            float gap = c.limit - dot(point, c.normal);
            float next = std::max(0.f, c.lambda + (-gap - alpha * c.lambda) / denom);
            float dl = next - c.lambda;
            c.lambda = next;
            for (int i = 0; i < 3; ++i) {
                auto &node = nodes_[c.nodes[i]];
                node.position -= c.normal * (node.inverse_mass * c.weights[i] * dl);
            }
            if (c.max_tangent_multiplier > 0) {
                // Normal displacement has no tangential component. Reuse the
                // point and effective inverse mass for the two tangent axes.
                auto error = tangent(point - c.tangent_position, c.normal);
                auto next_tangent = friction_disk(
                    c.tangent_lambda + (-error - c.tangent_lambda * alpha) / denom, c.max_tangent_multiplier);
                auto delta = next_tangent - c.tangent_lambda;
                c.tangent_lambda = next_tangent;
                for (int i = 0; i < 3; ++i) {
                    auto &node = nodes_[c.nodes[i]];
                    node.position += delta * (node.inverse_mass * c.weights[i]);
                }
            }
        }
    }
}
void DeformableDomain::finish(float dt, float damping) {
    if (!std::isfinite(dt) || dt <= 0 || !std::isfinite(damping) || damping < 0)
        throw std::invalid_argument("Invalid deformable velocity update");
    float decay = std::exp(-damping * dt);
    for (auto &node : nodes_)
        node.velocity = (node.inertial_velocity + (node.position - node.predicted) / dt) * decay;
}
} // namespace fidgets::physics
