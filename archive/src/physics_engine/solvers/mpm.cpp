#include "mpm.hpp"
#include "../step_failure.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace fidgets::physics {
using namespace avbd;
namespace {
bool finite(float3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
bool finite(float3x3 v) { return finite(v[0]) && finite(v[1]) && finite(v[2]); }
float det(float3x3 v) { return dot(v[0], cross(v[1], v[2])); }
void check(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
} // namespace
MpmDomain::MpmDomain(MpmGridDescription d, std::vector<MpmPoint> points)
    : description_(d), points_(std::move(points)) {
    check(finite(d.origin) && std::isfinite(d.spacing) && d.spacing > 0,
          "Invalid MPM grid geometry");
    std::uint64_t count = 1;
    for (unsigned n : d.size) {
        check(n >= 3 && n <= 128, "Invalid MPM grid axis capacity");
        count *= n;
    }
    check(count <= 262144 && points_.size() <= 65536, "MPM reference capacity exceeded");
    grid_.resize(count);
    proposed_.resize(points_.size());
    contributions_.resize(points_.size() * 27);
    for (const auto &p : points_)
        validate(p);
}
void MpmDomain::phase(Phase expected) const {
    if (phase_ != expected)
        throw std::logic_error("MPM stage order violation");
}
float3 MpmDomain::grid_position(unsigned node) const {
    check(node < grid_.size(), "MPM grid index out of range");
    const auto &n = description_.size;
    return description_.origin +
           float3{float(node % n[0]), float(node / n[0] % n[1]), float(node / (n[0] * n[1]))} *
               description_.spacing;
}
std::array<MpmDomain::Sample, 27> MpmDomain::stencil(float3 position) const {
    check(finite(position), "Nonfinite MPM particle position");
    const float3 q = (position - description_.origin) / description_.spacing;
    int base[3];
    float weights[3][3];
    for (unsigned d = 0; d < 3; ++d) {
        // Check in float before conversion: out-of-range float-to-int is undefined.
        const float b = std::floor(q[d] - .5f);
        check(std::isfinite(b) && b >= 0 && b + 2 < description_.size[d], "Incomplete MPM stencil");
        base[d] = int(b);
        const float f = q[d] - b;
        weights[d][0] = .5f * (1.5f - f) * (1.5f - f);
        weights[d][1] = .75f - (f - 1) * (f - 1);
        weights[d][2] = .5f * (f - .5f) * (f - .5f);
    }
    std::array<Sample, 27> result{};
    unsigned at = 0;
    for (int z = 0; z < 3; ++z)
        for (int y = 0; y < 3; ++y)
            for (int x = 0; x < 3; ++x) {
                const unsigned node = (base[2] + z) * description_.size[0] * description_.size[1] +
                                      (base[1] + y) * description_.size[0] + base[0] + x;
                result[at++] = {node, weights[0][x] * weights[1][y] * weights[2][z],
                                grid_position(node) - position};
            }
    return result;
}
void MpmDomain::validate(const MpmPoint &p) const {
    check(finite(p.velocity) && finite(p.affine) && finite(p.strain), "Nonfinite MPM state");
    check(std::isfinite(p.mass) && p.mass > 0 && std::isfinite(p.rest_volume) && p.rest_volume > 0,
          "Invalid MPM mass or rest volume");
    check(std::isfinite(p.mass / p.rest_volume) && p.mass / p.rest_volume > 0,
          "Unrepresentable MPM reference density");
    check(std::isfinite(p.volume_ratio) && p.volume_ratio >= .2f && p.volume_ratio <= 5,
          "MPM volume ratio outside supported range");
    const auto &m = p.material;
    check(std::isfinite(m.shear_modulus) && m.shear_modulus >= 0 && std::isfinite(m.lame_lambda) &&
              m.lame_lambda >= 0 && std::isfinite(m.relaxation_rate) && m.relaxation_rate >= 0,
          "Invalid MPM material");
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < 3; ++j)
            check(std::abs(p.strain[i][j] - p.strain[j][i]) <=
                      1e-5f * (1 + std::abs(p.strain[i][j])),
                  "MPM strain must be symmetric");
    check(p.strain[0][0] > 0 &&
              p.strain[0][0] * p.strain[1][1] - p.strain[0][1] * p.strain[1][0] > 0 &&
              std::isfinite(det(p.strain)) && det(p.strain) > 0,
          "MPM strain must be positive definite");
    stencil(p.position);
}
float MpmDomain::timestep_limit() const {
    float limit = std::numeric_limits<float>::infinity();
    for (const auto &p : points_) {
        const float stiffness = p.material.lame_lambda + 2 * p.material.shear_modulus;
        if (stiffness > 0)
            limit = std::min(limit, .25f * description_.spacing *
                                        std::sqrt((p.mass / p.rest_volume) / stiffness));
    }
    return limit;
}
void MpmDomain::particle_to_grid(float dt) {
    phase(Phase::idle);
    check(std::isfinite(dt) && dt > 0 && dt <= timestep_limit(),
          "MPM timestep exceeds material bound");
    dt_ = dt;
    std::fill(grid_.begin(), grid_.end(), MpmGridNode{});
    const auto identity = diagonal(1, 1, 1);
    const float factor = 4 / (description_.spacing * description_.spacing);
    unsigned order = 0;
    for (const auto &p : points_) {
        const auto stress = (p.strain - identity) * p.material.shear_modulus +
                            identity * (p.material.lame_lambda * std::log(p.volume_ratio));
        const auto affine = p.affine * p.mass - stress * (dt * factor * p.rest_volume);
        for (const auto &s : stencil(p.position)) {
            auto &c = contributions_[order];
            c = {s.node, order, s.weight * p.mass,
                 (p.velocity * p.mass + affine * s.delta) * s.weight};
            check(std::isfinite(c.mass) && (s.weight == 0 || c.mass > 0) && finite(c.momentum),
                  "Unrepresentable MPM contribution");
            ++order;
        }
    }
    std::sort(contributions_.begin(), contributions_.end(), [](const auto &a, const auto &b) {
        return a.node < b.node || (a.node == b.node && a.order < b.order);
    });
    for (const auto &c : contributions_) {
        grid_[c.node].mass += c.mass;
        grid_[c.node].momentum += c.momentum;
    }
    phase_ = Phase::scattered;
}
void MpmDomain::update_grid(float3 acceleration, float damping) {
    phase(Phase::scattered);
    check(finite(acceleration), "Nonfinite MPM acceleration");
    check(std::isfinite(damping) && damping >= 0, "Invalid MPM damping");
    const float decay = std::exp(-damping * dt_);
    for (auto &n : grid_) {
        check(std::isfinite(n.mass) && finite(n.momentum), "MPM reduction overflow");
        if (n.mass > 0)
            n.velocity = (n.momentum / n.mass + acceleration * dt_) * decay;
        check(finite(n.velocity), "Nonfinite MPM grid velocity");
    }
    phase_ = Phase::updated;
}
void MpmDomain::apply_particle_impulse(unsigned point, avbd::float3 impulse) {
    phase(Phase::updated);
    if(point>=points_.size() || !std::isfinite(impulse.x) || !std::isfinite(impulse.y) || !std::isfinite(impulse.z))
        throw std::invalid_argument("Invalid material pointer impulse");
    for(const auto &sample:stencil(points_[point].position))
        if(sample.weight>0) apply_grid_impulse(sample.node,impulse*sample.weight);
}
void MpmDomain::apply_grid_impulse(unsigned node, float3 impulse) {
    phase(Phase::updated);
    check(node < grid_.size() && grid_[node].mass > 0 && finite(impulse),
          "Invalid MPM grid impulse");
    const auto velocity = grid_[node].velocity + impulse / grid_[node].mass;
    check(finite(velocity), "MPM grid impulse overflow");
    grid_[node].velocity = velocity;
}
void MpmDomain::grid_to_particle(float damping) {
    phase(Phase::updated);
    check(std::isfinite(damping) && damping >= 0, "Invalid MPM damping");
    const float decay = std::exp(-damping * dt_);
    const auto identity = diagonal(1, 1, 1);
    const float factor = 4 / (description_.spacing * description_.spacing);
    for (unsigned i = 0; i < points_.size(); ++i) {
        auto p = points_[i];
        p.velocity = {};
        p.affine = {};
        for (const auto &s : stencil(p.position)) {
            const auto v = grid_[s.node].velocity;
            p.velocity += v * s.weight;
            p.affine += outer(v, s.delta) * (s.weight * factor);
        }
        const auto a = identity + p.affine * dt_;
        check(det(a) > 0, "MPM inverted deformation increment");
        p.volume_ratio *= det(a);
        p.strain = a * p.strain * transpose(a);
        const float relaxation = -std::expm1(-dt_ * p.material.relaxation_rate);
        p.strain = p.strain * (1 - relaxation) +
                   identity * (relaxation * std::pow(p.volume_ratio, 2.f / 3));
        const auto displacement = p.velocity * dt_;
        check(length(displacement) <= .25f * description_.spacing,
              "MPM particle travel exceeds cell bound");
        p.position += displacement;
        p.velocity = p.velocity * decay;
        p.affine = p.affine * decay;
        validate(p);
        proposed_[i] = p;
    }
    phase_ = Phase::proposed;
}
void MpmDomain::commit() {
    phase(Phase::proposed);
    points_.swap(proposed_);
    phase_ = Phase::idle;
}
void MpmDomain::rollback() noexcept { phase_ = Phase::idle; }
void MpmDomain::step(float dt, float3 acceleration, float damping) {
    try {
        particle_to_grid(dt);
        update_grid(acceleration);
        grid_to_particle(damping);
        commit();
    } catch (const std::runtime_error &error) {
        rollback();
        throw StepRejected(StepFailure::mpm_stability, error.what());
    } catch (...) {
        rollback();
        throw;
    }
}
std::vector<MpmPoint> MpmDomain::capture_history() const {
    phase(Phase::idle);
    return points_;
}
void MpmDomain::restore_history(const std::vector<MpmPoint> &history) noexcept {
    // World edits are prohibited during a transaction, so the point count is fixed.
    std::copy(history.begin(), history.end(), points_.begin());
    rollback();
}
} // namespace fidgets::physics
