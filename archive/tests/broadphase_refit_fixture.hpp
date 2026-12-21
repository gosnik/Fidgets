#pragma once
// Native GPU regression helper. The owning test target supplies a live Sokol
// GLCORE context before calling this function; its readback is deliberately
// confined here rather than becoming part of the broadphase API.
#include "broadphase_fixture.hpp"
#include <memory>
#include <stdexcept>
#include <string>

namespace fidgets::tests {
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
inline std::vector<physics::compute::Record>
broadphase_refit_fixture_read_records(const physics::compute::Storage &storage) {
    using physics::compute::Record;
    std::vector<Record> values(storage.count());
    const auto info = sg_gl_query_buffer_info(storage.buffer());
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    GLint previous = 0;
    glGetIntegerv(GL_COPY_READ_BUFFER_BINDING, &previous);
    glBindBuffer(GL_COPY_READ_BUFFER, info.buf[info.active_slot]);
    glGetBufferSubData(GL_COPY_READ_BUFFER, 0, values.size() * sizeof(Record), values.data());
    glBindBuffer(GL_COPY_READ_BUFFER, previous);
    if (glGetError() != GL_NO_ERROR)
        throw std::runtime_error("broadphase refit fixture readback failed");
    return values;
}

inline void run_broadphase_refit_tests() {
    using physics::compute::Broadphase;
    using physics::compute::BroadphaseConfig;
    using physics::compute::Record;
    using physics::compute::Storage;
    constexpr unsigned capacity = 8;
    std::vector<Record> minimum(capacity), maximum(capacity), filters(capacity, {1, ~0u, 0, 0});
    for (unsigned i = 0; i < capacity; ++i) {
        const std::array<float, 4> center{float(i) * 3.f, float(i & 1u), 0, 0};
        std::array<float, 4> low = center, high = center;
        for (unsigned axis = 0; axis != 3; ++axis) {
            low[axis] -= .75f;
            high[axis] += .75f;
        }
        minimum[i] = pack(low);
        maximum[i] = pack(high);
    }

    struct Input {
        Storage minimum, maximum, filters, static_flags, metadata;
    };
    std::vector<std::unique_ptr<Input>> inputs;
    std::vector<Record> static_flags(capacity);
    for (unsigned i = 0; i < 4; ++i)
        static_flags[i].x = 1;
    const auto add = [&](std::vector<Record> low, std::vector<Record> high, std::vector<Record> mask,
                         std::vector<Record> fixed, unsigned count, unsigned version) {
        auto input = std::make_unique<Input>();
        const Record meta{count, 0, 0, version};
        if (!input->minimum.setup(capacity, "physics-state-refit-minimum", low.data()) ||
            !input->maximum.setup(capacity, "physics-state-refit-maximum", high.data()) ||
            !input->filters.setup(capacity, "physics-state-refit-filters", mask.data()) ||
            !input->static_flags.setup(capacity, "physics-state-refit-static-flags", fixed.data()) ||
            !input->metadata.setup(1, "physics-state-refit-metadata", &meta))
            throw std::runtime_error("broadphase refit fixture allocation failed");
        inputs.push_back(std::move(input));
    };

    // The immutable inputs make every call a valid GPU execution boundary.
    // The same version covers motion; slot reassignment deliberately changes it.
    add(minimum, maximum, filters, static_flags, 8, 1);           // initial full build
    add(minimum, maximum, filters, static_flags, 8, 1);           // static cache hit
    auto moved_minimum = minimum, moved_maximum = maximum;
    moved_minimum[0] = pack({2.25f, -.75f, -.75f, 0});
    moved_maximum[0] = pack({3.75f, .75f, .75f, 0});
    add(moved_minimum, moved_maximum, filters, static_flags, 8, 1); // changed static bound, same topology
    add(moved_minimum, moved_maximum, filters, static_flags, 8, 2); // explicit identity/version rebuild
    add(moved_minimum, moved_maximum, filters, static_flags, 6, 2); // active-count rebuild
    auto reordered_minimum = moved_minimum, reordered_maximum = moved_maximum, reordered_filters = filters,
         reordered_static = static_flags;
    std::swap(reordered_minimum[1], reordered_minimum[6]);
    std::swap(reordered_maximum[1], reordered_maximum[6]);
    std::swap(reordered_filters[1], reordered_filters[6]);
    std::swap(reordered_static[1], reordered_static[6]);
    add(reordered_minimum, reordered_maximum, reordered_filters, reordered_static, 6, 3); // reassigned indexed proxies
    add(reordered_minimum, reordered_maximum, reordered_filters, reordered_static, 6, 3); // cache hit after reassignment
    auto reclassified = reordered_static;
    reclassified[1].x ^= 1u;
    add(reordered_minimum, reordered_maximum, reordered_filters, reclassified, 6, 3); // classification invalidates cached partition
    add(reordered_minimum, reordered_maximum, reordered_filters, reclassified, 6, 3); // periodic quality rebuild

    BroadphaseConfig refit_config{capacity, 64, 15};
    refit_config.refit = true;
    refit_config.refit_period = 9;
    Broadphase refit, full;
    if (!refit.setup(refit_config) || !full.setup({capacity, 64, 15}))
        throw std::runtime_error("broadphase refit fixture setup failed");
    const unsigned expected_hit[] = {0, 1, 1, 0, 0, 0, 1, 0, 0};
    const unsigned expected_period[] = {0, 0, 0, 0, 0, 0, 0, 0, 1};
    const unsigned expected_reused[] = {0, 8, 7, 0, 0, 0, 6, 0, 0};
    for (unsigned step = 0; step < inputs.size(); ++step) {
        const auto &input = *inputs[step];
        const auto &refit_pairs = refit.build(input.minimum, input.maximum, input.filters, input.metadata,
                                               &input.static_flags);
        const auto refit_meta = broadphase_refit_fixture_read_records(input.metadata)[0];
        const auto route = broadphase_refit_fixture_read_records(refit.refit_diagnostics())[0];
        auto actual = broadphase_refit_fixture_read_records(refit_pairs);
        actual.resize(refit_meta.y);

        // Use a separate metadata record because build writes pair count/errors.
        Storage baseline_metadata;
        const Record baseline_meta{refit_meta.x, 0, 0, refit_meta.w};
        if (!baseline_metadata.setup(1, "physics-state-refit-baseline-metadata", &baseline_meta))
            throw std::runtime_error("broadphase refit baseline metadata allocation failed");
        const auto &baseline_pairs = full.build(input.minimum, input.maximum, input.filters, baseline_metadata,
                                                &input.static_flags);
        const auto baseline_result = broadphase_refit_fixture_read_records(baseline_metadata)[0];
        auto expected = broadphase_refit_fixture_read_records(baseline_pairs);
        expected.resize(baseline_result.y);
        const auto by_pair = [](const Record &a, const Record &b) {
            return a.x != b.x ? a.x < b.x : a.y < b.y;
        };
        const auto same_pairs = [](const std::vector<Record> &a, const std::vector<Record> &b) {
            if (a.size() != b.size())
                return false;
            for (std::size_t i = 0; i < a.size(); ++i)
                if (a[i].x != b[i].x || a[i].y != b[i].y || a[i].z != b[i].z || a[i].w != b[i].w)
                    return false;
            return true;
        };
        std::sort(actual.begin(), actual.end(), by_pair);
        std::sort(expected.begin(), expected.end(), by_pair);
        if (refit_meta.z || baseline_result.z || !same_pairs(actual, expected) || route.x != baseline_meta.x ||
            route.y != expected_hit[step] || route.z != expected_period[step])
            throw std::runtime_error("GPU broadphase refit diverged from a full rebuild");
        if (route.w != expected_reused[step])
            throw std::runtime_error("GPU broadphase refit leaf reuse accounting differed at step " +
                                     std::to_string(step) + ": got " + std::to_string(route.w) + " expected " +
                                     std::to_string(expected_reused[step]));
    }
}
#else
inline void run_broadphase_refit_tests() {}
#endif
} // namespace fidgets::tests
