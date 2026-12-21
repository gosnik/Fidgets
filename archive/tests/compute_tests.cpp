#include <memory>
#include "physics_engine/compute/retry_schedule.hpp"
#include "physics_engine/compute/state_checkpoint.hpp"
// Real backend execution. CPU comparisons/readback are confined to this executable.
#define SOKOL_IMPL
#include "sokol_app.h"
#include "sokol_gfx.h"
#include "sokol_glue.h"
#include "sokol_log.h"
#undef SOKOL_IMPL
#undef SOKOL_GFX_IMPL
#include "../shaders/broadphase_fixture.glsl.h"
#include "../shaders/contact_cache_fixture.glsl.h"
#include "../shaders/elastic_fixture.glsl.h"
#include "../shaders/incidence_fixture.glsl.h"
#include "../shaders/joints_fixture.glsl.h"
#include "../shaders/narrowphase_fixture.glsl.h"
#include "../shaders/rigid_elastic_fixture.glsl.h"
#include "../shaders/rigid_primal_fixture.glsl.h"
#include "../shaders/rigid_solve_fixture.glsl.h"
#include "../shaders/schedule_fixture.glsl.h"
#include "../shaders/surface_narrow_fixture.glsl.h"
#include "../shaders/surface_key_fixture.glsl.h"
#include "bounds_fixture.hpp"
#include "broadphase_fixture.hpp"
#include "contact_cache_fixture.hpp"
#include "contacts_fixture.hpp"
#include "elastic_solve_fixture.hpp"
#include "dem_contact_fixture.hpp"
#include "dem_neighbor_fixture.hpp"
#include "dem_history_fixture.hpp"
#include "dem_grain_fixture.hpp"
#include "dem_rigid_fixture.hpp"
#include "rigid_grain_fixture.hpp"
#include "incidence_fixture.hpp"
#include "joints_fixture.hpp"
#include "narrowphase_fixture.hpp"
#include "physics_engine/compute/primitives.hpp"
#include "physics_engine/compute/segmented_reduction.hpp"
#include "reduction_fixture.hpp"
#include "rigid_elastic_fixture.hpp"
#include "rigid_integration_fixture.hpp"
#include "rigid_primal_fixture.hpp"
#include "rigid_solve_fixture.hpp"
#include "rigid_world_fixture.hpp"
#include "schedule_fixture.hpp"
#include "surface_narrow_fixture.hpp"
#include "physics_engine/compute/surface_dem_step.hpp"
#include "physics_engine/compute/grain_surface_packing.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#endif

namespace {
using namespace fidgets::physics::compute;
unsigned capacity = 65537;
constexpr unsigned cases = 48, operations = 37;
Primitives primitives;
Storage input, metadata;
const Storage *result = nullptr;
unsigned test_case = 0, operation = 0;
bool pending = false;
bool single_family = false;
bool reducing = false;
bool broadphasing = false;
bool bounding = false;
ColliderBounds collider_bounds;
Storage collider_proxies, collider_geometry, collider_current, collider_previous;
fidgets::tests::BoundsCase bounds_data;
const Storage *generated_minimum = nullptr, *generated_maximum = nullptr;
Broadphase broadphase;
Storage bounds_minimum, bounds_maximum, bounds_filters, bounds_static_flags, move_parameters, move_stats;
sg_shader move_shaders[2]{};
sg_pipeline move_pipelines[2]{};
fidgets::tests::BroadphaseCase broadphase_data;
const Storage *candidate_pairs = nullptr;
SegmentedReduction reduction;
Storage contribution_values;
const Storage *reduced_segments = nullptr, *reduced_sums = nullptr;
fidgets::tests::ReductionCase reduction_data;
std::vector<Record> records;
Record initial_meta;
const unsigned counts[cases] = {0,     1,     127,   128,   129,  16383, 16384, 16385, 65537, 65537, 65537,
                                65537, 65537, 65537, 65538, 129,  65537, 65537, 65537, 255,   256,   257,
                                511,   512,   513,   1023,  1024, 1025,  1024,  1024,  1025,  129,
                                2047, 2048, 2049, 4095, 4096, 4097, 8191, 8192, 8193,
                                4097, 0, 8193, 4097, 31, 32, 33};

void require(bool ok, const char *what) {
    if (!ok) {
        std::fprintf(stderr, "Compute fixture failed: %s (case %u, operation %u)\n", what, test_case,
                     operation);
        std::exit(1);
    }
}
#include "narrowphase_fixture_run.hpp"
#include "rigid_primal_fixture_run.hpp"
#include "surface_narrow_fixture_run.hpp"

// Incidence checks use the native readback declaration above.
#include "incidence_fixture_run.hpp"

// Integration uses the primal fixture resources above.
#include "rigid_integration_fixture_run.hpp"
#include "schedule_fixture_run.hpp"

// Colored joint fixtures use the schedule and integration resources above.
#include "contact_cache_fixture_run.hpp"
#include "joints_fixture_run.hpp"

// Contacts use both the cache resources and the joint color probe above.
#include "../shaders/world_elastic_fixture.glsl.h"
#include "contacts_fixture_run.hpp"
#include "elastic_solve_fixture_run.hpp"
#include "rigid_elastic_fixture_run.hpp"
#include "rigid_solve_fixture_run.hpp"
#include "rigid_world_fixture_run.hpp"
#include "dem_contact_fixture_run.hpp"
#include "dem_neighbor_fixture_run.hpp"
#include "dem_history_fixture_run.hpp"
#include "dem_grain_fixture_run.hpp"
#include "dem_rigid_fixture_run.hpp"
#include "rigid_grain_fixture_run.hpp"
void run_reduction() {
    reduction_data = fidgets::tests::reduction_case(test_case);
    capacity = reduction_data.capacity;
    if (primitives.capacity() != capacity)
        require(primitives.setup(capacity), "sort workspace resize");
    if (reduction.capacity() != capacity)
        require(reduction.setup(capacity), "reduction workspace resize");
    if (test_case == 8 && operation == 0)
        std::printf("reduction workspace capacity=%u bytes=%llu\n", capacity,
                    static_cast<unsigned long long>(reduction.resident_bytes()));
    require(input.setup(capacity, "physics-state-fixture-input", reduction_data.keys.data()),
            "reduction keys");
    require(contribution_values.setup(capacity, "physics-state-fixture-values", reduction_data.values.data()),
            "reduction values");
    initial_meta = {reduction_data.count, 0, reduction_data.initial_error, 0x12345678u};
    require(metadata.setup(1, "physics-state-fixture-meta", &initial_meta), "reduction metadata");
#if defined(__EMSCRIPTEN__)
    EM_ASM({
        if (window.__computeAudit)
            window.__computeAudit.begin();
    });
#endif
    const Storage *keys = &input;
    if (operation)
        keys = &primitives.radix_sort(input, metadata);
    auto result = reduction.sum(*keys, contribution_values, metadata);
    if (operation == 2) {
        auto repeated = reduction.sum(*keys, contribution_values, metadata);
        require(result.segments.buffer().id == repeated.segments.buffer().id &&
                    result.sums.buffer().id == repeated.sums.buffer().id,
                "reused reduction output allocations");
    }
    bool rejected = false;
    try {
        reduction.sum(result.segments, contribution_values, metadata);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "reduction output/input alias rejected");
    reduced_segments = &result.segments;
    reduced_sums = &result.sums;
}
void ensure_move_programs() {
    if (!move_shaders[0].id) {
        const sg_shader_desc *descs[] = {broad_fixture_move_shader_desc(sg_query_backend()),
                                         broad_fixture_capture_shader_desc(sg_query_backend())};
        for (unsigned i = 0; i < 2; ++i) {
            move_shaders[i] = sg_make_shader(descs[i]);
            require(sg_query_shader_state(move_shaders[i]) == SG_RESOURCESTATE_VALID,
                    "fixture producer shader");
            sg_pipeline_desc p{};
            p.compute = true;
            p.shader = move_shaders[i];
            p.label = descs[i]->label;
            move_pipelines[i] = sg_make_pipeline(&p);
            require(sg_query_pipeline_state(move_pipelines[i]) == SG_RESOURCESTATE_VALID,
                    "fixture producer pipeline");
        }
    }
}
void run_broadphase() {
    broadphase_data = fidgets::tests::broadphase_case(test_case);
    auto &f = broadphase_data;
    // Re-run with a larger workspace to check exact pair order across algorithms.
    const bool medium_repeat = operation == 1 && f.config.object_capacity <= 256 &&
                               (!f.error || f.error == fidgets::physics::compute::pair_capacity_exceeded ||
                                f.error == fidgets::physics::compute::invalid_bounds);
    const bool boundary_repeat = operation == 1 && !f.error && test_case >= 28;
    if (medium_repeat || boundary_repeat) {
        f.config.object_capacity = boundary_repeat ? 1024 : 512;
        const Record poison{0x7fc00000u,0x7fc00000u,0x7fc00000u,0u};
        f.minimum.resize(f.config.object_capacity, poison);
        f.maximum.resize(f.config.object_capacity, poison);
        f.filters.resize(f.config.object_capacity, poison);
    }
    capacity = f.config.object_capacity;
    unsigned leaves = 1;
    while (leaves < capacity)
        leaves *= 2;
    f.config.max_visits_per_query = std::min(f.config.max_visits_per_query, 2 * leaves - 1);
    auto old = broadphase.config();
    if (old.object_capacity != capacity || old.pair_capacity != f.config.pair_capacity ||
        old.max_visits_per_query != f.config.max_visits_per_query)
        require(broadphase.setup(f.config), "broadphase setup/resize");
    ensure_move_programs();
    require(bounds_minimum.setup(capacity, "physics-state-fixture-bounds-min", f.minimum.data()),
            "input minimums");
    require(bounds_maximum.setup(capacity, "physics-state-fixture-bounds-max", f.maximum.data()),
            "input maximums");
    require(bounds_filters.setup(capacity, "physics-state-fixture-bounds-filters", f.filters.data()),
            "input filters");
    const Storage *classification = nullptr;
    if (test_case == 28 || test_case == 29) {
        std::vector<Record> flags(capacity);
        for (unsigned i = 0; i < f.count; ++i) flags[i].x = i % 2;
        require(bounds_static_flags.setup(capacity, "physics-state-fixture-static-flags", flags.data()),
                "broadphase static classification");
        classification = &bounds_static_flags;
    }
    initial_meta = {f.count, 0, f.initial_error, 0x12345678u};
    require(metadata.setup(1, "physics-state-fixture-meta", &initial_meta), "broadphase metadata");
    const Record move{capacity, test_case == 11 ? 1u : 0u, 0x3fa00000u, 0}, zero{};
    require(move_parameters.setup(1, "physics-state-fixture-move-parameters", &move), "movement parameters");
    require(move_stats.setup(1, "physics-state-fixture-move-stats", &zero), "movement diagnostics");
    if (test_case == 9 && operation == 0)
        std::printf("broadphase workspace capacity=%u bytes=%llu\n", capacity,
                    static_cast<unsigned long long>(broadphase.resident_bytes()));
#if defined(__EMSCRIPTEN__)
    EM_ASM({
        if (window.__computeAudit)
            window.__computeAudit.begin();
    });
#endif
    candidate_pairs = &broadphase.build(bounds_minimum, bounds_maximum, bounds_filters, metadata, classification);
    if (operation == 2) {
        sg_pass p{};
        p.compute = true;
        sg_begin_pass(&p);
        sg_apply_pipeline(move_pipelines[0]);
        sg_bindings bindings{};
        bindings.views[0] = bounds_minimum.view();
        bindings.views[1] = bounds_maximum.view();
        bindings.views[2] = metadata.view();
        bindings.views[3] = move_stats.view();
        bindings.views[7] = move_parameters.view();
        sg_apply_bindings(&bindings);
        sg_dispatch((capacity + 127) / 128, 1, 1);
        sg_end_pass();
    }
    if (operation) {
        const auto &again = broadphase.build(bounds_minimum, bounds_maximum, bounds_filters, metadata, classification);
        require(again.buffer().id == candidate_pairs->buffer().id, "reused pair allocation");
    }
    if (operation == 2) {
        sg_pass p{};
        p.compute = true;
        sg_begin_pass(&p);
        sg_apply_pipeline(move_pipelines[1]);
        sg_bindings bindings{};
        bindings.views[0] = metadata.view();
        bindings.views[1] = move_stats.view();
        sg_apply_bindings(&bindings);
        sg_dispatch(1, 1, 1);
        sg_end_pass();
    }
    bool rejected = false;
    try {
        broadphase.build(bounds_minimum, bounds_maximum, bounds_filters, broadphase.diagnostics());
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "broadphase internal metadata alias rejected");
}
void run_bounds() {
    bounds_data = fidgets::tests::bounds_case(test_case);
    const auto &f = bounds_data;
    capacity = f.config.proxy_capacity;
    auto config = collider_bounds.config();
    if (config.proxy_capacity != capacity || config.sample_capacity != f.config.sample_capacity)
        require(collider_bounds.setup(f.config), "collider bounds setup");
    if (operation == 2 &&
        (broadphase.config().object_capacity != capacity || broadphase.config().pair_capacity != 65536))
        require(broadphase.setup({capacity, 65536, 4096}), "bounds chain broadphase setup");
    require(collider_proxies.setup(capacity, "physics-state-fixture-collider-proxies", f.proxies.data()),
            "collider proxies");
    require(collider_geometry.setup(capacity, "physics-state-fixture-collider-geometry", f.geometry.data()),
            "collider geometry");
    require(collider_current.setup(2 * f.config.sample_capacity, "physics-state-fixture-collider-current",
                                   f.current.data()),
            "collider current");
    require(collider_previous.setup(2 * f.config.sample_capacity, "physics-state-fixture-collider-previous",
                                    f.previous.data()),
            "collider previous");
    initial_meta = {f.count, 0, f.initial_error, f.samples};
    require(metadata.setup(1, "physics-state-fixture-meta", &initial_meta), "collider metadata");
    if (operation == 2) {
        ensure_move_programs();
        std::vector<Record> filters(capacity, {1, 0xffffffffu, 0, 0});
        require(bounds_filters.setup(capacity, "physics-state-fixture-bounds-filters", filters.data()),
                "collider filters");
        const Record move{capacity, test_case == 40 ? 1u : 0u, 0x3fa00000u, 3}, zero{};
        require(move_parameters.setup(1, "physics-state-fixture-move-parameters", &move),
                "collider move command");
        require(move_stats.setup(1, "physics-state-fixture-move-stats", &zero), "collider move stats");
    }
    if (test_case == 14 && operation == 0)
        std::printf("collider bounds workspace capacity=%u bytes=%llu\n", capacity,
                    static_cast<unsigned long long>(collider_bounds.resident_bytes()));
#if defined(__EMSCRIPTEN__)
    EM_ASM({
        if (window.__computeAudit)
            window.__computeAudit.begin();
    });
#endif
    auto out = collider_bounds.build(collider_proxies, collider_geometry, collider_current, collider_previous,
                                     metadata);
    generated_minimum = &out.minimum;
    generated_maximum = &out.maximum;
    if (operation == 2) {
        candidate_pairs = &broadphase.build(out.minimum, out.maximum, bounds_filters, metadata);
        sg_pass p{};
        p.compute = true;
        sg_begin_pass(&p);
        sg_apply_pipeline(move_pipelines[0]);
        sg_bindings b{};
        b.views[0] = collider_current.view();
        b.views[1] = collider_previous.view();
        b.views[2] = metadata.view();
        b.views[3] = move_stats.view();
        b.views[7] = move_parameters.view();
        sg_apply_bindings(&b);
        sg_dispatch((capacity + 127) / 128, 1, 1);
        sg_end_pass();
    }
    if (operation) {
        const auto again = collider_bounds.build(collider_proxies, collider_geometry, collider_current,
                                                 collider_previous, metadata);
        require(out.minimum.buffer().id == again.minimum.buffer().id &&
                    out.maximum.buffer().id == again.maximum.buffer().id,
                "retained bounds output");
    }
    if (operation == 2) {
        candidate_pairs = &broadphase.build(out.minimum, out.maximum, bounds_filters, metadata);
        sg_pass p{};
        p.compute = true;
        sg_begin_pass(&p);
        sg_apply_pipeline(move_pipelines[1]);
        sg_bindings b{};
        b.views[0] = metadata.view();
        b.views[1] = move_stats.view();
        sg_apply_bindings(&b);
        sg_dispatch(1, 1, 1);
        sg_end_pass();
    }
    bool rejected = false;
    try {
        collider_bounds.build(out.minimum, collider_geometry, collider_current, collider_previous, metadata);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "bounds output/input alias rejected");
}
void run() {
    if(rigid_grain_running){
        // Fixture families retain their last case for paused readback. Release
        // those workspaces at the next family boundary, outside the residency audit.
        cleanup_dem_fixture();cleanup_dem_neighbor_fixture();cleanup_dem_history_fixture();
        cleanup_dem_grain_fixture();cleanup_dem_rigid_fixture();
        run_rigid_grain();return;
    }
    cleanup_rigid_grain_fixture();
    if(dem_rigid_running){run_dem_rigid();return;}
    if(dem_grain_running){run_dem_grain();return;}
    if(dem_history_running){run_dem_history();return;}
    if(dem_neighbor_running){run_dem_neighbor();return;}
    if(dem_running){run_dem();return;}
    if (incidence_running) {
        run_incidence();
        return;
    }
    if (surface_narrow_running) {
        run_surface_narrow();
        return;
    }
    if (coupled_running) {
        run_coupled();
        return;
    }
    if (elastic_running) {
        run_elastic();
        return;
    }
    if (world_running) {
        run_rigid_world();
        return;
    }
    if (solving_rigid) {
        run_rigid_solve();
        return;
    }
    if (solving_contacts) {
        run_contacts();
        return;
    }
    if (caching_contacts) {
        run_cache();
        return;
    }
    if (solving_joints) {
        run_joints();
        return;
    }
    if (scheduling) {
        run_schedule();
        return;
    }
    if (integrating) {
        run_integration();
        return;
    }
    if (solving_primal) {
        run_primal();
        return;
    }
    if (narrowing) {
        run_narrow();
        return;
    }
    if (bounding) {
        run_bounds();
        return;
    }
    if (broadphasing) {
        run_broadphase();
        return;
    }
    if (reducing) {
        run_reduction();
        return;
    }
    // Medium-sort partial tiles, empty count, overflow and upstream rejection.
    capacity = test_case >= 41 && test_case <= 44 ? 8192
               : test_case <= 4 || test_case >= 19 ? std::max(1u, counts[test_case]) : 65537;
    if (test_case == 30)
        capacity = 1024;
    if (primitives.capacity() != capacity)
        require(primitives.setup(capacity), "workspace resize boundary");
    records.resize(capacity);
    for (unsigned i = 0; i < capacity; ++i) {
        // Deliberately nonzero inactive entries; every pass must honor device count.
        unsigned key = (i * 1664525u + 1013904223u) ^ (i << 16u);
        if (test_case == 9 || test_case == 29)
            key = i % 7;
        if (test_case == 10)
            key = 0xffffffffu - i;
        if (test_case == 11 || test_case == 28 || test_case == 41)
            key = 0xffffffffu;
        unsigned value = i % 17, flag = (i % 3 == 0) ? 7 : 0;
        if (test_case == 12)
            flag = 0;
        if (test_case == 13)
            flag = 0xffffffffu;
        if (test_case == 16)
            value = i == 0 ? 0xffffffffu : 0;
        if (test_case == 17)
            value = (i == 0 || i == 16384) ? 0x80000000u : 0;
        if (test_case == 18)
            value = 0xffffffffu;
        records[i] = {key, i, value, flag};
    }
    initial_meta = {counts[test_case], 0,
                    test_case == 15 || test_case == 31 || test_case == 44 ? 8u : 0u, 0x12345678u};
    require(input.setup(capacity, "physics-state-fixture-input", records.data()), "input allocation");
    require(metadata.setup(1, "physics-state-fixture-meta", &initial_meta), "metadata allocation");
#if defined(__EMSCRIPTEN__)
    EM_ASM({
        if (window.__computeAudit)
            window.__computeAudit.begin();
    });
#endif
    if (operation == 0) {
        result = &primitives.exclusive_scan(input, metadata);
        bool rejected = false;
        try {
            primitives.compact(*result, metadata);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "scan scratch cannot alias subsequent scatter input");
    } else if (operation == 1)
        result = &primitives.compact(input, metadata);
    else if (operation == 2)
        result = &primitives.radix_sort(input, metadata);
    else if (operation == 3) {
        const auto &selected = primitives.compact(input, metadata);
        primitives.use_output_count(metadata);
        result = &primitives.radix_sort(selected, metadata);
    } else if (operation == 4) {
        const auto &first = primitives.radix_sort(input, metadata);
        result = &primitives.radix_sort(first, metadata);
    } else
        result = &primitives.radix_sort(input, metadata, operation - 4);
}

#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
std::vector<Record> read(const Storage &storage) {
    std::vector<Record> values(storage.count());
    const auto info = sg_gl_query_buffer_info(storage.buffer());
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    GLint previous = 0;
    glGetIntegerv(GL_COPY_READ_BUFFER_BINDING, &previous);
    glBindBuffer(GL_COPY_READ_BUFFER, info.buf[info.active_slot]);
    glGetBufferSubData(GL_COPY_READ_BUFFER, 0, values.size() * sizeof(Record), values.data());
    glBindBuffer(GL_COPY_READ_BUFFER, previous);
    require(glGetError() == GL_NO_ERROR, "GL readback");
    return values;
}
void check() {
    const auto meta = read(metadata)[0];
    unsigned error = initial_meta.z | (initial_meta.x > capacity ? capacity_exceeded : 0u);
    std::vector<Record> expected;
    std::uint64_t total = 0;
    if (!error) {
        for (unsigned i = 0; i < initial_meta.x; ++i) {
            if (operation == 0) {
                expected.push_back({unsigned(total), unsigned(total >> 32u) != 0u, 0, 0});
                total += records[i].z;
            } else if ((operation != 1 && operation != 3) || records[i].w)
                expected.push_back(records[i]);
        }
        if (operation == 0 && total > 0xffffffffu)
            error |= sum_overflow;
        if (operation >= 2)
            std::stable_sort(expected.begin(), expected.end(), [](auto a, auto b) {
                const unsigned bits = operation >= 5 ? operation - 4 : 32;
                const unsigned mask = bits == 32 ? 0xffffffffu : (1u << bits) - 1;
                return (a.x & mask) < (b.x & mask);
            });
    }
    require(meta.z == error, "sticky error bits");
    require(meta.w == initial_meta.w, "reserved metadata preserved");
    require(meta.y == (error            ? 0u
                       : operation == 0 ? unsigned(total)
                                        : unsigned(expected.size())),
            "GPU result count/total");
    require(meta.x == (operation == 3 ? (error ? 0u : expected.size()) : initial_meta.x),
            "GPU promoted count");
    if (!error) {
        const auto actual = read(*result);
        require(actual.size() >= expected.size(), "result capacity");
        for (std::size_t i = 0; i < expected.size(); ++i)
            if (std::memcmp(&actual[i], &expected[i], sizeof(Record)) != 0) {
                std::fprintf(stderr, "Mismatch at %zu: got %u/%u/%u/%u expected %u/%u/%u/%u\n", i,
                             actual[i].x, actual[i].y, actual[i].z, actual[i].w, expected[i].x, expected[i].y,
                             expected[i].z, expected[i].w);
                require(false, "GPU data equals independent CPU result");
            }
        if (operation == 0)
            for (unsigned i = initial_meta.x; i < capacity; ++i)
                require(actual[i].x == total && actual[i].y == 0, "inactive scan lanes are masked");
    }
    std::printf("compute case=%u operation=%u passed\n", test_case, operation);
}
void check_reduction() {
    const auto meta = read(metadata)[0];
    const auto expected = fidgets::tests::reduction_reference(reduction_data, operation != 0);
    require(meta.x == reduction_data.count && meta.w == initial_meta.w, "reduction metadata preserved");
    require(meta.z == reduction_data.error, "reduction GPU error flags");
    require(meta.y == expected.size(), "resident segment count");
    double maximum_error = 0;
    if (!meta.z) {
        const auto segments = read(*reduced_segments), sums = read(*reduced_sums);
        std::array<double, 4> net{};
        for (std::size_t i = 0; i < expected.size(); ++i) {
            require(std::memcmp(&segments[i], &expected[i].descriptor, sizeof(Record)) == 0,
                    "segment key/range");
            auto sum = fidgets::tests::unpack(sums[i]);
            for (unsigned k = 0; k < 4; ++k) {
                const double error = std::abs(sum[k] - expected[i].sum[k]);
                const double bound =
                    std::max(2e-6, 32 * std::numeric_limits<float>::epsilon() * expected[i].magnitude[k]);
                require(std::isfinite(sum[k]) && error <= bound, "FP32 reduction vs double reference");
                if (test_case == 24 || test_case == 26 || test_case == 28 || test_case == 30)
                    require(error == 0, "exact representable boundary / zero result");
                if (test_case == 31 || test_case == 32)
                    require(sum[k] == 0, "defined flush-to-zero policy");
                maximum_error = std::max(maximum_error, error);
                net[k] += sum[k];
            }
        }
        if (test_case == 21)
            for (auto v : net)
                require(std::abs(v) < .01, "paired contribution net conservation");
    }
    std::printf("reduction case=%u operation=%u segments=%u max_error=%.9g passed\n", test_case, operation,
                meta.y, maximum_error);
}
void check_broadphase() {
    const auto &f = broadphase_data;
    const auto meta = read(metadata)[0], diag = read(broadphase.diagnostics())[0];
    const auto expected = fidgets::tests::broadphase_reference(f, test_case == 11 && operation == 2);
    require(meta.x == f.count && meta.w == initial_meta.w, "broadphase metadata preserved");
    require(meta.z == f.error && diag.z == f.error, "broadphase error flags");
    require(meta.y == (f.error ? 0 : expected.size()), "resident pair count");
    require(diag.x == ((f.error == 0 || (f.error == 64 && operation == 0)) ? expected.size() : 0),
            "required pair count or explicit unknown after prior error");
    require(diag.y == f.config.pair_capacity && diag.w == f.config.max_visits_per_query,
            "capacity/visit diagnostics");
    if (!f.error) {
        auto actual = read(*candidate_pairs);
        actual.resize(meta.y);
        for (auto pair : actual)
            require(pair.x < pair.y && pair.y < f.count && pair.z == 0 && pair.w == 0,
                    "canonical valid pair indices");
        std::sort(actual.begin(), actual.end(),
                  [](auto a, auto b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
        for (std::size_t i = 0; i < expected.size(); ++i)
            require(std::memcmp(&actual[i], &expected[i], sizeof(Record)) == 0,
                    "GPU pairs equal independent CPU sweep");
    }
    if (operation == 2) {
        auto stats = read(move_stats)[0];
        auto before = fidgets::tests::broadphase_reference(f, false);
        require(stats.x == (f.error ? 0 : before.size()) && stats.y == meta.y && stats.z == meta.z,
                "GPU graph-change diagnostics");
        if (test_case == 11)
            require(stats.x == 0 && stats.y == 64, "GPU motion changed candidate graph");
    }
    std::printf("broadphase case=%u operation=%u pairs=%u errors=%u passed\n", test_case, operation, meta.y,
                meta.z);
}
void check_bounds() {
    const auto &f = bounds_data;
    const auto meta = read(metadata)[0];
    require(meta.x == f.count && meta.w == f.samples, "bounds input counts preserved");
    require(meta.z == f.error, "bounds errors");
    const auto pairs = test_case == 40 && operation == 2 ? 64u : 0u;
    require(meta.y == (f.error ? 0 : operation == 2 ? pairs : f.count), "bounds/chain output count");
    if (!f.error) {
        const auto expected = fidgets::tests::bounds_reference(f, test_case == 40 && operation == 2);
        const auto low = read(*generated_minimum), high = read(*generated_maximum);
        for (unsigned i = 0; i < f.count; ++i) {
            const auto a = fidgets::tests::unpack(low[i]), b = fidgets::tests::unpack(high[i]);
            require(low[i].w == 0 && high[i].w == 0, "valid bound flags");
            for (unsigned k = 0; k < 3; ++k) {
                require(std::isfinite(a[k]) && std::isfinite(b[k]), "finite generated bounds");
                require(double(a[k]) <= expected[i].low[k] && double(b[k]) >= expected[i].high[k],
                        "generated bounds contain exact geometry");
                require(expected[i].low[k] - a[k] <= expected[i].tolerance &&
                            b[k] - expected[i].high[k] <= expected[i].tolerance,
                        "bounded outward numerical padding");
            }
        }
        if (pairs) {
            const auto actual = read(*candidate_pairs);
            std::vector<bool> seen(64);
            for (unsigned i = 0; i < pairs; ++i) {
                const auto p = actual[i];
                require(p.x % 2 == 0 && p.y == p.x + 1 && p.x < 128 && p.z == 0 && p.w == 0 && !seen[p.x / 2],
                        "state-to-bounds-to-pairs graph");
                seen[p.x / 2] = true;
            }
        }
    }
    if (operation == 2) {
        const auto stats = read(move_stats)[0];
        require(stats.x == 0 && stats.y == meta.y && stats.z == meta.z, "device state movement graph counts");
    }
    std::printf("bounds case=%u operation=%u count=%u errors=%u passed\n", test_case, operation, meta.y,
                meta.z);
}
#endif

void init() {
    sg_desc desc{};
    // Keep all compute stages and fixture producers alive together.
    desc.shader_pool_size = 1024;
    desc.pipeline_pool_size = 1024;
    desc.buffer_pool_size = 2048;
    desc.view_pool_size = 8192;
    desc.environment = sglue_environment();
    desc.logger.func = slog_func;
    sg_setup(&desc);
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
    std::printf("GL renderer: %s; version: %s\n", glGetString(GL_RENDERER), glGetString(GL_VERSION));
#endif
    if (!sg_query_features().compute) {
        std::fprintf(stderr, "Compute fixture requires a compute-capable backend\n");
        std::exit(2);
    }
    require(!primitives.setup(0), "zero capacity rejected");
    require(!primitives.setup(Primitives::max_capacity + 1), "excess capacity rejected");
    require(primitives.setup(1), "workspace setup");
    require(!reduction.setup(0), "zero reduction capacity rejected");
    require(!reduction.setup(Primitives::max_capacity + 1), "excess reduction capacity rejected");
    require(reduction.setup(1), "reduction workspace setup");
    require(!broadphase.setup({0, 1, 1}), "zero broadphase capacity rejected");
    require(!broadphase.setup({Broadphase::max_objects + 1, 1, 1}), "excess broadphase capacity rejected");
    require(!broadphase.setup({1, 0, 1}), "zero pair capacity rejected");
    require(!broadphase.setup({1, 1, 0}), "zero traversal budget rejected");
    require(broadphase.setup({1, 1, 1}), "broadphase workspace setup");
    require(!collider_bounds.setup({0, 1}), "zero proxy capacity rejected");
    require(!collider_bounds.setup({1, 0}), "zero sample capacity rejected");
    require(!collider_bounds.setup({1, Primitives::max_capacity}), "excess sample capacity rejected");
    require(!narrowphase.setup({1, 1, 0, 1}), "zero narrow pair capacity rejected");
    require(!narrowphase.setup({1, 1, 1, 0}), "zero narrow contact capacity rejected");
    require(!narrowphase.setup({1, 1, 1, Primitives::max_capacity}),
            "excess narrow contact capacity rejected");
    require(!rigid_primal.setup(0), "zero primal capacity rejected");
    require(!rigid_primal.setup(RigidPrimal::max_capacity + 1), "excess primal capacity rejected");
    require(!rigid_integration.setup(0), "zero integration capacity rejected");
    require(!rigid_integration.setup(RigidIntegration::max_capacity + 1),
            "excess integration capacity rejected");
    {
        Storage one, two, empty;
        require(one.setup(1, "physics-state-fixture-validation-one"), "validation buffer");
        require(two.setup(2, "physics-state-fixture-validation-two"), "validation buffer");
        const auto rejects = [](auto call) {
            try {
                call();
            } catch (const std::invalid_argument &) {
                return true;
            }
            return false;
        };
        require(rejects([&] { primitives.compact(empty, one); }), "empty input rejected");
        require(rejects([&] { primitives.compact(one, one); }), "metadata/input alias rejected");
        require(rejects([&] { primitives.compact(one, two); }), "invalid metadata size rejected");
        require(rejects([&] { primitives.radix_sort(two, one, 0); }), "zero key width rejected");
        require(rejects([&] { primitives.radix_sort(two, one, 33); }), "excess key width rejected");
        require(rejects([&] { reduction.sum(empty, two, one); }), "empty reduction input rejected");
        require(rejects([&] { reduction.sum(two, two, one); }), "reduction input alias rejected");
        require(rejects([&] { reduction.sum(two, one, one); }), "reduction metadata alias rejected");
        require(rejects([&] { broadphase.build(empty, two, one, one); }), "empty broadphase input rejected");
        require(rejects([&] { broadphase.build(two, two, one, one); }), "broadphase input aliases rejected");
    }
    std::printf("compute workspace bytes=%llu\n",
                static_cast<unsigned long long>(primitives.resident_bytes()));
#if defined(__EMSCRIPTEN__)
    EM_ASM({ window.computeFixtureReady = true; });
#elif defined(__linux__) && defined(SOKOL_GLCORE)
    if (const char *focus = std::getenv("FIDGETS_COMPUTE_ONLY")) {
        single_family = std::strcmp(focus,"dem_pipeline")!=0;
        require(std::strcmp(focus, "broadphase") == 0 || std::strcmp(focus, "reductions") == 0 || std::strcmp(focus, "primitives") == 0 || std::strcmp(focus, "primal") == 0 || std::strcmp(focus, "integration") == 0 || std::strcmp(focus, "schedule") == 0 ||
                    std::strcmp(focus, "joints") == 0 || std::strcmp(focus, "cache") == 0 ||
                    std::strcmp(focus, "contacts") == 0 || std::strcmp(focus, "rigid") == 0 ||
                    std::strcmp(focus, "world") == 0 || std::strcmp(focus, "elastic") == 0 ||
                    std::strcmp(focus, "coupled") == 0 || std::strcmp(focus, "surface") == 0 ||
                    std::strcmp(focus, "incidence") == 0 || std::strcmp(focus, "dem") == 0 || std::strcmp(focus,"dem_neighbors")==0 || std::strcmp(focus,"dem_history")==0 || std::strcmp(focus,"dem_pipeline")==0 || std::strcmp(focus,"dem_grains")==0 || std::strcmp(focus,"dem_rigid")==0 || std::strcmp(focus,"rigid_grains")==0,
                "Supported native fixture focus");
        broadphasing = std::strcmp(focus, "broadphase") == 0;
        reducing = std::strcmp(focus, "reductions") == 0;
        rigid_grain_running=std::strcmp(focus,"rigid_grains")==0;
        if(rigid_grain_running)if(const char *first=std::getenv("FIDGETS_RIGID_GRAIN_FIRST_CASE")){test_case=std::strtoul(first,nullptr,10);require(test_case<fidgets::tests::rigid_grain_case_count,"rigid/grain first case");}
        dem_rigid_running=std::strcmp(focus,"dem_rigid")==0;
        if (dem_rigid_running)
            if (const char *first=std::getenv("FIDGETS_DEM_RIGID_FIRST_CASE")) {
                test_case=std::strtoul(first,nullptr,10);
                require(test_case<fidgets::tests::dem_rigid_case_count,"DEM rigid first case");
            }
        dem_grain_running=std::strcmp(focus,"dem_grains")==0;
        if (dem_grain_running)
            if (const char *first = std::getenv("FIDGETS_DEM_GRAIN_FIRST_CASE")) {
                test_case = std::strtoul(first, nullptr, 10);
                require(test_case < fidgets::tests::dem_grain_case_count, "DEM grain first case");
            }
        dem_history_running=std::strcmp(focus,"dem_history")==0;
        dem_neighbor_running=std::strcmp(focus,"dem_neighbors")==0;
        dem_running=std::strcmp(focus,"dem")==0 || std::strcmp(focus,"dem_pipeline")==0;
        incidence_running = std::strcmp(focus, "incidence") == 0;
        if (incidence_running)
            if (const char *first = std::getenv("FIDGETS_INCIDENCE_FIRST_CASE")) {
                test_case = std::strtoul(first, nullptr, 10);
                require(test_case < fidgets::tests::incidence_case_count, "incidence first case");
            }
        surface_narrow_running = std::strcmp(focus, "surface") == 0;
        if (surface_narrow_running)
            if (const char *first = std::getenv("FIDGETS_SURFACE_FIRST_CASE")) {
                test_case = std::strtoul(first, nullptr, 10);
                require(test_case < fidgets::tests::surface_narrow_case_count, "surface first case");
            }
        scheduling = std::strcmp(focus, "schedule") == 0;
        solving_primal = std::strcmp(focus, "primal") == 0;
        integrating = std::strcmp(focus, "integration") == 0;
        solving_joints = std::strcmp(focus, "joints") == 0;
        caching_contacts = std::strcmp(focus, "cache") == 0;
        solving_contacts = std::strcmp(focus, "contacts") == 0;
        solving_rigid = std::strcmp(focus, "rigid") == 0;
        world_running = std::strcmp(focus, "world") == 0;
        if (world_running)
            if (const char *first = std::getenv("FIDGETS_WORLD_FIRST_CASE")) {
                test_case = std::strtoul(first, nullptr, 10);
                require(test_case < fidgets::tests::rigid_world_case_count, "world first case");
            }
        if (world_running)
            if (const char *last = std::getenv("FIDGETS_WORLD_LAST_CASE")) {
                const auto value = std::strtoul(last, nullptr, 10);
                require(value >= test_case && value < fidgets::tests::rigid_world_case_count,"world last case");
                world_end_case = unsigned(value) + 1;
            }
        if (world_running)
            if (const char *first = std::getenv("FIDGETS_WORLD_FIRST_OPERATION")) {
                operation = std::strtoul(first, nullptr, 10);
                require(operation < 3, "world first operation");
            }
        elastic_running = std::strcmp(focus, "elastic") == 0;
        if (elastic_running)
            if (const char *first = std::getenv("FIDGETS_ELASTIC_FIRST_CASE")) {
                test_case = std::strtoul(first, nullptr, 10);
                require(test_case < fidgets::tests::elastic_case_count, "elastic first case");
            }
        coupled_running = std::strcmp(focus, "coupled") == 0;
        if (coupled_running)
            if (const char *first = std::getenv("FIDGETS_COUPLED_FIRST_CASE")) {
                test_case = std::strtoul(first, nullptr, 10);
                require(test_case < fidgets::tests::rigid_elastic_case_count, "coupled first case");
            }
    }
    pending = true;
#else
    std::fprintf(stderr, "Native debug readback is currently implemented for Linux GL only\n");
    sapp_request_quit();
#endif
}
void frame() {
    const bool submitted = pending || world_submitting || dem_grain_submitting || rigid_grain_submitting;
    if (pending) {
        run();
        pending = false;
    } else if(rigid_grain_submitting)
        submit_rigid_grain();
    else if(dem_grain_submitting)
        submit_dem_grain();
    else if (world_submitting)
        submit_rigid_world();
    sg_pass pass{};
    pass.swapchain = sglue_swapchain();
    pass.action.colors[0].clear_value = {.05f, .1f, .15f, 1};
    sg_begin_pass(&pass);
    sg_end_pass();
    sg_commit();
    if (!submitted || world_submitting || dem_grain_submitting || rigid_grain_submitting)
        return;
#if defined(__EMSCRIPTEN__)
    // Only labels/counts reach JS; the test harness explicitly reads frozen buffers.
    EM_ASM({
        if (window.__computeAudit)
            window.__computeAudit.end();
    });
    if(rigid_grain_running){
        EM_ASM({window.computeRigidGrainResult=({testCase:$0,operation:$1,error:$2,steps:$3,grains:$4,bodies:$5,grainPrefix:$6,bodyPrefix:$7,conserves:$8});},test_case,operation,rg_data.error,rg_data.steps,rg_data.data.config.grains,rg_data.data.config.bodies,rg_data.data.grain_meta.x,rg_data.data.body_meta.x,rg_data.conserves);
    } else if(dem_rigid_running){
        EM_ASM({window.computeDemRigidResult=({testCase:$0,operation:$1,grains:$2,bodies:$3,error:$4,contacts:$5,seed:$6,grainPrefix:$7,bodyPrefix:$8});},test_case,operation,df_data.config.grains,df_data.config.bodies,df_data.error,df_data.contacts,df_data.seed,df_data.grain_meta.x,df_data.body_meta.x);
    } else if(dem_grain_running){
        EM_ASM({window.computeDemGrainResult=({testCase:$0,operation:$1,capacity:$2,error:$3,count:$4,contacts:$5,steps:$6,conserves:$7,energy:$8,seed:$9});},test_case,operation,capacity,dg_data.error,dg_data.count,dg_data.contacts,dg_data.steps,dg_data.conserves,dg_data.energy,dg_data.seed);
    } else if(dem_history_running){
        EM_ASM({window.computeDemHistoryResult=({testCase:$0,operation:$1,capacity:$2,error:$3,count:$4});},test_case,operation,capacity,dh_data.error,dh_data.error?dh_data.initial_count:dh_data.next_count);
    } else if(dem_neighbor_running){
        EM_ASM({window.computeDemNeighborResult=({testCase:$0,operation:$1,capacity:$2,error:$3,count:$4,opaque:$5});},test_case,operation,capacity,dn_data.error,dn_data.metadata.x,dn_data.metadata.w);
    } else if(dem_running){
        EM_ASM({window.computeDemResult=({testCase:$0,operation:$1,capacity:$2,error:$3});},test_case,operation,capacity,dem_data.error);
    } else if (incidence_running) {
        EM_ASM(
            {
                window.computeIncidenceResult = ({
                    testCase : $0,
                    operation : $1,
                    colors : UTF8ToString($2),
                    incidence : UTF8ToString($3),
                    ranges : UTF8ToString($4)
                });
            },
            test_case, operation, ic_colors->label(), ic_incidence->label(), ic_ranges->label());
    } else if (surface_narrow_running) {
        EM_ASM({ window.computeSurfaceResult = ({testCase : $0, operation : $1}); }, test_case, operation);
    } else if (coupled_running) {
        EM_ASM(
            {
                window.computeCoupledResult = ({
                    testCase : $0,
                    operation : $1,
                    bodies : $2,
                    nodes : $3,
                    accepted : $4,
                    error : $5,
                    assemblyOnly : $6,
                    steps : $7
                });
            },
            test_case, operation, capacity, coupled_data.nodes.size(), coupled_data.accepted,
            coupled_data.error, coupled_data.assembly_only, coupled_data.steps);
    } else if (elastic_running) {
        EM_ASM(
            {
                window.computeElasticResult =
                    ({testCase : $0, operation : $1, capacity : $2, accepted : $3, error : $4, count : $5});
            },
            test_case, operation, capacity, elastic_data.accepted, elastic_data.error,
            elastic_data.metadata.x);
    } else if (world_running) {
        EM_ASM(
            {
                window.computeWorldResult = ({
                    testCase : $0,
                    operation : $1,
                    capacity : $2,
                    steps : $3,
                    accepted : $4,
                    error : $5,
                    reference : $6,
                    commandPackets : $7,
                    queued : $8,
                    queueError : $9,
                    pointerPackets : $10,
                    stability : $11,
                    commandUniformBytes : $12,
                    commandUniformAlignedBytes : $13
                });
            },
            test_case, operation, capacity, world_data.steps, world_data.accepted, world_data.error,
            world_data.reference, fidgets::tests::rigid_world_command_packets(world_data), world_data.queued,
            world_data.queue_error, fidgets::tests::rigid_world_pointer_packets(world_data), world_data.stability,
            fidgets::tests::rigid_world_command_upload_bytes(world_data, false),
            fidgets::tests::rigid_world_command_upload_bytes(world_data, true));
    } else if (solving_rigid) {
        EM_ASM(
            {
                window.computeRigidResult = ({
                    testCase : $0,
                    operation : $1,
                    capacity : $2,
                    count : $3,
                    contactCount : $4,
                    jointCount : $5,
                    error : $6,
                    iterations : $7,
                    steps : $8
                });
            },
            test_case, operation, capacity, mixed_data.contacts.bodies.count,
            mixed_data.contacts.graph.edge_count, mixed_data.joint_count, mixed_data.contacts.error,
            mixed_data.contacts.iterations, mixed_data.contacts.steps);
    } else if (solving_contacts) {
        EM_ASM(
            {
                window.computeContactsResult = ({
                    testCase : $0,
                    operation : $1,
                    capacity : $2,
                    count : $3,
                    contactCount : $4,
                    error : $5,
                    iterations : $6,
                    steps : $9,
                    pipeline : $7,
                    cacheLabel : UTF8ToString($8)
                });
            },
            test_case, operation, capacity, contacts_data.bodies.count, contacts_data.graph.edge_count,
            contacts_data.error, contacts_data.iterations, contacts_data.pipeline,
            contacts_cache_source->label(), contacts_data.steps);
    } else if (caching_contacts) {
        EM_ASM(
            {
                window.computeCacheResult = ({
                    testCase : $0,
                    operation : $1,
                    capacity : $2,
                    count : $3,
                    error : $4,
                    bodies : $5,
                    historyCount : $6
                });
            },
            test_case, operation, capacity, cache_data.count, cache_data.error, cache_data.bodies,
            cache_expected.history_count);
    } else if (solving_joints) {
        EM_ASM(
            {
                window.computeJointsResult = ({
                    testCase : $0,
                    operation : $1,
                    capacity : $2,
                    steps : $3,
                    count : $4,
                    joints : $5,
                    history : UTF8ToString($6),
                    error : $7
                });
            },
            test_case, operation, capacity, joints_data.steps, joints_data.bodies.count,
            joints_data.graph.edge_count, rigid_joints.history().label(), joints_data.error);
    } else if (scheduling) {
        EM_ASM(
            {
                window.computeScheduleResult = ({
                    testCase : $0,
                    operation : $1,
                    capacity : $2,
                    edgeCapacity : $3,
                    colors : UTF8ToString($4),
                    adjacency : UTF8ToString($5),
                    ranges : UTF8ToString($6),
                    diagnostics : UTF8ToString($7)
                });
            },
            test_case, operation, capacity, schedule_data.config.edge_capacity, schedule_colors->label(),
            schedule_adjacency->label(), schedule_ranges->label(), constraint_schedule.diagnostics().label());
    } else if (integrating) {
        EM_ASM(
            {
                window.computeIntegrationResult = ({
                    testCase : $0,
                    operation : $1,
                    capacity : $2,
                    steps : $3,
                    diagnostics : UTF8ToString($4)
                });
            },
            test_case, operation, capacity, integration_data.steps, rigid_integration.diagnostics().label());
    } else if (solving_primal) {
        EM_ASM(
            {
                window.computePrimalResult =
                    ({testCase : $0, operation : $1, capacity : $2, diagnostics : UTF8ToString($3)});
            },
            test_case, operation, capacity, rigid_primal.diagnostics().label());
    } else if (narrowing) {
        EM_ASM(
            {
                window.computeNarrowResult = ({
                    testCase : $0,
                    operation : $1,
                    capacity : $2,
                    contacts : UTF8ToString($3),
                    diagnostics : UTF8ToString($4)
                });
            },
            test_case, operation, capacity, generated_contacts->label(), narrowphase.diagnostics().label());
    } else if (bounding) {
        EM_ASM(
            {
                window.computeBoundsResult = ({
                    testCase : $0,
                    operation : $1,
                    capacity : $2,
                    minimum : UTF8ToString($3),
                    maximum : UTF8ToString($4),
                    pairs : UTF8ToString($5)
                });
            },
            test_case, operation, capacity, generated_minimum->label(), generated_maximum->label(),
            operation == 2 ? candidate_pairs->label() : "");
    } else if (broadphasing) {
        EM_ASM(
            {
                window.computeBroadphaseResult = ({
                    testCase : $0,
                    operation : $1,
                    capacity : $2,
                    pairs : UTF8ToString($3),
                    diagnostics : UTF8ToString($4)
                });
            },
            test_case, operation, capacity, candidate_pairs->label(), broadphase.diagnostics().label());
    } else if (reducing) {
        EM_ASM(
            {
                window.computeReductionResult = ({
                    testCase : $0,
                    operation : $1,
                    capacity : $2,
                    segments : UTF8ToString($3),
                    sums : UTF8ToString($4)
                });
            },
            test_case, operation, capacity, reduced_segments->label(), reduced_sums->label());
    } else
        EM_ASM(
            {
                window.computeFixtureResult =
                    ({testCase : $0, operation : $1, label : UTF8ToString($2), capacity : $3});
            },
            test_case, operation, result->label(), capacity);
#elif defined(__linux__) && defined(SOKOL_GLCORE)
    if(rigid_grain_running)
        check_rigid_grain();
    else if(dem_rigid_running)
        check_dem_rigid();
    else if(dem_grain_running)
        check_dem_grain();
    else if(dem_history_running)
        check_dem_history();
    else if(dem_neighbor_running)
        check_dem_neighbor();
    else if(dem_running)
        check_dem();
    else if (incidence_running)
        check_incidence();
    else if (surface_narrow_running)
        check_surface_narrow();
    else if (coupled_running)
        check_coupled();
    else if (elastic_running)
        check_elastic();
    else if (world_running)
        check_rigid_world();
    else if (solving_rigid)
        check_rigid_solve();
    else if (solving_contacts)
        check_contacts();
    else if (caching_contacts)
        check_cache();
    else if (solving_joints)
        check_joints();
    else if (scheduling)
        check_schedule();
    else if (integrating)
        check_integration();
    else if (solving_primal)
        check_primal();
    else if (narrowing)
        check_narrow();
    else if (bounding)
        check_bounds();
    else if (broadphasing)
        check_broadphase();
    else if (reducing)
        check_reduction();
    else
        check();
    if (++operation ==
        ((reducing || broadphasing || bounding || narrowing || solving_primal || integrating || scheduling ||
          solving_joints || caching_contacts || solving_contacts || solving_rigid || world_running ||
          elastic_running || coupled_running || surface_narrow_running || incidence_running || dem_running || dem_neighbor_running || dem_history_running || dem_grain_running || dem_rigid_running || rigid_grain_running)
             ? 3
             : operations)) {
        operation = 0;
        ++test_case;
    }
    if (test_case == (rigid_grain_running ? fidgets::tests::rigid_grain_case_count : dem_rigid_running ? fidgets::tests::dem_rigid_case_count : dem_grain_running ? fidgets::tests::dem_grain_case_count : dem_history_running ? fidgets::tests::dem_history_case_count : dem_neighbor_running ? fidgets::tests::dem_neighbor_case_count : dem_running ? fidgets::tests::dem_case_count : incidence_running        ? fidgets::tests::incidence_case_count
                      : surface_narrow_running ? fidgets::tests::surface_narrow_case_count
                      : coupled_running        ? fidgets::tests::rigid_elastic_case_count
                      : elastic_running        ? fidgets::tests::elastic_case_count
                      : world_running          ? world_end_case
                      : solving_rigid          ? fidgets::tests::rigid_solve_case_count
                      : solving_contacts       ? fidgets::tests::contacts_case_count
                      : caching_contacts       ? fidgets::tests::cache_case_count
                      : solving_joints         ? fidgets::tests::joints_case_count
                      : scheduling             ? fidgets::tests::schedule_case_count
                      : integrating            ? fidgets::tests::integration_case_count
                      : solving_primal         ? fidgets::tests::primal_case_count
                      : narrowing              ? fidgets::tests::narrow_case_count
                      : bounding               ? fidgets::tests::bounds_case_count
                      : broadphasing           ? fidgets::tests::broadphase_case_count
                      : reducing               ? fidgets::tests::reduction_case_count
                                               : cases)) {
        if (rigid_grain_running || single_family) {
            std::puts("Native GPU compute fixture run passed");
            sapp_request_quit();
            return;
        }
        if(dem_rigid_running){dem_rigid_running=false;rigid_grain_running=true;}
        else if(dem_grain_running){dem_grain_running=false;dem_rigid_running=true;}
        else if(dem_history_running){dem_history_running=false;dem_grain_running=true;}
        else if(dem_neighbor_running){dem_neighbor_running=false;dem_history_running=true;}
        else if(dem_running){dem_running=false;dem_neighbor_running=true;}
        else if(coupled_running){coupled_running=false;dem_running=true;}
        else if (incidence_running) {
            incidence_running = false;
            solving_primal = true;
        } else if (surface_narrow_running) {
            surface_narrow_running = false;
            incidence_running = true;
        } else if (elastic_running)
            coupled_running = true;
        else if (world_running)
            elastic_running = true;
        else if (solving_rigid)
            world_running = true;
        else if (solving_contacts)
            solving_rigid = true;
        else if (caching_contacts)
            solving_contacts = true;
        else if (solving_joints)
            caching_contacts = true;
        else if (scheduling)
            solving_joints = true;
        else if (integrating)
            scheduling = true;
        else if (solving_primal)
            integrating = true;
        else if (narrowing)
            surface_narrow_running = true;
        else if (bounding)
            narrowing = true;
        else if (broadphasing)
            bounding = true;
        else if (reducing)
            broadphasing = true;
        else
            reducing = true;
        test_case = 0;
    }
    pending = true;
#endif
}
void cleanup() {
    cleanup_rigid_grain_fixture();
    cleanup_dem_fixture();
    cleanup_dem_neighbor_fixture();
    cleanup_dem_history_fixture();
    cleanup_dem_rigid_fixture();
    cleanup_dem_grain_fixture();
    cleanup_incidence();
    cleanup_surface_narrow();
    cleanup_world_elastic_fixture();
    cleanup_coupled_fixture();
    cleanup_elastic_fixture();
    device_world.shutdown();
    cleanup_rigid_solve_fixture();
    rigid_contacts.shutdown();
    contacts_input.shutdown();
    contacts_settings.shutdown();
    cleanup_cache_fixture();
    cleanup_joint_probe();
    rigid_joints.shutdown();
    joints_definitions.shutdown();
    joints_settings.shutdown();
    joints_schedule_meta.shutdown();
    constraint_schedule.shutdown();
    schedule_vertices.shutdown();
    schedule_edges.shutdown();
    schedule_command.shutdown();
    if (schedule_update_pipeline.id)
        sg_destroy_pipeline(schedule_update_pipeline);
    if (schedule_update_shader.id)
        sg_destroy_shader(schedule_update_shader);
    rigid_integration.shutdown();
    integration_velocity.shutdown();
    integration_settings.shutdown();
    input.shutdown();
    metadata.shutdown();
    primitives.shutdown();
    contribution_values.shutdown();
    reduction.shutdown();
    broadphase.shutdown();
    collider_bounds.shutdown();
    rigid_primal.shutdown();
    for (auto *s : {&primal_properties, &primal_forces, &primal_step, &primal_command})
        s->shutdown();
    if (primal_load_pipeline.id)
        sg_destroy_pipeline(primal_load_pipeline);
    if (primal_load_shader.id)
        sg_destroy_shader(primal_load_shader);
    narrowphase.shutdown();
    narrow_pairs.shutdown();
    narrow_command.shutdown();
    if (restore_pipeline.id)
        sg_destroy_pipeline(restore_pipeline);
    if (restore_shader.id)
        sg_destroy_shader(restore_shader);
    for (auto *s : {&collider_proxies, &collider_geometry, &collider_current, &collider_previous})
        s->shutdown();
    for (auto *s : {&bounds_minimum, &bounds_maximum, &bounds_filters, &bounds_static_flags, &move_parameters, &move_stats})
        s->shutdown();
    for (auto p : move_pipelines)
        if (p.id)
            sg_destroy_pipeline(p);
    for (auto s : move_shaders)
        if (s.id)
            sg_destroy_shader(s);
    sg_shutdown();
}
} // namespace
#if defined(__EMSCRIPTEN__)
extern "C" EMSCRIPTEN_KEEPALIVE void compute_fixture_run(unsigned c, unsigned op) {
    rigid_grain_running=false;dem_rigid_running = false;
    dem_grain_running = false;
    dem_history_running = false;
    dem_neighbor_running = false;
    dem_running = false;
    incidence_running = false;
    surface_narrow_running = false;
    coupled_running = false;
    elastic_running = false;
    world_running = false;
    solving_rigid = false;
    solving_joints = false;
    caching_contacts = false;
    solving_contacts = false;
    scheduling = false;
    integrating = false;
    solving_primal = false;
    narrowing = false;
    bounding = false;
    require(c < cases && op < operations, "fixture arguments");
    test_case = c;
    operation = op;
    reducing = false;
    broadphasing = false;
    pending = true;
    EM_ASM({ window.computeFixtureResult = null; });
}
extern "C" EMSCRIPTEN_KEEPALIVE void compute_reduction_run(unsigned c, unsigned op) {
    rigid_grain_running=false;dem_rigid_running = false;
    dem_grain_running = false;
    dem_history_running = false;
    dem_neighbor_running = false;
    dem_running = false;
    incidence_running = false;
    surface_narrow_running = false;
    coupled_running = false;
    elastic_running = false;
    world_running = false;
    solving_rigid = false;
    solving_joints = false;
    caching_contacts = false;
    solving_contacts = false;
    scheduling = false;
    integrating = false;
    solving_primal = false;
    narrowing = false;
    bounding = false;
    require(c < fidgets::tests::reduction_case_count && op < 3, "reduction fixture arguments");
    test_case = c;
    operation = op;
    reducing = true;
    broadphasing = false;
    pending = true;
    EM_ASM({ window.computeReductionResult = null; });
}
extern "C" EMSCRIPTEN_KEEPALIVE void compute_broadphase_run(unsigned c, unsigned op) {
    rigid_grain_running=false;dem_rigid_running = false;
    dem_grain_running = false;
    dem_history_running = false;
    dem_neighbor_running = false;
    dem_running = false;
    incidence_running = false;
    surface_narrow_running = false;
    coupled_running = false;
    elastic_running = false;
    world_running = false;
    solving_rigid = false;
    solving_joints = false;
    caching_contacts = false;
    solving_contacts = false;
    scheduling = false;
    integrating = false;
    solving_primal = false;
    narrowing = false;
    bounding = false;
    require(c < fidgets::tests::broadphase_case_count && op < 3, "broadphase fixture arguments");
    test_case = c;
    operation = op;
    broadphasing = true;
    pending = true;
    EM_ASM({ window.computeBroadphaseResult = null; });
}
extern "C" EMSCRIPTEN_KEEPALIVE void compute_bounds_run(unsigned c, unsigned op) {
    rigid_grain_running=false;dem_rigid_running = false;
    dem_grain_running = false;
    dem_history_running = false;
    dem_neighbor_running = false;
    dem_running = false;
    incidence_running = false;
    surface_narrow_running = false;
    coupled_running = false;
    elastic_running = false;
    world_running = false;
    solving_rigid = false;
    solving_joints = false;
    caching_contacts = false;
    solving_contacts = false;
    scheduling = false;
    integrating = false;
    solving_primal = false;
    narrowing = false;
    require(c < fidgets::tests::bounds_case_count && op < 3, "bounds fixture arguments");
    test_case = c;
    operation = op;
    bounding = true;
    pending = true;
    EM_ASM({ window.computeBoundsResult = null; });
}
extern "C" EMSCRIPTEN_KEEPALIVE void compute_narrow_run(unsigned c, unsigned op) {
    rigid_grain_running=false;dem_rigid_running = false;
    dem_grain_running = false;
    dem_history_running = false;
    dem_neighbor_running = false;
    dem_running = false;
    incidence_running = false;
    surface_narrow_running = false;
    coupled_running = false;
    elastic_running = false;
    world_running = false;
    solving_rigid = false;
    solving_joints = false;
    caching_contacts = false;
    solving_contacts = false;
    scheduling = false;
    integrating = false;
    solving_primal = false;
    require(c < fidgets::tests::narrow_case_count && op < 3, "narrow fixture arguments");
    test_case = c;
    operation = op;
    narrowing = true;
    pending = true;
    EM_ASM({ window.computeNarrowResult = null; });
}
extern "C" EMSCRIPTEN_KEEPALIVE void compute_incidence_run(unsigned c, unsigned op) {
    rigid_grain_running=false;dem_rigid_running = false;
    dem_grain_running = false;
    dem_history_running = false;
    dem_neighbor_running = false;
    dem_running = false;
    require(c < fidgets::tests::incidence_case_count && op < 3, "incidence fixture arguments");
    test_case = c;
    operation = op;
    incidence_running = true;
    pending = true;
    EM_ASM({ window.computeIncidenceResult = null; });
}
extern "C" EMSCRIPTEN_KEEPALIVE void compute_surface_run(unsigned c, unsigned op) {
    rigid_grain_running=false;dem_rigid_running = false;
    dem_grain_running = false;
    dem_history_running = false;
    dem_neighbor_running = false;
    dem_running = false;
    incidence_running = false;
    require(c < fidgets::tests::surface_narrow_case_count && op < 3, "surface fixture arguments");
    test_case = c;
    operation = op;
    surface_narrow_running = true;
    pending = true;
    EM_ASM({ window.computeSurfaceResult = null; });
}
extern "C" EMSCRIPTEN_KEEPALIVE void compute_coupled_run(unsigned c, unsigned op) {
    rigid_grain_running=false;dem_rigid_running = false;
    dem_grain_running = false;
    dem_history_running = false;
    dem_neighbor_running = false;
    dem_running = false;
    incidence_running = false;
    surface_narrow_running = false;
    require(c < fidgets::tests::rigid_elastic_case_count && op < 3, "coupled fixture arguments");
    test_case = c;
    operation = op;
    coupled_running = true;
    pending = true;
    EM_ASM({ window.computeCoupledResult = null; });
}
extern "C" EMSCRIPTEN_KEEPALIVE void compute_elastic_run(unsigned c, unsigned op) {
    rigid_grain_running=false;dem_rigid_running = false;
    dem_grain_running = false;
    dem_history_running = false;
    dem_neighbor_running = false;
    dem_running = false;
    incidence_running = false;
    surface_narrow_running = false;
    coupled_running = false;
    require(c < fidgets::tests::elastic_case_count && op < 3, "elastic fixture arguments");
    test_case = c;
    operation = op;
    elastic_running = true;
    pending = true;
    EM_ASM({ window.computeElasticResult = null; });
}
extern "C" EMSCRIPTEN_KEEPALIVE void compute_dem_run(unsigned c,unsigned op){
    require(c<fidgets::tests::dem_case_count&&op<3,"DEM fixture arguments");
    rigid_grain_running=false;dem_rigid_running=false;dem_grain_running=false;dem_history_running=false;dem_neighbor_running=false;dem_running=true;test_case=c;operation=op;pending=true;
    EM_ASM({window.computeDemResult=null;});
}
extern "C" EMSCRIPTEN_KEEPALIVE void compute_world_run(unsigned c, unsigned op) {
    rigid_grain_running=false;dem_rigid_running = false;
    dem_grain_running = false;
    dem_history_running = false;
    dem_neighbor_running = false;
    dem_running = false;
    incidence_running = false;
    surface_narrow_running = false;
    coupled_running = false;
    elastic_running = false;
    require(c < fidgets::tests::rigid_world_case_count && op < 3, "world fixture arguments");
    test_case = c;
    operation = op;
    world_running = true;
    pending = true;
    EM_ASM({ window.computeWorldResult = null; });
}
extern "C" EMSCRIPTEN_KEEPALIVE void compute_rigid_run(unsigned c, unsigned op) {
    rigid_grain_running=false;dem_rigid_running = false;
    dem_grain_running = false;
    dem_history_running = false;
    dem_neighbor_running = false;
    dem_running = false;
    incidence_running = false;
    surface_narrow_running = false;
    coupled_running = false;
    elastic_running = false;
    world_running = false;
    require(c < fidgets::tests::rigid_solve_case_count && op < 3, "rigid solve fixture arguments");
    test_case = c;
    operation = op;
    solving_rigid = true;
    pending = true;
    EM_ASM({ window.computeRigidResult = null; });
}
extern "C" EMSCRIPTEN_KEEPALIVE void compute_contacts_run(unsigned c, unsigned op) {
    rigid_grain_running=false;dem_rigid_running = false;
    dem_grain_running = false;
    dem_history_running = false;
    dem_neighbor_running = false;
    dem_running = false;
    incidence_running = false;
    surface_narrow_running = false;
    coupled_running = false;
    elastic_running = false;
    world_running = false;
    solving_rigid = false;
    require(c < fidgets::tests::contacts_case_count && op < 3, "contact fixture arguments");
    test_case = c;
    operation = op;
    solving_contacts = true;
    pending = true;
    EM_ASM({ window.computeContactsResult = null; });
}
extern "C" EMSCRIPTEN_KEEPALIVE void compute_cache_run(unsigned c, unsigned op) {
    rigid_grain_running=false;dem_rigid_running = false;
    dem_grain_running = false;
    dem_history_running = false;
    dem_neighbor_running = false;
    dem_running = false;
    incidence_running = false;
    surface_narrow_running = false;
    coupled_running = false;
    elastic_running = false;
    world_running = false;
    solving_rigid = false;
    require(c < fidgets::tests::cache_case_count && op < 3, "cache fixture arguments");
    test_case = c;
    operation = op;
    caching_contacts = true;
    solving_contacts = false;
    pending = true;
    EM_ASM({ window.computeCacheResult = null; });
}
extern "C" EMSCRIPTEN_KEEPALIVE void compute_joints_run(unsigned c, unsigned op) {
    rigid_grain_running=false;dem_rigid_running = false;
    dem_grain_running = false;
    dem_history_running = false;
    dem_neighbor_running = false;
    dem_running = false;
    incidence_running = false;
    surface_narrow_running = false;
    coupled_running = false;
    elastic_running = false;
    world_running = false;
    solving_rigid = false;
    require(c < fidgets::tests::joints_case_count && op < 3, "joint fixture arguments");
    test_case = c;
    operation = op;
    solving_joints = true;
    caching_contacts = false;
    solving_contacts = false;
    pending = true;
    EM_ASM({ window.computeJointsResult = null; });
}
extern "C" EMSCRIPTEN_KEEPALIVE void compute_schedule_run(unsigned c, unsigned op) {
    rigid_grain_running=false;dem_rigid_running = false;
    dem_grain_running = false;
    dem_history_running = false;
    dem_neighbor_running = false;
    dem_running = false;
    incidence_running = false;
    surface_narrow_running = false;
    coupled_running = false;
    elastic_running = false;
    world_running = false;
    solving_rigid = false;
    require(c < fidgets::tests::schedule_case_count && op < 3, "schedule fixture arguments");
    test_case = c;
    operation = op;
    solving_joints = false;
    caching_contacts = false;
    solving_contacts = false;
    scheduling = true;
    pending = true;
    EM_ASM({ window.computeScheduleResult = null; });
}
extern "C" EMSCRIPTEN_KEEPALIVE void compute_integration_run(unsigned c, unsigned op) {
    rigid_grain_running=false;dem_rigid_running = false;
    dem_grain_running = false;
    dem_history_running = false;
    dem_neighbor_running = false;
    dem_running = false;
    incidence_running = false;
    surface_narrow_running = false;
    coupled_running = false;
    elastic_running = false;
    world_running = false;
    solving_rigid = false;
    require(c < fidgets::tests::integration_case_count && op < 3, "integration fixture arguments");
    test_case = c;
    operation = op;
    solving_joints = false;
    caching_contacts = false;
    solving_contacts = false;
    scheduling = false;
    integrating = true;
    pending = true;
    EM_ASM({ window.computeIntegrationResult = null; });
}
extern "C" EMSCRIPTEN_KEEPALIVE void compute_primal_run(unsigned c, unsigned op) {
    rigid_grain_running=false;dem_rigid_running = false;
    dem_grain_running = false;
    dem_history_running = false;
    dem_neighbor_running = false;
    dem_running = false;
    incidence_running = false;
    surface_narrow_running = false;
    coupled_running = false;
    elastic_running = false;
    world_running = false;
    solving_rigid = false;
    require(c < fidgets::tests::primal_case_count && op < 3, "primal fixture arguments");
    test_case = c;
    operation = op;
    solving_joints = false;
    caching_contacts = false;
    solving_contacts = false;
    scheduling = false;
    integrating = false;
    solving_primal = true;
    pending = true;
    EM_ASM({ window.computePrimalResult = null; });
}
#endif
sapp_desc sokol_main(int, char **) {
    sapp_desc app{};
    app.init_cb = init;
    app.frame_cb = frame;
    app.cleanup_cb = cleanup;
    app.width = 400;
    app.height = 200;
    app.window_title = "Fidgets GPU compute fixtures";
    app.logger.func = slog_func;
    return app;
}

#if defined(__EMSCRIPTEN__)
extern "C" EMSCRIPTEN_KEEPALIVE void compute_dem_neighbor_run(unsigned c,unsigned op){
    require(c<fidgets::tests::dem_neighbor_case_count&&op<3,"DEM neighbour fixture arguments");
    rigid_grain_running=false;dem_rigid_running=false;dem_grain_running=false;dem_history_running=false;dem_neighbor_running=true;test_case=c;operation=op;pending=true;
    EM_ASM({window.computeDemNeighborResult=null;});
}
#endif

#if defined(__EMSCRIPTEN__)
extern "C" EMSCRIPTEN_KEEPALIVE void compute_dem_history_run(unsigned c,unsigned op){require(c<fidgets::tests::dem_history_case_count&&op<3,"DEM history fixture arguments");rigid_grain_running=false;dem_rigid_running=false;dem_grain_running=false;dem_history_running=true;test_case=c;operation=op;pending=true;EM_ASM({window.computeDemHistoryResult=null;});}
#endif

#if defined(__EMSCRIPTEN__)
extern "C" EMSCRIPTEN_KEEPALIVE void compute_dem_grain_run(unsigned c,unsigned op){require(c<fidgets::tests::dem_grain_case_count&&op<3,"DEM grain fixture arguments");rigid_grain_running=false;dem_rigid_running=false;dem_grain_running=true;test_case=c;operation=op;pending=true;EM_ASM({window.computeDemGrainResult=null;});}
#endif

#if defined(__EMSCRIPTEN__)
extern "C" EMSCRIPTEN_KEEPALIVE void compute_dem_rigid_run(unsigned c,unsigned op){require(c<fidgets::tests::dem_rigid_case_count&&op<3,"DEM rigid fixture arguments");rigid_grain_running=false;dem_rigid_running=true;dem_grain_running=false;test_case=c;operation=op;pending=true;EM_ASM({window.computeDemRigidResult=null;});}
#endif

#if defined(__EMSCRIPTEN__)
extern "C" EMSCRIPTEN_KEEPALIVE void compute_rigid_grain_run(unsigned c,unsigned op){
    require(c<fidgets::tests::rigid_grain_case_count&&op<3,"rigid/grain fixture arguments");
    rigid_grain_running=true;test_case=c;operation=op;pending=true;
    EM_ASM({window.computeRigidGrainResult=null;});
}
#endif
