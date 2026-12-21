#include "segmented_reduction.hpp"
#include "../../../shaders/segmented_reduction.glsl.h"
#include <stdexcept>

namespace fidgets::physics::compute {
static_assert(sizeof(Record) == sizeof(SegmentRecord_t));
namespace {
std::uint32_t groups(std::uint32_t n) { return (n + 127) / 128; }
enum Kernel {
    prepare_kernel,
    scan_kernel,
    offset_kernel,
    errors_kernel,
    total_kernel,
    scatter_kernel,
    gather_scan_kernel,
    finish_kernel
};
} // namespace
bool SegmentedReduction::setup(std::uint32_t capacity) {
    shutdown();
    if (!capacity || capacity > Primitives::max_capacity || !sg_query_features().compute ||
        sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {
        segment_prepare_shader_desc(backend),     segment_scan_shader_desc(backend),
        segment_offset_shader_desc(backend),      segment_errors_shader_desc(backend),
        segment_total_shader_desc(backend),       segment_scatter_shader_desc(backend),
        segment_gather_scan_shader_desc(backend), segment_finish_shader_desc(backend)};
    for (unsigned i = 0; i < shaders_.size(); ++i) {
        shaders_[i] = sg_make_shader(descs[i]);
        if (sg_query_shader_state(shaders_[i]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
        sg_pipeline_desc desc{};
        desc.compute = true;
        desc.shader = shaders_[i];
        desc.label = descs[i]->label;
        pipelines_[i] = sg_make_pipeline(&desc);
        if (sg_query_pipeline_state(pipelines_[i]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
    }
    bool ok = segments_.setup(capacity, "physics-state-segment-output-keys");
    ok = sums_.setup(capacity, "physics-state-segment-output-sums") && ok;
    for (auto n = capacity;; n = groups(n)) {
        levels_.emplace_back();
        auto &level = levels_.back();
        level.size = n;
        ok = level.prefix.sums.setup(n, "physics-state-segment-prefix-sums") && ok;
        ok = level.prefix.control.setup(n, "physics-state-segment-prefix-control") && ok;
        ok = level.totals.sums.setup(groups(n), "physics-state-segment-total-sums") && ok;
        ok = level.totals.control.setup(groups(n), "physics-state-segment-total-control") && ok;
        ok = level.errors.setup(groups(n), "physics-state-segment-errors") && ok;
        if (groups(n) == 1)
            break;
    }
    if (!ok) {
        shutdown();
        return false;
    }
    std::vector<Record> params((1 + levels_.size()) * 16);
    params[0] = {capacity, 0, 0, 0};
    for (unsigned i = 0; i < levels_.size(); ++i)
        params[(i + 1) * 16] = {levels_[i].size, i > 0 ? 1u : 0u, 0, 0};
    if (!parameters_.setup(static_cast<std::uint32_t>(params.size()), "physics-state-segment-parameters",
                           params.data())) {
        shutdown();
        return false;
    }
    for (unsigned i = 0; i < 1 + levels_.size(); ++i) {
        sg_view_desc view{};
        view.storage_buffer.buffer = parameters_.buffer();
        view.storage_buffer.offset = i * 256;
        parameter_views_.push_back(sg_make_view(&view));
        if (sg_query_view_state(parameter_views_.back()) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
    }
    capacity_ = capacity;
    return true;
}
void SegmentedReduction::shutdown() {
    for (auto view : parameter_views_)
        if (view.id)
            sg_destroy_view(view);
    parameter_views_.clear();
    parameters_.shutdown();
    levels_.clear();
    segments_.shutdown();
    sums_.shutdown();
    for (auto &p : pipelines_) {
        if (p.id)
            sg_destroy_pipeline(p);
        p = {};
    }
    for (auto &s : shaders_) {
        if (s.id)
            sg_destroy_shader(s);
        s = {};
    }
    capacity_ = 0;
}
bool SegmentedReduction::owns(sg_buffer buffer) const {
    for (const auto *storage : {&segments_, &sums_, &parameters_})
        if (buffer.id == storage->buffer().id)
            return true;
    for (const auto &level : levels_)
        for (const auto *storage : {&level.prefix.sums, &level.prefix.control, &level.totals.sums,
                                    &level.totals.control, &level.errors})
            if (buffer.id == storage->buffer().id)
                return true;
    return false;
}
void SegmentedReduction::dispatch(unsigned kernel, std::initializer_list<sg_view> views, int parameters,
                                  std::uint32_t count) {
    sg_apply_pipeline(pipelines_[kernel]);
    sg_bindings bindings{};
    unsigned i = 0;
    for (auto view : views)
        bindings.views[i++] = view;
    if (parameters >= 0)
        bindings.views[7] = parameter_views_[parameters];
    sg_apply_bindings(&bindings);
    sg_dispatch(count, 1, 1);
}
SegmentResult SegmentedReduction::sum(const Storage &keys, const Storage &values, const Storage &metadata) {
    if (!capacity_ || keys.count() < capacity_ || values.count() < capacity_ || metadata.count() != 1 ||
        keys.buffer().id == values.buffer().id || keys.buffer().id == metadata.buffer().id ||
        values.buffer().id == metadata.buffer().id || owns(keys.buffer()) || owns(values.buffer()) ||
        owns(metadata.buffer()))
        throw std::invalid_argument("Invalid segmented reduction allocations or aliased inputs");
    sg_pass pass{};
    pass.compute = true;
    begin_compute_pass(&pass);
    dispatch(prepare_kernel, {metadata.view()}, 0, 1);
    if (capacity_ <= 16384) {
        auto &leaf = levels_[0];
        dispatch(gather_scan_kernel,
                 {keys.view(), values.view(), leaf.prefix.sums.view(), leaf.prefix.control.view(),
                  leaf.totals.sums.view(), leaf.totals.control.view(), metadata.view()},
                 0, groups(capacity_));
        dispatch(finish_kernel,
                 {keys.view(), leaf.prefix.sums.view(), leaf.prefix.control.view(), leaf.totals.sums.view(),
                  leaf.totals.control.view(), segments_.view(), sums_.view(), metadata.view()},
                 -1, 1);
        end_compute_pass();
        return {segments_, sums_};
    }
    const Pair *source = nullptr;
    for (unsigned i = 0; i < levels_.size(); ++i) {
        auto &level = levels_[i];
        if (i == 0) {
            dispatch(gather_scan_kernel,
                     {keys.view(), values.view(), level.prefix.sums.view(), level.prefix.control.view(),
                      level.totals.sums.view(), level.totals.control.view(), metadata.view()},
                     0, groups(level.size));
        } else {
            dispatch(scan_kernel,
                     {source->sums.view(), source->control.view(), level.prefix.sums.view(),
                      level.prefix.control.view(), level.totals.sums.view(), level.totals.control.view()},
                     i + 1, groups(level.size));
        }
        source = &level.totals;
    }
    for (std::size_t i = levels_.size() - 1; i > 0; --i) {
        auto &child = levels_[i - 1];
        const auto &parent = levels_[i];
        dispatch(offset_kernel,
                 {child.prefix.sums.view(), child.prefix.control.view(), parent.prefix.sums.view(),
                  parent.prefix.control.view()},
                 i, groups(child.size));
    }
    // The first error level does not read child errors. Bind valid metadata
    // storage until a previous level supplies the actual child allocation.
    const Storage *child_errors = &metadata;
    for (unsigned i = 0; i < levels_.size(); ++i) {
        auto &level = levels_[i];
        dispatch(errors_kernel, {level.prefix.control.view(), child_errors->view(), level.errors.view()},
                 i + 1, groups(level.size));
        child_errors = &level.errors;
    }
    dispatch(total_kernel,
             {levels_.back().totals.control.view(), levels_.back().errors.view(), metadata.view()}, -1, 1);
    dispatch(scatter_kernel,
             {keys.view(), levels_[0].prefix.sums.view(), levels_[0].prefix.control.view(), segments_.view(),
              sums_.view(), metadata.view()},
             0, groups(capacity_));
    end_compute_pass();
    return {segments_, sums_};
}
std::uint64_t SegmentedReduction::resident_bytes() const {
    std::uint64_t n = segments_.count() + sums_.count() + parameters_.count();
    for (const auto &level : levels_)
        n += level.prefix.sums.count() + level.prefix.control.count() + level.totals.sums.count() +
             level.totals.control.count() + level.errors.count();
    return n * sizeof(Record);
}
} // namespace fidgets::physics::compute
