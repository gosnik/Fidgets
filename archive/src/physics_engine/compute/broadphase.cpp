#include "broadphase.hpp"
#include "../../../shaders/broadphase.glsl.h"
#include <algorithm>
#include <stdexcept>

namespace fidgets::physics::compute {
static_assert(sizeof(Record) == sizeof(BoundsRecord_t) && sizeof(Record) == sizeof(QueryDiagnostics_t));
namespace {
std::uint32_t groups(std::uint32_t n) { return (n + 127) / 128; }
enum Kernel {
    prepare_kernel,
    leaves_kernel,
    tree_kernel,
    check_kernel,
    keys_kernel,
    count_kernel,
    finish_kernel,
    scatter_kernel,
    small_tree_kernel, small_build_kernel, select_order_kernel, cache_order_kernel, validate_static_kernel,
    finish_static_kernel, medium_keys_kernel, medium_count_kernel, medium_scatter_kernel
};
} // namespace
bool Broadphase::setup(BroadphaseConfig config) {
    shutdown();
    if (!config.object_capacity || config.object_capacity > max_objects || !config.pair_capacity ||
        config.pair_capacity > Primitives::max_capacity || !config.max_visits_per_query ||
        config.max_visits_per_query > Primitives::max_capacity || !sg_query_features().compute ||
        sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    leaves_ = 1;
    while (leaves_ < config.object_capacity)
        leaves_ *= 2;
    config.max_visits_per_query = std::min(config.max_visits_per_query, leaves_ * 2 - 1);
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {broad_prepare_shader_desc(backend), broad_leaves_shader_desc(backend),
                                     broad_tree_shader_desc(backend),    broad_check_shader_desc(backend),
                                     broad_keys_shader_desc(backend),    broad_count_shader_desc(backend),
                                     broad_finish_shader_desc(backend),  broad_scatter_shader_desc(backend),
                                     broad_small_tree_shader_desc(backend), broad_small_build_shader_desc(backend),
                                     broad_select_order_shader_desc(backend), broad_cache_order_shader_desc(backend),
                                     broad_validate_static_shader_desc(backend), broad_finish_static_shader_desc(backend),
                                     broad_medium_keys_shader_desc(backend), broad_medium_count_shader_desc(backend),
                                     broad_medium_scatter_shader_desc(backend)};
    const bool use_masks = !config.refit && leaves_ == 512 && config.max_visits_per_query == 2 * leaves_ - 1;
    const unsigned pipeline_count = use_masks ? shaders_.size() : unsigned(medium_keys_kernel);
    for (unsigned i = 0; i < pipeline_count; ++i) {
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
    bool ok = worklists_.setup(config.object_capacity, "physics-state-broadphase-worklists");
    ok = minimum_.setup(2 * leaves_ - 1, "physics-state-broadphase-minimum") && ok;
    ok = maximum_.setup(2 * leaves_ - 1, "physics-state-broadphase-maximum") && ok;
    ok = keys_.setup(config.object_capacity, "physics-state-broadphase-keys") && ok;
    std::vector<Record> dynamic_flags(config.object_capacity);
    ok = static_flags_.setup(config.object_capacity, "physics-state-broadphase-static-flags", dynamic_flags.data()) && ok;
    ok = order_.setup(config.object_capacity, "physics-state-broadphase-order") && ok;
    ok = cached_order_.setup(config.object_capacity, "physics-state-broadphase-cached-order") && ok;
    const Record zero{};
    ok = cache_state_.setup(1, "physics-state-broadphase-cache-state", &zero) && ok;
    ok = refit_.setup(1, "physics-state-broadphase-refit-diagnostics", &zero) && ok;
    ok = counts_.setup(config.object_capacity, "physics-state-broadphase-counts") && ok;
    if (use_masks)
        ok = pair_masks_.setup(4 * config.object_capacity, "physics-state-broadphase-pair-masks") && ok;
    ok = pairs_.setup(config.pair_capacity, "physics-state-broadphase-pairs") && ok;
    ok = diagnostics_.setup(1, "physics-state-broadphase-diagnostics") && ok;
    for (auto n = leaves_ / 2; n > 0; n /= 2)
        levels_.push_back({n - 1, n});
    std::vector<Record> params((4 + levels_.size()) * 16);
    params[0] = {leaves_, 0, leaves_ - 1, config.object_capacity};
    params[16] = {leaves_, 1, leaves_ - 1, config.object_capacity};
    params[32] = {config.object_capacity, config.pair_capacity, leaves_ - 1, config.max_visits_per_query};
    // The prepare/select/cache kernels use this independent parameter record.
    params[48] = {config.refit ? 1u : 0u, config.refit_period, config.pair_capacity, config.max_visits_per_query};
    for (unsigned i = 0; i < levels_.size(); ++i)
        params[(4 + i) * 16] = {levels_[i].start, levels_[i].count, 0, 0};
    ok = parameters_.setup(static_cast<std::uint32_t>(params.size()), "physics-state-broadphase-parameters",
                           params.data()) &&
         ok;
    if (!ok) {
        shutdown();
        return false;
    }
    for (unsigned i = 0; i < 4 + levels_.size(); ++i) {
        sg_view_desc desc{};
        desc.storage_buffer.buffer = parameters_.buffer();
        desc.storage_buffer.offset = i * 256;
        parameter_views_.push_back(sg_make_view(&desc));
        if (sg_query_view_state(parameter_views_.back()) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
    }
    config_ = config;
    return true;
}
void Broadphase::shutdown() {
    for (auto view : parameter_views_)
        if (view.id)
            sg_destroy_view(view);
    parameter_views_.clear();
    levels_.clear();
    for (auto *s : {&minimum_, &maximum_, &keys_, &static_flags_, &order_, &cached_order_, &cache_state_, &refit_, &counts_, &pair_masks_, &pairs_, &diagnostics_, &parameters_})
        s->shutdown();
    worklists_.shutdown();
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
    config_ = {};
    leaves_ = 0;
}
bool Broadphase::owns(sg_buffer buffer) const {
    for (const auto *s : {&minimum_, &maximum_, &keys_, &static_flags_, &order_, &cached_order_, &cache_state_, &refit_, &counts_, &pair_masks_, &pairs_, &diagnostics_, &parameters_})
        if (s->buffer().id == buffer.id)
            return true;
    return false;
}
void Broadphase::dispatch(unsigned kernel, std::initializer_list<sg_view> views, int parameters,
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
void Broadphase::tree(const Storage &minimum, const Storage &maximum, const Storage &keys,
                      const Storage &metadata, bool sorted) {
    if (leaves_ <= 256) {
        dispatch(small_tree_kernel,
                 {minimum.view(), maximum.view(), keys.view(), metadata.view(), minimum_.view(), maximum_.view(), refit_.view()},
                 sorted ? 1 : 0, 1);
        return;
    }
    dispatch(leaves_kernel,
             {minimum.view(), maximum.view(), keys.view(), metadata.view(), minimum_.view(), maximum_.view(), refit_.view()},
             sorted ? 1 : 0, groups(leaves_));
    for (unsigned i = 0; i < levels_.size(); ++i)
        dispatch(tree_kernel, {minimum_.view(), maximum_.view()}, 4 + i, groups(levels_[i].count));
    dispatch(check_kernel, {maximum_.view(), metadata.view()}, -1, 1);
}
const Storage &Broadphase::build(const Storage &minimum, const Storage &maximum, const Storage &filters,
                                 const Storage &metadata, const Storage *static_flags) {
    if (!config_.object_capacity || minimum.count() < config_.object_capacity ||
        maximum.count() < config_.object_capacity || filters.count() < config_.object_capacity ||
        metadata.count() != 1)
        throw std::invalid_argument("Invalid broadphase allocations");
    if (static_flags && static_flags->count() < config_.object_capacity)
        throw std::invalid_argument("Invalid broadphase static classification allocation");
    const Storage *inputs[] = {&minimum, &maximum, &filters, &metadata, static_flags};
    const unsigned input_count = static_flags ? 5 : 4;
    for (unsigned i = 0; i < input_count; ++i) {
        if (owns(inputs[i]->buffer()))
            throw std::invalid_argument("Broadphase input aliases workspace");
        for (unsigned j = 0; j < i; ++j)
            if (inputs[i]->buffer().id == inputs[j]->buffer().id)
                throw std::invalid_argument("Broadphase inputs must not alias");
    }
    sg_pass pass{};
    pass.compute = true;
    begin_compute_pass(&pass);
    if (!config_.refit && !static_flags && leaves_ <= 256 && config_.max_visits_per_query == 2 * leaves_ - 1) {
        dispatch(small_build_kernel,
                 {minimum.view(), maximum.view(), filters.view(), metadata.view(), pairs_.view(), diagnostics_.view()},
                 2, 1);
        end_compute_pass();
        return pairs_;
    }
    // 257--512 proxies with a full traversal budget are faster as ordered
    // all-pairs work: build Morton keys directly from input bounds, retain the
    // normal stable GPU radix sort, then count/scatter sorted rows.  This
    // avoids two temporary BVHs and their two stackless traversals.  Refit
    // retains the BVH path because it needs its cached topology.
    if (pair_masks_.count()) {
        const Storage &classification = static_flags ? *static_flags : static_flags_;
        // Keep externally visible no-refit cache/refit diagnostics identical
        // to the general path (including its frame/periodic counters).
        dispatch(prepare_kernel, {metadata.view(), diagnostics_.view(), cache_state_.view(), refit_.view()}, 3, 1);
        dispatch(medium_keys_kernel,
                 {minimum.view(), maximum.view(), classification.view(), metadata.view(), keys_.view(), minimum_.view(), maximum_.view()},
                 2, 1);
        end_compute_pass();
        const auto &sorted = worklists_.radix_sort(keys_, metadata, 32);
        begin_compute_pass(&pass);
        dispatch(medium_count_kernel,
                 {minimum_.view(), maximum_.view(), sorted.view(), filters.view(), metadata.view(), pair_masks_.view(), counts_.view()},
                 2, (config_.object_capacity + 31) / 32);
        end_compute_pass();
        const auto &offsets = worklists_.exclusive_scan(counts_, metadata);
        begin_compute_pass(&pass);
        dispatch(finish_kernel, {metadata.view(), diagnostics_.view()}, -1, 1);
        dispatch(medium_scatter_kernel,
                 {sorted.view(), metadata.view(), pair_masks_.view(), offsets.view(), pairs_.view()},
                 -1, (config_.object_capacity + 31) / 32);
        end_compute_pass();
        return pairs_;
    }
    // prepare records the GPU-only cache decision. On a hit it temporarily
    // sets metadata.x to zero, so radix-sort kernels take their existing
    // active-count guards without host readback or a CPU-side branch.
    dispatch(prepare_kernel, {metadata.view(), diagnostics_.view(), cache_state_.view(), refit_.view()}, 3, 1);
    const Storage &classification = static_flags ? *static_flags : static_flags_;
    dispatch(validate_static_kernel, {cached_order_.view(), classification.view(), refit_.view()}, -1,
             groups(config_.object_capacity));
    dispatch(finish_static_kernel, {metadata.view(), refit_.view()}, -1, 1);
    tree(minimum, maximum, keys_, metadata, false);
    dispatch(keys_kernel, {minimum_.view(), maximum_.view(), keys_.view(), metadata.view(), classification.view()}, 2,
             groups(config_.object_capacity));
    end_compute_pass();
    const auto &sorted = worklists_.radix_sort(keys_, metadata, 32);
    begin_compute_pass(&pass);
    dispatch(select_order_kernel, {sorted.view(), cached_order_.view(), order_.view(), metadata.view(), refit_.view()},
             3, groups(config_.object_capacity));
    // `order_` is either the newly sorted stream or the persistent stream.
    // Both keep original proxy indices in y, so this refit always reads the
    // current predicted bounds and never caches geometry or candidate pairs.
    tree(minimum, maximum, order_, metadata, true);
    dispatch(cache_order_kernel, {order_.view(), metadata.view(), cache_state_.view(), refit_.view(), cached_order_.view()},
             3, groups(config_.object_capacity));
    dispatch(count_kernel,
             {minimum_.view(), maximum_.view(), order_.view(), filters.view(), metadata.view(),
              counts_.view(), diagnostics_.view()},
             2, groups(config_.object_capacity));
    end_compute_pass();
    const auto &offsets = worklists_.exclusive_scan(counts_, metadata);
    begin_compute_pass(&pass);
    dispatch(finish_kernel, {metadata.view(), diagnostics_.view()}, -1, 1);
    dispatch(scatter_kernel,
             {minimum_.view(), maximum_.view(), order_.view(), filters.view(), metadata.view(),
              offsets.view(), pairs_.view()},
             2, groups(config_.object_capacity));
    end_compute_pass();
    return pairs_;
}
std::uint64_t Broadphase::resident_bytes() const {
    std::uint64_t n = 0;
    for (const auto *s : {&minimum_, &maximum_, &keys_, &static_flags_, &order_, &cached_order_, &cache_state_, &refit_, &counts_, &pair_masks_, &pairs_, &diagnostics_, &parameters_})
        n += s->count();
    return n * sizeof(Record) + worklists_.resident_bytes();
}
} // namespace fidgets::physics::compute
