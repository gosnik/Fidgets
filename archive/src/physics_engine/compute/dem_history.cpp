#include "dem_history.hpp"
#include "../../../shaders/dem_history.glsl.h"
#include <stdexcept>
namespace fidgets::physics::compute {
namespace {
unsigned groups(unsigned n) { return (n + 127) / 128; }
} // namespace
bool DemHistoryCache::setup(unsigned capacity, unsigned visits) {
    shutdown();
    if (!capacity || capacity > 262144 || !visits || visits > 1048576)
        throw std::invalid_argument("Invalid DEM history capacities");
    if (!sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {
        dem_history_prepare_shader_desc(backend),  dem_history_keys_shader_desc(backend),
        dem_history_control_shader_desc(backend),  dem_history_match_shader_desc(backend),
        dem_history_finish_shader_desc(backend),   dem_history_gather_shader_desc(backend),
        dem_history_validate_shader_desc(backend), dem_history_commit_gate_shader_desc(backend),
        dem_history_publish_shader_desc(backend),  dem_history_publish_count_shader_desc(backend)};
    for (unsigned i = 0; i < 10; ++i) {
        shaders_[i] = sg_make_shader(descs[i]);
        if (sg_query_shader_state(shaders_[i]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
        sg_pipeline_desc p{};
        p.compute = true;
        p.shader = shaders_[i];
        p.label = descs[i]->label;
        pipelines_[i] = sg_make_pipeline(&p);
        if (sg_query_pipeline_state(pipelines_[i]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
    }
    const Record params{capacity, visits, 0, 0}, empty{};
    bool ok = parameters_.setup(1, "physics-state-dem-history-parameters", &params);
    ok = control_.setup(1, "physics-state-dem-history-control") && ok;
    ok = errors_.setup(1, "physics-state-dem-history-errors") && ok;
    ok = keys_.setup(capacity, "physics-state-dem-history-sort-input") && ok;
    ok = sort_meta_.setup(1, "physics-state-dem-history-sort-meta") && ok;
    ok = history_keys_.setup(3 * capacity, "physics-state-dem-history-keys") && ok;
    ok = history_sort_.setup(capacity, "physics-state-dem-history-sorted") && ok;
    ok = history_meta_.setup(1, "physics-state-dem-history-meta", &empty) && ok;
    ok = history_.setup(2 * capacity, "physics-state-dem-history-saved") && ok;
    ok = working_.setup(2 * capacity, "physics-state-dem-history-working") && ok;
    ok = matches_.setup(capacity, "physics-state-dem-history-matches") && ok;
    ok = sorter_.setup(capacity, "physics-state-dem-history-sort") && ok;
    if (!ok) {
        shutdown();
        return false;
    }
    capacity_ = capacity;
    return true;
}
void DemHistoryCache::shutdown() {
    for (auto *s : {&parameters_, &control_, &errors_, &keys_, &sort_meta_, &history_keys_, &history_sort_,
                    &history_meta_, &history_, &working_, &matches_})
        s->shutdown();
    sorter_.shutdown();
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
    capacity_ = metadata_id_ = 0;
    input_keys_ = sorted_ = nullptr;
    prepared_ = validated_ = false;
}
bool DemHistoryCache::owns(sg_buffer b) const {
    for (const auto *s : {&parameters_, &control_, &errors_, &keys_, &sort_meta_, &history_keys_,
                          &history_sort_, &history_meta_, &history_, &working_, &matches_})
        if (s->buffer().id == b.id)
            return true;
    return false;
}
void DemHistoryCache::dispatch(unsigned k, std::initializer_list<sg_view> views, unsigned n) {
    sg_apply_pipeline(pipelines_[k]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    b.views[7] = parameters_.view();
    sg_apply_bindings(&b);
    sg_dispatch(n, 1, 1);
}
void DemHistoryCache::prepare(const Storage &keys, const Storage &metadata) {
    if (!capacity_ || keys.count() != 3 * capacity_ || metadata.count() != 1 ||
        keys.buffer().id == metadata.buffer().id || owns(keys.buffer()) || owns(metadata.buffer()))
        throw std::invalid_argument("DEM history input allocations/alias");
    input_keys_ = &keys;
    metadata_id_ = metadata.buffer().id;
    prepared_ = true;
    validated_ = false;
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(0, {metadata.view(), history_meta_.view(), control_.view(), errors_.view()}, 1);
    dispatch(1, {keys.view(), control_.view(), keys_.view(), errors_.view()}, groups(capacity_));
    dispatch(2, {control_.view(), errors_.view(), sort_meta_.view()}, 1);
    end_compute_pass();
    sorted_ = &sorter_.radix_sort(keys_, sort_meta_);
    begin_compute_pass(&p);
    dispatch(3,
             {keys.view(), sorted_->view(), history_keys_.view(), history_sort_.view(), control_.view(),
              matches_.view(), errors_.view()},
             groups(capacity_));
    dispatch(4, {control_.view(), errors_.view(), sort_meta_.view(), metadata.view()}, 1);
    dispatch(5, {matches_.view(), history_.view(), control_.view(), working_.view(), sorted_->view()},
             groups(capacity_));
    end_compute_pass();
}
void DemHistoryCache::validate(const Storage &metadata) {
    if (!prepared_ || metadata.count() != 1 || metadata.buffer().id != metadata_id_)
        throw std::invalid_argument("DEM history validation requires its prepared acceptance gate");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(6, {working_.view(), control_.view(), metadata.view(), errors_.view()}, groups(capacity_));
    dispatch(7, {control_.view(), errors_.view(), metadata.view()}, 1);
    end_compute_pass();
    validated_ = true;
}
void DemHistoryCache::commit(const Storage &metadata) {
    if (!prepared_ || !validated_ || metadata.count() != 1 || metadata.buffer().id != metadata_id_)
        throw std::invalid_argument("DEM history commit requires validation and the common acceptance gate");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    // Refresh sticky parent failures after all domains have validated.
    dispatch(7, {control_.view(), errors_.view(), metadata.view()}, 1);
    dispatch(8,
             {input_keys_->view(), sorted_->view(), working_.view(), control_.view(), history_keys_.view(),
              history_sort_.view(), history_.view()},
             groups(capacity_));
    dispatch(9, {control_.view(), history_meta_.view()}, 1);
    end_compute_pass();
    prepared_ = validated_ = false;
}
std::uint64_t DemHistoryCache::resident_bytes() const {
    std::uint64_t n = 0;
    for (const auto *s : {&parameters_, &control_, &errors_, &keys_, &sort_meta_, &history_keys_,
                          &history_sort_, &history_meta_, &history_, &working_, &matches_})
        n += s->count();
    return n * sizeof(Record) + sorter_.resident_bytes();
}
} // namespace fidgets::physics::compute
