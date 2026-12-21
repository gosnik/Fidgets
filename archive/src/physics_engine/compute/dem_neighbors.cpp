#include "dem_neighbors.hpp"
#include "../../../shaders/dem_neighbors.glsl.h"
#include <stdexcept>
namespace fidgets::physics::compute {
namespace {
unsigned groups(unsigned n) { return (n + 127) / 128; }
} // namespace
bool DemNeighbors::setup(DemNeighborConfig c) {
    shutdown();
    if (!c.grain_capacity || c.grain_capacity > 131072 || !c.contact_capacity ||
        c.contact_capacity > 1048576 || !c.max_visits_per_query || c.max_visits_per_query > 1048576)
        throw std::invalid_argument("Invalid DEM neighbour capacities");
    if (!sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {
        dem_neighbor_prepare_shader_desc(backend), dem_neighbor_validate_shader_desc(backend),
        dem_neighbor_control_shader_desc(backend), dem_neighbor_keys_shader_desc(backend),
        dem_neighbor_count_shader_desc(backend),   dem_neighbor_finish_shader_desc(backend),
        dem_neighbor_scatter_shader_desc(backend)};
    for (unsigned i = 0; i < 7; ++i) {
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
    const Record p{c.grain_capacity, c.contact_capacity, c.max_visits_per_query, 0};
    bool ok = parameters_.setup(1, "physics-state-dem-neighbor-parameters", &p);
    ok = control_.setup(1, "physics-state-dem-neighbor-control") && ok;
    ok = errors_.setup(1, "physics-state-dem-neighbor-errors") && ok;
    ok = keys_.setup(c.grain_capacity, "physics-state-dem-neighbor-keys") && ok;
    ok = cells_.setup(c.grain_capacity, "physics-state-dem-neighbor-cells") && ok;
    ok = counts_.setup(c.grain_capacity, "physics-state-dem-neighbor-counts") && ok;
    ok = sort_meta_.setup(1, "physics-state-dem-neighbor-sort-meta") && ok;
    ok = scan_meta_.setup(1, "physics-state-dem-neighbor-scan-meta") && ok;
    ok = pairs_.setup(c.contact_capacity, "physics-state-dem-neighbor-pairs") && ok;
    ok = diagnostics_.setup(1, "physics-state-dem-neighbor-diagnostics") && ok;
    ok = sorter_.setup(c.grain_capacity, "physics-state-dem-neighbor-sort") && ok;
    ok = scanner_.setup(c.grain_capacity, "physics-state-dem-neighbor-scan") && ok;
    if (!ok) {
        shutdown();
        return false;
    }
    config_ = c;
    return true;
}
void DemNeighbors::shutdown() {
    for (auto *s : {&parameters_, &control_, &errors_, &keys_, &cells_, &counts_, &sort_meta_, &scan_meta_,
                    &pairs_, &diagnostics_})
        s->shutdown();
    sorter_.shutdown();
    scanner_.shutdown();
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
}
bool DemNeighbors::owns(sg_buffer b) const {
    for (const auto *s : {&parameters_, &control_, &errors_, &keys_, &cells_, &counts_, &sort_meta_,
                          &scan_meta_, &pairs_, &diagnostics_})
        if (b.id == s->buffer().id)
            return true;
    return false;
}
void DemNeighbors::dispatch(unsigned k, std::initializer_list<sg_view> views, unsigned n) {
    sg_apply_pipeline(pipelines_[k]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    b.views[7] = parameters_.view();
    sg_apply_bindings(&b);
    sg_dispatch(n, 1, 1);
}
const Storage &DemNeighbors::build(const Storage &spheres, const Storage &identities, const Storage &filters,
                                   const Storage &metadata) {
    const Storage *in[] = {&spheres, &identities, &filters, &metadata};
    for (unsigned i = 0; i < 4; ++i) {
        if (!config_.grain_capacity || in[i]->count() != (i == 3 ? 1 : config_.grain_capacity) ||
            owns(in[i]->buffer()))
            throw std::invalid_argument("DEM neighbour input allocations");
        for (unsigned j = 0; j < i; ++j)
            if (in[i]->buffer().id == in[j]->buffer().id)
                throw std::invalid_argument("DEM neighbour input alias");
    }
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(0, {metadata.view(), control_.view(), errors_.view()}, 1);
    dispatch(1, {spheres.view(), identities.view(), control_.view(), errors_.view()},
             groups(config_.grain_capacity));
    dispatch(2, {control_.view(), errors_.view(), sort_meta_.view(), scan_meta_.view()}, 1);
    dispatch(3, {spheres.view(), identities.view(), control_.view(), keys_.view(), cells_.view()},
             groups(config_.grain_capacity));
    end_compute_pass();
    const auto &sorted = sorter_.radix_sort(keys_, sort_meta_);
    begin_compute_pass(&p);
    dispatch(4,
             {spheres.view(), filters.view(), cells_.view(), sorted.view(), control_.view(), counts_.view(),
              errors_.view()},
             groups(config_.grain_capacity));
    end_compute_pass();
    const auto &offsets = scanner_.exclusive_scan(counts_, scan_meta_);
    begin_compute_pass(&p);
    dispatch(5,
             {control_.view(), errors_.view(), sort_meta_.view(), scan_meta_.view(), metadata.view(),
              diagnostics_.view()},
             1);
    dispatch(6,
             {spheres.view(), filters.view(), cells_.view(), sorted.view(), control_.view(), offsets.view(),
              pairs_.view()},
             groups(config_.grain_capacity));
    end_compute_pass();
    return pairs_;
}
std::uint64_t DemNeighbors::resident_bytes() const {
    std::uint64_t n = 0;
    for (const auto *s : {&parameters_, &control_, &errors_, &keys_, &cells_, &counts_, &sort_meta_,
                          &scan_meta_, &pairs_, &diagnostics_})
        n += s->count();
    return n * sizeof(Record) + sorter_.resident_bytes() + scanner_.resident_bytes();
}
} // namespace fidgets::physics::compute
