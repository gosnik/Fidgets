#include "surface_contact_reduction.hpp"
#include "../../../shaders/surface_contact_reduction.glsl.h"
#include <stdexcept>

namespace fidgets::physics::compute {
bool SurfaceContactReduction::setup(unsigned contacts, unsigned proxies, unsigned max_visits) {
    shutdown();
    if (!contacts || contacts > 65536 || !proxies || proxies > Primitives::max_capacity / 2 || !max_visits ||
        max_visits > (1u << 20))
        throw std::invalid_argument("Invalid surface reduction capacity/budget");
    if (!sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {
        surface_reduce_prepare_shader_desc(backend), surface_reduce_keys_shader_desc(backend),
        surface_reduce_control_shader_desc(backend), surface_reduce_groups_shader_desc(backend),
        surface_reduce_scatter_shader_desc(backend), surface_reduce_publish_shader_desc(backend),
        surface_reduce_rekey_shader_desc(backend)};
    for (unsigned i = 0; i < shaders_.size(); ++i) {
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
    const Record parameters{contacts, proxies, max_visits, 0};
    if (!keys_.setup(contacts, "physics-state-surface-reduce-keys") ||
        !keep_.setup(contacts, "physics-state-surface-reduce-keep") ||
        !control_.setup(1, "physics-state-surface-reduce-control") ||
        !work_meta_.setup(1, "physics-state-surface-reduce-work-meta") ||
        !parameters_.setup(1, "physics-state-surface-reduce-parameters", &parameters) ||
        !output_.setup(6 * contacts, "physics-state-surface-reduce-contacts") ||
        !diagnostics_.setup(1, "physics-state-surface-reduce-diagnostics") ||
        !work_.setup(contacts, "physics-state-surface-reduce-sort")) {
        shutdown();
        return false;
    }
    proxy_bits_ = 1;
    while ((1u << proxy_bits_) < proxies)
        ++proxy_bits_;
    capacity_ = contacts;
    proxies_ = proxies;
    return true;
}
void SurfaceContactReduction::shutdown() {
    for (auto *s : {&keys_, &keep_, &control_, &work_meta_, &parameters_, &output_, &diagnostics_})
        s->shutdown();
    work_.shutdown();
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
    capacity_ = proxies_ = 0;
}
void SurfaceContactReduction::dispatch(unsigned k, std::initializer_list<sg_view> views, unsigned groups) {
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    sg_apply_pipeline(pipelines_[k]);
    sg_apply_bindings(&b);
    sg_dispatch(groups, 1, 1);
}
const Storage &SurfaceContactReduction::build(const Storage &contacts, const Storage &owners,
                                              const Storage &metadata) {
    const Storage *inputs[] = {&contacts, &owners, &metadata};
    const unsigned counts[] = {6 * capacity_, proxies_, 1};
    for (unsigned i = 0; i < 3; ++i) {
        if (!capacity_ || inputs[i]->count() != counts[i])
            throw std::invalid_argument("Surface reduction input allocation mismatch");
        for (unsigned j = 0; j < i; ++j)
            if (inputs[i]->buffer().id == inputs[j]->buffer().id)
                throw std::invalid_argument("Surface reduction inputs alias");
        for (const auto *s : {&keys_, &keep_, &control_, &work_meta_, &parameters_, &output_, &diagnostics_})
            if (inputs[i]->buffer().id == s->buffer().id)
                throw std::invalid_argument("Surface reduction input aliases workspace");
    }
    const unsigned groups = (capacity_ + 127) / 128;
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(0, {metadata.view(), parameters_.view(), control_.view(), diagnostics_.view()}, 1);
    dispatch(
        1, {contacts.view(), owners.view(), control_.view(), keys_.view(), keep_.view(), diagnostics_.view()},
        groups);
    dispatch(2, {control_.view(), work_meta_.view(), diagnostics_.view()}, 1);
    end_compute_pass();
    // Stable two-key ordering: authored face first, then rigid/domain hash.
    // Reusing the sorter is safe because rekey copies its output to owned keys.
    const auto &faces = work_.radix_sort(keys_, work_meta_, proxy_bits_);
    begin_compute_pass(&p);
    dispatch(6, {faces.view(), control_.view(), keys_.view()}, groups);
    end_compute_pass();
    const auto &sorted = work_.radix_sort(keys_, work_meta_);
    begin_compute_pass(&p);
    dispatch(3,
             {contacts.view(), owners.view(), sorted.view(), control_.view(), keep_.view(),
              parameters_.view(), diagnostics_.view()},
             groups);
    dispatch(2, {control_.view(), work_meta_.view(), diagnostics_.view()}, 1);
    end_compute_pass();
    const auto &compacted = work_.compact(keep_, work_meta_);
    begin_compute_pass(&p);
    dispatch(4, {contacts.view(), compacted.view(), work_meta_.view(), output_.view()}, groups);
    dispatch(5, {control_.view(), work_meta_.view(), metadata.view(), diagnostics_.view()}, 1);
    end_compute_pass();
    return output_;
}
std::uint64_t SurfaceContactReduction::resident_bytes() const {
    std::uint64_t n = 0;
    for (const auto *s : {&keys_, &keep_, &control_, &work_meta_, &parameters_, &output_, &diagnostics_})
        n += s->count();
    return n * sizeof(Record) + work_.resident_bytes();
}
} // namespace fidgets::physics::compute
