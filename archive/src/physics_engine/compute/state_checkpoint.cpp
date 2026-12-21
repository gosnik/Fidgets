#include "state_checkpoint.hpp"
#include "../../../shaders/state_checkpoint.glsl.h"
#include <stdexcept>
namespace fidgets::physics::compute {
bool StateCheckpoint::setup(const std::vector<const Storage *> &sources, const char *prefix) {
    shutdown();
    if (!prefix || !*prefix) throw std::invalid_argument("Checkpoint label is empty");
    if (sources.empty())
        throw std::invalid_argument("Empty checkpoint");
    for (unsigned i = 0; i < sources.size(); ++i) {
        if (!sources[i] || !sources[i]->count())
            throw std::invalid_argument("Checkpoint allocation");
        for (unsigned j = 0; j < i; ++j)
            if (sources[i]->buffer().id == sources[j]->buffer().id)
                throw std::invalid_argument("Checkpoint aliases");
    }
    const Record zero{};
    if (!gate_.setup(1, (std::string(prefix)+"-gate").c_str(), &zero))
        return false;
    saved_.resize(sources.size());
    for (unsigned i = 0; i < sources.size(); ++i) {
        const auto label = std::string(prefix) + "-" + std::to_string(i);
        if (!saved_[i].setup(sources[i]->count(), label.c_str())) {
            shutdown();
            return false;
        }
    }
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {checkpoint_save_shader_desc(backend),
                                     checkpoint_gate_shader_desc(backend),
                                     checkpoint_restore_shader_desc(backend)};
    for (unsigned i = 0; i < 3; ++i) {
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
    sources_ = sources;
    for (auto *s : sources)
        ids_.push_back(s->buffer().id);
    return true;
}
void StateCheckpoint::shutdown() {
    captured_ = false;
    sources_.clear();
    ids_.clear();
    saved_.clear();
    gate_.shutdown();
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
}
void StateCheckpoint::validate() const {
    if (sources_.empty())
        throw std::logic_error("Checkpoint is not configured");
    for (unsigned i = 0; i < sources_.size(); ++i)
        if (sources_[i]->buffer().id != ids_[i] || sources_[i]->count() != saved_[i].count())
            throw std::invalid_argument("Checkpoint source allocation changed");
}
void StateCheckpoint::dispatch(unsigned k, std::initializer_list<sg_view> views, unsigned n) {
    sg_apply_pipeline(pipelines_[k]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    sg_apply_bindings(&b);
    sg_dispatch(n, 1, 1);
}
const Storage &StateCheckpoint::saved(const Storage &source) const {
    validate();
    for (unsigned i = 0; i < sources_.size(); ++i)
        if (sources_[i] == &source)
            return saved_[i];
    throw std::invalid_argument("Storage is not checkpointed");
}
void StateCheckpoint::save() {
    validate();
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    for (unsigned i = 0; i < sources_.size(); ++i)
        dispatch(0, {sources_[i]->view(), saved_[i].view()}, (saved_[i].count() + 127) / 128);
    end_compute_pass();
    captured_ = true;
}
void StateCheckpoint::restore_if_failed(const Storage &metadata) {
    validate();
    if (!captured_)
        throw std::logic_error("Checkpoint has not been captured");
    if (metadata.count() != 1 || metadata.buffer().id == gate_.buffer().id)
        throw std::invalid_argument("Checkpoint predicate allocation");
    for (const auto &s : saved_)
        if (metadata.buffer().id == s.buffer().id)
            throw std::invalid_argument("Checkpoint predicate aliases backup");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(1, {metadata.view(), gate_.view()}, 1);
    for (unsigned i = 0; i < sources_.size(); ++i)
        dispatch(2, {saved_[i].view(), sources_[i]->view(), gate_.view()}, (saved_[i].count() + 127) / 128);
    end_compute_pass();
}
std::uint64_t StateCheckpoint::resident_bytes() const {
    std::uint64_t n = gate_.count();
    for (const auto &s : saved_)
        n += s.count();
    return n * sizeof(Record);
}
} // namespace fidgets::physics::compute
