#include "contact_cache.hpp"
#include "../../../shaders/contact_cache.glsl.h"
#include <stdexcept>

namespace fidgets::physics::compute {
static_assert(sizeof(Record) == sizeof(CacheRecord_t));
namespace {
constexpr unsigned pair_index_limit = 2048;
std::uint32_t groups(std::uint32_t n) { return (n + 127) / 128; }
} // namespace
bool ContactCache::setup(ContactCacheConfig c) {
    shutdown();
    if (!c.body_capacity || c.body_capacity > max_bodies || !c.proxy_capacity ||
        c.proxy_capacity > max_proxies || !c.contact_capacity || c.contact_capacity > max_contacts ||
        !sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    const bool indexed = c.contact_capacity <= pair_index_limit;
    if (!indexed && !sorter_.setup(c.contact_capacity, "physics-state-contact-cache-sort"))
        return false;
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {
        cache_prepare_shader_desc(backend), cache_initialize_shader_desc(backend),
        cache_keys_shader_desc(backend),    cache_match_shader_desc(backend),
        cache_apply_shader_desc(backend),   cache_reduce_shader_desc(backend),
        cache_publish_shader_desc(backend), cache_commit_shader_desc(backend),
        cache_empty_shader_desc(backend), cache_index_build_shader_desc(backend),
        cache_index_match_shader_desc(backend), cache_index_publish_shader_desc(backend)};
    for (unsigned i = 0; i < shaders_.size(); ++i) {
        if ((indexed && (i == 2 || i == 3 || i == 4 || i == 5 || i == 6)) || (!indexed && i >= 9)) continue;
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
    const Record zero{};
    std::vector<Record> zero_history(11 * c.contact_capacity);
    bool ok = working_.setup(11 * c.contact_capacity, "physics-state-contact-cache-working");
    ok =
        history_.setup(11 * c.contact_capacity, "physics-state-contact-cache-history", zero_history.data()) &&
        ok;
    ok = history_keys_.setup(c.contact_capacity, "physics-state-contact-cache-history-keys",
                             zero_history.data()) &&
         ok;
    ok = history_meta_.setup(1, "physics-state-contact-cache-history-meta", &zero) && ok;
    ok = matches_.setup(c.contact_capacity, "physics-state-contact-cache-matches") && ok;
    ok = edges_.setup(c.contact_capacity, "physics-state-contact-cache-edges") && ok;
    ok = keys_.setup(c.contact_capacity, "physics-state-contact-cache-keys") && ok;
    ok = sort_meta_.setup(1, "physics-state-contact-cache-sort-meta") && ok;
    ok = graph_meta_.setup(1, "physics-state-contact-cache-graph-meta") && ok;
    ok = control_.setup(3, "physics-state-contact-cache-control") && ok;
    ok = errors_.setup(c.contact_capacity, "physics-state-contact-cache-errors") && ok;
    std::vector<Record> params;
    const auto add = [&](Record r) {
        params.resize(params.size() + 16);
        params[params.size() - 16] = r;
    };
    // Low bit selects empty/second pass. Bit 1 identifies the key layout at commit.
    const unsigned key_layout = indexed ? 2u : 0u;
    add({c.body_capacity, c.proxy_capacity, c.contact_capacity, key_layout});
    add({c.body_capacity, c.proxy_capacity, c.contact_capacity, key_layout | 1u});
    for (auto n = c.contact_capacity; !indexed; n = groups(n)) {
        add({n, 0, 0, 0});
        reductions_.emplace_back();
        auto label = "physics-state-contact-cache-reduction-" + std::to_string(reductions_.size() - 1);
        ok = reductions_.back().setup(groups(n), label.c_str()) && ok;
        if (groups(n) == 1)
            break;
    }
    ok = parameters_.setup(params.size(), "physics-state-contact-cache-parameters", params.data()) && ok;
    if (!ok) {
        shutdown();
        return false;
    }
    for (unsigned i = 0; i < params.size() / 16; ++i) {
        sg_view_desc d{};
        d.storage_buffer.buffer = parameters_.buffer();
        d.storage_buffer.offset = i * 256;
        auto v = sg_make_view(&d);
        parameter_views_.push_back(v);
        if (sg_query_view_state(v) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
    }
    config_ = c;
    return true;
}
void ContactCache::shutdown() {
    for (auto v : parameter_views_)
        if (v.id)
            sg_destroy_view(v);
    parameter_views_.clear();
    reductions_.clear();
    for (auto *s : {&working_, &history_, &history_keys_, &history_meta_, &matches_, &edges_, &keys_,
                    &sort_meta_, &control_, &graph_meta_, &errors_, &parameters_})
        s->shutdown();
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
    sorter_.shutdown();
    commit_keys_ = nullptr;
    metadata_id_ = 0;
    config_ = {};
}
bool ContactCache::owns(sg_buffer b) const {
    if (commit_keys_ && commit_keys_->buffer().id == b.id)
        return true;
    for (auto *s : {&working_, &history_, &history_keys_, &history_meta_, &matches_, &edges_, &keys_,
                    &sort_meta_, &control_, &graph_meta_, &errors_, &parameters_})
        if (s->buffer().id == b.id)
            return true;
    for (const auto &s : reductions_)
        if (s.buffer().id == b.id)
            return true;
    return false;
}
void ContactCache::validate(const Storage &s, std::uint32_t n) const {
    if (!config_.contact_capacity || s.count() != n || owns(s.buffer()))
        throw std::invalid_argument("Invalid contact cache allocation or workspace alias");
}
void ContactCache::dispatch(unsigned k, std::initializer_list<sg_view> views, int slot, std::uint32_t n) {
    sg_apply_pipeline(pipelines_[k]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    if (slot >= 0)
        b.views[7] = parameter_views_[slot];
    sg_apply_bindings(&b);
    sg_dispatch(n, 1, 1);
}
void ContactCache::publish(const Storage &m) {
    const Storage *s = &errors_;
    for (unsigned i = 0; i < reductions_.size(); ++i) {
        dispatch(5, {s->view(), reductions_[i].view()}, 2 + i, reductions_[i].count());
        s = &reductions_[i];
    }
    dispatch(6, {s->view(), control_.view(), m.view(), graph_meta_.view()}, -1, 1);
}
void ContactCache::prepare(const Storage &contacts, const Storage &owners, const Storage &poses,
                           const Storage &materials, const Storage &settings, const Storage &cm,
                           const Storage &m, bool known_empty) {
    if (metadata_id_)
        throw std::logic_error("Contact cache interval already prepared");
    validate(contacts, 4 * config_.contact_capacity);
    validate(owners, config_.proxy_capacity);
    validate(poses, 2 * config_.body_capacity);
    validate(materials, config_.proxy_capacity);
    validate(settings, 1);
    validate(cm, 1);
    validate(m, 1);
    const Storage *inputs[] = {&contacts, &owners, &poses, &materials, &settings, &cm, &m};
    for (unsigned i = 0; i < 7; ++i)
        for (unsigned j = 0; j < i; ++j)
            if (inputs[i]->buffer().id == inputs[j]->buffer().id)
                throw std::invalid_argument("Contact cache inputs alias");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(0, {m.view(), cm.view(), settings.view(), control_.view(), history_meta_.view()},
             known_empty ? 1 : 0, 1);
    if (known_empty) {
        dispatch(8,
                 {keys_.view(), matches_.view(), errors_.view(), control_.view(), m.view(),
                  graph_meta_.view(), sort_meta_.view()},
                 -1, groups(config_.contact_capacity));
        end_compute_pass();
        commit_keys_ = &keys_;
        metadata_id_ = m.buffer().id;
        return;
    }
    dispatch(1,
             {contacts.view(), owners.view(), poses.view(), materials.view(), working_.view(), edges_.view(),
              errors_.view(), control_.view()},
             -1, groups(config_.contact_capacity));
    const bool indexed = config_.contact_capacity <= pair_index_limit;
    if (indexed) {
        dispatch(11, {errors_.view(), control_.view(), m.view(), graph_meta_.view(), keys_.view()}, 0, 1);
        dispatch(9, {working_.view(), keys_.view(), control_.view()}, -1, groups(config_.contact_capacity));
        commit_keys_ = &keys_;
        dispatch(10, {keys_.view(), history_keys_.view(), history_.view(), working_.view(), matches_.view(),
                      control_.view(), history_meta_.view()}, -1, groups(config_.contact_capacity));
        dispatch(11, {matches_.view(), control_.view(), m.view(), graph_meta_.view(), keys_.view()}, 1, 1);
    } else {
        publish(m);
        dispatch(2, {history_keys_.view(), working_.view(), keys_.view(), sort_meta_.view(), control_.view()}, 0,
                 groups(config_.contact_capacity));
        end_compute_pass();
        // When both proxy IDs fit in one word, sorting their packed key is
        // exactly the same stable lexicographic order as the two-pass sort.
        if (config_.proxy_capacity > (1u << 16)) {
            const auto &by_b = sorter_.radix_sort(keys_, sort_meta_);
            begin_compute_pass(&p);
            dispatch(2, {by_b.view(), working_.view(), keys_.view(), sort_meta_.view(), control_.view()}, 1,
                     groups(config_.contact_capacity));
            end_compute_pass();
        }
        commit_keys_ = &sorter_.radix_sort(keys_, sort_meta_);
        begin_compute_pass(&p);
        dispatch(3,
                 {commit_keys_->view(), history_keys_.view(), history_.view(), working_.view(), matches_.view(),
                  control_.view(), history_meta_.view(), sort_meta_.view()},
                 -1, groups(config_.contact_capacity));
        dispatch(4, {history_.view(), working_.view(), matches_.view(), errors_.view(), control_.view()}, -1,
                 groups(config_.contact_capacity));
        publish(m);
    }
    end_compute_pass();
    metadata_id_ = m.buffer().id;
}
void ContactCache::commit(const Storage &m) {
    validate(m, 1);
    if (!metadata_id_ || metadata_id_ != m.buffer().id)
        throw std::logic_error("Contact cache commit requires matching prepare");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(7,
             {working_.view(), commit_keys_->view(), history_.view(), history_keys_.view(), history_meta_.view(),
              control_.view(), m.view()},
             -1, groups(config_.contact_capacity));
    end_compute_pass();
    metadata_id_ = 0;
}
std::uint64_t ContactCache::resident_bytes() const {
    std::uint64_t n = 0;
    for (auto *s : {&working_, &history_, &history_keys_, &history_meta_, &matches_, &edges_, &keys_,
                    &sort_meta_, &control_, &graph_meta_, &errors_, &parameters_})
        n += s->count();
    for (const auto &s : reductions_)
        n += s.count();
    return n * sizeof(Record) + sorter_.resident_bytes();
}
} // namespace fidgets::physics::compute
