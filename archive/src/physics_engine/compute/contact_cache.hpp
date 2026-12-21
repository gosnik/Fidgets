#pragma once
#include "primitives.hpp"

namespace fidgets::physics::compute {
struct ContactCacheConfig {
    std::uint32_t body_capacity = 0, proxy_capacity = 0, contact_capacity = 0;
};
// Persistent rigid contact identity and transported AVBD friction history.
// Working records may be updated by a resident solver before transactional commit.
class ContactCache {
  public:
    static constexpr std::uint32_t max_bodies = 1u << 17, max_proxies = 1u << 17, max_contacts = 1u << 16,
                                   records_per_contact = 11;
    ContactCache() = default;
    ~ContactCache() { shutdown(); }
    ContactCache(const ContactCache &) = delete;
    ContactCache &operator=(const ContactCache &) = delete;
    bool setup(ContactCacheConfig);
    void shutdown();
    // contacts: Narrowphase's 4C output. owners[P]: body, body generation,
    // proxy generation, kind (sphere=0/box=1). poses[2N]: body positions/quaternions.
    // materials[P]: friction, contact offset, ignored, ignored (FP32).
    // settings[1]: match distance, minimum normal cosine, ignored, ignored (FP32).
    // collision metadata: active proxies, contacts, errors, active collision samples.
    // physics metadata: active bodies, output bodies, sticky errors, opaque.
    // known_empty uses compact preparation; a nonzero device contact count rejects the
    // interval. Select it from immutable topology, never a CPU state readback.
    void prepare(const Storage &contacts, const Storage &owners, const Storage &poses,
                 const Storage &materials, const Storage &settings, const Storage &collision_metadata,
                 const Storage &physics_metadata, bool known_empty = false);
    // Same physics metadata as prepare, after all solver/integration acceptance checks.
    void commit(const Storage &physics_metadata);
    const Storage &working() const { return working_; }
    const Storage &history() const { return history_; }
    const Storage &history_metadata() const { return history_meta_; }
    const Storage &matches() const { return matches_; }
    const Storage &edges() const { return edges_; }
    // Active bodies, active edges, errors, preserved word; can feed a graph build.
    const Storage &graph_metadata() const { return graph_meta_; }
    ContactCacheConfig config() const { return config_; }
    std::uint64_t resident_bytes() const;

  private:
    void validate(const Storage &, std::uint32_t) const;
    bool owns(sg_buffer) const;
    void dispatch(unsigned, std::initializer_list<sg_view>, int, std::uint32_t);
    void publish(const Storage &);
    ContactCacheConfig config_{};
    Primitives sorter_;
    Storage working_, history_, history_keys_, history_meta_, matches_, edges_, keys_, sort_meta_, control_,
        graph_meta_, errors_, parameters_;
    std::vector<Storage> reductions_;
    std::vector<sg_view> parameter_views_;
    std::array<sg_shader, 12> shaders_{};
    std::array<sg_pipeline, 12> pipelines_{};
    const Storage *commit_keys_ = nullptr;
    std::uint32_t metadata_id_ = 0;
};
} // namespace fidgets::physics::compute
