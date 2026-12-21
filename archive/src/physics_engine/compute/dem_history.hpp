#pragma once
#include "primitives.hpp"
namespace fidgets::physics::compute {
// Exact, generation-aware contact matching. A world owns one cache per topology lifetime.
class DemHistoryCache {
  public:
    DemHistoryCache() = default;
    ~DemHistoryCache() { shutdown(); }
    DemHistoryCache(const DemHistoryCache &) = delete;
    DemHistoryCache &operator=(const DemHistoryCache &) = delete;
    bool setup(unsigned contact_capacity, unsigned max_visits = 4096);
    void shutdown();
    // keys[3C] packs the CPU 9-word identity followed by three zero padding words:
    // grain slot,generation,B kind,B slot; B generation,feature0,feature1,feature2; side,0,0,0.
    // metadata[1]={capacity,active contacts,sticky errors,opaque}.
    // Keep keys allocated and unchanged through commit; all calls enqueue GPU work.
    void prepare(const Storage &keys, const Storage &metadata);
    // A contact law may update working history. Merge every domain's failure into
    // the same metadata before commit. No history is published for a failed interval.
    // Validate working history without publishing it. Run all domains' validation
    // before any commit. Then keep keys/history/count stable through publication.
    void validate(const Storage &metadata);
    void commit(const Storage &metadata);
    const Storage &working() const { return working_; } // 2C normal/active, displacement.
    const Storage &history() const { return history_; }
    const Storage &history_keys() const { return history_keys_; }
    // Persistent hash/index lookup; restore together with keys and friction history.
    const Storage &history_sorted() const { return history_sort_; }
    const Storage &history_metadata() const { return history_meta_; } // accepted count,0,0,0.
    const Storage &matches() const {
        return matches_;
    } // Sorted-position order: previous index or UINT_MAX,0,0,0.
    std::uint64_t resident_bytes() const;

  private:
    void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
    bool owns(sg_buffer) const;
    unsigned capacity_ = 0, metadata_id_ = 0;
    const Storage *input_keys_ = nullptr;
    const Storage *sorted_ = nullptr;
    bool prepared_ = false, validated_ = false;
    Primitives sorter_;
    Storage parameters_, control_, errors_, keys_, sort_meta_, history_keys_, history_sort_, history_meta_,
        history_, working_, matches_;
    std::array<sg_shader, 10> shaders_{};
    std::array<sg_pipeline, 10> pipelines_{};
};
} // namespace fidgets::physics::compute
