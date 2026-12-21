#pragma once
#include "primitives.hpp"

namespace fidgets::physics::compute {
// Reduce already validated SurfaceNarrowphase geometry, preferring the lowest authored
// face proxy within each rigid/mesh pair, independently of broadphase order. Mesh identity is proxy
// owner.xyz; owner.w is policy. Hash collisions are resolved by comparing full identities, never merged.
class SurfaceContactReduction {
  public:
    ~SurfaceContactReduction() { shutdown(); }
    bool setup(unsigned contacts, unsigned proxies, unsigned max_visits = 4096);
    void shutdown();
    const Storage &build(const Storage &contacts, const Storage &proxy_owners, const Storage &metadata);
    // {input contacts, retained contacts, sticky error, maximum bucket visits}.
    const Storage &diagnostics() const { return diagnostics_; }
    std::uint64_t resident_bytes() const;

  private:
    void dispatch(unsigned, std::initializer_list<sg_view>, unsigned);
    unsigned capacity_ = 0, proxies_ = 0, proxy_bits_ = 1;
    Storage keys_, keep_, control_, work_meta_, parameters_, output_, diagnostics_;
    Primitives work_;
    std::array<sg_shader, 7> shaders_{};
    std::array<sg_pipeline, 7> pipelines_{};
};
} // namespace fidgets::physics::compute
