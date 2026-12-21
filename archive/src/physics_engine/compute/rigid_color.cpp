#include "rigid_color.hpp"
#include "../../../shaders/rigid_color.glsl.h"
#include <algorithm>
#include <stdexcept>
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
#include <GL/gl.h>
#include <string_view>
#endif
namespace fidgets::physics::compute {
// Reciprocal-root lowering in the original tiled shader is driver-specific.
// Use the staged variant only where its rounding has been verified against it.
static const sg_shader_desc *contact_tile_shader(sg_backend backend) {
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
    if (backend == SG_BACKEND_GLCORE) {
        const auto *renderer = reinterpret_cast<const char *>(glGetString(GL_RENDERER));
        const auto *version = reinterpret_cast<const char *>(glGetString(GL_VERSION));
        if (renderer && version && std::string_view(renderer) == "NVIDIA GeForce RTX 5080/PCIe/SSE2" &&
            std::string_view(version) == "4.3.0 NVIDIA 595.99.02")
            return rigid_color_solve_tiles_staged_shader_desc(backend);
    }
#endif
    return rigid_color_solve_tiles_shader_desc(backend);
}

// Small independent stacks can run concurrently. An edge crossing the
// proposed cut extends the tile. Retain the original granularity for the
// pointer and multi-iteration kernels, which have different work per tile.
unsigned RigidColor::min_contact_range() const {
    return !pointer_tiles_ && iterations_per_dispatch_ == 1 ? 4u : 16u;
}
bool RigidColor::supports(unsigned n, unsigned j, unsigned c, unsigned colors) {
    // One 256-lane group processes up to two bodies per lane. 512 poses occupy
    // exactly 16 KiB of workgroup storage, the portable WebGPU minimum.
    return n > 0 && n <= 512 && j > 0 && c > 0 && colors > 0 && colors <= 64 &&
           18ull * j + 20ull * c + 7ull * n + 48 <= Primitives::max_capacity;
}
bool RigidColor::setup(unsigned n, unsigned j, unsigned c, unsigned colors, bool parallel_islands,
                       bool partition_contacts, bool pointer_tiles, unsigned iterations_per_dispatch,
                       bool resident_iterations, bool spread_contacts) {
    shutdown();
    if (!supports(n, j, c, colors) || (iterations_per_dispatch != 1 && iterations_per_dispatch != 2 &&
                                       iterations_per_dispatch != 4))
        return false;
    const unsigned js = 16, cs = js + 16 + 16 * j, jg = cs + 16 + 18 * c + 2 * n, cg = jg + n,
                   ja = cg + n, ca = ja + 2 * j, active = ca + 2 * c, total = active + 3 * n;
    std::vector<Record> records(total);
    records[0] = {n, j, c, parallel_islands ? 1u : 0u};
    partition_contacts_ = partition_contacts && n > 256;
    pointer_tiles_ = partition_contacts_ && pointer_tiles;
    iterations_per_dispatch_ = pointer_tiles_ ? 1 : iterations_per_dispatch;
    records[1] = {js, cs, jg, cg};
    records[2] = {ja, ca, colors, active};
    records[6] = {min_contact_range(), 0, 0, 0};
    std::vector<Record> identity(4 + 3 * n);
    identity[0] = {1, 1, 1, n};
    identity[1] = {0, 0, 0, 0};
    for (unsigned i = 0; i < n; ++i) identity[4 + n + i].x = i;
    if (!packed_.setup(total, "physics-state-rigid-color-packed", records.data(), true) ||
        !identity_.setup(identity.size(), "physics-state-rigid-color-identity", identity.data()) ||
        !island_errors_.setup(1 + n + unsigned(partition_contacts_), "physics-state-rigid-color-island-errors"))
        return false;
    const auto b = sg_query_backend();
    const sg_shader_desc *descs[] = {
        n <= 256 ? rigid_color_pack_small_shader_desc(b) : rigid_color_pack_shader_desc(b),
        rigid_color_solve_shader_desc(b), rigid_color_publish_shader_desc(b),
        rigid_color_prepare_shader_desc(b), rigid_color_refresh_shader_desc(b),
        rigid_color_pack_tiles_shader_desc(b), partition_contacts_ ? contact_tile_shader(b) : nullptr,
        rigid_color_tile_settings_shader_desc(b), rigid_color_solve_tiles_2_shader_desc(b),
        rigid_color_solve_tiles_4_shader_desc(b), rigid_color_solve_pointer_tiles_shader_desc(b)};
    const unsigned pipeline_count = !partition_contacts_ ? 5 : pointer_tiles_ ? 9
                                            : iterations_per_dispatch_ == 1 ? 8
                                            : iterations_per_dispatch_ == 2 ? 9 : 10;
    for (unsigned pipeline_index = 0; pipeline_index < pipeline_count; ++pipeline_index) {
        const unsigned k = pointer_tiles_ && pipeline_index == 8 ? 10 : pipeline_index;
        shaders_[k] = sg_make_shader(descs[k]);
        sg_pipeline_desc p{};
        p.compute = true;
        p.shader = shaders_[k];
        // Keep queue timing labels comparable across implementations.
        p.label = k == 6 ? rigid_color_solve_tiles_shader_desc(b)->label : descs[k]->label;
        pipelines_[k] = sg_make_pipeline(&p);
        if (sg_query_pipeline_state(pipelines_[k]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
    }
    // The resident kernel binds 13 storage buffers and keeps one workgroup
    // alive for the whole interval. Only native GL selects it.
    if (resident_iterations && n <= 256 && j == 1 && !partition_contacts_ && b == SG_BACKEND_GLCORE &&
        sg_query_limits().max_storage_buffer_bindings_per_stage >= 13) {
        const sg_shader_desc *desc = spread_contacts ? rigid_color_solve_resident_spread_shader_desc(b)
                                                     : rigid_color_solve_resident_shader_desc(b);
        shaders_[11] = sg_make_shader(desc);
        sg_pipeline_desc p{};
        p.compute = true;
        p.shader = shaders_[11];
        p.label = desc->label;
        pipelines_[11] = sg_make_pipeline(&p);
        if (sg_query_pipeline_state(pipelines_[11]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
        spread_contacts_ = spread_contacts;
    }
    parallel_islands_ = parallel_islands;
    return true;
}
void RigidColor::shutdown() {
    packed_.shutdown(); identity_.shutdown(); island_errors_.shutdown();
    parallel_islands_ = partition_contacts_ = pointer_tiles_ = spread_contacts_ = false;
    iterations_per_dispatch_ = 1;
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
void RigidColor::iterate(const Storage &js, const Storage &cs, const Storage &jg, const Storage &cg,
                         const Storage &ja, const Storage &ca, const Storage &poses, const Storage &target,
                         const Storage &properties, const Storage &step, const Storage &metadata,
                         const Storage &forces, const Storage &selected, const Storage *active, bool indirect, bool reuse_pack,
                         bool defer_publish, unsigned workgroup_iterations) {
    if (workgroup_iterations != 1 && workgroup_iterations != 2 && workgroup_iterations != 4)
        throw std::invalid_argument("Invalid rigid color workgroup iteration count");
    if (workgroup_iterations > iterations_per_dispatch_)
        throw std::invalid_argument("Rigid color workgroup iteration exceeds configured pipeline");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    sg_bindings b{};
    const bool tiles = uses_contact_tiles(active);
    // Pointer tiles retain fixed topology throughout an interval. Refresh only
    // their small mutable joint state; contact state is read live by the tile
    // solver, so it does not need copying into the fused pack.
    if (reuse_pack && (!tiles || pointer_tiles_)) {
        sg_apply_pipeline(pipelines_[4]);
        b.views[0] = js.view();
        b.views[1] = cs.view();
        b.views[2] = packed_.view();
        sg_apply_bindings(&b);
        const unsigned capacity = pointer_tiles_ ? (js.count() - 16) / 16
                                                 : std::max((js.count() - 16) / 16,
                                                            (cs.count() - 16 - 2 * properties.count()) / 18);
        sg_dispatch((capacity + 127) / 128, 1, 1);
    } else if (!reuse_pack) {
        sg_apply_pipeline(pipelines_[tiles ? 5 : 0]);
        b.views[0] = js.view();
        if (!tiles) b.views[1] = cs.view();
        b.views[2] = jg.view();
        b.views[3] = cg.view();
        b.views[4] = ja.view();
        b.views[5] = ca.view();
        b.views[6] = packed_.view();
        b.views[7] = active ? active->view() : identity_.view();
        sg_apply_bindings(&b);
        sg_dispatch((std::max({js.count(), tiles ? 0u : cs.count(), jg.count(), cg.count(), ja.count(), ca.count()}) + 127) /
                        128,
                    1, 1);
    }
    const bool islands = tiles || (active && parallel_islands_);
    if (islands && (!tiles || !reuse_pack)) {
        sg_apply_pipeline(pipelines_[tiles ? 7 : 3]);
        b = {}; b.views[0] = island_errors_.view(); b.views[1] = metadata.view();
        if (tiles) b.views[2] = step.view();
        sg_apply_bindings(&b); sg_dispatch(1, 1, 1);
    }
    const unsigned solve_pipeline = !tiles ? 1 : pointer_tiles_ ? 10 : workgroup_iterations == 1 ? 6 : workgroup_iterations == 2 ? 8 : 9;
    sg_apply_pipeline(pipelines_[solve_pipeline]);
    b = {};
    b.views[0] = poses.view();
    b.views[1] = target.view();
    b.views[2] = properties.view();
    b.views[4] = tiles ? cs.view() : step.view();
    b.views[5] = islands ? island_errors_.view() : metadata.view();
    b.views[6] = forces.view();
    b.views[7] = selected.view();
    b.views[3] = packed_.view();
    sg_apply_bindings(&b);
    if (active && indirect) {
        sg_dispatch_indirect(packed_.buffer(), 4 * sizeof(Record));
    } else {
        unsigned groups = 1;
        if (tiles) groups = (properties.count() + min_contact_range() - 1) / min_contact_range();
        else if (islands) groups = properties.count();
        sg_dispatch(groups, 1, 1);
    }
    if (islands && !(tiles && defer_publish)) {
        sg_apply_pipeline(pipelines_[2]);
        b = {}; b.views[0] = packed_.view(); b.views[1] = island_errors_.view(); b.views[2] = metadata.view();
        sg_apply_bindings(&b); sg_dispatch(1, 1, 1);
    }
    end_compute_pass();
}
void RigidColor::iterate_resident(const Storage &js, const Storage &cs, const Storage &jg, const Storage &cg,
                                  const Storage &ja, const Storage &ca, const Storage &poses, const Storage &target,
                                  const Storage &properties, const Storage &step, const Storage &metadata,
                                  const Storage &forces, const Storage &selected, const Storage &joint_errors,
                                  const Storage &contact_errors, unsigned iterations) {
    if (!resident())
        throw std::logic_error("Resident rigid color solve is not configured");
    if (!iterations || iterations > 256)
        throw std::invalid_argument("Invalid resident rigid color iteration count");
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    // Identical to the first iteration of iterate(): a full pack of the
    // full-domain identity order.
    sg_apply_pipeline(pipelines_[0]);
    sg_bindings b{};
    b.views[0] = js.view();
    b.views[1] = cs.view();
    b.views[2] = jg.view();
    b.views[3] = cg.view();
    b.views[4] = ja.view();
    b.views[5] = ca.view();
    b.views[6] = packed_.view();
    b.views[7] = identity_.view();
    sg_apply_bindings(&b);
    sg_dispatch((std::max({js.count(), cs.count(), jg.count(), cg.count(), ja.count(), ca.count()}) + 127) / 128, 1,
                1);
    sg_apply_pipeline(pipelines_[11]);
    b = {};
    b.views[0] = poses.view();
    b.views[1] = target.view();
    b.views[2] = properties.view();
    b.views[3] = packed_.view();
    b.views[4] = cs.view();
    b.views[5] = metadata.view();
    b.views[6] = forces.view();
    b.views[7] = selected.view();
    b.views[8] = step.view();
    b.views[9] = cs.view();
    b.views[10] = js.view();
    b.views[11] = joint_errors.view();
    b.views[12] = contact_errors.view();
    sg_apply_bindings(&b);
    const rc_resident_params_t params{{int(iterations), 0, 0, 0}};
    sg_apply_uniforms(UB_rc_resident_params, SG_RANGE(params));
    sg_dispatch(1, 1, 1);
    end_compute_pass();
}
} // namespace fidgets::physics::compute
