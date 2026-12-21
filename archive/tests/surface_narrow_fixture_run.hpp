#pragma once
bool surface_narrow_running = false;
SurfaceNarrowphase surface_narrowphase;
SurfaceKinematics surface_motion;
Storage sn_velocities, sn_forces;
SurfaceReactions surface_reactions;
SurfaceLoads surface_loads;
Storage sn_load_override;
std::vector<unsigned> sn_grain_samples, sn_elastic_samples;
SurfaceContactReduction surface_dem_reduce;
unsigned sn_raw_count = 0;
SurfaceDem surface_dem;
DemContacts surface_dem_law;
Storage sn_grain_motion, sn_dem_materials, sn_dem_settings, sn_identities, sn_node_identities;
SurfaceContactKeys surface_keys;
DemHistoryCache surface_history;
const Storage *sn_keys = nullptr;
std::vector<Record> sn_key_expected, sn_history_expected;
Storage sn_key_command, sn_key_baseline, sn_stability_override, sn_stability_motion;
sg_shader sn_key_shader{};
sg_pipeline sn_key_pipeline{};
std::vector<Record> sn_dem_expected;
std::vector<Record> sn_motion_expected;
const Storage *sn_motion = nullptr;
ColliderBounds surface_bounds;
Broadphase surface_broadphase;
Storage sn_proxies, sn_geometry, sn_state, sn_previous, sn_pairs, sn_filters, sn_meta, sn_stats, sn_command;
sg_shader sn_restore_shader{};
sg_pipeline sn_restore_pipeline{};
fidgets::tests::SurfaceNarrowCase sn_data;
std::vector<Record> sn_expected;
const Storage *sn_contacts = nullptr;
#include "surface_dem_step_fixture.hpp"
void cleanup_surface_narrow() {
    cleanup_surface_step_fixture();
    surface_narrowphase.shutdown();
    surface_motion.shutdown();
    sn_velocities.shutdown();
    sn_forces.shutdown();
    surface_reactions.shutdown();
    surface_loads.shutdown();
    sn_load_override.shutdown();
    surface_dem_reduce.shutdown();
    surface_dem.shutdown();
    surface_dem_law.shutdown();
    sn_key_command.shutdown();
    sn_stability_override.shutdown();
    sn_stability_motion.shutdown();
    sn_key_baseline.shutdown();
    if (sn_key_pipeline.id)
        sg_destroy_pipeline(sn_key_pipeline);
    if (sn_key_shader.id)
        sg_destroy_shader(sn_key_shader);
    sn_key_pipeline = {};
    sn_key_shader = {};
    surface_keys.shutdown();
    surface_history.shutdown();
    sn_keys = nullptr;
    sn_identities.shutdown();
    sn_node_identities.shutdown();
    for (auto *s : {&sn_grain_motion, &sn_dem_materials, &sn_dem_settings})
        s->shutdown();
    sn_motion = nullptr;
    surface_bounds.shutdown();
    surface_broadphase.shutdown();
    for (auto *s : {&sn_proxies, &sn_geometry, &sn_state, &sn_previous, &sn_pairs, &sn_filters, &sn_meta,
                    &sn_stats, &sn_command})
        s->shutdown();
    if (sn_restore_pipeline.id)
        sg_destroy_pipeline(sn_restore_pipeline);
    if (sn_restore_shader.id)
        sg_destroy_shader(sn_restore_shader);
    sn_restore_pipeline = {};
    sn_restore_shader = {};
    sn_contacts = nullptr;
}
void run_surface_narrow() {
    cleanup_surface_narrow();
    sn_data = fidgets::tests::surface_narrow_case(test_case);
    if (test_case == 76 && operation)
        sn_data.key_error = 4;
    const auto &f = sn_data;
    setup_surface_step_fixture(f);
    require(surface_narrowphase.setup(f.config), "surface narrowphase setup");
    require(surface_motion.setup(f.config.sample_capacity, f.config.contact_capacity),
            "Surface motion setup");
    require(surface_reactions.setup(f.config.sample_capacity, f.config.contact_capacity),
            "Surface reactions setup");
    sn_grain_samples.clear();
    sn_elastic_samples.clear();
    if (f.dem_case) {
        // Reverse the solver slots to ensure this is a gather, not a prefix copy.
        for (unsigned i = f.config.sample_capacity; i-- > 0;)
            (i % 4 == 0 ? sn_grain_samples : sn_elastic_samples).push_back(i);
        sn_grain_samples.push_back(UINT32_MAX);
        sn_elastic_samples.push_back(UINT32_MAX);
        require(surface_loads.setup(f.config.sample_capacity, sn_grain_samples, sn_elastic_samples),
                "Surface loads setup");
    }
    if (f.load_error) {
        std::vector<Record> bad(f.config.sample_capacity);
        if (f.dem_case == 86)
            bad[0].w = 0x3f800000u; // Grain reserved force word.
        if (f.dem_case == 87)
            bad[1].x = 0x7fc00011u; // Node force, later workgroup.
        if (f.dem_case == 88)
            bad[1].x = 0x3f800000u; // Nodal torque cannot be discarded.
        if (f.dem_case == 89)
            bad[0].x = 0xbf800000u; // Negative stiffness.
        require(sn_load_override.setup(bad.size(), "physics-state-fixture-surface-load-override", bad.data()),
                "Surface invalid load fixture");
    }
    std::vector<Record> forces(f.config.contact_capacity,
                               fidgets::tests::pack(f.motion_case == 55
                                                        ? std::array<float, 4>{0, 0, 0, 0}
                                                        : std::array<float, 4>{1.25f, -.75f, 2.f, 0}));
    if (f.reaction_error)
        forces[128].x = f.motion_case == 53 ? 0x7fc00011u : 0x7f800000u;
    require(sn_forces.setup(forces.size(), "physics-state-fixture-surface-forces", forces.data()),
            "Surface forces");
    std::vector<Record> velocities(f.config.sample_capacity);
    for (unsigned i = 0; i < velocities.size(); i++) {
        const auto p = fidgets::tests::unpack(f.current[i]);
        auto v = fidgets::avbd::cross(fidgets::avbd::float3{.2f, -.3f, .4f},
                                      fidgets::avbd::float3{p[0], p[1], p[2]}) +
                 fidgets::avbd::float3{1, .1f * float(i % 4), -.05f * float(i % 3)};
        if (f.motion_case == 51)
            v = {1, -2, .5f};
        if (f.motion_case == 52)
            v = fidgets::avbd::cross(fidgets::avbd::float3{.2f, -.3f, .4f},
                                     fidgets::avbd::float3{p[0], p[1], p[2]}) +
                fidgets::avbd::float3{1, -2, .5f};
        if (f.dem_case == 58)
            v = {};
        velocities[i] = fidgets::tests::pack({v.x, v.y, v.z,
                                              f.motion_case == 51 ? 0.f
                                              : i % 4 == 1        ? 0.f
                                                                  : 1.f / (1 + i % 3)});
    }
    std::vector<Record> grains(2 * f.config.sample_capacity), dem_materials(2 * f.config.proxy_capacity);
    if (f.dem_case) {
        require(
            surface_dem.setup(f.config.sample_capacity, f.config.proxy_capacity, f.config.contact_capacity),
            "Surface DEM setup");
        require(surface_dem_reduce.setup(f.config.contact_capacity, f.config.proxy_capacity,
                                         f.reduce_error ? 1 : 4096),
                "Surface DEM reduction setup");
        require(surface_dem_law.setup(f.config.contact_capacity), "Surface DEM law setup");
        require(
            surface_keys.setup(f.config.sample_capacity, f.config.proxy_capacity, f.config.contact_capacity),
            "Surface key setup");
        require(surface_history.setup(f.config.contact_capacity), "Surface history setup");
        if (f.dem_case >= 74 && f.dem_case <= 76) {
            require(sn_key_baseline.setup(2 * f.config.contact_capacity,
                                          "physics-state-fixture-surface-key-baseline"),
                    "Key history baseline");
            const Record command{f.dem_case - 73, 0, 0, 0};
            require(sn_key_command.setup(1, "physics-state-fixture-surface-key-command", &command),
                    "Key edit command");
            sn_key_shader = sg_make_shader(surface_key_edit_shader_desc(sg_query_backend()));
            require(sg_query_shader_state(sn_key_shader) == SG_RESOURCESTATE_VALID, "Key fixture shader");
            sg_pipeline_desc p{};
            p.compute = true;
            p.shader = sn_key_shader;
            p.label = "surface-key-edit";
            sn_key_pipeline = sg_make_pipeline(&p);
            require(sg_query_pipeline_state(sn_key_pipeline) == SG_RESOURCESTATE_VALID,
                    "Key fixture pipeline");
        }
        std::vector<Record> identities(f.config.proxy_capacity), nodes(f.config.sample_capacity);
        for (unsigned i = 0; i < f.config.proxy_capacity; ++i)
            identities[i] = i % 2 ? Record{7, 9, 2, 1} : Record{500 + i / 2, 3, 0, 1};
        for (unsigned i = 0; i < f.config.sample_capacity; ++i)
            nodes[i] = {f.config.sample_capacity - 1 - i, 7, 9, 1};
        if (f.dem_case == 79) {
            for (unsigned i = 1; i < f.count; i += 2)
                identities[2 * i + 1].x = 8;
            for (unsigned k = 5; k < 8; ++k)
                nodes[k].y = 8;
        }
        if (f.dem_case == 66)
            nodes[f.samples - 1].w = 0;
        if (f.dem_case == 67)
            nodes[f.samples - 1].x = nodes[f.samples - 2].x;
        if (f.dem_case == 68)
            identities[f.proxies - 2].y = 0;
        if (f.dem_case == 69)
            nodes[f.samples - 1].z = 10;
        require(sn_identities.setup(identities.size(), "physics-state-fixture-surface-identities",
                                    identities.data()),
                "Surface identities");
        require(sn_node_identities.setup(nodes.size(), "physics-state-fixture-surface-node-identities",
                                         nodes.data()),
                "Surface node identities");
        for (unsigned i = 0; i < f.config.sample_capacity; ++i) {
            auto v = fidgets::tests::unpack(velocities[i]);
            grains[2 * i] = fidgets::tests::pack({v[0], v[1], v[2], 1.f / (2 + i % 3)});
            grains[2 * i + 1] = fidgets::tests::pack(
                f.dem_case == 58 ? std::array<float, 4>{0, 0, 0, 10.f / (2 + i % 3)}
                                 : std::array<float, 4>{.3f, -.2f, .5f, 10.f / (2 + i % 3)});
        }
        for (unsigned i = 0; i < f.config.proxy_capacity; ++i) {
            dem_materials[2 * i] = fidgets::tests::pack({100.f, 40.f, 2.f, 1.f});
            dem_materials[2 * i + 1] = fidgets::tests::pack({f.dem_case == 57 && i % 2 ? 0.f
                                                             : i % 2                   ? .4f
                                                                                       : .9f,
                                                             0, 0, 0});
        }
        const unsigned last = 4 * (f.count - 1);
        if (f.dem_case == 59)
            grains[2 * last + 1].x = 0x7fc00011u;
        if (f.dem_case == 60)
            grains[2 * last + 1].w = 0xbf800000u;
        if (f.dem_case == 61)
            dem_materials[2 * (f.proxies - 1) + 1].x = 0xbf800000u;
        if (f.dem_case == 62)
            grains[2 * last + 1].z = fidgets::tests::pack({2000, 0, 0, 0}).x;
        if (f.dem_case == 63)
            grains[2 * last + 1].w = fidgets::tests::pack({3e38f, 0, 0, 0}).x;
        require(
            sn_grain_motion.setup(grains.size(), "physics-state-fixture-surface-grain-motion", grains.data()),
            "Surface grain motion");
        require(sn_dem_materials.setup(dem_materials.size(), "physics-state-fixture-surface-dem-materials",
                                       dem_materials.data()),
                "Surface DEM materials");
        const auto settings = fidgets::tests::pack({.001f, 0, 0, 0});
        require(sn_dem_settings.setup(1, "physics-state-fixture-surface-dem-settings", &settings),
                "Surface DEM settings");
    }
    if (f.stability_error) {
        auto bounds = std::vector<Record>(f.config.contact_capacity, fidgets::tests::pack({1, 2, 0, 0}));
        auto motion = velocities;
        if (f.dem_case == 82)
            bounds[128].x = 0xbf800000u;
        if (f.dem_case == 83)
            motion[f.samples - 1].w = 0x7fc00011u;
        if (f.dem_case == 84)
            bounds[128].w = 0x3f800000u;
        require(sn_stability_override.setup(bounds.size(), "physics-state-fixture-surface-stability-override",
                                            bounds.data()),
                "Stability override");
        require(sn_stability_motion.setup(motion.size(), "physics-state-fixture-surface-stability-motion",
                                          motion.data()),
                "Stability motion override");
    }
    auto gpu_velocities = velocities;
    if (f.motion_case == 48)
        gpu_velocities[f.samples - 1].x = 0x7fc00011u;
    if (f.motion_case == 49)
        gpu_velocities[f.samples - 1].w = 0xbf800000u;
    if (f.motion_case == 50)
        gpu_velocities[f.samples - 1].w = 0x7f800000u;
    require(sn_velocities.setup(velocities.size(), "physics-state-fixture-surface-velocities",
                                gpu_velocities.data()),
            "Surface sample velocities");
    if (operation == 2 && !f.error) {
        require(surface_bounds.setup({f.config.proxy_capacity, f.config.sample_capacity}),
                "surface bounds setup");
        require(surface_broadphase.setup({f.config.proxy_capacity, f.config.pair_capacity, 4096}),
                "surface broadphase setup");
    }
    require(sn_proxies.setup(f.descriptions.size(), "physics-state-fixture-surface-proxies",
                             f.descriptions.data()),
            "surface proxies");
    require(sn_geometry.setup(f.geometry.size(), "physics-state-fixture-surface-geometry", f.geometry.data()),
            "surface geometry");
    require(sn_state.setup(f.current.size(), "physics-state-fixture-surface-state", f.current.data()),
            "surface state");
    require(sn_previous.setup(f.current.size(), "physics-state-fixture-surface-previous", f.current.data()),
            "surface previous");
    require(sn_pairs.setup(f.pairs.size(), "physics-state-fixture-surface-pairs", f.pairs.data()),
            "surface pairs");
    require(sn_filters.setup(f.filters.size(), "physics-state-fixture-surface-filters", f.filters.data()),
            "surface filters");
    const Record meta{f.proxies, f.count, f.initial_error, f.samples}, command{f.movement, 0, 0, 0}, zero{};
    require(sn_meta.setup(1, "physics-state-fixture-surface-meta", &meta), "surface metadata");
    require(sn_stats.setup(1, "physics-state-fixture-surface-stats", &zero), "surface stats");
    require(sn_command.setup(1, "physics-state-fixture-surface-command", &command), "surface command");
    sn_restore_shader = sg_make_shader(surface_narrow_restore_shader_desc(sg_query_backend()));
    require(sg_query_shader_state(sn_restore_shader) == SG_RESOURCESTATE_VALID, "surface fixture shader");
    sg_pipeline_desc desc{};
    desc.compute = true;
    desc.shader = sn_restore_shader;
    desc.label = "surface-narrow-fixture-restore";
    sn_restore_pipeline = sg_make_pipeline(&desc);
    require(sg_query_pipeline_state(sn_restore_pipeline) == SG_RESOURCESTATE_VALID,
            "surface fixture pipeline");
    sn_expected = fidgets::tests::surface_narrow_reference(f, operation != 0);
    sn_raw_count = sn_expected.size() / 6;
    if (f.dem_case) {
        std::vector<Record> reduced;
        for (unsigned i = 0; i < sn_raw_count; ++i) {
            const auto id = sn_expected[6 * i];
            const unsigned domain = f.dem_case == 79 && ((id.y / 2) % 2) ? 8 : 7;
            auto p = fidgets::tests::unpack(sn_expected[6 * i + 5]),
                 n = fidgets::tests::unpack(sn_expected[6 * i + 3]);
            bool duplicate = false;
            for (unsigned j = 0; j < reduced.size() / 6; ++j) {
                const auto old = reduced[6 * j];
                if (old.x != id.x || (f.dem_case == 79 && ((old.y / 2) % 2) ? 8u : 7u) != domain)
                    continue;
                auto q = fidgets::tests::unpack(reduced[6 * j + 5]),
                     m = fidgets::tests::unpack(reduced[6 * j + 3]);
                double distance = 0, dot = 0;
                for (unsigned k = 0; k < 3; ++k) {
                    distance += double(p[k] - q[k]) * (p[k] - q[k]);
                    dot += double(n[k]) * m[k];
                }
                if (distance < 1e-12 && dot > .99999) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate)
                reduced.insert(reduced.end(), sn_expected.begin() + 6 * i, sn_expected.begin() + 6 * i + 6);
        }
        sn_expected = std::move(reduced);
    }
    sn_motion_expected.clear();
    auto current = f.current;
    if (operation && f.movement == 2) {
        auto p = fidgets::tests::unpack(current[3]);
        p[2] += .2f;
        current[3] = fidgets::tests::pack(p);
    }
    for (unsigned i = 0; i < sn_expected.size() / 6; i++) {
        const auto ids = sn_expected[6 * i + 1];
        const unsigned indices[] = {ids.y, ids.z, ids.w};
        const auto weights = fidgets::tests::unpack(sn_expected[6 * i + 2]);
        std::array<fidgets::avbd::float3, 3> p, v;
        fidgets::avbd::float3 velocity{};
        float response = 0;
        for (unsigned k = 0; k < 3; k++) {
            auto pos = fidgets::tests::unpack(current[indices[k]]),
                 m = fidgets::tests::unpack(velocities[indices[k]]);
            p[k] = {pos[0], pos[1], pos[2]};
            v[k] = {m[0], m[1], m[2]};
            velocity += v[k] * weights[k];
            response += weights[k] * weights[k] * m[3];
        }
        const auto spin = fidgets::physics::triangle_angular_velocity(p, v);
        sn_motion_expected.push_back(fidgets::tests::pack({velocity.x, velocity.y, velocity.z, response}));
        sn_motion_expected.push_back(fidgets::tests::pack({spin.x, spin.y, spin.z, 0}));
    }
    sn_key_expected.assign(3 * (sn_expected.size() / 6), {});
    sn_history_expected.assign(2 * (sn_expected.size() / 6), {});
    sn_dem_expected.assign(6 * (sn_expected.size() / 6), {});
    if (f.dem_case && !f.dem_error) {
        using namespace fidgets::physics;
        using fidgets::avbd::float3;
        for (unsigned i = 0; i < sn_expected.size() / 6; ++i) {
            auto ids = sn_expected[6 * i + 1];
            auto center = fidgets::tests::unpack(current[ids.x]),
                 point = fidgets::tests::unpack(sn_expected[6 * i + 5]);
            auto n = fidgets::tests::unpack(sn_expected[6 * i + 3]),
                 weights = fidgets::tests::unpack(sn_expected[6 * i + 2]);
            auto v = fidgets::tests::unpack(grains[2 * ids.x]),
                 w = fidgets::tests::unpack(grains[2 * ids.x + 1]);
            auto sv = fidgets::tests::unpack(sn_motion_expected[2 * i]),
                 sw = fidgets::tests::unpack(sn_motion_expected[2 * i + 1]);
            const float3 arm{point[0] - center[0], point[1] - center[1], point[2] - center[2]},
                normal{n[0], n[1], n[2]};
            const auto relative = float3{v[0], v[1], v[2]} +
                                  fidgets::avbd::cross(float3{w[0], w[1], w[2]}, arm) -
                                  float3{sv[0], sv[1], sv[2]};
            const float twist =
                .5f * fidgets::avbd::dot(float3{w[0] + sw[0], w[1] + sw[1], w[2] + sw[2]}, normal);
            const float overlap = std::max(0.f, -weights[3]);
            const float response = overlap > 0 ? v[3] + fidgets::avbd::lengthSq(arm) * w[3] + sv[3] : 0;
            DemMaterial material{100, 40, 2, 1, f.dem_case == 57 ? 0.f : .6f};
            DemResponse result;
            DemHistory history;
            for (unsigned step = 0; step <= operation; ++step) {
                if (f.dem_case == 76 && step > 0)
                    break;
                if (f.dem_case >= 74 && f.dem_case <= 75 && step == 1)
                    history = {};
                result = evaluate_dem_contact(material, {normal, relative, overlap, twist}, history, .001f);
                history = result.history;
            }
            sn_history_expected[2 * i] =
                fidgets::tests::pack({history.normal.x, history.normal.y, history.normal.z, 0});
            sn_history_expected[2 * i].w = history.active ? 1u : 0u;
            sn_history_expected[2 * i + 1] = fidgets::tests::pack(
                {history.displacement.x, history.displacement.y, history.displacement.z, 0});
            std::array<unsigned, 3> sample_ids{ids.y, ids.z, ids.w};
            std::vector<unsigned> feature;
            for (unsigned k = 0; k < 3; ++k)
                if (weights[k] > 1e-6f)
                    feature.push_back(f.config.sample_capacity - 1 - sample_ids[k]);
            std::sort(feature.begin(), feature.end());
            unsigned side = 0;
            if (feature.size() == 3) {
                std::array<float3, 3> p;
                for (unsigned k = 0; k < 3; ++k) {
                    auto v = fidgets::tests::unpack(current[f.config.sample_capacity - 1 - feature[k]]);
                    p[k] = {v[0], v[1], v[2]};
                }
                side = fidgets::avbd::dot(fidgets::avbd::cross(p[1] - p[0], p[2] - p[0]), normal) < 0;
            }
            feature.resize(3, 0xffffffffu);
            sn_key_expected[3 * i] = {500 + sn_expected[6 * i].x / 2, f.dem_case == 74 && operation ? 4u : 3u,
                                      2, 7};
            if (f.dem_case == 79 && ((sn_expected[6 * i].y / 2) % 2))
                sn_key_expected[3 * i].w = 8;
            sn_key_expected[3 * i + 1] = {f.dem_case == 75 && operation ? 10u : 9u, feature[0], feature[1],
                                          feature[2]};
            sn_key_expected[3 * i + 2] = {side, 0, 0, 0};
            sn_dem_expected[6 * i] = fidgets::tests::pack({normal.x, normal.y, normal.z, overlap});
            sn_dem_expected[6 * i + 1] = fidgets::tests::pack({relative.x, relative.y, relative.z, twist});
            sn_dem_expected[6 * i + 2] = fidgets::tests::pack({100, 40, 2, 1});
            sn_dem_expected[6 * i + 3] = fidgets::tests::pack({material.friction, 0, 0, 0});
            sn_dem_expected[6 * i + 4] = fidgets::tests::pack({100 * response, 2 * response, 0, 0});
            sn_dem_expected[6 * i + 5] =
                fidgets::tests::pack({result.force.x, result.force.y, result.force.z, result.normal_force});
        }
    }
#if defined(__EMSCRIPTEN__)
    EM_ASM(
        {
            window.computeSurfaceKeyExpected = Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $1 * 4));
            window.computeSurfaceHistoryExpected =
                Array.from(HEAPU32.subarray($2 >>> 2, ($2 >>> 2) + $3 * 4));
        },
        sn_key_expected.data(), sn_key_expected.size(), sn_history_expected.data(),
        sn_history_expected.size());
#endif
#if defined(__EMSCRIPTEN__)
    EM_ASM(
        { window.computeSurfaceDemExpected = Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $1 * 4)); },
        sn_dem_expected.data(), sn_dem_expected.size());
#endif
#if defined(__EMSCRIPTEN__)
    EM_ASM(
        {
            window.computeSurfaceMotionExpected = Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $1 * 4));
        },
        sn_motion_expected.data(), sn_motion_expected.size());
#endif

    const auto before = fidgets::tests::surface_narrow_reference(f, false);
    if (test_case == 0 && operation == 0) {
        SurfaceNarrowphase bad;
        require(!bad.setup({0, 1, 1, 1}) && !bad.setup({1, 0, 1, 1}) && !bad.setup({1, 1, 0, 1}) &&
                    !bad.setup({1, 1, 1, Primitives::max_capacity / 6 + 1}),
                "surface invalid capacities");
    }
    bool rejected = false;
    try {
        surface_narrowphase.build(sn_proxies, sn_geometry, sn_state, sn_pairs,
                                  surface_narrowphase.diagnostics());
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "surface workspace alias rejected");
#if defined(__EMSCRIPTEN__)
    EM_ASM(
        {
            window.computeSurfaceExpected = Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $1 * 4));
            window.computeSurfaceConfig = ({
                proxies : $2,
                samples : $3,
                pairs : $4,
                error : $5,
                capacity : $6,
                before : $7,
                motionError : $8,
                reactionError : $9,
                demCase : $10,
                demError : $11,
                keyError : $12,
                reduceError : $13,
                rawCount : $14,
                stabilityError : $15
            });
            window.__computeAudit.begin();
        },
        sn_expected.data(), sn_expected.size(), f.proxies, f.samples, f.count, f.error,
        f.config.contact_capacity, before.size() / 6, f.motion_error, f.reaction_error, f.dem_case,
        f.dem_error, f.key_error, f.reduce_error, sn_raw_count, f.stability_error);
    EM_ASM({ window.computeSurfaceConfig.loadError = $0; }, f.load_error);
#endif
    sn_contacts = &surface_narrowphase.build(sn_proxies, sn_geometry, sn_state, sn_pairs, sn_meta);
    if (!f.motion_error || !operation)
        sn_motion = &surface_motion.evaluate(*sn_contacts, sn_state, sn_velocities, sn_meta);
    if (!f.reaction_error && !f.motion_error)
        surface_reactions.evaluate(*sn_contacts, sn_state, sn_forces, sn_meta);
    if (operation) {
        sg_pass pass{};
        pass.compute = true;
        sg_begin_pass(&pass);
        sg_apply_pipeline(sn_restore_pipeline);
        sg_bindings bindings{};
        bindings.views[0] = sn_meta.view();
        bindings.views[1] = surface_narrowphase.diagnostics().view();
        bindings.views[2] = sn_state.view();
        bindings.views[3] = sn_stats.view();
        bindings.views[4] = sn_command.view();
        sg_apply_bindings(&bindings);
        sg_dispatch(1, 1, 1);
        sg_end_pass();
        const Storage *pairs = &sn_pairs;
        if (operation == 2 && !f.error) {
            const auto bounds = surface_bounds.build(sn_proxies, sn_geometry, sn_state, sn_previous, sn_meta);
            pairs = &surface_broadphase.build(bounds.minimum, bounds.maximum, sn_filters, sn_meta);
        }
        auto &again = surface_narrowphase.build(sn_proxies, sn_geometry, sn_state, *pairs, sn_meta);
        require(again.buffer().id == sn_contacts->buffer().id, "surface output stays allocated");
        const auto &motion = surface_motion.evaluate(again, sn_state, sn_velocities, sn_meta);
        require(!sn_motion || motion.buffer().id == sn_motion->buffer().id,
                "Surface motion remains allocated");
        sn_motion = &motion;
    }
    if (f.dem_case) {
        sn_contacts = &surface_dem_reduce.build(*sn_contacts, sn_identities, sn_meta);
        sn_motion = &surface_motion.evaluate(*sn_contacts, sn_state, sn_velocities, sn_meta);
        sn_keys = &surface_keys.evaluate(*sn_contacts, sn_state, sn_identities, sn_node_identities, sn_meta);
        surface_dem.evaluate(*sn_contacts, sn_state, sn_grain_motion, *sn_motion, sn_dem_materials, sn_meta);
        for (unsigned step = 0; step <= operation; ++step) {
            if (f.dem_case >= 74 && f.dem_case <= 76 && step == 1) {
                sg_pass p{};
                p.compute = true;
                sg_begin_pass(&p);
                sg_apply_pipeline(sn_key_pipeline);
                sg_bindings b{};
                b.views[0] = sn_identities.view();
                b.views[1] = sn_node_identities.view();
                b.views[2] = sn_key_command.view();
                b.views[3] = surface_history.history().view();
                b.views[4] = sn_key_baseline.view();
                sg_apply_bindings(&b);
                sg_dispatch((std::max(f.config.sample_capacity, 2 * f.config.contact_capacity) + 127) / 128,
                            1, 1);
                sg_end_pass();
                sn_keys = &surface_keys.evaluate(*sn_contacts, sn_state, sn_identities, sn_node_identities,
                                                 sn_meta);
                surface_dem.merge_errors(sn_meta);
            }
            surface_history.prepare(*sn_keys, surface_dem.metadata());
            surface_dem_law.evaluate({surface_dem.kinematics(), surface_dem.materials(),
                                      surface_history.working(), sn_dem_settings, surface_dem.metadata()});
            surface_dem_law.commit(surface_history.working(), surface_dem.metadata());
            surface_dem.merge_errors(sn_meta);
            const bool bounds_enabled = !(f.dem_case == 85 && step > 0);
            surface_reactions.evaluate(
                *sn_contacts, sn_state, surface_dem_law.forces(), sn_meta,
                bounds_enabled ? (f.stability_error ? &sn_stability_override : &surface_dem.response())
                               : nullptr,
                bounds_enabled ? (f.stability_error ? &sn_stability_motion : &sn_velocities) : nullptr);
            surface_dem.merge_errors(sn_meta);
            surface_loads.evaluate(
                f.dem_case == 86 || f.dem_case == 87 ? sn_load_override : surface_reactions.owner_forces(),
                f.dem_case == 88 ? sn_load_override : surface_reactions.owner_torques(),
                f.dem_case == 89 ? sn_load_override : surface_reactions.owner_stability(), sn_meta);
            surface_dem.merge_errors(sn_meta);
            surface_history.validate(surface_dem.metadata());
            surface_dem.merge_errors(sn_meta);
            surface_history.commit(surface_dem.metadata());
        }
    } else
        surface_reactions.evaluate(*sn_contacts, sn_state, sn_forces, sn_meta);
    run_surface_step_fixture();
}
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
void check_surface_narrow() {
    check_surface_step_fixture();
    const auto &f = sn_data;
    const auto m = read(sn_meta)[0], d = read(surface_narrowphase.diagnostics())[0];
    const unsigned count = sn_expected.size() / 6, error = f.error | f.motion_error | f.reaction_error |
                                                           f.dem_error | f.key_error | f.reduce_error |
                                                           f.stability_error | f.load_error;
    if (m.z != error || m.y != (error ? 0 : count))
        std::fprintf(stderr, "surface count=%u expected=%u error=%u expected=%u\n", m.y, count, m.z, f.error);
    require(m.x == f.proxies && m.w == f.samples && m.z == error && d.z == f.error,
            "surface narrow acceptance metadata");
    require(m.y == (error ? 0 : count), "surface contact count matches CPU");
    require(d.y == f.config.contact_capacity &&
                d.x == ((!f.error || (f.error == 512 && operation == 0)) ? sn_raw_count : 0),
            "surface required pool capacity");
    require(d.w == f.count || (operation == 2 && !f.error && d.w < f.count),
            "resident surface candidate count");
    const auto reaction_meta = read(surface_reactions.metadata())[0];
    const unsigned reaction_error = f.load_error && operation == 0 ? 0 : error;
    require(reaction_meta.x == 4 * f.config.contact_capacity &&
                reaction_meta.y == (reaction_error ? 0 : 4 * count) && reaction_meta.z == reaction_error &&
                reaction_meta.w == 0,
            "Surface reaction shared gate");
    if (f.dem_case) {
        const auto rd = read(surface_dem_reduce.diagnostics())[0];
        require(rd.x == sn_raw_count && rd.y == (f.reduce_error ? 0 : count) && rd.z == f.reduce_error,
                "Surface duplicate reduction diagnostics");
    }
    if (!f.error && !f.reduce_error) {
        const auto actual = read(*sn_contacts);
        const auto state = read(sn_state);
        const auto motion = read(*sn_motion);
        const auto keys = read(surface_reactions.keys()), linear = read(surface_reactions.linear()),
                   angular = read(surface_reactions.angular());
        std::vector<fidgets::avbd::float3> owner_forces(f.config.sample_capacity),
            owner_torques(f.config.sample_capacity), owner_stability(f.config.sample_capacity);
        const auto sample_motion = read(sn_velocities);
        std::vector<bool> matched(count);

        std::vector<Record> dem_kin, dem_mat, dem_response, dem_forces, contact_keys, contact_history;
        if (f.dem_case) {
            const auto dm = read(surface_dem.metadata())[0];
            require(dm.x == f.config.contact_capacity && dm.y == m.y && dm.z == error && dm.w == 0,
                    "Surface DEM shared gate");
            contact_keys = read(*sn_keys);
            contact_history = read(surface_history.history());
            if (f.dem_case == 76 && operation) {
                const auto baseline = read(sn_key_baseline);
                require(std::memcmp(baseline.data(), contact_history.data(),
                                    baseline.size() * sizeof(Record)) == 0,
                        "Late invalid key preserves history bitwise");
            }
            const auto hm = read(surface_history.history_metadata())[0];
            require(hm.x == (error && !(f.dem_case == 76 && operation) ? 0 : count),
                    "Surface history publishes only accepted contacts");
            if (!error) {
                const auto matches = read(surface_history.matches());
                for (unsigned i = 0; i < count; ++i)
                    require((matches[i].x != 0xffffffffu) ==
                                (operation > 0 && !(f.dem_case >= 74 && f.dem_case <= 75 && operation == 1)),
                            "Surface friction history retained across steps");
            }
            dem_kin = read(surface_dem.kinematics());
            dem_mat = read(surface_dem.materials());
            dem_response = read(surface_dem.response());
            dem_forces = read(surface_dem_law.forces());
        }
        std::vector<std::vector<unsigned>> groups(f.config.proxy_capacity);
        for (unsigned i = 0; i < count; ++i)
            groups[sn_expected[6 * i].x].push_back(i);
        for (unsigned i = 0; i < count; ++i) {
            const auto id = actual[6 * i];
            require(id.x < f.proxies && id.y < f.proxies, "surface proxy identities");
            const auto geometry = fidgets::tests::unpack(f.geometry[id.x]);
            const float scale = std::max({geometry[0], geometry[1], geometry[2], 1e-6f});
            bool found = false;
            for (auto j : groups[id.x]) {
                if (matched[j] || id.y != sn_expected[6 * j].y || id.z != sn_expected[6 * j].z ||
                    id.w != sn_expected[6 * j].w)
                    continue;
                bool equal = true;
                const auto ai = actual[6 * i + 1], ri = sn_expected[6 * j + 1];
                equal &= ai.x == ri.x && ai.y == ri.y && ai.z == ri.z && ai.w == ri.w;
                for (unsigned r = 2; r < 6; ++r) {
                    auto got = fidgets::tests::unpack(actual[6 * i + r]),
                         ref = fidgets::tests::unpack(sn_expected[6 * j + r]);
                    for (unsigned k = 0; k < 4; ++k) {
                        if (r == 4 && k == 3) {
                            equal &= actual[6 * i + r].w == 1;
                            continue;
                        }
                        const bool dimensioned = r == 4 || (r == 2 && k == 3) || (r == 3 && k == 3);
                        const float tolerance = r == 5 ? 3e-4f * scale + 4e-6f * std::abs(ref[k])
                                                       : 3e-4f * (dimensioned ? scale : 1.f);
                        equal &= std::isfinite(got[k]) && std::abs(got[k] - ref[k]) <= tolerance;
                    }
                }
                if (equal) {
                    found = true;
                    if (!f.motion_error)
                        for (unsigned r = 0; r < 2; r++) {
                            auto a = fidgets::tests::unpack(motion[2 * i + r]),
                                 b = fidgets::tests::unpack(sn_motion_expected[2 * j + r]);
                            for (unsigned k = 0; k < 4; k++)
                                require(std::isfinite(a[k]) &&
                                            std::abs(a[k] - b[k]) < .002f + .0002f * std::abs(b[k]),
                                        "Surface velocity/spin/response matches CPU");
                        }

                    if (f.dem_case == 76 && operation) {
                        for (unsigned r = 0; r < 2; ++r) {
                            const auto a = fidgets::tests::unpack(contact_history[2 * i + r]),
                                       b = fidgets::tests::unpack(sn_history_expected[2 * j + r]);
                            for (unsigned k = 0; k < 4; ++k)
                                require(std::isfinite(a[k]) &&
                                            std::abs(a[k] - b[k]) < 1e-5f + .0002f * std::abs(b[k]),
                                        "Late invalid key preserves accepted history");
                        }
                    }
                    if (f.dem_case && !error) {
                        for (unsigned r = 0; r < 3; ++r) {
                            const auto a = contact_keys[3 * i + r], b = sn_key_expected[3 * j + r];
                            require(a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w,
                                    "Canonical generation-aware surface key");
                        }
                        for (unsigned r = 0; r < 2; ++r) {
                            auto a = fidgets::tests::unpack(contact_history[2 * i + r]),
                                 b = fidgets::tests::unpack(sn_history_expected[2 * j + r]);
                            for (unsigned k = 0; k < 4; ++k) {
                                if (r == 0 && k == 3)
                                    require(contact_history[2 * i].w == sn_history_expected[2 * j].w,
                                            "Surface history activity");
                                else
                                    require(std::isfinite(a[k]) &&
                                                std::abs(a[k] - b[k]) < 1e-5f + .0002f * std::abs(b[k]),
                                            "Surface accepted friction history matches CPU");
                            }
                        }
                        const Record values[] = {dem_kin[2 * i],     dem_kin[2 * i + 1], dem_mat[2 * i],
                                                 dem_mat[2 * i + 1], dem_response[i],    dem_forces[i]};
                        for (unsigned r = 0; r < 6; ++r) {
                            auto a = fidgets::tests::unpack(values[r]),
                                 b = fidgets::tests::unpack(sn_dem_expected[6 * j + r]);
                            for (unsigned k = 0; k < 4; ++k)
                                require(std::isfinite(a[k]) &&
                                            std::abs(a[k] - b[k]) < .002f + .0002f * std::abs(b[k]),
                                        "Surface DEM inputs, stability response and law match CPU");
                        }
                    }
                    matched[j] = true;
                    break;
                }
            }
            if (!found) {
                auto a = fidgets::tests::unpack(actual[6 * i + 4]);
                std::fprintf(stderr, "unmatched surface contact %u proxy=%u local=(%g,%g,%g) feature=%u\n", i,
                             id.x, a[0], a[1], a[2], id.z);
                for (unsigned r = 2; r < 6; ++r) {
                    auto value = fidgets::tests::unpack(actual[6 * i + r]);
                    std::fprintf(stderr, "actual record %u: %g %g %g %g\n", r, value[0], value[1], value[2],
                                 value[3]);
                }
                for (auto j : groups[id.x]) {
                    auto w = fidgets::tests::unpack(sn_expected[6 * j + 2]),
                         l = fidgets::tests::unpack(sn_expected[6 * j + 4]);
                    std::fprintf(
                        stderr,
                        "CPU contact %u feature=%u mask=%u weights=%g,%g,%g local=%g,%g,%g matched=%u\n", j,
                        sn_expected[6 * j].z, sn_expected[6 * j].w, w[0], w[1], w[2], l[0], l[1], l[2],
                        unsigned(matched[j]));
                }
            }
            require(found, "surface manifold matches independent CPU geometry");
            const auto w = fidgets::tests::unpack(actual[6 * i + 2]),
                       normal = fidgets::tests::unpack(actual[6 * i + 3]);
            require(w[0] >= 0 && w[1] >= 0 && w[2] >= 0 && std::abs(w[0] + w[1] + w[2] - 1) < 1e-4f,
                    "valid contact barycentrics");
            require(std::abs(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2] - 1) <
                        2e-4f,
                    "unit surface normal");
            // Reconstruct both witnesses from the actual GPU-moved state, not
            // from the oracle's chosen manifold. This also checks output layout.
            const auto ids = actual[6 * i + 1];
            const auto p = fidgets::tests::unpack(state[ids.x]);
            const auto q = fidgets::tests::unpack(state[f.config.sample_capacity + ids.x]);
            const auto local = fidgets::tests::unpack(actual[6 * i + 4]);
            const auto surface = fidgets::tests::unpack(actual[6 * i + 5]);
            fidgets::avbd::float3 reconstructed{};
            const unsigned nodes[] = {ids.y, ids.z, ids.w};
            for (unsigned k = 0; k < 3; ++k) {
                const auto vertex = fidgets::tests::unpack(state[nodes[k]]);
                reconstructed += fidgets::avbd::float3{vertex[0], vertex[1], vertex[2]} * w[k];
            }
            if (!error) {
                using fidgets::avbd::float3;
                float3 force = f.motion_case == 55 ? float3{} : float3{1.25f, -.75f, 2.f};
                if (f.dem_case) {
                    auto expected_force = fidgets::tests::unpack(dem_forces[i]);
                    force = {expected_force[0], expected_force[1], expected_force[2]};
                }
                const float3 point{surface[0], surface[1], surface[2]}, center{p[0], p[1], p[2]};
                float3 total_force{}, total_moment{};
                const unsigned owners[] = {ids.x, ids.y, ids.z, ids.w};
                for (unsigned k = 0; k < 4; k++) {
                    const unsigned j = 4 * i + k;
                    require(keys[j].x == owners[k] && keys[j].y == j && keys[j].z == 0 && keys[j].w == 0,
                            "Surface reaction owner mapping");
                    auto l = fidgets::tests::unpack(linear[j]), a = fidgets::tests::unpack(angular[j]);
                    const float3 lf{l[0], l[1], l[2]}, af{a[0], a[1], a[2]};
                    const auto want_l = k ? force * -w[k - 1] : force;
                    const auto want_a = k ? float3{} : fidgets::avbd::cross(point - center, force);
                    owner_forces[owners[k]] += want_l;
                    owner_torques[owners[k]] += want_a;
                    if (f.dem_case && !(f.dem_case == 85 && operation) &&
                        fidgets::tests::unpack(sample_motion[owners[k]])[3] > 0 && (k == 0 || w[k - 1] > 0)) {
                        const auto kd = fidgets::tests::unpack(dem_response[i]);
                        owner_stability[owners[k]].x += kd[0];
                        owner_stability[owners[k]].y += kd[1];
                    }
                    for (unsigned d = 0; d < 3; d++) {
                        require(std::isfinite(l[d]) && std::abs(l[d] - want_l[d]) < 1e-5f,
                                "Surface reaction force");
                        require(std::isfinite(a[d]) &&
                                    std::abs(a[d] - want_a[d]) < 1e-4f * (1 + std::abs(want_a[d])),
                                "Surface reaction torque");
                    }
                    require(l[3] == 0 && a[3] == 0, "Reaction reserved words");
                    auto owner = fidgets::tests::unpack(state[owners[k]]);
                    total_force += lf;
                    total_moment += af + fidgets::avbd::cross(float3{owner[0], owner[1], owner[2]}, lf);
                }
                require(fidgets::avbd::length(total_force) < 1e-5f,
                        "Surface reactions conserve linear momentum");
                require(fidgets::avbd::length(total_moment) < .003f * (1 + fidgets::avbd::length(point)),
                        "Surface reactions conserve world angular momentum");
            }
            const auto rigid = fidgets::avbd::float3{p[0], p[1], p[2]} +
                               fidgets::avbd::rotate(fidgets::avbd::quat{q[0], q[1], q[2], q[3]},
                                                     {local[0], local[1], local[2]});
            const auto delta =
                rigid - reconstructed - fidgets::avbd::float3{normal[0], normal[1], normal[2]} * w[3];
            for (unsigned k = 0; k < 3; ++k) {
                const float tolerance =
                    3e-4f * scale + 4e-6f * std::max(std::abs(p[k]), std::abs(surface[k]));
                require(std::abs(reconstructed[k] - surface[k]) <= tolerance,
                        "surface witness reconstructs from GPU state");
                require(std::abs(delta[k]) <= tolerance, "contact witnesses reproduce signed gap");
            }
        }
        if (!error) {
            const auto lf = read(surface_reactions.owner_forces()),
                       af = read(surface_reactions.owner_torques()),
                       kdf = read(surface_reactions.owner_stability());
            for (unsigned i = 0; i < f.config.sample_capacity; ++i) {
                const auto l = fidgets::tests::unpack(lf[i]), a = fidgets::tests::unpack(af[i]),
                           kd = fidgets::tests::unpack(kdf[i]);
                for (unsigned k = 0; k < 3; ++k) {
                    require(std::isfinite(kd[k]) && std::abs(kd[k] - owner_stability[i][k]) <
                                                        .001f * (1 + std::abs(owner_stability[i][k])),
                            "Reduced dynamic-owner stiffness/damping");
                    require(std::isfinite(l[k]) && std::abs(l[k] - owner_forces[i][k]) <
                                                       .001f * (1 + std::abs(owner_forces[i][k])),
                            "Reduced owner force");
                    require(std::isfinite(a[k]) && std::abs(a[k] - owner_torques[i][k]) <
                                                       .001f * (1 + std::abs(owner_torques[i][k])),
                            "Reduced owner torque");
                }
                require(l[3] == 0 && a[3] == 0 && kd[3] == 0, "Reduced reserved words");
            }
        }
    }
    if (f.dem_case && !f.load_error) {
        const auto gf = read(surface_loads.grain_loads()), nf = read(surface_loads.elastic_forces()),
                   nk = read(surface_loads.elastic_stability());
        const auto lf = read(surface_reactions.owner_forces()), tf = read(surface_reactions.owner_torques()),
                   kd = read(surface_reactions.owner_stability());
        auto equal = [](Record a, Record b) { return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w; };
        for (unsigned i = 0; i < sn_grain_samples.size(); ++i) {
            const auto s = sn_grain_samples[i];
            const bool active = !error && s < f.samples;
            require(equal(gf[3 * i], active ? lf[s] : Record{}) &&
                        equal(gf[3 * i + 1], active ? tf[s] : Record{}) &&
                        equal(gf[3 * i + 2], active ? kd[s] : Record{}),
                    "Grain loads gather exactly once");
        }
        for (unsigned i = 0; i < sn_elastic_samples.size(); ++i) {
            const auto s = sn_elastic_samples[i];
            const bool active = !error && s < f.samples;
            require(equal(nf[i], active ? lf[s] : Record{}) && equal(nk[i], active ? kd[s] : Record{}),
                    "Elastic loads retain fixed reactions and bounds");
        }
    }
    if (operation)
        require(read(sn_stats)[0].x ==
                    (f.error ? 0 : fidgets::tests::surface_narrow_reference(f, false).size() / 6),
                "resident prior surface count");
    std::printf("surface narrow case=%u operation=%u contacts=%u errors=%u passed\n", test_case, operation,
                m.y, m.z);
}
#endif
