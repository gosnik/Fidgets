#pragma once
bool dem_history_running = false;
DemHistoryCache dh_cache;
DemContacts dh_law;
Storage dh_before_history, dh_before_keys, dh_before_meta;
Storage dh_keys, dh_next_keys, dh_kin, dh_next_kin, dh_materials, dh_settings, dh_meta, dh_next_meta,
    dh_bad_history, dh_late, dh_empty, dh_probe;
fidgets::tests::DemHistoryCase dh_data;
sg_shader dh_copy_shader{};
sg_pipeline dh_copy_pipeline{};
void dh_copy(const Storage &from, const Storage &to) {
    sg_pass p{};
    p.compute = true;
    sg_begin_pass(&p);
    sg_apply_pipeline(dh_copy_pipeline);
    sg_bindings b{};
    b.views[0] = from.view();
    b.views[1] = to.view();
    sg_apply_bindings(&b);
    sg_dispatch((from.count() + 127) / 128, 1, 1);
    sg_end_pass();
}
void cleanup_dem_history_fixture() {
    dh_cache.shutdown();
    dh_law.shutdown();
    for (auto *s : {&dh_before_history, &dh_before_keys, &dh_before_meta, &dh_keys, &dh_next_keys, &dh_kin,
                    &dh_next_kin, &dh_materials, &dh_settings, &dh_meta, &dh_next_meta, &dh_bad_history,
                    &dh_late, &dh_empty, &dh_probe})
        s->shutdown();
    if (dh_copy_pipeline.id)
        sg_destroy_pipeline(dh_copy_pipeline);
    if (dh_copy_shader.id)
        sg_destroy_shader(dh_copy_shader);
    dh_copy_pipeline = {};
    dh_copy_shader = {};
}
void run_dem_history() {
    dh_data = fidgets::tests::dem_history_case(test_case, operation);
    const auto &f = dh_data;
    capacity = f.capacity;
    require(dh_cache.setup(capacity, f.visits) && dh_law.setup(capacity), "DEM history/law setup");
    require(dh_keys.setup(3 * capacity, "physics-state-fixture-dem-history-keys", f.initial_keys.data()),
            "DEM history keys");
    require(
        dh_next_keys.setup(3 * capacity, "physics-state-fixture-dem-history-next-keys", f.next_keys.data()),
        "DEM next keys");
    require(dh_kin.setup(2 * capacity, "physics-state-fixture-dem-history-kin", f.kinematics.data()),
            "DEM history kinematics");
    require(dh_next_kin.setup(2 * capacity, "physics-state-fixture-dem-history-next-kin",
                              f.next_kinematics.data()),
            "DEM next kinematics");
    require(
        dh_materials.setup(2 * capacity, "physics-state-fixture-dem-history-materials", f.materials.data()),
        "DEM history materials");
    require(dh_settings.setup(1, "physics-state-fixture-dem-history-settings", &f.settings),
            "DEM history settings");
    require(dh_meta.setup(1, "physics-state-fixture-dem-history-meta", &f.initial_meta),
            "DEM history metadata");
    require(dh_next_meta.setup(1, "physics-state-fixture-dem-history-next-meta", &f.next_meta),
            "DEM next metadata");
    const Record late{capacity, test_case == 27 ? capacity - 1 : capacity, test_case == 27 ? 0u : 8u,
                      0xabcdu},
        empty{capacity, 0, 0, 0xabcdu};
    require(dh_late.setup(1, "physics-state-fixture-dem-history-late", &late) &&
                dh_empty.setup(1, "physics-state-fixture-dem-history-empty", &empty),
            "DEM history late/empty metadata");
    auto bad = f.initial_saved;
    bad.back().x = 0x7fc00011;
    require(dh_bad_history.setup(2 * capacity, "physics-state-fixture-dem-history-bad", bad.data()),
            "DEM poisoned history");
    require(dh_probe.setup(2 * capacity, "physics-state-fixture-dem-history-probe"), "DEM matched probe");
    if (!dh_copy_shader.id) {
        dh_copy_shader = sg_make_shader(world_surface_history_shader_desc(sg_query_backend()));
        require(sg_query_shader_state(dh_copy_shader) == SG_RESOURCESTATE_VALID, "DEM history copy shader");
        sg_pipeline_desc p{};
        p.compute = true;
        p.shader = dh_copy_shader;
        p.label = "dem-history-fixture-copy";
        dh_copy_pipeline = sg_make_pipeline(&p);
        require(sg_query_pipeline_state(dh_copy_pipeline) == SG_RESOURCESTATE_VALID,
                "DEM history copy pipeline");
    }
    require(dh_before_history.setup(2 * capacity, "physics-state-fixture-dem-history-before"),
            "DEM old history snapshot");
    require(dh_before_keys.setup(3 * capacity, "physics-state-fixture-dem-history-before-keys"),
            "DEM old keys snapshot");
    require(dh_before_meta.setup(1, "physics-state-fixture-dem-history-before-meta"),
            "DEM old metadata snapshot");
    const auto rejects = [&](auto call) {
        bool threw = false;
        try {
            call();
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        require(threw, "DEM history host validation");
    };
    rejects([&] { dh_cache.commit(dh_meta); });
    rejects([&] { dh_cache.prepare(dh_cache.history_keys(), dh_meta); });
#if defined(__EMSCRIPTEN__)
    EM_ASM(
        {
            window.computeDemHistoryExpected = ({
                saved : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $3 * 8)),
                keys : Array.from(HEAPU32.subarray($1 >>> 2, ($1 >>> 2) + $3 * 12)),
                matched : Array.from(HEAPU32.subarray($2 >>> 2, ($2 >>> 2) + $3 * 8))
            });
            if (window.__computeAudit)
                window.__computeAudit.begin();
        },
        f.saved.data(), f.expected_keys.data(), f.matched.data(), capacity);
#endif
    const auto law = [&] {
        dh_law.evaluate({dh_kin, dh_materials, dh_cache.working(), dh_settings, dh_meta});
        dh_law.commit(dh_cache.working(), dh_meta);
    };
    dh_cache.prepare(dh_keys, dh_meta);
    rejects([&]{dh_cache.commit(dh_meta);});
    law();
    dh_cache.validate(dh_meta);
    dh_cache.commit(dh_meta);
    dh_copy(dh_cache.history(), dh_before_history);
    dh_copy(dh_cache.history_keys(), dh_before_keys);
    dh_copy(dh_cache.history_metadata(), dh_before_meta);
    if (test_case == 24) {
        dh_copy(dh_empty, dh_meta);
        dh_cache.prepare(dh_keys, dh_meta);
        law();
        dh_cache.validate(dh_meta);
        dh_cache.commit(dh_meta);
    }
    dh_copy(dh_next_keys, dh_keys);
    dh_copy(dh_next_kin, dh_kin);
    dh_copy(dh_next_meta, dh_meta);
    if (test_case == 25) {
        dh_cache.prepare(dh_keys, dh_meta);
        law();
        dh_copy(dh_late, dh_meta);
        dh_cache.validate(dh_meta);
        dh_cache.commit(dh_meta);
        dh_copy(dh_next_meta, dh_meta);
    }
    if (test_case == 29) {
        dh_cache.prepare(dh_keys, dh_meta);
        law();
    }
    dh_cache.prepare(dh_keys, dh_meta);
    dh_copy(dh_cache.working(), dh_probe);
    law();
    if (test_case == 27)
        dh_copy(dh_late, dh_meta);
    if (test_case == 16)
        dh_copy(dh_bad_history, dh_cache.working());
    dh_cache.validate(dh_meta);
    if (test_case == 15)
        dh_copy(dh_late, dh_meta);
    dh_cache.commit(dh_meta);
}
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
void check_dem_history() {
    const auto m = read(dh_meta)[0], hm = read(dh_cache.history_metadata())[0];
    const auto &f = dh_data;
    if (m.z != f.error)
        std::fprintf(stderr, "DEM history flags %u expected %u case %u op %u\n", m.z, f.error, test_case,
                     operation);
    require(m.z == f.error, "DEM history acceptance");
    require(hm.x == (f.error ? f.initial_count : f.next_count) && hm.y == 0 && hm.z == 0 && hm.w == 0,
            "DEM accepted history count");
    require(m.y == (f.error ? 0 : f.next_count) && m.w == 0xabcdu,
            "DEM history common output count / opaque");
    const auto keys = read(dh_cache.history_keys());
    require(std::memcmp(keys.data(), f.expected_keys.data(), keys.size() * sizeof(Record)) == 0,
            "DEM exact accepted identity / rollback");
    const auto compare = [&](const std::vector<Record> &actual, const std::vector<Record> &expected) {
        for (unsigned i = 0; i < actual.size(); ++i) {
            auto a = fidgets::tests::unpack(actual[i]), e = fidgets::tests::unpack(expected[i]);
            for (unsigned k = 0; k < 3; ++k)
                require(std::isfinite(a[k]) && std::abs(a[k] - e[k]) < 2e-6f + 2e-5f * std::abs(e[k]),
                        "DEM exact-key transported history reference");
            require(actual[i].w == expected[i].w, "DEM history flags/padding");
        }
    };
    if (f.error) {
        const auto exact = [](const Storage &a, const Storage &b) {
            const auto x = read(a), y = read(b);
            return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(Record)) == 0;
        };
        require(exact(dh_cache.history(), dh_before_history) &&
                    exact(dh_cache.history_keys(), dh_before_keys) &&
                    exact(dh_cache.history_metadata(), dh_before_meta),
                "DEM rejection preserves complete device history exactly");
    }
    compare(read(dh_cache.history()), f.saved);
    if (!f.error)
        compare(read(dh_probe), f.matched);
    std::printf("dem-history case=%u operation=%u capacity=%u accepted=%u error=%u passed\n", test_case,
                operation, capacity, hm.x, m.z);
}
#endif
