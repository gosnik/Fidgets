#pragma once
bool caching_contacts = false;
ContactCache contact_cache;
Storage cache_contacts, cache_owners, cache_materials, cache_settings, cache_collision_meta, cache_command,
    cache_reject;
sg_shader cache_update_shader{};
sg_pipeline cache_update_pipeline{};
sg_view cache_replace_view{};
fidgets::tests::CacheCase cache_data;
fidgets::tests::CacheReference cache_expected;
void cleanup_cache_fixture() {
    if (cache_replace_view.id)
        sg_destroy_view(cache_replace_view);
    cache_replace_view = {};
    for (auto *s : {&cache_contacts, &cache_owners, &cache_materials, &cache_settings, &cache_collision_meta,
                    &cache_command, &cache_reject})
        s->shutdown();
    if (cache_update_pipeline.id)
        sg_destroy_pipeline(cache_update_pipeline);
    if (cache_update_shader.id)
        sg_destroy_shader(cache_update_shader);
    cache_update_pipeline = {};
    cache_update_shader = {};
    contact_cache.shutdown();
}
void run_cache() {
    cache_data = fidgets::tests::cache_case(test_case, operation);
    const auto &f = cache_data;
    auto cfg = f.config;
    capacity = cfg.contact_capacity;
    require(contact_cache.setup(cfg), "contact cache setup");
    if (!cache_update_shader.id) {
        cache_update_shader = sg_make_shader(cache_fixture_update_shader_desc(sg_query_backend()));
        require(sg_query_shader_state(cache_update_shader) == SG_RESOURCESTATE_VALID,
                "cache producer shader");
        sg_pipeline_desc p{};
        p.compute = true;
        p.shader = cache_update_shader;
        cache_update_pipeline = sg_make_pipeline(&p);
        require(sg_query_pipeline_state(cache_update_pipeline) == SG_RESOURCESTATE_VALID,
                "cache producer pipeline");
    }
    if (cache_replace_view.id)
        sg_destroy_view(cache_replace_view);
    cache_replace_view = {};
    require(cache_contacts.setup(4 * capacity, "physics-state-fixture-cache-contacts", f.contacts.data()),
            "cache contacts");
    require(cache_owners.setup(cfg.proxy_capacity, "physics-state-fixture-cache-owners", f.owners.data()),
            "cache owners");
    require(cache_materials.setup(cfg.proxy_capacity, "physics-state-fixture-cache-materials",
                                  f.materials.data()),
            "cache materials");
    require(cache_settings.setup(1, "physics-state-fixture-cache-settings", &f.settings), "cache settings");
    require(collider_current.setup(2 * cfg.body_capacity, "physics-state-fixture-collider-current",
                                   f.poses.data()),
            "cache body poses");
    const Record m{f.bodies, 0, 0, 0x12345678}, cm{f.proxies, f.first_count, 0, f.bodies};
    require(metadata.setup(1, "physics-state-fixture-meta", &m), "cache physics metadata");
    require(cache_collision_meta.setup(1, "physics-state-fixture-cache-collision-meta", &cm),
            "cache collision metadata");
    std::vector<Record> command(20 + 4 * capacity + 2 * cfg.proxy_capacity);
    command[0] = {cfg.body_capacity, cfg.proxy_capacity, capacity, 0};
    command[1] = {test_case, operation, 0, 0};
    command[16] = {cfg.body_capacity, cfg.proxy_capacity, capacity, 1};
    command[17] = {f.bodies, 0, operation == 2 && test_case == 12 ? 1048576u : 0u, 0x12345678};
    command[18] = {f.proxies, f.count, 0, f.bodies};
    command[19] = f.next_settings;
    std::copy(f.next_contacts.begin(), f.next_contacts.end(), command.begin() + 20);
    std::copy(f.next_owners.begin(), f.next_owners.end(), command.begin() + 20 + 4 * capacity);
    std::copy(f.next_materials.begin(), f.next_materials.end(),
              command.begin() + 20 + 4 * capacity + cfg.proxy_capacity);
    require(cache_command.setup(command.size(), "physics-state-fixture-cache-command", command.data()),
            "cache command");
    sg_view_desc view{};
    view.storage_buffer.buffer = cache_command.buffer();
    view.storage_buffer.offset = 256;
    cache_replace_view = sg_make_view(&view);
    require(sg_query_view_state(cache_replace_view) == SG_RESOURCESTATE_VALID, "cache replacement view");
    const Record reject{cfg.body_capacity, cfg.proxy_capacity, capacity, 2};
    require(cache_reject.setup(1, "physics-state-fixture-cache-reject", &reject), "cache reject command");
    if (test_case == 31) {
        require(collider_bounds.setup({cfg.proxy_capacity, cfg.body_capacity}), "cache chain bounds");
        require(broadphase.setup({cfg.proxy_capacity, capacity, 4096}), "cache chain broadphase");
        require(narrowphase.setup({cfg.proxy_capacity, cfg.body_capacity, capacity, capacity}),
                "cache chain narrowphase");
        std::vector<Record> proxies(cfg.proxy_capacity),
            geometry(cfg.proxy_capacity, fidgets::tests::pack({.5f, 0, 0, .005f})),
            filters(cfg.proxy_capacity, {1, ~0u, 0, 0});
        for (unsigned i = 0; i < cfg.proxy_capacity; ++i)
            proxies[i] = {0, i, 0, 0};
        require(collider_proxies.setup(cfg.proxy_capacity, "physics-state-fixture-collider-proxies",
                                       proxies.data()),
                "cache chain proxies");
        require(collider_geometry.setup(cfg.proxy_capacity, "physics-state-fixture-collider-geometry",
                                        geometry.data()),
                "cache chain geometry");
        require(collider_previous.setup(2 * cfg.body_capacity, "physics-state-fixture-collider-previous",
                                        f.poses.data()),
                "cache chain previous poses");
        require(
            bounds_filters.setup(cfg.proxy_capacity, "physics-state-fixture-bounds-filters", filters.data()),
            "cache chain filters");
    }
    cache_expected = fidgets::tests::cache_reference(f, test_case, operation);
#if defined(__EMSCRIPTEN__)
    EM_ASM(
        {
            window.computeCacheExpected = ({
                working : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $3 * 44)),
                history : Array.from(HEAPU32.subarray($1 >>> 2, ($1 >>> 2) + $3 * 44)),
                matches : Array.from(HEAPU32.subarray($2 >>> 2, ($2 >>> 2) + $3))
            });
            if (window.__computeAudit)
                window.__computeAudit.begin();
        },
        cache_expected.working.data(), cache_expected.history.data(), cache_expected.matches.data(),
        capacity);
#endif
    unsigned preparations=0;
    const auto prepare = [&] {
        const Storage *contacts = &cache_contacts;
        if (test_case == 31) {
            auto bounds = collider_bounds.build(collider_proxies, collider_geometry, collider_current,
                                                collider_previous, cache_collision_meta);
            const auto &pairs =
                broadphase.build(bounds.minimum, bounds.maximum, bounds_filters, cache_collision_meta);
            contacts = &narrowphase.build(collider_proxies, collider_geometry, collider_current, pairs,
                                          cache_collision_meta);
        }
        contact_cache.prepare(*contacts, cache_owners, collider_current, cache_materials, cache_settings,
                              cache_collision_meta, metadata, preparations++ ? f.next_empty : f.first_empty);
    };
    const auto update = [&](sg_view parameters) {
        sg_pass p{};
        p.compute = true;
        sg_begin_pass(&p);
        sg_apply_pipeline(cache_update_pipeline);
        sg_bindings b{};
        b.views[0] = cache_contacts.view();
        b.views[1] = cache_owners.view();
        b.views[2] = cache_materials.view();
        b.views[3] = cache_settings.view();
        b.views[4] = metadata.view();
        b.views[5] = cache_collision_meta.view();
        b.views[6] = contact_cache.working().view();
        b.views[7] = parameters;
        sg_apply_bindings(&b);
        sg_dispatch((std::max(4 * capacity, cfg.proxy_capacity) + 127) / 128, 1, 1);
        sg_end_pass();
    };
    prepare();
    if (operation) {
        update(cache_command.view());
        contact_cache.commit(metadata);
        update(cache_replace_view);
        prepare();
    }
    if (operation == 2 && test_case == 22)
        update(cache_reject.view());
    contact_cache.commit(metadata);
}
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
void check_cache() {
    const auto &f = cache_data;
    auto m = read(metadata)[0], hm = read(contact_cache.history_metadata())[0];
    if (m.z != f.error)
        std::fprintf(stderr, "cache error %u expected %u\n", m.z, f.error);
    require(m.x == f.bodies && m.y == (f.error ? 0 : f.bodies) && m.z == f.error && m.w == 0x12345678,
            "cache physics gate");
    require(hm.x == cache_expected.history_count && hm.y == 0 && hm.z == 0 && hm.w == 0,
            "committed cache count");
    auto history = read(contact_cache.history()), working = read(contact_cache.working()),
         matches = read(contact_cache.matches()), edges = read(contact_cache.edges());
    const auto compare = [&](const std::vector<Record> &a, const std::vector<Record> &b, unsigned count,
                             bool exact) {
        for (unsigned i = 0; i < count; ++i)
            for (unsigned r = 0; r < 11; ++r) {
                auto av = fidgets::tests::unpack(a[11 * i + r]), bv = fidgets::tests::unpack(b[11 * i + r]);
                unsigned aa[4] = {a[11 * i + r].x, a[11 * i + r].y, a[11 * i + r].z, a[11 * i + r].w},
                         bb[4] = {b[11 * i + r].x, b[11 * i + r].y, b[11 * i + r].z, b[11 * i + r].w};
                for (unsigned k = 0; k < 4; ++k)
                    if (exact || r < 2 || k == 3)
                        require(aa[k] == bb[k], "cache exact history/key fields");
                    else
                        require(std::isfinite(av[k]) &&
                                    std::abs(av[k] - bv[k]) < 2e-5f + 2e-5f * std::abs(bv[k]),
                                "cache CPU floating fields");
            }
    };
    compare(history, cache_expected.history, capacity, f.error != 0);
    if (!f.error) {
        compare(working, cache_expected.working, f.count, false);
        std::vector<bool> used(f.first_count);
        for (unsigned i = 0; i < capacity; ++i) {
            require(matches[i].x == cache_expected.matches[i] && matches[i].w == 0,
                    "cache one-to-one CPU match");
            if (i >= f.count)
                continue;
            if (matches[i].x != ~0u) {
                require(matches[i].x < f.first_count && !used[matches[i].x], "history has one new owner");
                used[matches[i].x] = true;
            }
            auto n = fidgets::tests::cache_vec(working[11 * i + 6]),
                 t = fidgets::tests::cache_vec(working[11 * i + 7]);
            require(std::abs(fidgets::avbd::dot(n, n) - 1) < 2e-5f &&
                        std::abs(fidgets::avbd::dot(t, t) - 1) < 2e-5f &&
                        std::abs(fidgets::avbd::dot(n, t)) < 2e-5f,
                    "orthonormal transported contact frame");
            require(edges[i].x == working[11 * i + 1].x && edges[i].y == working[11 * i + 1].y &&
                        edges[i].z == 0 && edges[i].w == 0,
                    "contact body graph edges");
        }
    }
    std::printf("cache case=%u operation=%u count=%u errors=%u passed\n", test_case, operation, hm.x, m.z);
}
#endif
