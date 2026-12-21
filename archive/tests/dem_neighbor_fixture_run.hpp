#pragma once
bool dem_neighbor_running = false;
DemNeighbors dem_neighbors;
Storage dn_spheres, dn_ids, dn_filters, dn_meta, dn_next_spheres, dn_next_ids, dn_next_filters, dn_next_meta,
    dn_before_pairs;
sg_shader dn_copy_shader{};
sg_pipeline dn_copy_pipeline{};
void dn_copy(const Storage &from, const Storage &to) {
    sg_pass p{};
    p.compute = true;
    sg_begin_pass(&p);
    sg_apply_pipeline(dn_copy_pipeline);
    sg_bindings b{};
    b.views[0] = from.view();
    b.views[1] = to.view();
    sg_apply_bindings(&b);
    sg_dispatch((from.count() + 127) / 128, 1, 1);
    sg_end_pass();
}
fidgets::tests::DemNeighborCase dn_data;
void cleanup_dem_neighbor_fixture() {
    dem_neighbors.shutdown();
    for (auto *s : {&dn_spheres, &dn_ids, &dn_filters, &dn_meta, &dn_next_spheres, &dn_next_ids,
                    &dn_next_filters, &dn_next_meta, &dn_before_pairs})
        s->shutdown();
    if (dn_copy_pipeline.id)
        sg_destroy_pipeline(dn_copy_pipeline);
    if (dn_copy_shader.id)
        sg_destroy_shader(dn_copy_shader);
    dn_copy_pipeline = {};
    dn_copy_shader = {};
}
void run_dem_neighbor() {
    dn_data = fidgets::tests::dem_neighbor_case(test_case, operation);
    const auto &f = dn_data;
    capacity = f.config.grain_capacity;
    require(dem_neighbors.setup(f.config), "DEM neighbour setup");
    auto initial_spheres = f.spheres, initial_ids = f.identities, initial_filters = f.filters;
    auto initial_meta = f.metadata;
    const bool changing = test_case >= 30 && test_case <= 37;
    if (changing) {
        for (auto &id : initial_ids)
            id = {};
        initial_spheres[0] = fidgets::tests::pack({0, 0, 0, .2f});
        initial_spheres[1] = fidgets::tests::pack({.3f, 0, 0, .2f});
        initial_ids[0] = {1, 1, 0, 0};
        initial_ids[1] = {2, 1, 0, 0};
        for (auto &filter : initial_filters)
            filter = {1, UINT32_MAX, 0, 0};
        initial_meta.z = 0;
    }
    require(dn_spheres.setup(capacity, "physics-state-fixture-dem-neighbor-spheres", initial_spheres.data()),
            "DEM spheres");
    require(dn_ids.setup(capacity, "physics-state-fixture-dem-neighbor-ids", initial_ids.data()),
            "DEM identities");
    require(dn_filters.setup(capacity, "physics-state-fixture-dem-neighbor-filters", initial_filters.data()),
            "DEM filters");
    require(dn_meta.setup(1, "physics-state-fixture-dem-neighbor-meta", &initial_meta), "DEM metadata");
    if (changing) {
        require(dn_next_spheres.setup(capacity, "physics-state-fixture-dem-neighbor-next-spheres",
                                      f.spheres.data()),
                "DEM next spheres");
        require(
            dn_next_ids.setup(capacity, "physics-state-fixture-dem-neighbor-next-ids", f.identities.data()),
            "DEM next IDs");
        require(dn_next_filters.setup(capacity, "physics-state-fixture-dem-neighbor-next-filters",
                                      f.filters.data()),
                "DEM next filters");
        require(dn_next_meta.setup(1, "physics-state-fixture-dem-neighbor-next-meta", &f.metadata),
                "DEM next metadata");
        require(dn_before_pairs.setup(f.config.contact_capacity,
                                      "physics-state-fixture-dem-neighbor-before-pairs"),
                "DEM old pair snapshot");
        if (!dn_copy_shader.id) {
            dn_copy_shader = sg_make_shader(world_surface_history_shader_desc(sg_query_backend()));
            require(sg_query_shader_state(dn_copy_shader) == SG_RESOURCESTATE_VALID,
                    "DEM neighbour copy shader");
            sg_pipeline_desc p{};
            p.compute = true;
            p.shader = dn_copy_shader;
            p.label = "dem-neighbor-fixture-copy";
            dn_copy_pipeline = sg_make_pipeline(&p);
            require(sg_query_pipeline_state(dn_copy_pipeline) == SG_RESOURCESTATE_VALID,
                    "DEM neighbour copy pipeline");
        }
    }
    bool threw = false;
    try {
        dem_neighbors.build(dn_spheres, dn_spheres, dn_filters, dn_meta);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    require(threw, "DEM neighbour aliases rejected");
#if defined(__EMSCRIPTEN__)
    EM_ASM(
        {
            window.computeDemNeighborExpected = Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $1 * 4));
            window.computeDemNeighborInputs = ({
                spheres : Array.from(HEAPU32.subarray($2 >>> 2, ($2 >>> 2) + $5 * 4)),
                ids : Array.from(HEAPU32.subarray($3 >>> 2, ($3 >>> 2) + $5 * 4)),
                filters : Array.from(HEAPU32.subarray($4 >>> 2, ($4 >>> 2) + $5 * 4))
            });
            if (window.__computeAudit)
                window.__computeAudit.begin();
        },
        f.expected.data(), f.expected.size(), f.spheres.data(), f.identities.data(), f.filters.data(),
        capacity);
#endif
    if (changing) {
        dem_neighbors.build(dn_spheres, dn_ids, dn_filters, dn_meta);
        dn_copy(dem_neighbors.pairs(), dn_before_pairs);
        dn_copy(dn_next_spheres, dn_spheres);
        dn_copy(dn_next_ids, dn_ids);
        dn_copy(dn_next_filters, dn_filters);
        dn_copy(dn_next_meta, dn_meta);
    }
    for (unsigned k = 0; k < (operation == 2 ? 3u : 1u); ++k)
        dem_neighbors.build(dn_spheres, dn_ids, dn_filters, dn_meta);
}
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
void check_dem_neighbor() {
    const auto m = read(dn_meta)[0], d = read(dem_neighbors.diagnostics())[0];
    require(m.x == dn_data.metadata.x && m.w == dn_data.metadata.w, "DEM neighbour metadata identity");
    if (m.z != dn_data.error)
        std::fprintf(stderr, "DEM neighbor unexpected flags %u expected %u case %u op %u\n", m.z,
                     dn_data.error, test_case, operation);
    require(m.z == dn_data.error && d.z == m.z, "DEM neighbour acceptance");
    require(m.y == dn_data.expected.size(), "DEM neighbour count / failure suppression");
    if (test_case >= 30 && test_case <= 37 && m.z) {
        const auto previous = read(dn_before_pairs), now = read(dem_neighbors.pairs());
        require(std::memcmp(previous.data(), now.data(), now.size() * sizeof(Record)) == 0,
                "DEM failed search preserves previous pair buffer");
    }
    if (!m.z) {
        float radius = 0;
        for (unsigned i = 0; i < dn_data.metadata.x; ++i)
            if (dn_data.identities[i].y)
                radius = std::max(radius, fidgets::tests::unpack(dn_data.spheres[i])[3]);
        float width = 1;
        if (radius > 0) {
            width = std::pow(2.f, std::ceil(std::log2(2.f * radius)));
        }
        require(fidgets::tests::unpack(d)[0] == width, "DEM live radius sets cell width on GPU");
    }
    auto actual = read(dem_neighbors.pairs());
    actual.resize(m.y);
    std::sort(actual.begin(), actual.end(), fidgets::tests::dem_pair_less);
    require(actual.size() == dn_data.expected.size() &&
                (actual.empty() ||
                 std::memcmp(actual.data(), dn_data.expected.data(), actual.size() * sizeof(Record)) == 0),
            "DEM neighbours equal independent all-pairs oracle without duplicates");
    const auto same = [](const Storage &s, const std::vector<Record> &expected) {
        auto actual = read(s);
        return actual.size() == expected.size() &&
               std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(Record)) == 0;
    };
    require(same(dn_spheres, dn_data.spheres) && same(dn_ids, dn_data.identities) &&
                same(dn_filters, dn_data.filters),
            "DEM neighbour input state unchanged");
    std::printf("dem-neighbor case=%u operation=%u grains=%u pairs=%u error=%u passed\n", test_case,
                operation, capacity, m.y, m.z);
}
#endif
