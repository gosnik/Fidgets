#pragma once
GrainSurfacePacking sn_packing;
std::array<Storage, 10> sn_pack_input;
std::array<Storage, 9> sn_pack_expected;
std::array<Storage, 8> sn_pack_before;
std::array<std::vector<Record>, 10> sn_pack_data;
unsigned sn_pack_error = 0;
GrainSurfacePackingInput sn_pack_in() {
    auto &s = sn_pack_input;
    return {s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9]};
}
std::array<const Storage *, 9> sn_pack_outputs() {
    return {&sn_packing.current(), &sn_packing.sample_motion(),    &sn_packing.grain_motion(),
            &sn_packing.proxies(), &sn_packing.geometry(),         &sn_packing.materials(),
            &sn_packing.filters(), &sn_packing.proxy_identities(), &sn_packing.node_identities()};
}
void cleanup_grain_surface_packing_fixture() {
    sn_packing.shutdown();
    for (auto &s : sn_pack_input)
        s.shutdown();
    for (auto &s : sn_pack_expected)
        s.shutdown();
    for (auto &s : sn_pack_before)
        s.shutdown();
    sn_pack_data = {};
}
void setup_grain_surface_packing_fixture() {
    const unsigned g = operation == 0 ? 1 : operation == 1 ? 129 : 257, n = 3 * g, s = g + n, p = 2 * g;
    const unsigned sizes[] = {g, 2 * g, g, g, 2 * g, g, n, n, 1, 1};
    for (unsigned i = 0; i < 10; ++i)
        sn_pack_data[i].resize(sizes[i]);
    std::vector<Record> ids(n);
    std::vector<GrainSurfaceFace> faces(g);
    std::array<std::vector<Record>, 9> expected;
    const unsigned output_sizes[] = {2 * s, s, 2 * s, p, p, 2 * p, p, p, s};
    for (unsigned i = 0; i < 9; ++i)
        expected[i].resize(output_sizes[i]);
    const auto pack = fidgets::tests::pack;
    for (unsigned i = 0; i < g; ++i) {
        auto &d = sn_pack_data;
        const float x = 2.f * (i % 16), y = 2.f * (i / 16), mass = float(1u << (i % 4));
        d[0][i] = pack({x, y, .2f, .25f});
        d[1][2 * i] = pack({.125f, -.25f, .5f, mass});
        d[1][2 * i + 1] = pack({.25f, .5f, -.125f, .25f});
        d[2][i] = pack({0, 0, 0, 1});
        d[3][i] = {i + 1, 1, 0, 0};
        d[4][2 * i] = pack({100, 50, 2, 1});
        d[4][2 * i + 1] = pack({.5f, 0, 0, 0});
        d[5][i] = {1, 2, 0, 0};
        expected[0][i] = pack({x, y, .2f, 0});
        expected[0][s + i] = d[2][i];
        expected[1][i] = pack({.125f, -.25f, .5f, 1 / mass});
        expected[2][2 * i] = expected[1][i];
        expected[2][2 * i + 1] = pack({.25f, .5f, -.125f, 4});
        expected[3][i] = {0, i, 0, 0};
        expected[4][i] = pack({.25f, 0, 0, 0});
        expected[5][2 * i] = d[4][2 * i];
        expected[5][2 * i + 1] = d[4][2 * i + 1];
        expected[6][i] = d[5][i];
        expected[7][i] = {i, i + 1, 0, 1};
        faces[i] = {{3 * i, 3 * i + 1, 3 * i + 2}, i, 7, {2, 1, 0, 0}, .75f, .005f};
        expected[3][g + i] = {2, g + 3 * i, g + 3 * i + 1, g + 3 * i + 2};
        expected[4][g + i] = pack({0, 0, 0, .005f});
        expected[5][2 * (g + i) + 1] = pack({.75f, 0, 0, 0});
        expected[6][g + i] = {2, 1, 0, 0};
        expected[7][g + i] = {i, 7, 2, 1};
        for (unsigned k = 0; k < 3; ++k) {
            unsigned j = 3 * i + k, at = g + j;
            const float inv = k == 0 ? 0.f : k == 1 ? .5f : 2.f;
            d[6][j] = pack({x + (k == 1 ? .5f : -.5f), y + (k == 2 ? .5f : -.5f), 0, inv});
            d[7][j] = pack({.125f, .25f, -.5f, 0});
            ids[j] = {k, i, 7, 1};
            expected[8][at] = ids[j];
            expected[0][at] = d[6][j];
            expected[0][at].w = 0;
            expected[0][s + at] = pack({0, 0, 0, 1});
            expected[1][at] = pack({.125f, .25f, -.5f, inv});
        }
    }
    sn_pack_data[8][0] = {g, g, 0, 0x12345678};
    sn_pack_data[9][0] = {n, n, 0, 0x87654321};
    sn_pack_error = 0;
    if (test_case == 58)
        sn_pack_error = 8;
    if (test_case == 64) {
        sn_pack_data[1][2 * (g - 1)].w = 0;
        sn_pack_error = 4194304;
    }
    if (test_case == 65) {
        sn_pack_data[3][g - 1].y = 0;
        sn_pack_error = 4;
    }
    if (test_case == 70) {
        sn_pack_data[8][0].x = g - 1;
        sn_pack_error = 1;
    }
    if (test_case == 71) {
        sn_pack_data[6][n - 1].w = 0xbf800000u;
        sn_pack_error = 4194304;
    }
    if (test_case == 72) {
        sn_pack_data[2][g - 1] = {};
        sn_pack_error = 4194304;
    }
    if (test_case == 73) {
        sn_pack_data[9][0].z = 8;
        sn_pack_error = 8;
    }
    require(sn_packing.setup(g, ids, faces), "Grain/surface packing setup");
    for (unsigned i = 0; i < 10; ++i) {
        const auto label = "physics-state-fixture-packing-input-" + std::to_string(i);
        require(sn_pack_input[i].setup(sizes[i], label.c_str(), sn_pack_data[i].data()), "Packing input");
    }
    for (unsigned i = 0; i < 9; ++i) {
        const auto label = "physics-state-fixture-packing-expected-" + std::to_string(i);
        require(sn_pack_expected[i].setup(expected[i].size(), label.c_str(), expected[i].data()),
                "Packing expected");
    }
    for (unsigned i = 0; i < 8; ++i) {
        const auto label = "physics-state-fixture-packing-before-" + std::to_string(i);
        require(sn_pack_before[i].setup(sizes[i], label.c_str()), "Packing input snapshot");
    }
}
void run_grain_surface_packing_fixture() {
    for (unsigned i = 0; i < 8; ++i)
        surface_step_copy(sn_pack_input[i], sn_pack_before[i]);
    sn_packing.pack(sn_pack_in());
    // Reuse the same buffers without host updates; every output must be overwritten correctly.
    sn_packing.pack(sn_pack_in());
    if (test_case == 58) {
        sg_pass p{};
        p.compute = true;
        sg_begin_pass(&p);
        sg_apply_pipeline(sn_step_fault_pipeline);
        sg_bindings b{};
        b.views[0] = sn_packing.metadata().view();
        sg_apply_bindings(&b);
        sg_dispatch(1, 1, 1);
        sg_end_pass();
    }
    sn_packing.merge_errors(sn_pack_in());
}
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
void check_grain_surface_packing_fixture() {
    const auto m = read(sn_packing.metadata())[0], g = read(sn_pack_input[8])[0],
               e = read(sn_pack_input[9])[0];
    require(m.z == sn_pack_error && g.z == m.z && e.z == m.z, "Packing shared error gate");
    require(g.w == 0x12345678 && e.w == 0x87654321, "Packing metadata opaque words");
    const unsigned grains = sn_pack_input[0].count(), nodes = sn_pack_input[6].count();
    require(m.x == 2 * grains && m.y == 0 && m.w == grains + nodes, "Packing metadata counts");
    for (unsigned i = 0; i < 8; ++i) {
        const auto before = read(sn_pack_before[i]), after = read(sn_pack_input[i]);
        require(before.size() == after.size() && std::memcmp(before.data(), after.data(), before.size()*sizeof(Record)) == 0, "Packing preserves authoritative input");
    }
    if (!sn_pack_error) {
        const auto outputs = sn_pack_outputs();
        for (unsigned i = 0; i < outputs.size(); ++i) {
            const auto a = read(*outputs[i]), b = read(sn_pack_expected[i]);
            require(a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size()*sizeof(Record)) == 0, "Packing CPU word-exact conversion");
        }
    }
    std::printf("grain/surface packing case=%u operation=%u passed\n", test_case, operation);
}
#endif
