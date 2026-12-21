#pragma once
// Included inside the standalone fixture's private namespace after shared resources.
bool narrowing = false;
Narrowphase narrowphase;
Storage narrow_pairs, narrow_command;
sg_shader restore_shader{};
sg_pipeline restore_pipeline{};
fidgets::tests::NarrowCase narrow_data;
std::vector<Record> narrow_expected;
const Storage *generated_contacts = nullptr;

void run_narrow() {
    narrow_data = fidgets::tests::narrow_case(test_case);
    const auto &f = narrow_data;
    capacity = f.config.pair_capacity;
    auto old = narrowphase.config();
    if (old.proxy_capacity != f.config.proxy_capacity || old.sample_capacity != f.config.sample_capacity ||
        old.pair_capacity != capacity || old.contact_capacity != f.config.contact_capacity)
        require(narrowphase.setup(f.config), "narrowphase setup");
    if (operation == 2 && !f.error) {
        auto bc = collider_bounds.config();
        if (bc.proxy_capacity != f.config.proxy_capacity || bc.sample_capacity != f.config.sample_capacity)
            require(collider_bounds.setup({f.config.proxy_capacity, f.config.sample_capacity}),
                    "narrow chain bounds setup");
        auto bp = broadphase.config();
        if (bp.object_capacity != f.config.proxy_capacity || bp.pair_capacity != capacity)
            require(broadphase.setup({f.config.proxy_capacity, capacity, 4096}),
                    "narrow chain broadphase setup");
    }
    if (!restore_shader.id) {
        const auto *desc = narrow_fixture_restore_shader_desc(sg_query_backend());
        restore_shader = sg_make_shader(desc);
        require(sg_query_shader_state(restore_shader) == SG_RESOURCESTATE_VALID, "narrow restore shader");
        sg_pipeline_desc p{};
        p.compute = true;
        p.shader = restore_shader;
        p.label = desc->label;
        restore_pipeline = sg_make_pipeline(&p);
        require(sg_query_pipeline_state(restore_pipeline) == SG_RESOURCESTATE_VALID,
                "narrow restore pipeline");
    }
    require(collider_proxies.setup(f.config.proxy_capacity, "physics-state-fixture-collider-proxies",
                                   f.descriptions.data()),
            "narrow proxies");
    require(collider_geometry.setup(f.config.proxy_capacity, "physics-state-fixture-collider-geometry",
                                    f.geometry.data()),
            "narrow geometry");
    require(collider_current.setup(2 * f.config.sample_capacity, "physics-state-fixture-collider-current",
                                   f.current.data()),
            "narrow state");
    require(collider_previous.setup(2 * f.config.sample_capacity, "physics-state-fixture-collider-previous",
                                    f.current.data()),
            "narrow previous state");
    require(narrow_pairs.setup(capacity, "physics-state-fixture-narrow-pairs", f.pairs.data()),
            "narrow candidate input");
    initial_meta = {f.proxies, f.count, f.initial_error, f.samples};
    require(metadata.setup(1, "physics-state-fixture-meta", &initial_meta), "narrow metadata");
    std::vector<Record> filters(f.config.proxy_capacity, {1, 0xffffffffu, 0, 0});
    require(
        bounds_filters.setup(f.config.proxy_capacity, "physics-state-fixture-bounds-filters", filters.data()),
        "narrow filters");
    const Record command{test_case == 35 ? 1u : 0u, 0, 0, 0}, zero{};
    require(narrow_command.setup(1, "physics-state-fixture-narrow-command", &command), "narrow command");
    require(move_stats.setup(1, "physics-state-fixture-move-stats", &zero), "narrow stats");
    // Retained CPU geometry is a paused parity oracle, completed before the audit.
    narrow_expected = fidgets::tests::narrow_reference(f, test_case == 35 && operation != 0);
    if (test_case == 19 && operation == 0)
        std::printf("narrow workspace capacity=%u bytes=%llu\n", capacity,
                    static_cast<unsigned long long>(narrowphase.resident_bytes()));
#if defined(__EMSCRIPTEN__)
    EM_ASM(
        {
            window.computeNarrowExpected = Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $1 * 4));
            if (window.__computeAudit)
                window.__computeAudit.begin();
        },
        narrow_expected.data(), narrow_expected.size());
#endif
    generated_contacts =
        &narrowphase.build(collider_proxies, collider_geometry, collider_current, narrow_pairs, metadata);
    if (operation) {
        sg_pass p{};
        p.compute = true;
        sg_begin_pass(&p);
        sg_apply_pipeline(restore_pipeline);
        sg_bindings b{};
        b.views[0] = metadata.view();
        b.views[1] = narrowphase.diagnostics().view();
        b.views[2] = collider_current.view();
        b.views[3] = move_stats.view();
        b.views[7] = narrow_command.view();
        sg_apply_bindings(&b);
        sg_dispatch(1, 1, 1);
        sg_end_pass();
        const Storage *pairs = &narrow_pairs;
        if (operation == 2 && !f.error) {
            const auto bounds = collider_bounds.build(collider_proxies, collider_geometry, collider_current,
                                                      collider_previous, metadata);
            pairs = &broadphase.build(bounds.minimum, bounds.maximum, bounds_filters, metadata);
        }
        const auto &again =
            narrowphase.build(collider_proxies, collider_geometry, collider_current, *pairs, metadata);
        require(again.buffer().id == generated_contacts->buffer().id, "retained contact output");
    }
    bool rejected = false;
    try {
        narrowphase.build(collider_proxies, collider_geometry, collider_current, narrow_pairs,
                          narrowphase.diagnostics());
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "narrow internal metadata alias rejected");
}

#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
std::vector<Record> read(const Storage &storage);
void check_narrow() {
    const auto &f = narrow_data;
    const auto meta = read(metadata)[0], diag = read(narrowphase.diagnostics())[0];
    require(meta.x == f.proxies && meta.w == f.samples, "narrow active counts preserved");
    require(meta.z == f.error && diag.z == f.error, "narrow error flags");
    const unsigned count = unsigned(narrow_expected.size() / 4);
    require(meta.y == (f.error ? 0 : count), "narrow contact count vs reference");
    require(diag.x == ((!f.error || (f.error == 512 && operation == 0)) ? count : 0) &&
                diag.y == f.config.contact_capacity,
            "required contact capacity");
    require(diag.w == f.count || (operation == 2 && !f.error && diag.w < f.count),
            "resident candidate input count");
    if (!f.error) {
        const auto actual = read(*generated_contacts);
        std::vector<unsigned> starts(f.count + 1, count);
        unsigned cursor = 0;
        for (unsigned i = 0; i < f.count; ++i) {
            starts[i] = cursor;
            while (cursor < count && narrow_expected[4 * cursor].x == 2 * i)
                ++cursor;
        }
        std::vector<bool> matched(count);
        for (unsigned i = 0; i < count; ++i) {
            const auto id = actual[4 * i];
            require(id.x % 2 == 0 && id.y == id.x + 1 && id.y < f.proxies && id.w == 0,
                    "canonical contact participants");
            auto a = fidgets::tests::unpack(actual[4 * i + 1]), b = fidgets::tests::unpack(actual[4 * i + 2]),
                 n = fidgets::tests::unpack(actual[4 * i + 3]);
            require(a[3] == 0 && b[3] == 0, "witness padding");
            double norm = 0, gap = 0;
            for (unsigned k = 0; k < 3; ++k) {
                norm += double(n[k]) * n[k];
                gap += (double(b[k]) - a[k]) * n[k];
            }
            require(std::abs(norm - 1) < 2e-4 && std::abs(gap - n[3]) < 1e-3,
                    "unit contact normal and signed separation");
            bool found = false;
            for (unsigned j = starts[id.x / 2]; j < starts[id.x / 2 + 1]; ++j) {
                if (matched[j])
                    continue;
                bool equal = true;
                for (unsigned r = 1; r < 4; ++r) {
                    auto got = fidgets::tests::unpack(actual[4 * i + r]),
                         expected = fidgets::tests::unpack(narrow_expected[4 * j + r]);
                    for (unsigned k = 0; k < 4; ++k) {
                        const double tolerance = r == 3 ? 1e-3 : 2e-4 + 4e-6 * std::abs(expected[k]);
                        equal &= std::isfinite(got[k]) && std::abs(double(got[k]) - expected[k]) <= tolerance;
                    }
                }
                if (equal) {
                    matched[j] = true;
                    found = true;
                    break;
                }
            }
            require(found, "GPU manifold matches independent retained CPU collision geometry");
        }
    }
    if (operation) {
        const auto before = fidgets::tests::narrow_reference(f, false);
        require(read(move_stats)[0].x == (f.error ? 0 : before.size() / 4),
                "GPU captured previous contact count");
        if (test_case == 35)
            require(meta.y == 1 && before.empty(), "resident movement creates contact");
    }
    std::printf("narrow case=%u operation=%u contacts=%u errors=%u passed\n", test_case, operation, meta.y,
                meta.z);
}
#endif
