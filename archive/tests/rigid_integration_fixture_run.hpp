#pragma once
// Included after the primal fixture's shared resources.
bool integrating = false;
RigidIntegration rigid_integration;
Storage integration_velocity, integration_settings;
fidgets::tests::IntegrationCase integration_data;
fidgets::tests::IntegrationReference integration_expected;
void run_integration() {
    integration_data = fidgets::tests::integration_case(test_case, operation);
    const auto &f = integration_data;
    capacity = f.capacity;
    if (rigid_integration.capacity() != capacity)
        require(rigid_integration.setup(capacity), "integration setup");
    if (rigid_primal.capacity() != capacity)
        require(rigid_primal.setup(capacity), "integration primal setup");
    require(collider_current.setup(2 * capacity, "physics-state-fixture-collider-current", f.pose.data()),
            "integration poses");
    require(integration_velocity.setup(3 * capacity, "physics-state-fixture-integration-velocity",
                                       f.velocity.data()),
            "integration velocities");
    require(primal_properties.setup(capacity, "physics-state-fixture-primal-properties", f.properties.data()),
            "integration properties");
    require(primal_forces.setup(7 * capacity, "physics-state-fixture-primal-forces", f.forces.data()),
            "integration force blocks");
    require(primal_step.setup(1, "physics-state-fixture-primal-step", &f.primal_step),
            "integration primal step");
    require(integration_settings.setup(2, "physics-state-fixture-integration-settings", f.settings),
            "integration settings");
    initial_meta = {f.count, 0, test_case == 28 ? 524288u : 0u, f.count};
    require(metadata.setup(1, "physics-state-fixture-meta", &initial_meta), "integration metadata");
    bool rejected = false;
    try {
        rigid_integration.finish(collider_current, integration_velocity, primal_properties,
                                 integration_settings, metadata);
    } catch (const std::logic_error &) {
        rejected = true;
    }
    require(rejected, "integration finish requires begin");
    integration_expected = fidgets::tests::integration_reference(f);
    if (test_case == 13 && operation == 0)
        std::printf("integration workspace capacity=%u bytes=%llu\n", capacity,
                    static_cast<unsigned long long>(rigid_integration.resident_bytes()));
#if defined(__EMSCRIPTEN__)
    EM_ASM(
        {
            window.computeIntegrationExpected = ({
                pose : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $2 * 8)),
                velocity : Array.from(HEAPU32.subarray($1 >>> 2, ($1 >>> 2) + $2 * 12))
            });
            window.computeIntegrationInitial = ({
                pose : Array.from(HEAPU32.subarray($3 >>> 2, ($3 >>> 2) + $2 * 8)),
                velocity : Array.from(HEAPU32.subarray($4 >>> 2, ($4 >>> 2) + $2 * 12)),
                properties : Array.from(HEAPU32.subarray($5 >>> 2, ($5 >>> 2) + $2 * 4))
            });
            if (window.__computeAudit)
                window.__computeAudit.begin();
        },
        integration_expected.pose.data(), integration_expected.velocity.data(), capacity, f.pose.data(),
        f.velocity.data(), f.properties.data());
#endif
    for (unsigned n = 0; n < f.steps; ++n) {
        rigid_integration.begin(collider_current, integration_velocity, primal_properties,
                                integration_settings, metadata);
        if (n == 0) {
            bool duplicate = false;
            try {
                rigid_integration.begin(collider_current, integration_velocity, primal_properties,
                                        integration_settings, metadata);
            } catch (const std::logic_error &) {
                duplicate = true;
            }
            require(duplicate, "duplicate integration begin rejected");
        }
        for (unsigned k = 0; k < 2; ++k)
            rigid_primal.solve(rigid_integration.working(), rigid_integration.target(), primal_properties,
                               primal_forces, primal_step, metadata);
        rigid_integration.finish(collider_current, integration_velocity, primal_properties,
                                 integration_settings, metadata);
    }
}
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
void check_integration() {
    const auto &f = integration_data;
    auto meta = read(metadata)[0];
    auto pose = read(collider_current), velocity = read(integration_velocity),
         diag = read(rigid_integration.diagnostics());
    if(test_case==30)
        require(velocity[0].x==f.velocity[0].x&&velocity[0].y==f.velocity[0].y&&velocity[0].z==f.velocity[0].z,
                "free velocity survives sub-ULP displacement");
    if (meta.z != f.error)
        std::fprintf(stderr, "integration case=%u op=%u actual error=%u expected=%u\n", test_case, operation,
                     meta.z, f.error);
    require(meta.x == f.count && meta.w == f.count && meta.z == f.error && meta.y == (f.error ? 0 : f.count),
            "integration metadata");
    unsigned flags = 0;
    for (unsigned i = 0; i < capacity; ++i)
        flags |= diag[i].w;
    require(flags == f.error && std::memcmp(&diag.back(), &meta, sizeof(Record)) == 0,
            "integration device error gate");
    if (f.error) {
        require(std::memcmp(pose.data(), f.pose.data(), pose.size() * sizeof(Record)) == 0,
                "failed interval preserves poses");
        require(std::memcmp(velocity.data(), f.velocity.data(), velocity.size() * sizeof(Record)) == 0,
                "failed interval preserves velocities");
    } else
        for (unsigned i = 0; i < capacity; ++i) {
            if (i >= f.count || f.velocity[i].w == 0) {
                for (unsigned k = 0; k < 2; ++k)
                    require(std::memcmp(&pose[k * capacity + i], &f.pose[k * capacity + i], sizeof(Record)) ==
                                0,
                            "fixed/inactive pose bits");
                for (unsigned k = 0; k < 3; ++k)
                    require(std::memcmp(&velocity[k * capacity + i], &f.velocity[k * capacity + i],
                                        sizeof(Record)) == 0,
                            "fixed/inactive velocity bits");
                continue;
            }
            require(pose[i].w == f.pose[i].w, "integrated position reserved word");
            auto p = fidgets::tests::unpack(pose[i]),
                 ep = fidgets::tests::unpack(integration_expected.pose[i]);
            auto q = fidgets::tests::unpack(pose[capacity + i]),
                 eq = fidgets::tests::unpack(integration_expected.pose[capacity + i]);
            double norm = 0, dot = 0;
            for (unsigned k = 0; k < 4; ++k) {
                norm += double(q[k]) * q[k];
                dot += double(q[k]) * eq[k];
            }
            require(std::abs(norm - 1) < 2e-5, "integration unit quaternion");
            if (test_case == 1 || test_case == 22)
                require(std::memcmp(&pose[capacity + i], &f.pose[capacity + i], sizeof(Record)) == 0,
                        "exact integrated rest orientation");
            for (unsigned k = 0; k < 3; ++k)
                require(std::isfinite(p[k]) && std::abs(p[k] - ep[k]) < 2e-4f + 2e-4f * std::abs(ep[k]),
                        "integrated CPU position");
            for (unsigned k = 0; k < 4; ++k)
                require(std::isfinite(q[k]) && std::abs(q[k] - (dot < 0 ? -eq[k] : eq[k])) < 3e-4f,
                        "integrated CPU orientation");
            for (unsigned j = 0; j < 3; ++j) {
                auto v = fidgets::tests::unpack(velocity[j * capacity + i]),
                     ev = fidgets::tests::unpack(integration_expected.velocity[j * capacity + i]);
                require(velocity[j * capacity + i].w == f.velocity[j * capacity + i].w,
                        "velocity reserved word");
                for (unsigned k = 0; k < 3; ++k)
                    require(std::isfinite(v[k]) && std::abs(v[k] - ev[k]) < 1e-3f + 1e-4f * std::abs(ev[k]),
                            "integrated CPU velocity");
            }
            if (test_case >= 4 && test_case <= 6) {
                auto m = fidgets::tests::unpack(f.properties[i]),
                     q0 = fidgets::tests::unpack(f.pose[capacity + i]),
                     w0 = fidgets::tests::unpack(f.velocity[capacity + i]),
                     w = fidgets::tests::unpack(velocity[capacity + i]);
                fidgets::avbd::float3 principal{m[1], m[2], m[3]}, initial_w{w0[0], w0[1], w0[2]},
                    final_w{w[0], w[1], w[2]};
                auto initial_l =
                    fidgets::physics::inertia_multiply(principal, {q0[0], q0[1], q0[2], q0[3]}, initial_w);
                auto final_l =
                    fidgets::physics::inertia_multiply(principal, {q[0], q[1], q[2], q[3]}, final_w);
                require(fidgets::avbd::length(final_l - initial_l) <
                            1e-5f + 5e-4f * fidgets::avbd::length(initial_l),
                        "free world angular momentum");
                float initial_energy = fidgets::avbd::dot(initial_l, initial_w),
                      final_energy = fidgets::avbd::dot(final_l, final_w);
                require(std::abs(final_energy - initial_energy) < 1e-5f + 2e-3f * initial_energy,
                        "free rotation energy");
            }
            if (test_case == 2 || test_case == 3 || test_case == 29 || test_case == 21) {
                auto initial = fidgets::tests::unpack(f.pose[i]), v = fidgets::tests::unpack(f.velocity[i]),
                     g = fidgets::tests::unpack(f.settings[0]);
                if (test_case == 21)
                    g[3] = -10;
                for (unsigned k = 0; k < 3; ++k) {
                    double expected = initial[k] + double(f.steps) * g[0] * v[k] +
                                      double(f.steps) * (f.steps + 1) * .5 * g[0] * g[0] * g[k + 1];
                    require(std::abs(p[k] - expected) < 2e-4 + 2e-4 * std::abs(expected),
                            "analytic linear integration");
                }
            }
        }
    std::printf("integration case=%u operation=%u steps=%u count=%u errors=%u passed\n", test_case, operation,
                f.steps, meta.y, meta.z);
}
#endif
