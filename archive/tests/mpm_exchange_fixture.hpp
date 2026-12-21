// Included inside the diagnostic executable namespace after read()/require().
MpmRigidExchangeStage exchange_stage;
Storage exchange_input, exchange_metadata;
Record exchange_pack(avbd::float3 v, float w = 0) {
  float f[4]{v.x, v.y, v.z, w};
  Record r;
  std::memcpy(&r, f, 16);
  return r;
}
void run_exchange() {
  const unsigned capacity = 129, count = test_case == 27 ? 129 : 2;
  std::vector<Record> input(
      8 * capacity, Record{0x7fc00000u, 0x7fc00000u, 0x7fc00000u, 0x7fc00000u}),
      expected(3 * capacity);
  for (unsigned i = 0; i < count; ++i) {
    MpmRigidContact c;
    const float masses[]{.01f, 1, 100};
    c.grid_mass = masses[i % 3];
    c.body_mass = masses[(i / 3) % 3];
    c.friction = float((i / 9) % 3) * .5f;
    c.grid_velocity = {1, -2, -3};
    c.body_velocity = {.1f, .2f, .3f};
    c.body_angular_velocity = {.3f, -.1f, .2f};
    c.body_center = {-1, 0, .2f};
    c.point = {.5f, -.2f, .3f};
    c.normal = avbd::normalize(avbd::float3{.2f, .4f, 1});
    c.body_rotation = avbd::normalize(avbd::quat{.1f, .2f, .3f, .9f});
    c.body_inertia = avbd::float3{.3f, .8f, .9f} * c.body_mass;
    if (test_case == 28)
      c.body_mass = 0;
    if (test_case == 29) {
      c.grid_velocity = c.normal * 3;
      c.body_velocity = c.body_angular_velocity = {};
    }
    if (test_case == 35) {
      c.body_rotation.x *= 1e20f;
      c.body_rotation.y *= 1e20f;
      c.body_rotation.z *= 1e20f;
      c.body_rotation.w *= 1e20f;
    }
    const auto result = exchange_mpm_rigid(c);
    input[8 * i] = exchange_pack(c.grid_velocity, c.grid_mass);
    input[8 * i + 1] = exchange_pack(c.body_velocity, c.body_mass);
    input[8 * i + 2] = exchange_pack(c.body_angular_velocity, c.friction);
    input[8 * i + 3] = exchange_pack(c.body_center);
    input[8 * i + 4] = exchange_pack(c.point);
    input[8 * i + 5] = exchange_pack(c.normal);
    input[8 * i + 6] = exchange_pack(c.body_inertia);
    input[8 * i + 7] =
        exchange_pack({c.body_rotation.x, c.body_rotation.y, c.body_rotation.z},
                      c.body_rotation.w);
    expected[3 * i] = exchange_pack(result.grid_impulse, result.normal_impulse);
    expected[3 * i + 1] =
        exchange_pack(result.body_impulse, float(result.dissipation));
    expected[3 * i + 2] =
        exchange_pack(result.body_angular_impulse, float(result.boundary_work));
  }
  unsigned error = (test_case >= 30 && test_case <= 32) || test_case == 36
                       ? invalid_mpm_state
                   : test_case == 33 ? 8u
                   : test_case == 34 ? capacity_exceeded
                                     : 0;
  if (test_case == 30)
    input[0].w = 0;
  if (test_case == 31)
    input[5] = exchange_pack({0, 0, 2});
  if (test_case == 32)
    input[6].x = 0;
  if (test_case == 36)
    input[7] = {};
  Record meta{test_case == 34 ? capacity + 1 : count, 0,
              test_case == 33 ? 8u : 0u, 4321};
  require(
      exchange_stage.setup(capacity) &&
          exchange_input.setup(8 * capacity, "physics-state-mpm-exchange-input",
                               input.data()) &&
          exchange_metadata.setup(1, "physics-state-mpm-exchange-meta", &meta),
      "exchange setup");
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.mpmExpected = ({
          input : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + $1)),
          output : Array.from(HEAPU32.subarray($2 >>> 2, ($2 >>> 2) + $3)),
          error : $4,
          count : $5
        });
        window.__mpmAudit.begin();
      },
      input.data(), input.size() * 4, expected.data(), expected.size() * 4,
      error, meta.x);
#endif
  exchange_stage.evaluate(exchange_input, exchange_metadata);
  exchange_stage.evaluate(exchange_input, exchange_metadata);
  sg_commit();
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.__mpmAudit.end();
        window.mpmFixtureResult = ({testCase : $0});
      },
      test_case);
#else
  const auto status = read(exchange_metadata)[0];
  const auto after = read(exchange_input);
  require(status.x == meta.x && status.y == (error ? 0 : count) &&
              status.z == error && status.w == 4321,
          "exchange metadata");
  require(std::memcmp(input.data(), after.data(), input.size() * 16) == 0,
          "exchange source changed");
  if (!error) {
    const auto output = read(exchange_stage.output());
    for (unsigned i = 0; i < output.size(); ++i) {
      float a[4], b[4];
      std::memcpy(a, &output[i], 16);
      std::memcpy(b, &expected[i], 16);
      for (unsigned k = 0; k < 4; ++k)
        require(std::isfinite(a[k]) &&
                    std::abs(a[k] - b[k]) < 3e-5f + 3e-5f * std::abs(b[k]),
                "CPU MPM rigid exchange");
    }
  }
  std::printf("MPM exchange case=%u contacts=%u error=%u passed\n", test_case,
              count, error);
  ++test_case;
#endif
}
