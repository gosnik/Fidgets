MpmSurfaceField surface_field;
Storage surface_points, surface_material, surface_empty;
void run_surface_field() {
  mpm_scene_world.shutdown();
  surface_field.shutdown();
  MpmSurfaceGrid grid;
  grid.origin = {-.2f, -.2f, -.3f};
  grid.size = {5, 5, 7};
  grid.spacing = .1f;
  grid.support = .3f;
  require(!surface_field.setup(0, grid), "surface zero capacity rejected");
  auto invalid = grid;
  invalid.support = 0;
  require(!surface_field.setup(2, invalid), "surface zero support rejected");
  invalid = grid;
  invalid.size = {128, 128, 128};
  require(!surface_field.setup(2, invalid), "surface excessive grid rejected");
  invalid = grid;
  invalid.size = {17,17,17};
  require(!surface_field.setup(65536, invalid), "surface work bound rejected");
  std::vector<MpmPoint> input(2);
  input[0].mass = 1;
  input[0].rest_volume = .008f;
  input[1].position = {.05f, 0, .05f};
  input[1].mass = 2;
  input[1].rest_volume = .006f;
  input[1].volume_ratio = .8f;
  MpmGridDescription physics_grid;
  physics_grid.origin = {-1,-1,-1};
  auto packed = pack_mpm(physics_grid, input);
  if (test_case == 87)
    packed.points[0].x = 0x7fc00000u;
  const unsigned count = test_case == 83 ? 2 : test_case == 86 ? 3 : 1;
  const unsigned error = test_case == 86   ? capacity_exceeded
                         : test_case == 87 ? invalid_mpm_state
                                           : 0;
  const Record material{count, 0,
                        test_case == 85 ? unsigned(invalid_mpm_state) : 0, 123},
      empty{};
  require(surface_points.setup(18, "physics-state-surface-fixture-points",
                               packed.points.data()) &&
              surface_material.setup(
                  1, "physics-state-surface-fixture-material", &material) &&
              surface_empty.setup(1, "physics-state-surface-fixture-empty",
                                  &empty) &&
              surface_field.setup(2, grid),
          "surface field setup");
  bool rejected = false;
  try {
    surface_field.build(surface_points, surface_field.metadata());
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "surface workspace alias rejected");
  const unsigned final_count = test_case == 84 ? 0 : count;
  std::vector<float> expected(175 * 4);
  const auto density = [&](double x, double y, double z) {
    double sum = 0, h = grid.support;
    for (unsigned p = 0; p < final_count; ++p) {
      const auto &v = input[p];
      double dx = x - v.position.x, dy = y - v.position.y,
             dz = z - v.position.z;
      double q = (dx * dx + dy * dy + dz * dz) / (h * h);
      if (q >= 1)
        continue;
      sum += double(v.rest_volume) * v.volume_ratio * 315 /
             (64 * 3.14159265358979323846 * h * h * h) * std::pow(1 - q, 3);
    }
    return sum;
  };
  if (!error)
    for (unsigned i = 0; i < 175; ++i) {
      const double x = double(grid.origin.x) + double(grid.spacing) * (i % 5),
                   y = double(grid.origin.y) +
                       double(grid.spacing) * ((i / 5) % 5),
                   z = double(grid.origin.z) + double(grid.spacing) * (i / 25),
                   e = 1e-5;
      expected[4 * i] = float(density(x, y, z));
      expected[4 * i + 1] =
          float((density(x + e, y, z) - density(x - e, y, z)) / (2 * e));
      expected[4 * i + 2] =
          float((density(x, y + e, z) - density(x, y - e, z)) / (2 * e));
      expected[4 * i + 3] =
          float((density(x, y, z + e) - density(x, y, z - e)) / (2 * e));
    }
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.mpmExpected = ({
          field : Array.from(HEAPF32.subarray($0 >>> 2, ($0 >>> 2) + 700)),
          initial : Array.from(HEAPU32.subarray($1 >>> 2, ($1 >>> 2) + 72)),
          error : $2,
          count : $3
        });
        window.__mpmAudit.begin();
      },
      expected.data(), packed.points.data(), error, final_count);
#endif
  surface_field.build(surface_points, surface_material);
  surface_field.build(surface_points,
                      test_case == 84 ? surface_empty : surface_material);
  sg_commit();
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.__mpmAudit.end();
        window.mpmFixtureResult = ({testCase : $0});
      },
      test_case);
#else
  const auto field = read(surface_field.field()),
             metadata = read(surface_field.metadata()),
             source = read(surface_points);
  require(metadata[0].x == 175 && metadata[0].y == (error ? 0 : 175) &&
              metadata[0].z == error && metadata[0].w == final_count,
          "surface metadata");
  require(std::memcmp(source.data(), packed.points.data(), 72 * 4) == 0,
          "surface leaves accepted particles unchanged");
  std::vector<float> actual(700);
  std::memcpy(actual.data(), field.data(), 700 * 4);
  for (unsigned i = 0; i < 700; ++i) {
    require(std::isfinite(actual[i]) &&
                std::abs(actual[i] - expected[i]) <
                    .001f + .0002f * std::abs(expected[i]),
            "surface density and finite-difference gradient");
    if (error || !final_count)
      require(actual[i] == 0, "failed/empty field cleared");
  }
  std::printf("MPM surface field case=%u error=%u passed\n", test_case, error);
  ++test_case;
#endif
}
