void run_curved_surface() {
  surface_mesh.shutdown();
  surface_field.shutdown();
  MpmSurfaceGrid grid;
  grid.origin = {-.3f, -.3f, -.3f};
  grid.size = {13, 13, 13};
  grid.spacing = .05f;
  grid.support = .3f;
  MpmPoint particle;
  particle.mass = 1;
  particle.rest_volume = .008f;
  MpmGridDescription physics_grid;
  physics_grid.origin = {-1, -1, -1};
  const auto packed = pack_mpm(physics_grid, {particle});
  const Record metadata{1, 0, test_case == 96 ? unsigned(invalid_mpm_state) : 0,
                        0},
      empty{};
  const float iso = .1f;
  const double h = grid.support,
               peak = particle.rest_volume * 315 /
                      (64 * 3.14159265358979323846 * h * h * h),
               radius = h * std::sqrt(1 - std::cbrt(double(iso) / peak));
  require(surface_points.setup(9, "physics-state-surface-fixture-points",
                               packed.points.data()) &&
              surface_material.setup(
                  1, "physics-state-surface-fixture-material", &metadata) &&
              surface_empty.setup(1, "physics-state-surface-fixture-empty",
                                  &empty) &&
              surface_field.setup(1, grid) &&
              surface_mesh.setup(grid.size, iso),
          "curved surface setup");
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.mpmExpected = ({
          radius : $0,
          empty : $1,
          initial : Array.from(HEAPU32.subarray($2 >>> 2, ($2 >>> 2) + 36))
        });
        window.__mpmAudit.begin();
      },
      radius, test_case == 97, packed.points.data());
#endif
  for (unsigned i = 0; i < 2; ++i) {
    surface_field.build(surface_points, i == 1 && test_case == 97
                                            ? surface_empty
                                            : surface_material);
    surface_mesh.build(surface_field.field(), surface_field.metadata(),
                       surface_field.geometry());
  }
  sg_commit();
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.__mpmAudit.end();
        window.mpmFixtureResult = ({testCase : $0});
      },
      test_case);
#else
  const auto vertices = read(surface_mesh.vertices()),
             meta = read(surface_mesh.metadata()),
             source = read(surface_points);
  require(meta[0].z == 0 && (test_case == 97 ? meta[0].y == 0 : meta[0].y > 0),
          "curved active prefix");
  require(std::memcmp(source.data(), packed.points.data(), 144) == 0,
          "curved source preserved");
  using Key = std::array<long long, 3>;
  std::map<std::pair<Key, Key>, unsigned> edges;
  double area = 0, volume = 0;
  for (unsigned i = 0; i < vertices.size() / 6; ++i) {
    float v[24];
    std::memcpy(v, &vertices[6 * i], sizeof(v));
    if (i >= meta[0].y) {
      for (float x : v)
        require(x == 0, "curved unused output cleared");
      continue;
    }
    avbd::float3 p[3], normal[3];
    Key keys[3];
    for (unsigned j = 0; j < 3; ++j) {
      const float *a = v + 8 * j;
      for (unsigned k = 0; k < 8; ++k)
        require(std::isfinite(a[k]), "finite curved vertex");
      require(a[3] == 1 && a[7] == 0, "curved vertex ABI");
      p[j] = {a[0], a[1], a[2]};
      normal[j] = {a[4], a[5], a[6]};
      const float r = avbd::length(p[j]);
      require(std::abs(double(r) - radius) < .02, "curved analytic radius");
      require(std::abs(avbd::length(normal[j]) - 1) < 2e-5f &&
                  avbd::dot(p[j], normal[j]) / r > .95f,
              "curved outward normal");
      for (unsigned k = 0; k < 3; ++k)
        keys[j][k] = std::llround(double(a[k]) * 1e6);
    }
    const auto face = avbd::cross(p[1] - p[0], p[2] - p[0]);
    require(avbd::dot(face, normal[0] + normal[1] + normal[2]) > 0,
            "curved outward winding");
    area += .5 * avbd::length(face);
    volume += avbd::dot(p[0], avbd::cross(p[1], p[2])) / 6;
    for (unsigned j = 0; j < 3; ++j) {
      auto a = keys[j], b = keys[(j + 1) % 3];
      if (b < a)
        std::swap(a, b);
      ++edges[{a, b}];
    }
  }
  for (const auto &[edge, count] : edges) {
    if(count!=2) std::printf("Unmatched curved edge count=%u (%lld,%lld,%lld)-(%lld,%lld,%lld)\n",count,edge.first[0],edge.first[1],edge.first[2],edge.second[0],edge.second[1],edge.second[2]);
    require(count == 2, "closed curved manifold edge");
  }
  if (test_case != 97) {
    const double a = 4 * 3.14159265358979323846 * radius * radius,
                 vol = a * radius / 3;
    require(std::abs(area / a - 1) < .1 && std::abs(volume / vol - 1) < .1,
            "curved area and enclosed volume");
  }
  std::printf("MPM curved case=%u triangles=%u area=%g volume=%g passed\n",
              test_case, meta[0].y, area, volume);
  ++test_case;
#endif
}
