RigidWorld mpm_scene_world;
void run_mpm_scene_stability() {
  auto scene = fidgets::scenes::material_spring_plate();
  scene.impulses = {{0, 500, {.15f, 0, 0}, {0, 0, .25f}},
                    {0, 1000, {-.15f, 0, 0}, {0, 0, .25f}}};
  RigidWorldCapacity caps;
  caps.pairs = 128;
  caps.contacts = 256;
  caps.colors = 1;
  caps.coloring_rounds = 1;
  const auto initial = pack_mpm(scene.mpm[0].grid, scene.mpm[0].points);
  require(mpm_scene_world.setup(scene, caps), "sustained material world setup");
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.mpmExpected = ({
          initial : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + 972))
        });
        window.__mpmAudit.begin();
      },
      initial.points.data());
#endif
  for (unsigned step = 0; step < 2000; ++step) {
    mpm_scene_world.step();
    sg_commit();
  }
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.__mpmAudit.end();
        window.mpmFixtureResult = ({testCase : $0});
      },
      test_case);
#else
  const auto clock = read(mpm_scene_world.clock()),
             metadata = read(mpm_scene_world.mpm_metadata()),
             state = read(mpm_scene_world.mpm_particles()),
             poses = read(mpm_scene_world.poses());
  std::printf("MPM sustained clock=%u,%u,%u,%u material=%u,%u,%u,%u\n",
              clock[0].x, clock[0].y, clock[0].z, clock[0].w, metadata[0].x,
              metadata[0].y, metadata[0].z, metadata[0].w);
  const auto retry=read(mpm_scene_world.retry_state()), common=read(mpm_scene_world.metadata());
  std::printf("MPM sustained common=%u,%u,%u,%u retry=%u,%u,%u,%u / %u,%u,%u,%u\n",
    common[0].x,common[0].y,common[0].z,common[0].w,
    retry[0].x,retry[0].y,retry[0].z,retry[0].w,retry[1].x,retry[1].y,retry[1].z,retry[1].w);
  require(clock[0].x == 2000 && clock[0].y == 0 && clock[0].z == 0 &&
              clock[0].w == 1 && metadata[0].x == 27 && metadata[0].z == 0,
          "sustained material accepts every interval");
  float max_speed = 0, min_z = 100, max_z = -100;
  for (unsigned i = 0; i < 27; ++i) {
    float p[36];
    std::memcpy(p, &state[9 * i], sizeof(p));
    for (float v : p)
      require(std::isfinite(v), "finite sustained material state");
    require(std::abs(p[0]) < .8f && std::abs(p[1]) < .8f && p[2] > -.1f &&
                p[2] < 1.2f,
            "sustained material remains in scene bounds");
    require(state[9 * i].w == initial.points[9 * i].w &&
                state[9 * i + 1].w == initial.points[9 * i + 1].w &&
                p[32] >= .2f && p[32] <= 5,
            "sustained mass, reference volume and J");
    const float speed = std::sqrt(p[4] * p[4] + p[5] * p[5] + p[6] * p[6]);
    require(speed < 2, "bounded sustained material speed");
    max_speed = std::max(max_speed, speed);
    min_z = std::min(min_z, p[2]);
    max_z = std::max(max_z, p[2]);
  }
  float plate[4];
  std::memcpy(plate, poses.data(), 16);
  require(std::abs(plate[0]) < .3f && std::abs(plate[1]) < .3f &&
              plate[2] > -.15f && plate[2] < .5f,
          "material plate remains supported");
  std::printf("MPM material scene 2000 intervals: final z=[%g,%g], max "
              "speed=%g passed\n",
              min_z, max_z, max_speed);
  ++test_case;
#endif
}
void run_mpm_world() {
  mpm_scene_world.shutdown();
  material_step.shutdown();
  material_rigid.shutdown();
  contact_solve.shutdown();
  transfer.shutdown();
  if (test_case == 81) {
    run_mpm_scene_stability();
    return;
  }
  SceneDescription scene;
  scene.world.timestep = test_case == 79 ? .5 : test_case == 80 ? .1 : .001;
  scene.world.gravity_z = 0;
  scene.world.damping = 0;
  scene.world.iterations = 8;
  scene.world.max_step_halvings = test_case == 80 ? 2 : 0;
  SceneMpm material;
  material.name = "resident material";
  material.grid.size = {5, 5, 5};
  material.grid.spacing = .25f;
  MpmPoint particle;
  particle.position = {.5f, .5f, .5f};
  particle.velocity = {0, 0, test_case == 77 ? -.1f : -1.0f};
  particle.mass = 1;
  particle.rest_volume = .01f;
  particle.material = {0, 0, 0};
  material.points.push_back(particle);
  scene.mpm.push_back(material);
  if (test_case == 78 || test_case == 79) {
    SceneBody body;
    body.name = "reaction plate";
    body.description.position = {.5f, .5f, 0};
    body.description.size = {4, 4, .5f};
    body.description.density = .25f;
    body.description.friction = 0;
    scene.bodies.push_back(body);
  }
  const auto initial = pack_mpm(material.grid, material.points);
  RigidWorldCapacity caps;
  caps.pairs = 16;
  caps.contacts = 16;
  caps.colors = 4;
  caps.mpm_contacts = 64;
  caps.mpm_iterations = 8;
  require(mpm_scene_world.setup(scene, caps) && mpm_scene_world.has_mpm(),
          "resident MPM world setup");
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.mpmExpected = ({
          initial : Array.from(HEAPU32.subarray($0 >>> 2, ($0 >>> 2) + 36)),
          rejected : $1,
          steps : $2,
          z : $3
        });
        window.__mpmAudit.begin();
      },
      initial.points.data(), test_case == 79, 1, test_case == 80 ? .4 : .4999);
#endif
  mpm_scene_world.step();
  sg_commit();
#if defined(__EMSCRIPTEN__)
  EM_ASM(
      {
        window.__mpmAudit.end();
        window.mpmFixtureResult = ({testCase : $0});
      },
      test_case);
#else
  const auto state = read(mpm_scene_world.mpm_particles()),
             previous = read(mpm_scene_world.previous_mpm_particles()),
             clock = read(mpm_scene_world.clock()),
             meta = read(mpm_scene_world.metadata());
  if (test_case == 80) {
    const auto retry = read(mpm_scene_world.retry_state());
    require(retry[0].x == 1 && retry[0].y == 2 && retry[0].z == 1 &&
                retry[0].w == 3 && retry[1].x == 1 && retry[1].z == 0,
            "MPM interval retries as two half steps");
    std::printf("MPM retry clock=%u,%u,%u,%u meta=%u,%u,%u,%u "
                "state=%u,%u,%u,%u / %u,%u,%u,%u\n",
                clock[0].x, clock[0].y, clock[0].z, clock[0].w, meta[0].x,
                meta[0].y, meta[0].z, meta[0].w, retry[0].x, retry[0].y,
                retry[0].z, retry[0].w, retry[1].x, retry[1].y, retry[1].z,
                retry[1].w);
  }
  require(std::memcmp(previous.data(), initial.points.data(), 144) == 0,
          "MPM previous covers outer interval");
  if (test_case == 79) {
    require(clock[0].x == 0 && clock[0].z != 0 && meta[0].z != 0 &&
                std::memcmp(state.data(), initial.points.data(), 144) == 0,
            "resident rejection preserves material and clock");
  } else {
    require(clock[0].x == 1 && clock[0].y == 0 && clock[0].z == 0 &&
                clock[0].w == 1 && meta[0].z == 0,
            "resident accepted MPM clock");
    float position[4], velocity[4];
    std::memcpy(position, &state[0], 16);
    std::memcpy(velocity, &state[1], 16);
    require(state[0].w == initial.points[0].w &&
                state[1].w == initial.points[1].w,
            "resident material mass/rest volume");
    if (test_case == 78) {
      const auto body = read(mpm_scene_world.velocities());
      float bv;
      std::memcpy(&bv, &body[0].z, 4);
      require(bv < 0 && velocity[2] > -1 &&
                  std::abs(velocity[2] + 2 * bv + 1) < 3e-5f,
              "resident two-way material momentum");
    } else
      require(
          std::abs(position[2] - (test_case == 80 ? .4f : .4999f)) < 2e-5f &&
              std::abs(velocity[2] - (test_case == 80 ? -1.0f : -.1f)) < 2e-5f,
          "resident material translation");
  }
  std::printf("MPM resident world case=%u clock=%u error=%u passed\n",
              test_case, clock[0].x, clock[0].z);
  ++test_case;
#endif
}
