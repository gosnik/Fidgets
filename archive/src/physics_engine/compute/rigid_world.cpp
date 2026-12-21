#include "rigid_world.hpp"
#include "mpm_packing.hpp"
#include "../../../shaders/rigid_world.glsl.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <tuple>

namespace fidgets::physics::compute {
static_assert(sizeof(RigidWorldRecord_t) == sizeof(Record));
static_assert(sizeof(rigid_world_upload_params_t) == 97 * sizeof(Record));
static_assert(sizeof(rigid_world_upload_one_params_t) == 4 * sizeof(Record));
static_assert(sizeof(rigid_world_upload_four_params_t) == 13 * sizeof(Record));
static_assert(sizeof(rigid_world_upload_eight_params_t) == 25 * sizeof(Record));
static_assert(sizeof(rigid_world_upload_sixteen_params_t) == 49 * sizeof(Record));
static_assert(sizeof(staged_upload_params_t) == sizeof(Record));
static_assert(UB_rigid_world_upload_params == UB_rigid_world_upload_one_params &&
              UB_rigid_world_upload_params == UB_rigid_world_upload_four_params &&
              UB_rigid_world_upload_params == UB_rigid_world_upload_eight_params &&
              UB_rigid_world_upload_params == UB_rigid_world_upload_sixteen_params);
namespace {
struct InputPacket { unsigned count, pipeline; };
constexpr InputPacket input_packets[] = {{32, 6}, {16, 27}, {8, 26}, {4, 25}, {1, 24}};
// All callers have at least one command remaining.
InputPacket largest_packet(unsigned remaining) {
    return *std::find_if(std::begin(input_packets), std::end(input_packets),
                         [remaining](InputPacket p) { return p.count <= remaining; });
}
std::uint32_t bits(float x) {
    std::uint32_t b;
    std::memcpy(&b, &x, 4);
    return b;
}
Record pack(avbd::float3 v, std::uint32_t w = 0) { return {bits(v.x), bits(v.y), bits(v.z), w}; }
Record floats(float a, float b, float c, float d) { return {bits(a), bits(b), bits(c), bits(d)}; }
unsigned groups(unsigned n) { return (n + 127) / 128; }
} // namespace
bool RigidWorld::setup(const SceneDescription &scene, RigidWorldCapacity caps) {
    shutdown();
    batch_compute_=caps.batch_compute;
    if(scene.mpm.size()>1||(!scene.mpm.empty()&&!scene.deformables.empty()))
        throw std::invalid_argument("GPU world requires one MPM domain without XPBD participants until their coupling is implemented");
    mpm_enabled_=!scene.mpm.empty();
    if(mpm_enabled_&&(!caps.mpm_contacts||caps.mpm_contacts>65536||!caps.mpm_iterations||caps.mpm_iterations>32))throw std::invalid_argument("Invalid GPU MPM world capacities");
    if (scene.world.max_step_halvings > 6 ||
        (scene.deformables.empty() && scene.world.max_interface_residual != 0))
        throw std::invalid_argument("GPU scenes support at most six retry halvings; interface residual "
                                    "limits need an elastic domain");
    if (!scene.deformables.empty() && scene.coupling_early_exit_tolerance != 0)
        throw std::invalid_argument("GPU coupled scenes currently require a fixed outer iteration budget");
    if (!sg_query_features().compute || sg_query_limits().max_storage_buffer_bindings_per_stage < 8)
        return false;
    if (!caps.pairs || caps.pairs > Primitives::max_capacity || !caps.contacts ||
        caps.contacts > ContactCache::max_contacts || !caps.colors || caps.colors > 64 ||
        !caps.coloring_rounds || caps.coloring_rounds > 256)
        throw std::invalid_argument("Invalid GPU rigid world capacities");
    // Shared creation validation/calibration only. The temporary CPU world never
    // steps and is destroyed before setup returns; no host pose mirror survives.
    auto initial = instantiate_scene(scene, Backend::cpu);
    unsigned face_count = 0;
    for (const auto &mesh : scene.deformables)
        if (mesh.description.collision != DeformableDesc::Collision::disabled)
            face_count += mesh.description.surface.size();
    surface_collision_ = face_count != 0;
    pointer_enabled_ = caps.pointer;
    const unsigned grain_count = scene.grains.size();
    const unsigned count = scene.bodies.size(), n = count + 1, p = std::max(1u, count + face_count),
                   j = std::max(1u, unsigned(scene.constraints.size()) + (pointer_enabled_ ? 1u : 0u));
    DeformableDesc elastic;
    std::vector<Record> node_positions, node_velocities;
    std::vector<DeviceAttachment> attachments;
    std::vector<Record> grain_surface_nodes;
    std::vector<GrainSurfaceFace> grain_surface_faces;
    std::vector<Record> surface_proxies, surface_geometry, surface_materials, surface_filters, surface_owners;
    for (unsigned mesh = 0; mesh < scene.deformables.size(); ++mesh) {
        const auto &d = scene.deformables[mesh].description;
        const unsigned first = elastic.nodes.size();
        deformables_.push_back({initial.deformables[mesh], first, unsigned(d.nodes.size())});
        elastic.nodes.insert(elastic.nodes.end(), d.nodes.begin(), d.nodes.end());
        for (unsigned local = 0; local < d.nodes.size(); ++local)
            grain_surface_nodes.push_back({local, mesh, initial.deformables[mesh].generation, 1});
        for (const auto &v : d.nodes) {
            node_positions.push_back(pack(v.position, bits(v.mass ? 1 / v.mass : 0)));
            node_velocities.push_back(pack(v.velocity));
        }
        for (unsigned i = 0; i < d.edges.size(); ++i) {
            auto e = d.edges[i];
            for (auto &node : e)
                node += first;
            elastic.edges.push_back(e);
            elastic.edge_compliances.push_back(d.edge_compliances.empty() ? d.edge_compliance
                                                                          : d.edge_compliances[i]);
        }
        for (unsigned i = 0; i < d.tetrahedra.size(); ++i) {
            auto t = d.tetrahedra[i];
            for (auto &node : t)
                node += first;
            elastic.tetrahedra.push_back(t);
            elastic.volume_compliances.push_back(d.volume_compliances.empty() ? d.volume_compliance
                                                                              : d.volume_compliances[i]);
        }
        for (auto face : d.surface) {
            for (auto &node : face)
                node += first;
            elastic.surface.push_back(face);
            if (d.collision != DeformableDesc::Collision::disabled) {
                surface_proxies.push_back(
                    {unsigned(ProxyKind::triangle), n + face[0], n + face[1], n + face[2]});
                surface_geometry.push_back(floats(0, 0, 0, .005f));
                const bool friction = d.collision == DeformableDesc::Collision::frictional_spheres ||
                                      d.collision == DeformableDesc::Collision::frictional_shapes;
                surface_materials.push_back(floats(friction ? d.friction : 0, .005f, 0, 0));
                grain_surface_faces.push_back(
                    {face,
                     mesh,
                     initial.deformables[mesh].generation,
                     {d.filter.category, d.filter.mask, static_cast<unsigned>(d.filter.group), 0},
                     friction ? d.friction : 0.f,
                     .005f});
                surface_filters.push_back(
                    {d.filter.category, d.filter.mask, static_cast<unsigned>(d.filter.group), 0});
                // Proxy owner kinds 2/3 declare sphere-only / box-and-sphere surface policies.
                surface_owners.push_back(
                    {mesh, initial.deformables[mesh].generation, 1,
                     d.collision == DeformableDesc::Collision::frictional_shapes ? 3u : 2u});
            }
        }
    }
    for (const auto &a : scene.attachments)
        attachments.push_back({a.body, deformables_[a.deformable].first + a.node, a.local_anchor});
    const unsigned node_count = node_positions.size();
    std::vector<Record> poses(2 * n), velocities(3 * n), properties(n), shapes(n), proxies(p), geometry(p),
        owners(p), materials(p), filters(p);
    std::vector<Record> edges(j), definitions(3 * j), exclusions;
    poses[2 * n - 1] = floats(0, 0, 0, 1);
    shapes[n - 1].w = 2; // Fixed world anchor, never rendered/collided.
    for (unsigned i = 0; i < count; ++i) {
        const auto &d = scene.bodies[i].description;
        auto state = initial.world->state(initial.bodies[i]);
        const auto mode = d.motion == Motion::dynamic ? 1u : d.motion == Motion::kinematic ? 2u : 0u;
        poses[i] = pack(state.position);
        poses[n + i] = floats(state.rotation.x, state.rotation.y, state.rotation.z, state.rotation.w);
        velocities[i] = pack(state.velocity, mode);
        velocities[n + i] = pack(state.angular_velocity);
        velocities[2 * n + i] = pack(initial.world->reference_body(initial.bodies[i]).prevVelocityLin);
        properties[i] = floats(state.mass, state.inertia.x, state.inertia.y, state.inertia.z);
        const unsigned kind = d.shape == Shape::sphere ? 0u : 1u;
        shapes[i] = pack(d.size, kind);
        proxies[i] = {kind, i, 0, 0};
        owners[i] = {i, initial.bodies[i].generation, 1, kind};
        geometry[i] = kind == 0 ? floats(d.size.x * .5f, 0, 0, .005f)
                                : floats(d.size.x * .5f, d.size.y * .5f, d.size.z * .5f, .005f);
        materials[i] = floats(d.friction, .005f, 0, 0);
        filters[i] = {d.filter.category, d.filter.mask, static_cast<unsigned>(d.filter.group), 0};
    }
    for (unsigned i = 0; i < face_count; ++i) {
        proxies[count + i] = surface_proxies[i];
        geometry[count + i] = surface_geometry[i];
        materials[count + i] = surface_materials[i];
        filters[count + i] = surface_filters[i];
        owners[count + i] = surface_owners[i];
    }
    for (unsigned i = 0; i < scene.constraints.size(); ++i) {
        std::visit(
            [&](const auto &d) {
                unsigned a = d.a < 0 ? count : unsigned(d.a), b = unsigned(d.b);
                edges[i] = {a, b, initial.constraints[i].generation, 0};
                if constexpr (std::is_same_v<std::decay_t<decltype(d)>, SceneSpring>) {
                    float rest = d.rest_length;
                    if (rest < 0) {
                        const auto &body_b = initial.world->reference_body(initial.bodies[b]);
                        const auto pb = avbd::transform(body_b.positionLin, body_b.positionAng, d.anchor_b);
                        auto pa = d.anchor_a;
                        if (d.a >= 0) {
                            const auto &body_a = initial.world->reference_body(initial.bodies[a]);
                            pa = avbd::transform(body_a.positionLin, body_a.positionAng, d.anchor_a);
                        }
                        rest = avbd::length(pa - pb);
                    }
                    definitions[3 * i] = pack(d.anchor_a, bits(d.stiffness));
                    definitions[3 * i + 1] = pack(d.anchor_b, bits(rest));
                    definitions[3 * i + 2] = {0, 0, 1, 0};
                    if (d.shear_stiffness != 0 || d.damping != 0)
                        definitions[3 * i + 2] = {bits(d.shear_stiffness),bits(d.damping),2,bits(float(scene.world.timestep))};
                } else {
                    auto size = scene.bodies[b].description.size;
                    if (d.a >= 0)
                        size += scene.bodies[a].description.size;
                    definitions[3 * i] = pack(d.anchor_a, bits(d.linear_stiffness));
                    definitions[3 * i + 1] = pack(d.anchor_b, bits(d.angular_stiffness));
                    definitions[3 * i + 2] = floats(avbd::lengthSq(size), INFINITY, 0, 0);
                    if (d.gear_ratio != 0) {
                        const auto qa = initial.world->state(initial.bodies[a]).rotation;
                        const auto qb = initial.world->state(initial.bodies[b]).rotation;
                        definitions[3*i] = floats(d.gear_ratio,0,2*std::atan2(qa.z,qa.w),2*std::atan2(qb.z,qb.w));
                        definitions[3*i+1] = {};
                        definitions[3*i+2] = {0,0,3,0};
                    }
                }
                if (d.a >= 0)
                    exclusions.push_back({std::min(a, b), std::max(a, b), 0, 0});
            },
            scene.constraints[i]);
    }
    std::sort(exclusions.begin(), exclusions.end(),
              [](auto a, auto b) { return std::tie(a.x, a.y) < std::tie(b.x, b.y); });
    exclusions.erase(std::unique(exclusions.begin(), exclusions.end(),
                                 [](auto a, auto b) { return a.x == b.x && a.y == b.y; }),
                     exclusions.end());
    const auto excluded = unsigned(exclusions.size());
    exclusions.resize(std::max(1u, excluded));
    struct ScheduledCommand { unsigned body; std::uint64_t step; unsigned kind; avbd::float3 a,b; };
    std::vector<ScheduledCommand> scheduled;
    for (const auto &c : scene.impulses) scheduled.push_back({c.body,c.step,c.point_space==PointSpace::local?2u:0u,c.impulse,c.point});
    for (const auto &c : scene.kinematic_velocities) scheduled.push_back({c.body,c.step,1,c.velocity,c.angular_velocity});
    std::stable_sort(scheduled.begin(), scheduled.end(), [](const auto &a, const auto &b) {
        return std::tie(a.step, a.body) < std::tie(b.step, b.body);
    });
    std::vector<Record> commands(3 * std::max(1u, unsigned(scheduled.size())));
    for (unsigned i = 0; i < scheduled.size(); ++i) {
        const auto &c = scheduled[i];
        commands[3 * i] = {c.body, std::uint32_t(c.step), std::uint32_t(c.step >> 32), c.kind};
        commands[3 * i + 1] = pack(c.a);
        commands[3 * i + 2] = pack(c.b);
    }
    const auto &reference = initial.world->reference_solver();
    const float dt = static_cast<float>(scene.world.timestep);
    Record integration[] = {floats(dt, 0, 0, scene.world.gravity_z), floats(.5f, 1e-7f, 100, 100)};
    Record primal = floats(0, 2, .5f, 1e-5f),
           joint = floats(reference.alpha, reference.betaLin, reference.betaAng, reference.gamma);
    Record contact = floats(reference.alpha, reference.betaLin, reference.gamma, 1e-5f),
           matching = floats(.08f, .5f, 0, 0);
    Record parameters[] = {
        {n, count, unsigned(scene.constraints.size()), count ? initial.bodies[0].world : 0},
        {unsigned(scheduled.size()), excluded, bits(node_count || grain_count ? 0.f : scene.world.damping), 0},
        {count + face_count, n + node_count, 0, bits(dt)}};
    Record meta{n, 0, 0, 0}, cm{count, 0, 0, n}, jm{n, unsigned(scene.constraints.size()), 0, 0}, zero{};
    const unsigned samples = surface_collision_ ? n + node_count : n;
    RigidSolveConfig rigid_config{
        n, j, caps.contacts, caps.colors, caps.coloring_rounds, unsigned(scene.world.iterations)};
    rigid_config.cache_topology = caps.cache_topology;
    rigid_config.cache_step_derivatives = caps.cache_step_derivatives;
    rigid_config.fused_body_limit = caps.fused_body_limit;
    rigid_config.color_dispatch = caps.indirect_dispatch ? caps.color_dispatch : ColorDispatchPolicy::direct;
    rigid_config.parallel_islands = caps.parallel_islands;
    rigid_config.parallel_constraints = caps.parallel_constraints;
    rigid_config.reuse_iteration_pack = caps.reuse_iteration_pack;
    // A pointer-capable tile kernel must retain a complete canonical fallback
    // for its temporary rigid joint. Keep that fallback at one iteration per
    // dispatch until grouped rigid-grab dual updates are implemented.
    rigid_config.iterations_per_dispatch = pointer_enabled_ ? 1 : caps.iterations_per_dispatch;
    // A pointer is resident state, not a setup-time exclusion: the color pack
    // observes its temporary rigid joint count on-device.  With no held rigid
    // grab, contact ranges may partition; a held grab conservatively falls
    // through to the ordinary single-workgroup color path.
    rigid_config.partition_contacts = caps.partition_contacts && scene.constraints.empty() &&
                                      !node_count && !grain_count && !mpm_enabled_ &&
                                      !caps.compact_active && !caps.gpu_sleeping;
    rigid_config.pointer_tiles = rigid_config.partition_contacts && pointer_enabled_;
    rigid_config.contact_graph_is_union = scene.constraints.empty() && !pointer_enabled_ &&
                                         !node_count && !grain_count && !mpm_enabled_;
    rigid_config.resident_iterations = caps.resident_iterations && rigid_config.contact_graph_is_union &&
                                       !caps.compact_active && !caps.gpu_sleeping;
    rigid_config.spread_contacts = caps.spread_contacts;
    const DynamicSurfacePoolConfig dynamic =
        surface_collision_
            ? DynamicSurfacePoolConfig{caps.surface_contacts, caps.surface_colors, caps.surface_rounds,
                                       caps.surface_visits, caps.surface_body_contacts}
            : DynamicSurfacePoolConfig{};
    const RigidGrainElasticConfig mixed{elastic, attachments, unsigned(scene.coupling_iterations),
                                        {},      dynamic,     pointer_enabled_};

    if ((pointer_enabled_ && !pointer_.setup(n, node_count, scene.constraints.size(), caps.pointer_settings,
                                             elastic.surface, grain_count, mpm_enabled_&&grain_count?unsigned(scene.mpm[0].points.size()):0)) ||
        !bounds_.setup({p, samples}) || !broadphase_.setup({p, caps.pairs, 4096, caps.refit_broadphase}) ||
        !narrowphase_.setup({p, samples, caps.pairs, caps.contacts}) ||
        !cache_.setup({n, p, caps.contacts}) ||
        (surface_collision_ &&
         (!surface_narrowphase_.setup({p, samples, caps.pairs, caps.surface_contacts}) ||
          !surface_reduction_.setup(caps.surface_contacts, p, caps.surface_reduction_visits) ||
          !surface_owner_.setup({n, node_count, p, samples, caps.surface_contacts}))) ||
        !(grain_count ? granular_.setup(
                            {rigid_config,
                             {grain_count, std::min(caps.grain_contacts, scene.world.granular.max_contacts),
                              std::min(caps.grain_visits, scene.world.granular.max_neighbors)},
                             std::min(caps.grain_body_contacts, scene.world.granular.max_contacts),
                             std::min(caps.grain_body_visits, scene.world.granular.max_boundary_visits),
                             caps.grain_history_visits},
                            nullptr, node_count ? &mixed : nullptr)
          : node_count
              ? coupled_.setup(rigid_config, elastic, attachments, unsigned(scene.coupling_iterations),
                               nullptr, {}, dynamic, pointer_enabled_)
              : (mpm_enabled_ || solve_.setup(rigid_config))) ||
        (grain_count && !grain_surface_faces.empty() &&
         !grain_surface_.setup(grain_count, grain_surface_nodes, grain_surface_faces,
                               {caps.grain_surface_pairs,
                                std::min(caps.grain_surface_contacts, scene.world.granular.max_contacts),
                                caps.grain_surface_visits, caps.grain_history_visits,
                                scene.world.granular.max_overlap_fraction})) ||
        !pair_compaction_.setup(caps.pairs, "physics-state-world-pair-compaction")) {
        shutdown();
        return false;
    }
    const auto backend = sg_query_backend();
    const sg_shader_desc *descs[] = {rigid_world_begin_shader_desc(backend),
                                     rigid_world_stage_shader_desc(backend),
                                     rigid_world_filter_shader_desc(backend),
                                     rigid_world_pairs_shader_desc(backend),
                                     rigid_world_commit_shader_desc(backend),
                                     rigid_world_clock_shader_desc(backend),
                                     rigid_world_upload_shader_desc(backend),
                                     rigid_world_live_shader_desc(backend),
                                     rigid_world_nodes_stage_shader_desc(backend),
                                     rigid_world_nodes_previous_shader_desc(backend),
                                     rigid_world_collision_samples_shader_desc(backend),
                                     rigid_world_route_shader_desc(backend),
                                     rigid_world_grain_collision_shader_desc(backend),
                                     rigid_world_grain_stage_shader_desc(backend),
                                     rigid_world_grain_previous_shader_desc(backend),
                                     rigid_world_grain_limit_shader_desc(backend),
                                     rigid_world_grain_surface_limit_shader_desc(backend),
                                     rigid_world_attempt_shader_desc(backend),
                                     rigid_world_retry_finish_shader_desc(backend),
                                     rigid_world_retry_previous_shader_desc(backend),
                                     rigid_world_retry_error_shader_desc(backend),rigid_world_mpm_prepare_shader_desc(backend),rigid_world_mpm_previous_shader_desc(backend),rigid_world_constraint_settings_shader_desc(backend),rigid_world_upload_one_shader_desc(backend),rigid_world_upload_four_shader_desc(backend),rigid_world_upload_eight_shader_desc(backend),rigid_world_upload_sixteen_shader_desc(backend),rigid_world_upload_staged_shader_desc(backend)};
    for (unsigned i = 0; i < shaders_.size(); ++i) {
        if ((i>=21&&i<=22&&!mpm_enabled_) || (i >= 10 && i < 12 && !surface_collision_) || (i >= 12 && i <= 16 && !grain_count) ||
            (i == 16 && !grain_surface_.ready()))
            continue;
        shaders_[i] = sg_make_shader(descs[i]);
        if (sg_query_shader_state(shaders_[i]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
        sg_pipeline_desc pipeline{};
        pipeline.compute = true;
        pipeline.shader = shaders_[i];
        pipeline.label = descs[i]->label;
        pipelines_[i] = sg_make_pipeline(&pipeline);
        if (sg_query_pipeline_state(pipelines_[i]) != SG_RESOURCESTATE_VALID) {
            shutdown();
            return false;
        }
    }
    bool ok = true;
    auto allocate = [&](Storage &s, unsigned size, const char *label, const Record *data = nullptr) {
        ok = s.setup(size, label, data) && ok;
    };
    std::array<Record, 1 + 3 * live_command_capacity> live{};
    // These backends support appending disjoint slices of a storage buffer before submission.
    if (backend == SG_BACKEND_GLCORE || backend == SG_BACKEND_WGPU)
        ok = command_upload_.setup_upload(3 * live_command_capacity, "rigid-input-upload") && ok;
    allocate(live_commands_, live.size(), "physics-state-world-live-commands", live.data());
    allocate(poses_, 2 * n, "physics-state-world-poses", poses.data());
    allocate(previous_, 2 * n, "physics-state-world-previous", poses.data());
    allocate(velocities_, 3 * n, "physics-state-world-velocities", velocities.data());
    allocate(properties_, n, "physics-state-world-properties", properties.data());
    allocate(shape_data_, n, "physics-state-world-shapes", shapes.data());
    allocate(trial_poses_, 2 * n, "physics-state-world-trial-poses");
    allocate(trial_velocities_, 3 * n, "physics-state-world-trial-velocities");
    allocate(proxies_, p, "physics-state-world-proxies", proxies.data());
    allocate(geometry_, p, "physics-state-world-geometry", geometry.data());
    allocate(owners_, p, "physics-state-world-owners", owners.data());
    allocate(materials_, p, "physics-state-world-materials", materials.data());
    allocate(filters_, p, "physics-state-world-filters", filters.data());
    if (caps.refit_broadphase) {
        std::vector<Record> fixed(p);
        for (unsigned i = 0; i < count; ++i)
            fixed[i].x = scene.bodies[i].description.motion == Motion::fixed;
        allocate(static_flags_, p, "physics-state-world-static-flags", fixed.data());
    }
    allocate(exclusions_, exclusions.size(), "physics-state-world-exclusions", exclusions.data());
    allocate(commands_, commands.size(), "physics-state-world-commands", commands.data());
    allocate(parameters_, 3, "physics-state-world-parameters", parameters);
    allocate(metadata_, 1, "physics-state-world-metadata", &meta);
    allocate(collision_meta_, 1, "physics-state-world-collision-meta", &cm);
    allocate(joint_meta_, 1, "physics-state-world-joint-meta", &jm);
    allocate(clock_, 1, "physics-state-world-clock", &zero);
    if (caps.trace_faults && !fault_trace_.setup(clock_)) {
        shutdown();
        return false;
    }
    const Record control_records[] = {Record{}, Record{bits(dt), 1, 1, 1}};
    allocate(control_, 2, "physics-state-world-control", control_records);
    allocate(filter_meta_, 1, "physics-state-world-filter-meta");
    allocate(filter_input_, caps.pairs, "physics-state-world-filter-input");
    allocate(pairs_, caps.pairs, "physics-state-world-pairs");
    allocate(joint_edges_, j, "physics-state-world-joint-edges", edges.data());
    allocate(joint_definitions_, 3 * j, "physics-state-world-joint-definitions", definitions.data());
    allocate(joint_settings_, 1, "physics-state-world-joint-settings", &joint);
    allocate(contact_settings_, 1, "physics-state-world-contact-settings", &contact);
    allocate(cache_settings_, 1, "physics-state-world-cache-settings", &matching);
    allocate(integration_settings_, 2, "physics-state-world-integration-settings", integration);
    allocate(primal_settings_, 1, "physics-state-world-primal-settings", &primal);
    if (grain_count) {
        std::vector<Record> spheres(grain_count), motion(2 * grain_count), rotations(grain_count),
            gm(2 * grain_count), ids(grain_count), gf(grain_count);
        for (unsigned i = 0; i < grain_count; ++i) {
            const auto state = initial.world->state(initial.grains[i]);
            const auto &d = scene.grains[i].description;
            spheres[i] = pack(state.position, bits(state.radius));
            motion[2 * i] = pack(state.velocity, bits(state.mass));
            motion[2 * i + 1] = pack(state.angular_velocity, bits(state.inertia));
            rotations[i] = floats(state.rotation.x, state.rotation.y, state.rotation.z, state.rotation.w);
            gm[2 * i] = floats(d.material.normal_stiffness, d.material.tangent_stiffness,
                               d.material.normal_damping, d.material.tangent_damping);
            gm[2 * i + 1] = floats(d.material.friction, 0, 0, 0);
            ids[i] = {initial.grains[i].generation, 1, 0, 0};
            gf[i] = {d.filter.category, d.filter.mask, std::uint32_t(d.filter.group), 0};
        }
        std::vector<Record> bi(n), bf(n), bm(n);
        for (unsigned i = 0; i < count; ++i) {
            bi[i] = {initial.bodies[i].generation, 1, 0, 0};
            bf[i] = filters[i];
            bm[i] = materials[i];
        }
        bi[n - 1] = {1, 1, 0, 0};
        const auto &policy = scene.world.granular;
        const Record settings[] = {floats(0, 0, 0, scene.world.gravity_z),
                                   floats(scene.world.damping, policy.stability_fraction,
                                          policy.max_overlap_fraction, policy.max_travel_fraction)};
        const Record meta{grain_count, 0, 0, 0}, limits{policy.max_contacts, 0, 0, 0};
        allocate(grain_spheres_, grain_count, "physics-state-world-grain-spheres", spheres.data());
        allocate(previous_grain_spheres_, grain_count, "physics-state-world-previous-grain-spheres",
                 spheres.data());
        allocate(trial_previous_grain_spheres_, grain_count,
                 "physics-state-world-trial-previous-grain-spheres");
        allocate(grain_motion_, 2 * grain_count, "physics-state-world-grain-motion", motion.data());
        allocate(grain_rotations_, grain_count, "physics-state-world-grain-rotations", rotations.data());
        allocate(grain_materials_, 2 * grain_count, "physics-state-world-grain-materials", gm.data());
        allocate(grain_ids_, grain_count, "physics-state-world-grain-ids", ids.data());
        allocate(grain_filters_, grain_count, "physics-state-world-grain-filters", gf.data());
        allocate(grain_settings_, 2, "physics-state-world-grain-settings", settings);
        allocate(grain_meta_, 1, "physics-state-world-grain-meta", &meta);
        allocate(grain_limits_, 1, "physics-state-world-grain-limits", &limits);
        allocate(grain_body_ids_, n, "physics-state-world-grain-body-ids", bi.data());
        allocate(grain_body_filters_, n, "physics-state-world-grain-body-filters", bf.data());
        allocate(grain_body_materials_, n, "physics-state-world-grain-body-materials", bm.data());
        allocate(grain_collision_poses_, 2 * n, "physics-state-world-grain-collision-poses");
    }
    if (node_count) {
        const Record elastic_settings[] = {
            floats(0, 0, 0, scene.world.gravity_z),
            floats(scene.world.damping, 100, 1,
                   grain_surface_.ready() ? scene.world.granular.stability_fraction : 0)};
        const Record interface_settings = floats(0, scene.world.max_interface_residual, 0, 0),
                     em{node_count, 0, 0, 0};
        allocate(nodes_, node_count, "physics-state-world-nodes", node_positions.data());
        allocate(previous_nodes_, node_count, "physics-state-world-previous-nodes", node_positions.data());
        allocate(trial_previous_nodes_, node_count, "physics-state-world-trial-previous-nodes");
        allocate(node_velocities_, node_count, "physics-state-world-node-velocities", node_velocities.data());
        allocate(elastic_meta_, 1, "physics-state-world-elastic-meta", &em);
        allocate(elastic_settings_, 2, "physics-state-world-elastic-settings", elastic_settings);
        allocate(interface_settings_, 1, "physics-state-world-interface-settings", &interface_settings);
    }
    if (surface_collision_) {
        std::vector<Record> sample_owners(samples);
        for (unsigned i = 0; i < samples; ++i)
            sample_owners[i] = {i < n ? 1u : 2u, i < n ? i : i - n, 0, 0};
        allocate(sample_owners_, samples, "physics-state-world-sample-owners", sample_owners.data());
        allocate(collision_samples_, 2 * samples, "physics-state-world-collision-samples");
        allocate(previous_collision_samples_, 2 * samples, "physics-state-world-previous-collision-samples");
        allocate(surface_filter_input_, caps.pairs, "physics-state-world-surface-filter-input");
        allocate(surface_filter_meta_, 1, "physics-state-world-surface-filter-meta");
        allocate(surface_pairs_, caps.pairs, "physics-state-world-surface-pairs");
        allocate(surface_collision_meta_, 1, "physics-state-world-surface-collision-meta");
    }
    if (!ok) {
        shutdown();
        return false;
    }
    grain_handles_ = std::move(initial.grains);
    grain_count_ = grain_count;
    handles_ = std::move(initial.bodies);
    for(const auto &constraint:scene.constraints) {
        const auto *joint=std::get_if<SceneJoint>(&constraint);
        releasable_constraints_.push_back(joint && joint->gear_ratio==0 && (joint->a<0 || joint->b<0));
    }
    for (const auto &b : scene.bodies)
        motions_.push_back(b.description.motion);
    prescribed_contacts_empty_ =
        !surface_collision_ &&
        std::none_of(motions_.begin(), motions_.end(), [](Motion m) { return m == Motion::dynamic; });
    node_count_ = node_count;
    body_capacity_ = n;
    pair_capacity_ = caps.pairs;
    if (caps.compact_active || caps.gpu_sleeping) {
        // Mixed-domain wake propagation is not represented by a rigid-only graph.
        // Reject an explicitly requested unsupported policy instead of sleeping
        // bodies coupled to active grains, deformables or MPM.
        if (node_count || grain_count || mpm_enabled_ ||
            !activity_.setup(n, {caps.gpu_sleeping, caps.indirect_dispatch, false,
                                caps.sleep_linear_threshold, caps.sleep_angular_threshold,
                                caps.sleep_delay, pointer_enabled_})) {
            shutdown(); return false;
        }
    }
    if(mpm_enabled_){
        auto packed=pack_mpm(scene.mpm[0].grid,scene.mpm[0].points);const unsigned capacity=std::max(1u,unsigned(scene.mpm[0].points.size()));packed.points.resize(9*capacity);
        const auto &d=scene.mpm[0].grid;const unsigned grid_nodes=d.size[0]*d.size[1]*d.size[2];
        std::vector<Record> body_filters(n),body_materials(n);for(unsigned i=0;i<count;++i){body_filters[i]=filters[i];body_materials[i]=materials[i];}
        const Record finish=floats(scene.world.damping,0,0,0),material_meta{unsigned(scene.mpm[0].points.size()),0,0,0};
        allocate(mpm_points_,9*capacity,"physics-state-world-mpm-points",packed.points.data());allocate(previous_mpm_,9*capacity,"physics-state-world-mpm-previous",packed.points.data());allocate(trial_previous_mpm_,9*capacity,"physics-state-world-mpm-trial-previous");allocate(mpm_grid_,2,"physics-state-world-mpm-grid",packed.grid.data());allocate(mpm_settings_,1,"physics-state-world-mpm-settings",integration);allocate(mpm_finish_,1,"physics-state-world-mpm-finish",&finish);allocate(mpm_meta_,1,"physics-state-world-mpm-meta",&material_meta);allocate(mpm_body_filters_,n,"physics-state-world-mpm-body-filters",body_filters.data());allocate(mpm_body_materials_,n,"physics-state-world-mpm-body-materials",body_materials.data());
        if(!ok||!(grain_count ? mpm_coupling_.setup({capacity,grid_nodes},n,grain_count,caps.mpm_contacts,caps.mpm_iterations) : mpm_step_.setup({{capacity,grid_nodes},rigid_config,caps.mpm_contacts,caps.mpm_iterations},trial_velocities_))){shutdown();return false;}
    }
    if (scene.world.max_step_halvings) {
        const auto state = checkpoint_state();
        if (!retry_.setup(dt, scene.world.max_step_halvings) || !root_checkpoint_.setup(state) ||
            !attempt_checkpoint_.setup(state) ||
            !inactive_attempt_.setup(1, "physics-state-world-inactive-attempt")) {
            shutdown();
            return false;
        }
    }
    // Rebuilding a world can recycle native GL names after many differently
    // sized storage views. Invalidate cached bindings at this setup boundary:
    // the material rebuild fixture otherwise silently submits to stale bindings.
    if (sg_query_backend() == SG_BACKEND_GLCORE)
        sg_reset_state_cache();
    return true;
}
void RigidWorld::shutdown() {
    mpm_step_.shutdown();mpm_coupling_.shutdown();
    mpm_enabled_=false;
    for(auto *s:{&mpm_points_,&previous_mpm_,&trial_previous_mpm_,&mpm_grid_,&mpm_settings_,&mpm_finish_,&mpm_meta_,&mpm_body_filters_,&mpm_body_materials_})s->shutdown();
    root_checkpoint_.shutdown();
    attempt_checkpoint_.shutdown();
    retry_.shutdown();
    inactive_attempt_.shutdown();
    fault_trace_.shutdown();
    bounds_.shutdown();
    broadphase_.shutdown();
    narrowphase_.shutdown();
    cache_.shutdown();
    solve_.shutdown();
    activity_.shutdown();
    coupled_.shutdown();
    granular_.shutdown();
    grain_surface_.shutdown();
    pair_compaction_.shutdown();
    pointer_.shutdown();
    pointer_enabled_ = false;
    surface_narrowphase_.shutdown();
    surface_reduction_.shutdown();
    surface_owner_.shutdown();
    surface_collision_ = false;
    prescribed_contacts_empty_ = false;
    for (auto *s : {&grain_spheres_,
                    &previous_grain_spheres_,
                    &trial_previous_grain_spheres_,
                    &grain_motion_,
                    &grain_rotations_,
                    &grain_materials_,
                    &grain_ids_,
                    &grain_filters_,
                    &grain_settings_,
                    &grain_meta_,
                    &grain_limits_,
                    &grain_body_ids_,
                    &grain_body_filters_,
                    &grain_body_materials_,
                    &grain_collision_poses_,
                    &live_commands_, &command_upload_,
                    &poses_,
                    &previous_,
                    &velocities_,
                    &trial_poses_,
                    &trial_velocities_,
                    &properties_,
                    &shape_data_,
                    &proxies_,
                    &geometry_,
                    &owners_,
                    &materials_,
                    &filters_,
                    &static_flags_,
                    &exclusions_,
                    &commands_,
                    &parameters_,
                    &metadata_,
                    &collision_meta_,
                    &joint_meta_,
                    &clock_,
                    &control_,
                    &filter_meta_,
                    &filter_input_,
                    &pairs_,
                    &joint_edges_,
                    &joint_definitions_,
                    &joint_settings_,
                    &contact_settings_,
                    &cache_settings_,
                    &integration_settings_,
                    &primal_settings_,
                    &nodes_,
                    &previous_nodes_,
                    &trial_previous_nodes_,
                    &node_velocities_,
                    &elastic_meta_,
                    &elastic_settings_,
                    &interface_settings_,
                    &collision_samples_,
                    &previous_collision_samples_,
                    &sample_owners_,
                    &surface_filter_input_,
                    &surface_filter_meta_,
                    &surface_pairs_,
                    &surface_collision_meta_})
        s->shutdown();
    for (auto &p : pipelines_) {
        if (p.id)
            sg_destroy_pipeline(p);
        p = {};
    }
    for (auto &s : shaders_) {
        if (s.id)
            sg_destroy_shader(s);
        s = {};
    }
    body_capacity_ = pair_capacity_ = node_count_ = grain_count_ = 0;
    grain_handles_.clear();
    deformables_.clear();
    handles_.clear();
    releasable_constraints_.clear();
    motions_.clear();
    pending_impulse_count_ = 0;
}
bool RigidWorld::contains(DeformableId id) const {
    return id.slot < deformables_.size() && deformables_[id.slot].id == id;
}
bool RigidWorld::contains(GrainId id) const {
    return id.slot < grain_handles_.size() && grain_handles_[id.slot] == id;
}
bool RigidWorld::contains(BodyId id) const { return id.slot < handles_.size() && handles_[id.slot] == id; }
void RigidWorld::dispatch(unsigned k, std::initializer_list<sg_view> views, std::uint32_t n) {
    sg_apply_pipeline(pipelines_[k]);
    sg_bindings b{};
    unsigned i = 0;
    for (auto v : views)
        b.views[i++] = v;
    if (k == 0 || k == 2 || k == 4 || k == 7 || k == 10 || k == 18)
        b.views[7] = parameters_.view();
    sg_apply_bindings(&b);
    sg_dispatch(n, 1, 1);
}
void RigidWorld::enqueue(const LiveRigidImpulse &command) {
    if (!ready())
        throw std::logic_error("GPU rigid world is not ready");
    if (!contains(command.body) || motions_[command.body.slot] != Motion::dynamic)
        throw std::invalid_argument("Live impulse requires a current dynamic body handle");
    const auto finite = [](avbd::float3 v) {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    };
    if (!finite(command.impulse) || !finite(command.point) ||
        (command.point_space != LiveRigidImpulse::PointSpace::local &&
         command.point_space != LiveRigidImpulse::PointSpace::world))
        throw std::invalid_argument("Invalid live rigid impulse");
    if (pending_impulse_count_ == live_command_capacity)
        throw std::length_error("Live rigid impulse batch is full");
    const unsigned i = 3 * pending_impulse_count_++;
    pending_impulses_[i] = {command.body.slot, command.body.generation, command.body.world,
                            command.point_space == LiveRigidImpulse::PointSpace::local ? 0u : 1u};
    pending_impulses_[i + 1] = pack(command.impulse);
    pending_impulses_[i + 2] = pack(command.point);
}
void RigidWorld::enqueue_angular(BodyId body,avbd::float3 impulse) {
    enqueue({body,impulse});
    pending_impulses_[3*(pending_impulse_count_-1)].w=3;
}
void RigidWorld::release_constraint(unsigned index) {
    if(!ready() || index>=releasable_constraints_.size() || !releasable_constraints_[index])
        throw std::invalid_argument("Constraint release requires an authored joint");
    if(pending_impulse_count_==live_command_capacity)throw std::length_error("Live command batch is full");
    const unsigned i=3*pending_impulse_count_++;
    pending_impulses_[i]={index,0,handles_.front().world,2};
    pending_impulses_[i+1]={};pending_impulses_[i+2]={};
}
void RigidWorld::flush_commands() {
    if (!ready())
        throw std::logic_error("GPU rigid world is not ready");
    if (pointer_enabled_)
        pointer_.flush_commands();
    if (!pending_impulse_count_)
        return;
    // Common exact packet sizes need only one uniform write. An irregular tail
    // appends just its occupied records; previously submitted slices stay intact.
    const unsigned tail = pending_impulse_count_ % 32;
    const bool irregular = tail && largest_packet(tail).count != tail;
    int staged_record = -1;
    if (irregular && command_upload_.count()) {
        sg_range data{pending_impulses_.data() + 3 * (pending_impulse_count_ - tail),
                      3 * tail * sizeof(Record)};
        if (!sg_query_buffer_will_overflow(command_upload_.buffer(), data.size))
            staged_record = sg_append_buffer(command_upload_.buffer(), &data) / int(sizeof(Record));
    }
    sg_pass pass{};
    pass.compute = true;
    begin_compute_pass(&pass);
    for (unsigned offset = 0; offset < pending_impulse_count_;) {
        const unsigned remaining = pending_impulse_count_ - offset;
        sg_bindings bindings{};
        bindings.views[0] = live_commands_.view();
        if (remaining == tail && staged_record >= 0) {
            const Record header{tail, pending_impulse_count_, offset, unsigned(staged_record)};
            sg_apply_pipeline(pipelines_[28]);
            bindings.views[1] = command_upload_.view();
            sg_apply_bindings(&bindings);
            sg_apply_uniforms(UB_staged_upload_params, SG_RANGE(header));
            sg_dispatch(1, 1, 1);
            break;
        }
        // After exhausting this frame's staging space, compose the remainder
        // from exact uniform packets. The first packet still validates the entire flush.
        const auto [count, pipeline] = largest_packet(remaining);
        const Record header{count, pending_impulse_count_, offset, live_command_capacity};
        alignas(16) std::array<unsigned char, sizeof(rigid_world_upload_params_t)> packet;
        std::memcpy(packet.data(), &header, sizeof(header));
        std::memcpy(packet.data()+sizeof(header), pending_impulses_.data()+3*offset, 3*count*sizeof(Record));
        const sg_range data{packet.data(), (1 + 3 * count) * sizeof(Record)};
        sg_apply_pipeline(pipelines_[pipeline]);
        sg_apply_bindings(&bindings);
        sg_apply_uniforms(UB_rigid_world_upload_params, &data);
        sg_dispatch(1, 1, 1);
        offset += count;
    }
    pending_impulse_count_ = 0;
    end_compute_pass();
}
void RigidWorld::step() {
    if (!ready())
        throw std::logic_error("GPU rigid world is not ready");
    flush_commands();
    ComputeBatch batch(batch_compute_);
    if (!retry_.max_attempts()) {
        step_attempt();
        return;
    }
    root_checkpoint_.save();
    retry_.begin();
    for (unsigned i = 0; i < retry_.max_attempts(); ++i) {
        retry_.prepare();
        attempt_checkpoint_.save();
        sg_pass p{};
        p.compute = true;
        begin_compute_pass(&p);
        dispatch(17,
                 {retry_.attempt().view(), integration_settings_.view(), control_.view(), metadata_.view(),
                  inactive_attempt_.view()},
                 1);
        end_compute_pass();
        step_attempt();
        retry_.finish(metadata_);
        root_checkpoint_.restore_if_failed(retry_.rewind());
        attempt_checkpoint_.restore_if_failed(inactive_attempt_);
    }
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(18, {retry_.state().view(), metadata_.view(), clock_.view(), integration_settings_.view()}, 1);
    dispatch(19, {root_checkpoint_.saved(poses_).view(), previous_.view(), retry_.state().view()},
             groups(previous_.count()));
    if(mpm_enabled_){dispatch(19,{root_checkpoint_.saved(mpm_points_).view(),previous_mpm_.view(),retry_.state().view()},groups(mpm_points_.count()));dispatch(20,{metadata_.view(),mpm_meta_.view()},1);}
    if (node_count_) {
        dispatch(19, {root_checkpoint_.saved(nodes_).view(), previous_nodes_.view(), retry_.state().view()},
                 groups(node_count_));
        dispatch(20, {metadata_.view(), elastic_meta_.view()}, 1);
    }
    if (grain_count_) {
        dispatch(19,
                 {root_checkpoint_.saved(grain_spheres_).view(), previous_grain_spheres_.view(),
                  retry_.state().view()},
                 groups(grain_count_));
        dispatch(20, {metadata_.view(), grain_meta_.view()}, 1);
    }
    end_compute_pass();
}
void RigidWorld::step_attempt() {
    sg_pass p{};
    p.compute = true;
    begin_compute_pass(&p);
    dispatch(0,
             {clock_.view(), metadata_.view(), collision_meta_.view(), control_.view(), live_commands_.view(),
              integration_settings_.view(), primal_settings_.view()},
             1);
    dispatch(1,
             {poses_.view(), velocities_.view(), properties_.view(), trial_poses_.view(),
              trial_velocities_.view(), commands_.view(), control_.view(), metadata_.view()},
             groups(body_capacity_));
    dispatch(7,
             {trial_poses_.view(), properties_.view(), trial_velocities_.view(), live_commands_.view(),
              owners_.view(), metadata_.view()},
             groups(body_capacity_));
    end_compute_pass();
    if (grain_count_) {
        begin_compute_pass(&p);
        dispatch(13,
                 {grain_spheres_.view(), trial_previous_grain_spheres_.view(), grain_meta_.view(),
                  metadata_.view(), collision_meta_.view(), integration_settings_.view(),
                  grain_settings_.view()},
                 groups(grain_count_));
        dispatch(12,
                 {trial_poses_.view(), trial_velocities_.view(), integration_settings_.view(),
                  grain_collision_poses_.view(), metadata_.view()},
                 groups(body_capacity_));
        end_compute_pass();
    }
    if (pointer_enabled_) {
        const DemGrainInput grains{grain_spheres_, grain_motion_,  grain_rotations_, grain_materials_,
                                   grain_ids_,     grain_filters_, grain_settings_,  grain_meta_};
        pointer_.prepare(trial_poses_, properties_, shape_data_, nodes_, metadata_, integration_settings_,
                         grain_spheres_.count() ? &grains : nullptr, mpm_enabled_&&grain_count_?&mpm_points_:nullptr);
        pointer_.constraints(shape_data_, joint_edges_, joint_definitions_, joint_meta_);
    }
    if (surface_collision_) {
        begin_compute_pass(&p);
        dispatch(10,
                 {(grain_count_ ? grain_collision_poses_ : trial_poses_).view(), previous_.view(),
                  nodes_.view(), previous_nodes_.view(), collision_samples_.view(),
                  previous_collision_samples_.view(), collision_meta_.view()},
                 groups(std::max(body_capacity_, node_count_)));
        end_compute_pass();
    }
    const auto &collision_current = surface_collision_ ? collision_samples_
                                    : grain_count_     ? grain_collision_poses_
                                                       : trial_poses_;
    const auto &collision_previous = surface_collision_ ? previous_collision_samples_ : previous_;
    auto bounds = bounds_.build(proxies_, geometry_, collision_current, collision_previous, collision_meta_);
    const auto &candidates = broadphase_.build(bounds.minimum, bounds.maximum, filters_, collision_meta_,
                                                 static_flags_.count() ? &static_flags_ : nullptr);
    begin_compute_pass(&p);
    dispatch(2,
             {candidates.view(), exclusions_.view(), collision_meta_.view(), filter_input_.view(),
              filter_meta_.view(), owners_.view(), velocities_.view()},
             groups(pair_capacity_));
    end_compute_pass();
    const auto &compacted = pair_compaction_.compact(filter_input_, filter_meta_);
    begin_compute_pass(&p);
    dispatch(3, {compacted.view(), filter_meta_.view(), pairs_.view(), collision_meta_.view()},
             groups(pair_capacity_));
    end_compute_pass();
    if (surface_collision_) {
        begin_compute_pass(&p);
        dispatch(11,
                 {pairs_.view(), collision_meta_.view(), owners_.view(), filter_input_.view(),
                  filter_meta_.view(), surface_filter_input_.view(), surface_filter_meta_.view(),
                  surface_collision_meta_.view()},
                 groups(pair_capacity_));
        end_compute_pass();
        const auto &rigid_pairs = pair_compaction_.compact(filter_input_, filter_meta_);
        begin_compute_pass(&p);
        dispatch(3, {rigid_pairs.view(), filter_meta_.view(), pairs_.view(), collision_meta_.view()},
                 groups(pair_capacity_));
        end_compute_pass();
        const auto &surface_pairs = pair_compaction_.compact(surface_filter_input_, surface_filter_meta_);
        begin_compute_pass(&p);
        dispatch(3,
                 {surface_pairs.view(), surface_filter_meta_.view(), surface_pairs_.view(),
                  surface_collision_meta_.view()},
                 groups(pair_capacity_));
        end_compute_pass();
    }
    const auto &contacts =
        narrowphase_.build(proxies_, geometry_, collision_current, pairs_, collision_meta_);
    cache_.prepare(contacts, owners_, grain_count_ ? grain_collision_poses_ : trial_poses_, materials_,
                   cache_settings_, collision_meta_, metadata_, prescribed_contacts_empty_);
    begin_compute_pass(&p);
    dispatch(23,{joint_definitions_.view(),integration_settings_.view(),live_commands_.view()},groups(joint_edges_.count()));
    end_compute_pass();
    if (node_count_) {
        begin_compute_pass(&p);
        dispatch(8,
                 {nodes_.view(), trial_previous_nodes_.view(), integration_settings_.view(),
                  elastic_settings_.view(), interface_settings_.view()},
                 groups(node_count_));
        end_compute_pass();
        const RigidElasticConstraints constraints{joint_edges_,     joint_definitions_,      joint_meta_,
                                                  cache_.working(), cache_.graph_metadata(), joint_settings_,
                                                  contact_settings_};
        if (surface_collision_) {
            const auto &surface_contacts = surface_narrowphase_.build(
                proxies_, geometry_, collision_current, surface_pairs_, surface_collision_meta_);
            const auto &reduced =
                surface_reduction_.build(surface_contacts, owners_, surface_collision_meta_);
            surface_owner_.build(reduced, surface_collision_meta_, sample_owners_, materials_);
        }
        const auto slots = surface_owner_.slots();
        if (grain_count_) {
            const RigidGrainInput input{{grain_spheres_, grain_motion_, grain_rotations_, grain_materials_,
                                         grain_ids_, grain_filters_, grain_settings_, grain_meta_},
                                        {trial_poses_, trial_velocities_, properties_, joint_edges_,
                                         joint_definitions_, joint_meta_, cache_.working(),
                                         cache_.graph_metadata(), integration_settings_, primal_settings_,
                                         joint_settings_, contact_settings_, metadata_},
                                        shape_data_,
                                        grain_body_ids_,
                                        grain_body_filters_,
                                        grain_body_materials_};
            const GrainSurfacePackingInput packing{
                grain_spheres_, grain_motion_, grain_rotations_, grain_ids_,  grain_materials_,
                grain_filters_, nodes_,        node_velocities_, grain_meta_, elastic_meta_};
            if (grain_surface_.ready())
                grain_surface_.prepare(packing, grain_settings_, elastic_settings_);
            auto *trace = fault_trace_.records().count() ? &fault_trace_ : nullptr;
            if (trace)
                trace->capture(FaultStage::surface_prepare, grain_meta_);
            const RigidGrainElasticInput e{
                {nodes_, node_velocities_, elastic_settings_, elastic_meta_},
                interface_settings_,
                surface_collision_ ? &surface_owner_.patches() : nullptr,
                surface_collision_ ? &slots : nullptr,
                pointer_enabled_ ? &pointer_.node_targets() : nullptr,
                grain_surface_.ready() ? &grain_surface_.loads().elastic_forces() : nullptr,
                grain_surface_.ready() ? &grain_surface_.loads().elastic_stability() : nullptr};
            granular_.prepare(input, pointer_enabled_ ? &pointer_.grain_targets() : nullptr,
                              grain_surface_.ready() ? &grain_surface_.loads().grain_loads() : nullptr, &e,
                              trace);
            begin_compute_pass(&p);
            if (grain_surface_.ready())
                dispatch(16,
                         {grain_meta_.view(), metadata_.view(), granular_.grains().contact_metadata().view(),
                          granular_.boundary().contact_metadata().view(), grain_limits_.view(),
                          grain_surface_.metadata().view()},
                         1);
            else
                dispatch(15,
                         {grain_meta_.view(), metadata_.view(), granular_.grains().contact_metadata().view(),
                          granular_.boundary().contact_metadata().view(), grain_limits_.view()},
                         1);
            end_compute_pass();
            if (trace)
                trace->capture(FaultStage::total_contact_budget, grain_meta_);
            granular_.validate_finish(input);
            if (grain_surface_.ready())
                grain_surface_.validate_proposal(packing, granular_.grains().proposed(),
                                                 granular_.coupled().elastic().working());
            if (trace)
                trace->capture(FaultStage::surface_proposal, grain_meta_);
            granular_.validate_finish(input);
            if (grain_surface_.ready())
                grain_surface_.validate_finish(packing);
            granular_.commit(input);
            if (grain_surface_.ready())
                grain_surface_.commit(packing);
        } else {
            coupled_.step({trial_poses_,
                           trial_velocities_,
                           properties_,
                           integration_settings_,
                           primal_settings_,
                           metadata_,
                           {nodes_, node_velocities_, elastic_settings_, elastic_meta_},
                           interface_settings_},
                          &constraints, surface_collision_ ? &surface_owner_.patches() : nullptr,
                          surface_collision_ ? &slots : nullptr,
                          pointer_enabled_ ? &pointer_.node_targets() : nullptr);
        }
    } else if (grain_count_) {
        const RigidGrainInput original{{grain_spheres_, grain_motion_, grain_rotations_, grain_materials_,
                                     grain_ids_, grain_filters_, grain_settings_, grain_meta_},
                                    {trial_poses_, trial_velocities_, properties_, joint_edges_,
                                     joint_definitions_, joint_meta_, cache_.working(),
                                     cache_.graph_metadata(), integration_settings_, primal_settings_,
                                     joint_settings_, contact_settings_, metadata_},
                                    shape_data_,
                                    grain_body_ids_,
                                    grain_body_filters_,
                                    grain_body_materials_};
        if(mpm_enabled_){
            begin_compute_pass(&p);dispatch(21,{metadata_.view(),integration_settings_.view(),mpm_grid_.view(),mpm_settings_.view(),mpm_meta_.view(),mpm_points_.view(),trial_previous_mpm_.view()},groups(mpm_points_.count()));end_compute_pass();
            mpm_coupling_.prepare(mpm_points_,mpm_grid_,mpm_settings_,mpm_finish_,mpm_meta_,original,pointer_enabled_?&pointer_.trial_selection():nullptr);
        }
        const RigidGrainInput input{
            {grain_spheres_,mpm_enabled_?mpm_coupling_.grain_motion():grain_motion_,grain_rotations_,grain_materials_,grain_ids_,grain_filters_,mpm_enabled_?mpm_coupling_.grain_settings():grain_settings_,grain_meta_},
            {trial_poses_,mpm_enabled_?mpm_coupling_.body_velocity():trial_velocities_,properties_,joint_edges_,joint_definitions_,joint_meta_,cache_.working(),cache_.graph_metadata(),mpm_enabled_?mpm_coupling_.rigid_settings():integration_settings_,primal_settings_,joint_settings_,contact_settings_,metadata_},
            shape_data_,grain_body_ids_,grain_body_filters_,grain_body_materials_};
        granular_.prepare(input, pointer_enabled_ ? &pointer_.grain_targets() : nullptr);
        begin_compute_pass(&p);
        dispatch(15,
                 {grain_meta_.view(), metadata_.view(), granular_.grains().contact_metadata().view(),
                  granular_.boundary().contact_metadata().view(), grain_limits_.view()},
                 1);
        end_compute_pass();
        if(mpm_enabled_)mpm_coupling_.merge_errors(metadata_);
        granular_.commit(input);
        if(mpm_enabled_)mpm_coupling_.commit(mpm_points_,grain_motion_,trial_velocities_,metadata_);
    } else if(mpm_enabled_){
        begin_compute_pass(&p);dispatch(21,{metadata_.view(),integration_settings_.view(),mpm_grid_.view(),mpm_settings_.view(),mpm_meta_.view(),mpm_points_.view(),trial_previous_mpm_.view()},groups(mpm_points_.count()));end_compute_pass();
        const MpmRigidInput input{mpm_points_,mpm_grid_,mpm_settings_,mpm_finish_,mpm_meta_,shape_data_,mpm_body_filters_,mpm_body_materials_,{trial_poses_,trial_velocities_,properties_,joint_edges_,joint_definitions_,joint_meta_,cache_.working(),cache_.graph_metadata(),integration_settings_,primal_settings_,joint_settings_,contact_settings_,metadata_}};
        mpm_step_.prepare(input);mpm_step_.merge_errors(input);mpm_step_.commit(input);
    } else {
        if (activity_.ready())
            activity_.prepare(properties_, trial_velocities_, joint_edges_, cache_.working(),
                              cache_.graph_metadata(), metadata_, live_commands_, &integration_settings_,
                              pointer_enabled_ ? &pointer_.trial_selection() : nullptr);
        solve_.step({trial_poses_, trial_velocities_, activity_.ready() ? activity_.properties() : properties_, joint_edges_, joint_definitions_,
                     joint_meta_, cache_.working(), cache_.graph_metadata(), integration_settings_,
                     primal_settings_, joint_settings_, contact_settings_, metadata_,
                     activity_.ready() ? &activity_.state() : nullptr, activity_.indirect_enabled()});
        if (activity_.ready()) activity_.finish(trial_velocities_, metadata_, integration_settings_);
    }
    cache_.commit(metadata_);
    if (fault_trace_.records().count())
        fault_trace_.capture(FaultStage::world_finish, metadata_);
    begin_compute_pass(&p);
    dispatch(4,
             {poses_.view(), previous_.view(), velocities_.view(), trial_poses_.view(),
              trial_velocities_.view(), metadata_.view(), integration_settings_.view()},
             groups(body_capacity_));
    if (node_count_)
        dispatch(9, {trial_previous_nodes_.view(), previous_nodes_.view(), metadata_.view()},
                 groups(node_count_));
    if (grain_count_)
        dispatch(14, {trial_previous_grain_spheres_.view(), previous_grain_spheres_.view(), metadata_.view()},
                 groups(grain_count_));
    if(mpm_enabled_)dispatch(22,{trial_previous_mpm_.view(),previous_mpm_.view(),metadata_.view()},groups(mpm_points_.count()));
    dispatch(5, {metadata_.view(), clock_.view(), live_commands_.view(), control_.view()}, 1);
    end_compute_pass();
    if (pointer_enabled_)
        pointer_.commit(metadata_);
}
std::vector<const Storage *> RigidWorld::checkpoint_state() const {
    if (!ready())
        throw std::logic_error("World checkpoint requires setup");
    std::vector<const Storage *> result;
    const auto append = [&](std::initializer_list<const Storage *> buffers) {
        for (auto *buffer : buffers) {
            if (!buffer->count())
                continue;
            for (auto *existing : result)
                if (existing->buffer().id == buffer->buffer().id)
                    throw std::logic_error("World checkpoint duplicate allocation");
            result.push_back(buffer);
        }
    };
    append({&poses_, &previous_, &velocities_, &metadata_, &collision_meta_, &joint_meta_, &clock_,
            &live_commands_, &integration_settings_, &primal_settings_, &cache_.history(),
            &cache_.history_metadata(), &joint_history(), &joint_definitions_});
    append({&activity_.state()});
    if(mpm_enabled_)append({&mpm_points_,&previous_mpm_,&mpm_meta_,&mpm_settings_,
                           grain_count_?&mpm_coupling_.reactions():&mpm_step_.contacts().boundary_reactions()});
    if(mpm_enabled_ && grain_count_)append({&mpm_coupling_.pointer_patch()});
    if (node_count_)
        append({&nodes_, &previous_nodes_, &node_velocities_, &elastic_meta_, &elastic_settings_,
                &interface_settings_, &elastic_solver().history(), &attachment_history(),
                &surface_history()});
    if (grain_count_)
        append({&grain_spheres_, &previous_grain_spheres_, &grain_motion_, &grain_rotations_, &grain_meta_,
                &grain_settings_, &granular_.grains().history(), &granular_.grains().history_keys(),
                &granular_.grains().history_metadata(), &granular_.grains().history_sorted(),
                &granular_.boundary().history(),
                &granular_.boundary().history_keys(), &granular_.boundary().history_metadata(),
                &granular_.boundary().history_sorted()});
    if (grain_surface_.ready())
        append({&grain_surface_.history().history(), &grain_surface_.history().history_keys(),
                &grain_surface_.history().history_metadata(), &grain_surface_.history().history_sorted()});
    if (pointer_enabled_)
        append({&pointer_.selection(), &pointer_.resident_command()});
    return result;
}
std::uint64_t RigidWorld::resident_bytes() const {
    std::uint64_t n = 0;
    for(auto *s:{&mpm_points_,&previous_mpm_,&trial_previous_mpm_,&mpm_grid_,&mpm_settings_,&mpm_finish_,&mpm_meta_,&mpm_body_filters_,&mpm_body_materials_})n+=s->count();
    for (auto *s : {&grain_spheres_,
                    &previous_grain_spheres_,
                    &trial_previous_grain_spheres_,
                    &grain_motion_,
                    &grain_rotations_,
                    &grain_materials_,
                    &grain_ids_,
                    &grain_filters_,
                    &grain_settings_,
                    &grain_meta_,
                    &grain_limits_,
                    &grain_body_ids_,
                    &grain_body_filters_,
                    &grain_body_materials_,
                    &grain_collision_poses_,
                    &live_commands_, &command_upload_,
                    &poses_,
                    &previous_,
                    &velocities_,
                    &trial_poses_,
                    &trial_velocities_,
                    &properties_,
                    &shape_data_,
                    &proxies_,
                    &geometry_,
                    &owners_,
                    &materials_,
                    &filters_,
                    &static_flags_,
                    &exclusions_,
                    &commands_,
                    &parameters_,
                    &metadata_,
                    &collision_meta_,
                    &joint_meta_,
                    &clock_,
                    &control_,
                    &filter_meta_,
                    &filter_input_,
                    &pairs_,
                    &joint_edges_,
                    &joint_definitions_,
                    &joint_settings_,
                    &contact_settings_,
                    &cache_settings_,
                    &integration_settings_,
                    &primal_settings_,
                    &nodes_,
                    &previous_nodes_,
                    &trial_previous_nodes_,
                    &node_velocities_,
                    &elastic_meta_,
                    &elastic_settings_,
                    &interface_settings_,
                    &collision_samples_,
                    &previous_collision_samples_,
                    &sample_owners_,
                    &surface_filter_input_,
                    &surface_filter_meta_,
                    &surface_pairs_,
                    &surface_collision_meta_})
        n += s->count();
    return n * sizeof(Record) + inactive_attempt_.count() * sizeof(Record) + retry_.resident_bytes() +
           root_checkpoint_.resident_bytes() + attempt_checkpoint_.resident_bytes() +
           bounds_.resident_bytes() + broadphase_.resident_bytes() + narrowphase_.resident_bytes() +
           cache_.resident_bytes() + solve_.resident_bytes() + activity_.resident_bytes() + fault_trace_.resident_bytes() +
           mpm_coupling_.resident_bytes() + mpm_step_.resident_bytes() + coupled_.resident_bytes() + granular_.resident_bytes() + grain_surface_.resident_bytes() +
           pair_compaction_.resident_bytes() + pointer_.resident_bytes() +
           surface_narrowphase_.resident_bytes() + surface_reduction_.resident_bytes() +
           surface_owner_.resident_bytes();
}
} // namespace fidgets::physics::compute
