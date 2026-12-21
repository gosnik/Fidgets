#include "avbd_cord_gpu.hpp"
#include "avbd_toy.hpp"
#include "collectibles.hpp"
#include "elastic_gpu.hpp"
#include "engine/render_target.hpp"
#include "engine/scene_renderer.hpp"
#include "imgui.h"
#include "karla.hpp"
#include "material_toys.hpp"
#include "physics_engine/compute/rigid_world.hpp"
#include "physics_engine/diagnostics/gpu_trace.hpp"
#include "physics_engine/pointer.hpp"
#include "physics_engine/scheduler.hpp"
#include "scenes/rigid_recipes.hpp"
#include "sokol_app.h"
#include "sokol_glue.h"
#include "sokol_imgui.h"
#include "sokol_log.h"
#include "toy_audio.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#endif

namespace {
namespace engine = fidgets::engine;
auto toy = std::make_unique<fidgets::AvbdToy>();
engine::SceneRenderer renderer;
engine::RenderTarget scene_target;
engine::OrbitCamera camera;
fidgets::AvbdCord cord;
fidgets::GpuAvbdCord gpu_cord;
fidgets::physics::compute::RigidWorld gpu_world;
fidgets::physics::SceneDescription rigid_scene;
fidgets::physics::SceneInstance cpu_rigid_scene;
fidgets::physics::WorldPointer cpu_world_pointer;
bool world_pointer_held = false;
bool mpm_translucent=true;
double rigid_world_accumulator = 0;
std::string rigid_world_fault;
int selected_toy = 24;
bool box3d_backend = false;
int gpu_policy = 0; // Validated, resident activity, experimental derivatives or parallel execution.
// Benchmark overrides start from the validated GPU sandbox profile.
struct SandboxBenchmark {
    bool enabled=false;
    int batch=1;
    fidgets::scenes::PlaygroundGpuProfile profile;
} sandbox_benchmark;

bool is_device_world() { return (selected_toy >= 17 && selected_toy <= 23) || (selected_toy==24 && gpu_world.ready()); }
void release_world_pointer() {
    gpu_world.release_pointer();
    cpu_world_pointer.release();
    world_pointer_held = false;
}
void reset_rigid_world() {
    release_world_pointer();
    rigid_scene = selected_toy == 24 ? toy->authored_scene() : selected_toy == 23 ? fidgets::scenes::material_mechanism_press(true)
                  : selected_toy == 22 ? fidgets::scenes::material_spring_plate()
                  : selected_toy == 21   ? fidgets::scenes::mixed_granular_tray()
                  : selected_toy == 20 ? fidgets::scenes::granular_platform()
                  : selected_toy == 19 ? fidgets::scenes::elastic_contact_tray()
                  : selected_toy == 18 ? fidgets::scenes::elastic_mechanism_board()
                                       : fidgets::scenes::rigid_collision_board();
    // Keep the live membrane tray recoverable under repeated pushes. The GPU
    // submission budget below bounds UI work while the resident solver is tuned.
    if (selected_toy == 21)
        rigid_scene.world.max_step_halvings = 1;
    if (selected_toy == 24)
        fidgets::scenes::apply_playground_gpu_profile(rigid_scene, sandbox_benchmark.profile);
#if defined(__EMSCRIPTEN__)
    EM_ASM({window.fidgetsSimulationSettings=({timestep:$0,iterations:$1,retryHalvings:$2});},
           rigid_scene.world.timestep,rigid_scene.world.iterations,rigid_scene.world.max_step_halvings);
#endif
    renderer.clear_device_elastics();
    renderer.clear_device_mpm();
    renderer.setup_device_visuals({});
    gpu_world.shutdown();
    cpu_rigid_scene = {};
    rigid_world_accumulator = 0;
    rigid_world_fault.clear();
    // Every greedy coloring round assigns at least one remaining writable body.
    // This scene-local bound covers even a complete contact graph without 64 empty rounds.
    unsigned dynamic = 0;
    for (const auto &body : rigid_scene.bodies)
        dynamic += body.description.motion == fidgets::physics::Motion::dynamic;
    fidgets::physics::compute::RigidWorldCapacity capacity{
        128, 256, selected_toy >= 18 ? std::max(1u, dynamic) : 4u, std::max(1u, dynamic)};
    capacity.pointer = true;
    capacity.refit_broadphase = gpu_policy != 0;
    const bool rigid_only = rigid_scene.deformables.empty() && rigid_scene.grains.empty() && rigid_scene.mpm.empty();
    capacity.compact_active = gpu_policy != 0 && rigid_only && rigid_scene.bodies.size() <= 511;
    capacity.gpu_sleeping = capacity.compact_active;
    capacity.cache_step_derivatives = gpu_policy == 2;
    capacity.parallel_islands = capacity.parallel_constraints = gpu_policy == 3;
    if(selected_toy==24) {
        capacity.pointer_settings={sandbox_benchmark.profile.pointer_stiffness,.08f,2};
        capacity.pairs=8192;capacity.contacts=2048;capacity.colors=16;capacity.coloring_rounds=64;
        capacity.grain_contacts=capacity.grain_body_contacts=128;capacity.mpm_contacts=1024;
        capacity.mpm_iterations=sandbox_benchmark.profile.material_iterations;
        capacity.batch_compute=!sandbox_benchmark.enabled || sandbox_benchmark.batch!=0;
    }
    if (selected_toy == 23) {
        capacity.pairs = capacity.contacts = 16;
        capacity.mpm_contacts = 256;
    }
    if (selected_toy == 20)
        capacity.grain_contacts = capacity.grain_body_contacts = 192;
    if (selected_toy == 19 || selected_toy == 21) {
        capacity.surface_contacts = 32;
        capacity.surface_colors = capacity.surface_rounds = 8;
    }
    if (selected_toy == 21) {
        capacity.grain_contacts = capacity.grain_body_contacts = 128;
        capacity.grain_surface_pairs = 64;
        capacity.grain_surface_contacts = 32;
    }
    if (!gpu_world.setup(rigid_scene, capacity)) {
        if(selected_toy==24)return;
        auto cpu_scene = rigid_scene;
        cpu_scene.world.max_step_halvings = 6;
        cpu_rigid_scene = fidgets::physics::instantiate_scene(cpu_scene);
    } else if (!renderer.setup_device_elastics(rigid_scene.deformables))
        throw std::runtime_error("Elastic visual topology allocation failed");
    if(gpu_world.ready() && selected_toy==24) {
        using namespace fidgets::physics::compute;
        const auto bits=[](float value){std::uint32_t out;std::memcpy(&out,&value,4);return out;};
        std::vector<Record> visuals(gpu_world.body_capacity(),{0,0,bits(1.f),0});
        const auto bodies=toy->world().bodies();
        for(unsigned i=0;i<bodies.size();++i) {
            const auto &b=toy->world().reference_body(bodies[i]);
            visuals[i]={b.shape==fidgets::avbd::Rigid::Shape::sphere?1u:0u,i%6,bits(1.f),1};
            for(const auto &v:toy->visuals())if(v.body==&b)visuals[i]={unsigned(v.mesh),unsigned(v.color),bits(v.alpha),v.hidden?0u:1u};
        }
        renderer.setup_device_visuals(visuals);
    }
    if (gpu_world.ready() && gpu_world.has_mpm()) {
        // Authored display bounds cover the tested press/recovery envelope.
        // Physics retains its full grid; this only bounds visual extraction cost.
        fidgets::physics::compute::MpmSurfaceGrid press_view;
        press_view.origin={.6f,.6f,.8f};press_view.size={25,25,25};
        press_view.spacing=1.6f/24;press_view.support=.15f;
        if(selected_toy==24){press_view.origin=rigid_scene.mpm[0].grid.origin;press_view.size=rigid_scene.mpm[0].grid.size;press_view.spacing=rigid_scene.mpm[0].grid.spacing;press_view.support=press_view.spacing*1.5f;}
        if (!renderer.setup_device_mpm(rigid_scene.mpm[0],selected_toy>=23?&press_view:nullptr))
            throw std::runtime_error("Material surface allocation failed");
    }
}
void swing_rigid_world(float direction) {
    if (selected_toy == 23) return;
    const unsigned index = selected_toy == 22 ? 0 : selected_toy == 21 ? 1 : selected_toy == 20 ? 0 : selected_toy >= 18 ? 4 : 3;
    const fidgets::avbd::float3 impulse{direction * (selected_toy == 20 ? 8.f : selected_toy >= 18 ? .15f : .8f), 0, 0};
    if (gpu_world.ready())
        gpu_world.enqueue({gpu_world.bodies()[index], impulse});
    else if (cpu_rigid_scene.world) {
        auto &world = *cpu_rigid_scene.world;
        auto body = cpu_rigid_scene.bodies[index];
        world.enqueue({body, impulse, world.state(body).position, world.step_count()});
    }
}
fidgets::physics::GpuTrace gpu_trace;
int audit_frames = 0, rendered_frames = 0;
fidgets::ElasticToy elastic;
fidgets::GpuElastic gpu_elastic;
fidgets::ToyAudio audio;
bool gpu_elastic_enabled = true;
fidgets::SandToy sand;
fidgets::SlimeToy slime;
float tilt_x = 0, tilt_y = 0;
bool orbit_touch = false;
bool playground_orbit_drag=false;
double cord_accumulator = 0;
engine::Vec3 cord_plane_normal{};
bool paused = false, renderer_ready = false, target_ready = false;
ImVec2 viewport_origin, viewport_size;

fidgets::avbd::float3 physics_vector(engine::Vec3 v) { return {v.x, v.y, v.z}; }
engine::Vec3 render_vector(fidgets::avbd::float3 v) { return {v.x, v.y, v.z}; }
bool is_elastic() { return selected_toy == 0 || selected_toy == 8; }
bool use_gpu_elastic() { return selected_toy == 0 && gpu_elastic_enabled && gpu_elastic.available(); }
bool is_rigid() { return selected_toy == 24 || (!is_elastic() && selected_toy < 11) || (selected_toy >= 14 && selected_toy <= 16); }
const char *toy_name(int index) {
    if(index==24)return "Physics playground";
    if(index==23)return "Material press";
    if(index==22)return "Material spring plate";
    if(index==21)return "Grain membrane tray";
    if(index==20)return "Granular spring tray";
    if (index == 19)
        return "Elastic contact tray";
    if (index == 18)
        return "Elastic mechanism board";
    if (index == 17)
        return "Rigid collision board";
    if (index == 16)
        return "Elastic sling";
    if (index == 15)
        return "Coupled elastic supports";
    if (index == 14)
        return "Shared physics world";
    return index == 13 ? "AVBD cord lab" : fidgets::collectible_catalogue[index].name.data();
}
void release_grab() {
    release_world_pointer();
    toy->release_grab();
    cord.held = elastic.held = sand.held = slime.held = gpu_elastic.held = false;
}
void reset_toys() {
    audio.reset();
    toy->reset();
    if ((selected_toy >= 17 && selected_toy <= 24))
        reset_rigid_world();
    cord.reset();
    cord_accumulator = 0;
    elastic.reset(selected_toy == 8);
    sand.reset();
    slime.reset();
    tilt_x = tilt_y = 0;
    if (gpu_elastic.available())
        gpu_elastic.reset(elastic);
    if (gpu_cord.available())
        gpu_cord.reset(cord);
}
void select_toy() {
    using Scene = fidgets::AvbdToy::Scene;
    const Scene scenes[] = {Scene::elastic_lattice,      Scene::chain_curtain,      Scene::spring_platform,
                            Scene::collapsing_tower,     Scene::folding_shapes,     Scene::suspension_bridge,
                            Scene::ball_bowl_tray,       Scene::pendulum_sculpture, Scene::elastic_lattice,
                            Scene::chain_reaction_table, Scene::gear_board};
    release_grab();
    if (!is_device_world()) {
        gpu_world.shutdown();
        renderer.clear_device_elastics();
        renderer.clear_device_mpm();
        cpu_rigid_scene = {};
    }
    if (is_rigid()) {
        if ((selected_toy == 24) != (toy->scene() == Scene::playground))
            toy = std::make_unique<fidgets::AvbdToy>(selected_toy == 24 ? fidgets::AvbdToy::playground_config() : fidgets::physics::WorldConfig{});
        toy->set_scene(selected_toy == 24 ? Scene::playground : selected_toy == 16   ? Scene::elastic_sling
                      : selected_toy == 15 ? Scene::coupled_elastic
                      : selected_toy == 14 ? Scene::shared_assemblies
                                           : scenes[selected_toy]);
    }
    toy->set_box3d(box3d_backend && is_rigid() && selected_toy < 17);
    reset_toys();
    camera = {};
    camera.distance = selected_toy == 0 ? 5.8f : 8.0f;
    camera.target.z = selected_toy == 0                                                ? .9f
                      : selected_toy == 6 || (selected_toy >= 11 && selected_toy < 14) ? .6f
                                                                                       : 1.5f;
    if(selected_toy==24){camera.distance=43;camera.max_distance=60;camera.target={0,1,0};camera.pitch=.85f;orbit_touch=false;}
    if(selected_toy==20){camera.distance=5;camera.target.z=.3f;}
    if(selected_toy==21){camera.distance=5;camera.target.z=1.3f;}
    if(selected_toy==22){camera.distance=3;camera.target.z=.4f;}
    if(selected_toy==23){camera.distance=3.8f;camera.target={1.42f,1.42f,1.6f};camera.pitch=.18f;orbit_touch=true;}
    if (selected_toy == 8)
        camera.distance = 6.8f;
    if (selected_toy == 10) {
        camera.pitch = 1.1f;
        camera.yaw = -1.57f;
        camera.target.z = .4f;
        camera.distance = 6.8f;
    }
}

void report_log(const char *tag, uint32_t level, uint32_t item, const char *message, uint32_t line,
                const char *file, void *user) {
    slog_func(tag, level, item, message, line, file, user);
#if defined(__EMSCRIPTEN__)
    if (level <= 1 && std::strcmp(tag, "sapp") == 0) {
        EM_ASM({
            document.getElementById('status').textContent =
                'Graphics device failure. Reload, or open the WebGL2 build. See the browser console for details.';
        });
    }
#endif
}
const char *backend_name() {
#if defined(SOKOL_WGPU)
    return "WebGPU";
#elif defined(__EMSCRIPTEN__)
    return "WebGL2 / WASM";
#elif defined(SOKOL_METAL)
    return "Metal";
#elif defined(SOKOL_D3D11)
    return "Direct3D 11";
#else
    return "OpenGL";
#endif
}

void focus_playground_station(int i) {
    if(selected_toy!=24||i<0||i>=13)return;
    camera.target=i==12?engine::Vec3{0,10,.3f}:engine::Vec3{(i%4-1.5f)*8.5f,(i/4-1)*6.5f,1.1f};
    camera.distance=i==12?4.f:7.f;camera.pitch=i==12?1.4f:.5f;
}
#if defined(__EMSCRIPTEN__)
extern "C" EMSCRIPTEN_KEEPALIVE void fidgets_focus_station(int i) { focus_playground_station(i); }
#endif

#if defined(__EMSCRIPTEN__) && defined(FIDGETS_HAS_BOX3D)
// Explicit diagnostic readback for browser smoke tests; never used by the frame loop.
extern "C" EMSCRIPTEN_KEEPALIVE void fidgets_box3d_snapshot() {
    EM_ASM({window.fidgetsBox3dSnapshot=({enabled:!!$0,ready:!!$1,paused:!!$2,
        fault:UTF8ToString($3),stepMs:$4,bodies:[]});},
        toy->box3d_enabled(),toy->box3d_ready(),paused,toy->physics_fault().c_str(),toy->physics_step_ms());
    for (auto id : toy->world().bodies()) {
        const auto state = toy->world().state(id);
        EM_ASM({window.fidgetsBox3dSnapshot.bodies.push({mass:$0,position:[$1,$2,$3],velocity:[$4,$5,$6]});},
            state.mass,state.position.x,state.position.y,state.position.z,state.velocity.x,state.velocity.y,state.velocity.z);
    }
}
#endif

#include "playground_diagnostics.hpp"

void viewport() {
    viewport_origin = ImGui::GetCursorScreenPos();
    viewport_size = ImVec2(std::max(1.0f, ImGui::GetContentRegionAvail().x),
                           std::max(1.0f, ImGui::GetContentRegionAvail().y - 40));
    ImGui::InvisibleButton("3D playground", viewport_size,
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
    auto *draw = ImGui::GetWindowDrawList();
    target_ready =
        scene_target.resize(int(viewport_size.x * sapp_dpi_scale()), int(viewport_size.y * sapp_dpi_scale()),
                            mpm_translucent && gpu_world.ready() && gpu_world.has_mpm() && renderer.supports_mpm_transparency());
    if (renderer_ready && target_ready) {
        const bool top = sg_query_features().origin_top_left;
        draw->AddImage(simgui_imtextureid(scene_target.texture()), viewport_origin,
                       ImVec2(viewport_origin.x + viewport_size.x, viewport_origin.y + viewport_size.y),
                       ImVec2(0, top ? 0.0f : 1.0f), ImVec2(1, top ? 1.0f : 0.0f));
    } else
        draw->AddText(ImVec2(viewport_origin.x + 20, viewport_origin.y + 20), IM_COL32(255, 150, 130, 255),
                      "3D renderer failed. See console.");
    const auto &io = ImGui::GetIO();
    const bool hovered = ImGui::IsItemHovered();
    if (hovered && io.MouseWheel != 0)
        camera.zoom(io.MouseWheel);
    if (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Right, 0))
        camera.orbit(io.MouseDelta.x, io.MouseDelta.y);
    if ((orbit_touch || (selected_toy==24&&playground_orbit_drag)) && !toy->grabbing() && ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0))
        camera.orbit(io.MouseDelta.x, io.MouseDelta.y);
    const float x = 2 * (io.MousePos.x - viewport_origin.x) / viewport_size.x - 1;
    const float y = 1 - 2 * (io.MousePos.y - viewport_origin.y) / viewport_size.y;
    const auto ray = camera.ray(x, y, viewport_size.x / viewport_size.y);
    playground_diagnostics();
    if(selected_toy==24&&!ImGui::IsMouseDown(ImGuiMouseButton_Left))playground_orbit_drag=false;
    if (!paused && !orbit_touch && hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        if(selected_toy==24&&!gpu_world.ready()){
            const bool held=toy->begin_grab(physics_vector(ray.origin),physics_vector(ray.direction));
            playground_orbit_drag=!held;
        } else if (is_device_world()) {
            const fidgets::physics::PointerRay pointer_ray{physics_vector(ray.origin),
                                                           physics_vector(ray.direction)};
            world_pointer_held = true;
            if (gpu_world.ready())
                gpu_world.begin_pointer(pointer_ray);
            else if (cpu_rigid_scene.world)
                cpu_world_pointer.begin(*cpu_rigid_scene.world, pointer_ray);
        } else if (selected_toy == 13) {
            cord.held = true;
            cord_plane_normal = ray.direction;
        } else if (use_gpu_elastic()) {
            gpu_elastic.held = true;
            gpu_elastic.pick = true;
        } else if (is_elastic())
            elastic.begin_grab(physics_vector(ray.origin), physics_vector(ray.direction));
        else if (selected_toy == 11)
            sand.held = true;
        else if (selected_toy == 12)
            slime.begin_grab(physics_vector(ray.origin), physics_vector(ray.direction));
        else
            toy->begin_grab(physics_vector(ray.origin), physics_vector(ray.direction));
    }
    if (world_pointer_held) {
        if (paused || orbit_touch || !ImGui::IsMousePosValid() || !ImGui::IsMouseDown(ImGuiMouseButton_Left))
            release_world_pointer();
        else {
            const fidgets::physics::PointerRay pointer_ray{physics_vector(ray.origin),
                                                           physics_vector(ray.direction)};
            if (gpu_world.ready())
                gpu_world.move_pointer(pointer_ray);
            else
                cpu_world_pointer.move(pointer_ray);
        }
    }
    if (elastic.held) {
        if (paused || !ImGui::IsMouseDown(ImGuiMouseButton_Left))
            elastic.held = false;
        else
            elastic.move_grab(physics_vector(ray.origin), physics_vector(ray.direction));
    }
    if (gpu_elastic.held) {
        if (paused || !ImGui::IsMouseDown(ImGuiMouseButton_Left))
            gpu_elastic.held = false;
        else {
            gpu_elastic.origin = ray.origin;
            gpu_elastic.direction = ray.direction;
        }
    }
    if (slime.held) {
        if (paused || !ImGui::IsMouseDown(ImGuiMouseButton_Left))
            slime.held = false;
        else
            slime.move_grab(physics_vector(ray.origin), physics_vector(ray.direction));
    }
    if (sand.held) {
        if (paused || !ImGui::IsMouseDown(ImGuiMouseButton_Left))
            sand.held = false;
        else if (std::abs(ray.direction.z) > 1e-6f) {
            float height = .55f;
            auto p = ray.origin + ray.direction * ((height - ray.origin.z) / ray.direction.z);
            sand.previous_target = sand.target;
            sand.target = physics_vector(p);
        }
    }
    if (toy->grabbing()) {
        if (paused || !ImGui::IsMouseDown(ImGuiMouseButton_Left))
            toy->release_grab();
        else
            toy->move_grab(physics_vector(ray.origin), physics_vector(ray.direction));
    }
    if (cord.held) {
        if (paused || !ImGui::IsMouseDown(ImGuiMouseButton_Left))
            cord.held = false;
        else {
            const float denominator = engine::dot(ray.direction, cord_plane_normal);
            if (std::abs(denominator) > 1e-6f) {
                const float t =
                    engine::dot(engine::Vec3{0, 0, 2.4f} - ray.origin, cord_plane_normal) / denominator;
                const auto p = ray.origin + ray.direction * t;
                cord.target = {std::clamp(p.x, -2.0f, 2.0f), std::clamp(p.y, -2.0f, 2.0f),
                               std::clamp(p.z, .7f, 4.0f)};
            }
        }
    }

}

void init() {
    sg_desc gfx{};
    gfx.buffer_pool_size = 2048;
    gfx.view_pool_size = 8192;
    // Resident mixed-world solvers, pointer queries and display stages share these pools.
    gfx.shader_pool_size = 1024;
    gfx.pipeline_pool_size = 1024;
    // The mixed solver reuses thousands of binding combinations each frame.
    // Avoid rebuilding WebGPU bind groups on collisions in the default 1K cache.
    gfx.wgpu.bindgroups_cache_size = 32768;
    gfx.environment = sglue_environment();
    gfx.logger.func = report_log;
    sg_setup(&gfx);
    if (audit_frames)
        gpu_trace.install();
    audio.setup();
    renderer_ready = renderer.setup();
    elastic.reset(false);
    gpu_elastic.setup(elastic);
    gpu_cord.setup(cord);
    simgui_desc_t gui{};
    gui.logger.func = report_log;
    simgui_setup(&gui);
    auto &io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImFontConfig font;
    font.FontDataOwnedByAtlas = false;
    io.FontDefault = io.Fonts->AddFontFromMemoryTTF(karla_font, sizeof(karla_font), 18, &font);
    ImGui::StyleColorsDark();
    auto &style = ImGui::GetStyle();
    style.WindowPadding = ImVec2(22, 20);
    style.ItemSpacing = ImVec2(12, 12);
    style.FramePadding = ImVec2(10, 6);
    style.FrameRounding = 6;
    style.Colors[ImGuiCol_WindowBg] = ImVec4(.055f, .08f, .11f, 1);
    style.Colors[ImGuiCol_Button] = ImVec4(.16f, .26f, .29f, 1);
    style.Colors[ImGuiCol_ButtonHovered] = ImVec4(.22f, .40f, .41f, 1);
    style.Colors[ImGuiCol_SliderGrab] = ImVec4(.42f, .91f, .75f, 1);
#if defined(__EMSCRIPTEN__)
    gpu_policy=EM_ASM_INT({const policy=new URLSearchParams(location.search).get('gpu-policy');
        return policy==='resident'?1:policy==='derivatives'?2:policy==='parallel'?3:0;});
    sandbox_benchmark.enabled=EM_ASM_INT({return new URLSearchParams(location.search).get('benchmark')==='1';});
    if(sandbox_benchmark.enabled) {
        const auto integer=[](const char *key,int fallback,int low,int high){
            return EM_ASM_INT({const q=new URLSearchParams(location.search);const v=q.get(UTF8ToString($0));
                return v===null||!Number.isFinite(Number(v))?$1:Math.max($2,Math.min($3,Math.trunc(Number(v))));},key,fallback,low,high);
        };
        sandbox_benchmark.profile.iterations=integer("iterations",int(sandbox_benchmark.profile.iterations),1,40);
        sandbox_benchmark.profile.retry_halvings=integer("retries",int(sandbox_benchmark.profile.retry_halvings),0,3);
        sandbox_benchmark.profile.material_iterations=integer("material_iterations",int(sandbox_benchmark.profile.material_iterations),1,32);
        sandbox_benchmark.profile.max_intervals=integer("budget",int(sandbox_benchmark.profile.max_intervals),1,64);
        sandbox_benchmark.batch=integer("batch",1,0,2);
        sandbox_benchmark.profile.grain_scale=integer("grain_scale",int(sandbox_benchmark.profile.grain_scale),1,7);
        sandbox_benchmark.profile.grain_damping=integer("grain_damping",int(sandbox_benchmark.profile.grain_damping*1000+.5f),100,2000)/1000.f;
        sandbox_benchmark.profile.grain_drop=integer("grain_drop_mm",int(sandbox_benchmark.profile.grain_drop*1000+.5f),0,220)/1000.f;
        sandbox_benchmark.profile.pointer_stiffness=integer("pointer_stiffness",int(sandbox_benchmark.profile.pointer_stiffness),10,1000);
        sandbox_benchmark.profile.material_scale=integer("material_scale",int(sandbox_benchmark.profile.material_scale),1,16);
        sandbox_benchmark.profile.coarse_material=integer("coarse_material",int(sandbox_benchmark.profile.coarse_material),0,1)!=0;
        sandbox_benchmark.profile.timestep=integer("timestep_us",int(sandbox_benchmark.profile.timestep*1000000+.5),125,16000)/1000000.0;
    }
    selected_toy = EM_ASM_INT({
        const value=new URLSearchParams(location.search).get('scene');
        return value===null ? 24 : Math.max(0, Math.min(24, Number(value) || 0));
    });
    elastic.lattice_shape = static_cast<fidgets::ElasticToy::LatticeShape>(EM_ASM_INT(
        {
            return Math.max(
                0, Math.min($0, Math.trunc(Number(new URLSearchParams(location.search).get('shape')) || 0)));
        },
        static_cast<int>(fidgets::ElasticToy::LatticeShape::count) - 1));
#endif
#if defined(__EMSCRIPTEN__) && defined(FIDGETS_HAS_BOX3D)
    box3d_backend = EM_ASM_INT({return new URLSearchParams(location.search).get('physics') === 'box3d';});
    if (box3d_backend && EM_ASM_INT({return !new URLSearchParams(location.search).has('scene');})) selected_toy = 14;
#endif
    select_toy();
}

void draw_world() {
    renderer.begin(camera, viewport_size.x / viewport_size.y);
    const std::array<float, 4> colors[] = {{1, .34f, .36f, 1}, {.16f, .83f, .73f, 1}, {.66f, .45f, 1, 1},
                                           {1, .75f, .22f, 1}, {.28f, .64f, 1, 1},    {1, .46f, .73f, 1}};
    const auto line = [&](engine::Vec3 a, engine::Vec3 b, float width, std::array<float, 4> color) {
        auto d = b - a;
        renderer.mesh(
            2,
            {(a + b) * .5f, engine::rotation_from_z(d), {width, width, std::sqrt(engine::dot(d, d))}, color});
    };
    if (is_device_world()) {
        if (gpu_world.ready()) {
            renderer.end();
            renderer.device_rigids(gpu_world.poses(), gpu_world.previous_poses(), gpu_world.shape_data());
            if(selected_toy==24)renderer.device_constraints(gpu_world.poses(),gpu_world.previous_poses(),gpu_world.shape_data(),gpu_world.constraint_edges(),gpu_world.constraint_definitions());
            if (selected_toy == 23)
                renderer.device_connector(gpu_world.poses(), gpu_world.previous_poses(), gpu_world.shape_data(), 1, 2, .06f);
            renderer.device_elastics(gpu_world.node_positions(), gpu_world.previous_nodes());
            if (gpu_world.has_mpm() && !scene_target.transparency())
                renderer.device_mpm_surface();
            renderer.device_grains(gpu_world.grain_spheres(),gpu_world.previous_grain_spheres(),gpu_world.grain_rotations(),gpu_world.grain_identities(),gpu_world.grain_metadata());
        } else if (cpu_rigid_scene.world) {
            for (unsigned i = 0; i < cpu_rigid_scene.bodies.size(); ++i) {
                auto state = cpu_rigid_scene.world->state(cpu_rigid_scene.bodies[i]);
                const auto &d = rigid_scene.bodies[i].description;
                renderer.mesh(d.shape == fidgets::physics::Shape::sphere ? 1 : 0,
                              {render_vector(state.position),
                               {state.rotation.x, state.rotation.y, state.rotation.z, state.rotation.w},
                               render_vector(d.size),
                               d.size.x > 3 && d.size.y > 2 ? std::array<float, 4>{.79f, .73f, .62f, 1}
                                                            : colors[i % 6]},
                              d.shape == fidgets::physics::Shape::sphere ? .12f : .3f,
                              d.size.x > 3 && d.size.y > 2 ? 0 : 1);
            }
            if (selected_toy == 23)
                line(render_vector(cpu_rigid_scene.world->state(cpu_rigid_scene.bodies[1]).position),
                     render_vector(cpu_rigid_scene.world->state(cpu_rigid_scene.bodies[2]).position), .06f, colors[3]);
            for(unsigned i=0;i<cpu_rigid_scene.grains.size();++i){auto g=cpu_rigid_scene.world->state(cpu_rigid_scene.grains[i]);const float diameter=2*g.radius;
                renderer.mesh(1,{render_vector(g.position),{g.rotation.x,g.rotation.y,g.rotation.z,g.rotation.w},{diameter,diameter,diameter},colors[i%6]},.12f,1);
            }
            for (auto domain : cpu_rigid_scene.mpm) {
                unsigned i = 0;
                for (const auto &point : cpu_rigid_scene.world->mpm(domain).points()) {
                    const float diameter = 2*std::cbrt(point.rest_volume*point.volume_ratio*.2387324146f);
                    renderer.mesh(1, {render_vector(point.position), {}, {diameter,diameter,diameter}, colors[i++%6]}, .12f, 1);
                }
            }
            std::vector<fidgets::SurfaceVertex> surface;
            for (unsigned mesh = 0; mesh < cpu_rigid_scene.deformables.size(); ++mesh) {
                const auto &nodes =
                    cpu_rigid_scene.world->deformable(cpu_rigid_scene.deformables[mesh]).nodes();
                const auto &d = rigid_scene.deformables[mesh].description;
                for (const auto &face : d.surface) {
                    const auto a = nodes[face[0]].position, b = nodes[face[1]].position,
                               c = nodes[face[2]].position;
                    auto normal = fidgets::avbd::cross(b - a, c - a);
                    const float length = fidgets::avbd::length(normal);
                    if (length < 1e-7f)
                        continue;
                    normal = normal / length;
                    for (auto node : face) {
                        const auto p = nodes[node].position;
                        surface.push_back({p, normal, p.x, p.y});
                    }
                    for (int i = 2; i >= 0; --i) {
                        const auto p = nodes[face[i]].position;
                        surface.push_back({p, -normal, p.x, p.y});
                    }
                }
                for (auto e : d.edges)
                    line(render_vector(nodes[e[0]].position), render_vector(nodes[e[1]].position), .06f,
                         colors[mesh % 6]);
                for (const auto &n : nodes)
                    renderer.mesh(1, {render_vector(n.position), {}, {.11f, .11f, .11f}, colors[mesh % 6]});
            }
            if (!surface.empty())
                renderer.skin(surface, colors[0], .3f);
            renderer.end();
        }
        return;
    }
    renderer.mesh(0, {{0, 0, -.2f}, {}, {9, 5, .4f}, {.79f, .73f, .62f, 1}}, .7f, 0);
    if (selected_toy == 13) {
        renderer.box({{0, 0, -.2f}, {}, {9, 5, .4f}, {.23f, .31f, .38f, 1}});
        for (float x : {-2.4f, 2.4f})
            renderer.box({{x, 0, 1.4f}, {}, {.18f, .18f, 2.8f}, {.35f, .44f, .51f, 1}});
        if (gpu_cord.available())
            gpu_cord.draw(camera, viewport_size.x / viewport_size.y, renderer.box_mesh());
        else
            for (int i = 0; i < fidgets::AvbdCord::count - 1; ++i) {
                const auto a = cord.position(i), b = cord.position(i + 1), delta = b - a;
                renderer.box({(a + b) * .5f,
                              engine::rotation_from_z(delta),
                              {.1f, .1f, std::sqrt(engine::dot(delta, delta))},
                              {.7f, .6f, 1, 1}});
            }
        renderer.end();
        return;
    }
    if (is_elastic()) {
        if (use_gpu_elastic()) {
            renderer.end();
            gpu_elastic.draw(camera, viewport_size.x / viewport_size.y, renderer);
            return;
        }
        if (selected_toy == 0) {
            for (auto &e : elastic.edges)
                line(render_vector(elastic.nodes[e.a].position), render_vector(elastic.nodes[e.b].position),
                     .065f, colors[e.a % 6]);
            for (size_t i = 0; i < elastic.nodes.size(); ++i)
                renderer.mesh(1,
                              {render_vector(elastic.nodes[i].position), {}, {.2f, .2f, .2f}, colors[i % 6]});
        } else {
            renderer.skin(elastic.surface(), {.74f, .39f, .94f, 1}, .25f);
            renderer.mesh(0, {{0, 0, elastic.platen + .09f}, {}, {3.7f, 2.2f, .18f}, {.44f, .86f, 1, .32f}},
                          .1f);
            for (float x : {-1.85f, 1.85f})
                renderer.mesh(2, {{x, 0, 1.25f}, {}, {.13f, .13f, 2.5f}, colors[4]});
            renderer.mesh(0, {{0, 0, 2.6f}, {}, {4.1f, .25f, .18f}, colors[4]});
            line({0, 0, elastic.platen + .18f}, {0, 0, 2.6f}, .14f, {.8f, .82f, .9f, 1});
        }
        renderer.end();
        return;
    }
    if (selected_toy == 11 || selected_toy == 12) {
        const float width = selected_toy == 11 ? 4.15f : 4.3f, depth = selected_toy == 11 ? 3.35f : 4.3f;
        renderer.mesh(0, {{0, 0, .04f}, {}, {width, depth, .15f}, {.20f, .29f, .4f, 1}}, .6f);
        for (float x : {-width * .5f, width * .5f})
            renderer.mesh(0, {{x, 0, .5f}, {}, {.12f, depth, 1}, {.55f, .8f, 1, .25f}}, .08f);
        for (float y : {-depth * .5f, depth * .5f})
            renderer.mesh(0, {{0, y, .5f}, {}, {width, .12f, 1}, {.55f, .8f, 1, .25f}}, .08f);
        if (selected_toy == 11) {
            for (auto &p : sand.grains)
                renderer.mesh(1,
                              {render_vector(p.position),
                               {},
                               {p.radius * 2, p.radius * 2, p.radius * 2},
                               colors[p.color % 6]},
                              .6f, 2);
            if (sand.sieve) {
                for (int i = -10; i <= 10; ++i)
                    line({i * .2f, -1.6f, 1.4f}, {i * .2f, 1.6f, 1.4f}, .05f, {.75f, .8f, .86f, 1});
                for (int i = -8; i <= 8; ++i)
                    line({-2, i * .2f, 1.4f}, {2, i * .2f, 1.4f}, .05f, {.75f, .8f, .86f, 1});
            }
        } else {
            renderer.skin(slime.surface(), {.30f, .92f, .68f, .84f}, .06f);
            for (size_t i = 0; i < slime.particles.size(); i += 19)
                renderer.mesh(
                    1, {render_vector(slime.particles[i].position), {}, {.028f, .028f, .028f}, colors[i % 6]},
                    .05f, 2);
        }
        renderer.end();
        return;
    }
    int index = 0;
    for (auto *body = toy->solver().bodies; body; body = body->next) {
        if (body->size.x == 9 && body->size.y == 5 && body->size.z == .4f)
            continue;
        auto q = body->positionAng;
        auto color = body->mass == 0 ? std::array<float, 4>{.32f, .4f, .5f, 1} : colors[index++ % 6];
        int mesh = body->shape == fidgets::avbd::Rigid::Shape::sphere ? 1 : 0;
        bool hidden = false;
        auto size = render_vector(body->size);
        if (selected_toy == 1 && body->mass > 0) {
            mesh = 3;
            size = {.43f, .6f, .54f};
            if (index % 2)
                q = q * fidgets::avbd::quat{0, 0, .70710678f, .70710678f};
        }
        if (selected_toy == 7 && body->mass > 0)
            mesh = body->size.z > .5f ? 2 : 1;
        for (const auto &v : toy->visuals())
            if (v.body == body) {
                mesh = v.mesh;
                color = colors[v.color % 6];
                color[3] = v.alpha;
                hidden = v.hidden;
                if (mesh == 4)
                    size = {4, 4, 3};
                break;
            }
        if (selected_toy == 10 && body->mass == 0 && mesh == 0)
            color = {.25f, .32f, .42f, 1};
        if (!hidden)
            renderer.mesh(mesh, {render_vector(body->positionLin), {q.x, q.y, q.z, q.w}, size, color},
                          mesh == 1 ? .12f : .3f, selected_toy == 3 || selected_toy == 5 ? 0 : 1);
    }
    for (auto *force = toy->solver().forces; force; force = force->next)
        if (auto *spring = dynamic_cast<fidgets::avbd::Spring *>(force)) {
            auto a =
                render_vector(spring->bodyA ? fidgets::avbd::transform(spring->bodyA->positionLin,
                                                                       spring->bodyA->positionAng, spring->rA)
                                            : spring->rA);
            auto b = render_vector(
                fidgets::avbd::transform(spring->bodyB->positionLin, spring->bodyB->positionAng, spring->rB));
            if (selected_toy == 2) {
                auto d = b - a, axis = engine::normalized(d),
                     u = engine::normalized(engine::cross(axis, {1, 0, 0})), v = engine::cross(axis, u),
                     last = a;
                for (int k = 1; k <= 48; ++k) {
                    float t = k / 48.0f, angle = t * 6.2831853f * 6;
                    auto p = a + d * t +
                             (u * std::cos(angle) + v * std::sin(angle)) * (.1f * std::sin(t * 3.1415926f));
                    line(last, p, .028f, {1, .8f, .25f, 1});
                    last = p;
                }
            } else
                line(a, b, .045f, {.9f, .87f, .55f, 1});
        }
    if (selected_toy == 14 || selected_toy == 16)
        for (auto *force = toy->solver().forces; force; force = force->next)
            if (auto *joint = dynamic_cast<fidgets::avbd::Joint *>(force))
                if (!joint->bodyA && std::isinf(joint->stiffnessLin)) {
                    auto end = joint->bodyB->positionLin;
                    if (selected_toy == 16)
                        end = fidgets::avbd::transform(end, joint->bodyB->positionAng, {0, joint->rB.y, 0});
                    line(render_vector(joint->rA), render_vector(end), .035f, {.9f, .87f, .55f, 1});
                }
    for (auto id : toy->world().grains()) {
        const auto grain=toy->world().state(id);const float diameter=2*grain.radius;
        renderer.mesh(1,{render_vector(grain.position),{grain.rotation.x,grain.rotation.y,grain.rotation.z,grain.rotation.w},
                         {diameter,diameter,diameter},colors[id.slot%6]},.12f,1);
    }
    for (auto id : toy->world().mpm_domains())
        for (const auto &point : toy->world().mpm(id).points()) {
            const float diameter=1.25f*std::cbrt(point.rest_volume*point.volume_ratio);
            renderer.mesh(1,{render_vector(point.position),{},{diameter,diameter,diameter},{.66f,.45f,1,.85f}},.12f,1);
        }
    for (auto id : toy->world().deformables()) {
        const auto &domain = toy->world().deformable(id);
        std::vector<fidgets::SurfaceVertex> surface;
        for (auto face : domain.description().surface) {
            auto a = domain.nodes()[face[0]].position, b = domain.nodes()[face[1]].position,
                 c = domain.nodes()[face[2]].position;
            auto normal = fidgets::avbd::cross(b - a, c - a);
            float length = fidgets::avbd::length(normal);
            if (length < 1e-7f)
                continue;
            normal = normal / length;
            for (auto node : face) {
                auto p = domain.nodes()[node].position;
                surface.push_back({p, normal, p.x, p.y});
            }
            // The sling is a thin sheet. The skin pipeline culls back faces, so
            // reversed triangles expose its underside without double blending.
            for (int i = 2; i >= 0; --i) {
                auto p = domain.nodes()[face[i]].position;
                surface.push_back({p, -normal, p.x, p.y});
            }
        }
        if (!surface.empty())
            renderer.skin(surface, {.32f, .85f, .94f, .65f}, .25f);
        for (auto edge : domain.description().edges)
            line(render_vector(domain.nodes()[edge[0]].position),
                 render_vector(domain.nodes()[edge[1]].position), .04f, colors[id.slot % 6]);
        for (const auto &node : domain.nodes())
            renderer.mesh(1, {render_vector(node.position), {}, {.085f, .085f, .085f}, colors[id.slot % 6]});
    }
    renderer.end();
}

void frame() {
    const bool paused_at_frame_start = paused;
    // Sokol's UI timing is smoothed and capped (even its unfiltered API).
    // World scheduling must retain actual elapsed time across slow frames.
    const auto now = std::chrono::steady_clock::now();
    static auto previous_frame = now;
    const double world_elapsed = std::chrono::duration<double>(now - previous_frame).count();
    previous_frame = now;
    simgui_new_frame({sapp_width(), sapp_height(), sapp_frame_duration(), sapp_dpi_scale()});
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("Fidgets", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings);
    ImGui::PushTextWrapPos(0);
    ImGui::TextColored(ImVec4(.42f, .91f, .75f, 1), "F I D G E T S   /   3D PHYSICS PLAYGROUND");
    ImGui::PopTextWrapPos();
    const bool wide = ImGui::GetContentRegionAvail().x > 700;
    ImGui::SetNextItemWidth(std::min(240.0f, ImGui::GetContentRegionAvail().x));
    if (ImGui::BeginCombo("##toy", toy_name(selected_toy))) {
        if (ImGui::Selectable("Physics playground", selected_toy == 24)) { selected_toy=24;select_toy(); }
        ImGui::SeparatorText("Archived fidgets / regression scenes");
        for (int i = 0; i < 24; ++i)
            if (ImGui::Selectable(toy_name(i), i == selected_toy)) {
                selected_toy = i;
                select_toy();
            }
        ImGui::EndCombo();
    }
#ifdef FIDGETS_HAS_BOX3D
    ImGui::SetNextItemWidth(180);
    const char *physics_backends[] = {"Existing solvers", "Box3D rigid toys"};
    int backend_choice = box3d_backend ? 1 : 0;
    if (ImGui::Combo("Physics backend", &backend_choice, physics_backends, 2)) {
        box3d_backend = backend_choice == 1;
        if (box3d_backend && (!is_rigid() || selected_toy >= 15)) selected_toy = 14;
        select_toy();
    }
    if (box3d_backend && !toy->box3d_enabled())
        ImGui::TextWrapped("This scene uses the existing solvers. Choose a rigid toy to use Box3D.");
    if (toy->box3d_ready()) ImGui::Text("Box3D: 4 substeps / sleep enabled / %.3f ms per physics step", toy->physics_step_ms());
#endif
    if (is_device_world()) {
        const char *policies[] = {"Validated", "Resident activity", "Experimental derivatives", "Experimental parallel"};
        if (ImGui::Combo("GPU policy", &gpu_policy, policies, 4)) reset_rigid_world();
    }
    if (wide)
        ImGui::SameLine();
    if (ImGui::Button(paused ? "Resume" : "Pause")) {
        paused = !paused;
        release_grab();
    }
    ImGui::SameLine();
    if (ImGui::Button("Rebuild")) {
        release_grab();
        reset_toys();
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(paused);
    if (ImGui::Button(is_device_world() && selected_toy!=24 ? "Replay" : selected_toy == 9 ? "Release ball" : "Nudge")) {
        if(selected_toy==24 && gpu_world.ready()) {
            const int trigger=toy->trigger_constraint();
            if(trigger>=0)gpu_world.release_constraint(unsigned(trigger));
            for(const auto &impulse:toy->nudge_impulses()) {
                if(impulse.angular)gpu_world.enqueue_angular(gpu_world.bodies()[impulse.body],impulse.impulse);
                else gpu_world.enqueue({gpu_world.bodies()[impulse.body],impulse.impulse,impulse.point});
            }
        } else if (is_device_world())
            reset_rigid_world();
        else if (is_rigid())
            toy->nudge();
        else if (use_gpu_elastic())
            gpu_elastic.kick = 1.5f;
        else if (is_elastic()) {
            for (auto &p : elastic.nodes)
                if (p.inverse_mass > 0)
                    p.velocity.x += 1.5f;
        } else if (selected_toy == 11) {
            for (auto &p : sand.grains)
                p.velocity.z += .8f;
        } else if (selected_toy == 12) {
            for (auto &p : slime.particles)
                p.velocity.x += .8f;
        }
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("View")) {
        camera = {};
        if(selected_toy==24){camera.distance=43;camera.max_distance=60;camera.target={0,1,0};camera.pitch=.85f;}
    }
    ImGui::TextWrapped(
        "%s", selected_toy == 24 ? "One shared table: mechanisms, elastic structures, rainbow grains and a material dish. Click or touch objects directly to grab them, including grains and slime. Right-drag or use orbit mode to look around."
              : selected_toy == 23 ? "The driver moves a spring-linked plate to compress the material. Replay starts a fresh cycle; drag to orbit."
              : selected_toy == 22 ? "Grab the spring plate to move the soft material; rebuild to reset."
              : selected_toy == 21 ? "Grab grains or the mesh; their weight pulls on the swinging supports."
              : selected_toy == 20 ? "Grab a grain or the tray; shake it to make the grains roll together."
              : selected_toy == 19
                  ? "Drag balls or coloured nodes; watch the mesh and supports give under their weight."
              : selected_toy == 18
                  ? "Drag bodies or coloured nodes; the elastic link pulls the loaded platform."
              : selected_toy == 17 ? "Drag blocks or the pendulum. Replay to rebuild; orbit to explore."
              : selected_toy == 16 ? "Drop balls into the sling or pull its swinging supports."
              : selected_toy == 15 ? "Pull the platform or drop balls. Elastic strands carry the load."
              : selected_toy == 14 ? "Swing the pendulum into the towers. All assemblies share one world."
              : selected_toy == 13 ? "Drag the middle of the cord."
                                   : fidgets::collectible_catalogue[selected_toy].interaction.data());
    ImGui::Checkbox("Orbit with touch", &orbit_touch);
    if (wide) {
        ImGui::SameLine();
        ImGui::TextDisabled("Right-drag or orbit mode to look around. Scroll to zoom.");
    }
    if (selected_toy == 24) {
        if(!gpu_world.ready())ImGui::Text("Simulation speed: %.0f%%",100*toy->simulation_rate());
        const char *stations[]={"Elastic lattice","Chain curtain","Spring platform","Tower","Folding panels","Bridge","Ball bowl","Pendulums","Soft block press","Chain reaction","Gears","Rainbow grains","Material dish"};
        ImGui::SetNextItemWidth(240);
        if(ImGui::BeginCombo("Focus station","Choose a toy")) {
            for(int i=0;i<13;++i)if(ImGui::Selectable(stations[i])) {
                focus_playground_station(i);
            }
            ImGui::EndCombo();
        }
    }
    ImGui::BeginDisabled(paused);
    if (selected_toy == 2 || selected_toy == 5 || selected_toy == 15 || selected_toy == 16) {
        if (ImGui::Button("Light ball"))
            toy->drop_ball(1);
        ImGui::SameLine();
        if (ImGui::Button("Heavy ball"))
            toy->drop_ball(5);
        if (selected_toy == 16) {
            ImGui::SameLine();
            if (ImGui::Button("Block"))
                toy->drop_block();
        }
    }
    if (selected_toy == 6 || selected_toy == 11) {
        ImGui::SetNextItemWidth(160);
        bool tilt = ImGui::SliderFloat("Tilt X", &tilt_x, -.4f, .4f);
        if (wide)
            ImGui::SameLine();
        ImGui::SetNextItemWidth(160);
        tilt |= ImGui::SliderFloat("Tilt Y", &tilt_y, -.4f, .4f);
        if (tilt) {
            if (selected_toy == 6)
                toy->set_tilt(tilt_x, tilt_y);
            else {
                sand.tilt_x = tilt_x;
                sand.tilt_y = tilt_y;
            }
        }
    }
    if (selected_toy == 8) {
        ImGui::SetNextItemWidth(260);
        ImGui::SliderFloat("Press height", &elastic.platen, .5f, 1.7f, "%.2f");
    }
    if (selected_toy == 23) ImGui::TextUnformatted("Press, hold, release, rest.");
    if (is_device_world() && selected_toy != 23 && selected_toy != 24) {
        if (ImGui::Button(selected_toy == 21 ? "Nudge left" : selected_toy == 20 ? "Shake left" : selected_toy == 19 ? "Roll left" : "Swing left"))
            swing_rigid_world(-1);
        ImGui::SameLine();
        if (ImGui::Button(selected_toy == 21 ? "Nudge right" : selected_toy == 20 ? "Shake right" : selected_toy == 19 ? "Roll right" : "Swing right"))
            swing_rigid_world(1);
    }
    if (selected_toy == 10) {
        if (ImGui::Button(toy->gears_connected() ? "Disconnect gears" : "Connect gears"))
            toy->toggle_gears();
        if (wide)
            ImGui::SameLine();
        ImGui::TextWrapped("12 : 20 : 12 teeth. Drag either side to reverse.");
        if (wide)
            ImGui::SameLine();
        ImGui::Checkbox("Sound", &audio.enabled);
    }
    if (selected_toy == 11) {
        ImGui::SetNextItemWidth(110);
        ImGui::Combo("Tool", &sand.tool, "Rake\0Dig\0Pour\0");
        if (wide)
            ImGui::SameLine();
        ImGui::SetNextItemWidth(120);
        ImGui::Combo("Colour", &sand.color, "Coral\0Mint\0Violet\0Gold\0Blue\0Pink\0");
        if (wide)
            ImGui::SameLine();
        ImGui::Checkbox("Sieve", &sand.sieve);
        if (ImGui::Button("Pour handful"))
            for (int i = 0; i < 20; ++i)
                sand.pour({0, 0, 2.4f + i * .16f});
    }
    if (selected_toy == 12) {
        ImGui::SetNextItemWidth(150);
        ImGui::Combo("Touch", &slime.tool, "Pull / fold\0Poke\0Twist\0");
    }
    ImGui::EndDisabled();
    if (is_device_world() && gpu_world.ready() && gpu_world.has_mpm() &&
        renderer.supports_mpm_transparency()) {
        if (wide)
            ImGui::SameLine();
        ImGui::Checkbox("Translucent", &mpm_translucent);
    }
    if (selected_toy == 0) {
        ImGui::SetNextItemWidth(180);
        int shape = static_cast<int>(elastic.lattice_shape);
        if (ImGui::Combo("Lattice shape", &shape, fidgets::ElasticToy::shape_names.data(),
                         static_cast<int>(fidgets::ElasticToy::shape_names.size()),
                         static_cast<int>(fidgets::ElasticToy::shape_names.size()))) {
            release_grab();
            elastic.lattice_shape = static_cast<fidgets::ElasticToy::LatticeShape>(shape);
            reset_toys();
        }
    }
    if (is_device_world() && !rigid_world_fault.empty()) {
        ImGui::TextWrapped("Physics paused: %s", rigid_world_fault.c_str());
        if (ImGui::Button("Retry physics"))
            rigid_world_fault.clear();
        ImGui::TextWrapped("Release the toy and retry, or use Rebuild to start again.");
    }
    if (selected_toy == 24)
        ImGui::TextWrapped("%s",gpu_world.ready()?"Shared GPU simulation: mechanisms, spring networks, grains and material.":"Shared CPU simulation: compute shaders are unavailable on this backend.");
    if (is_rigid() && !is_device_world() && !toy->physics_fault().empty()) {
        ImGui::TextWrapped("Physics paused: %s", toy->physics_fault().c_str());
        if (!toy->box3d_enabled() && ImGui::Button("Retry physics"))
            toy->retry_physics();
    }
    if (ImGui::CollapsingHeader("Physics & camera")) {
        if (selected_toy == 0 && gpu_elastic.available())
            if (ImGui::Checkbox("GPU XPBD", &gpu_elastic_enabled)) {
                release_grab();
                reset_toys();
            }
        if (is_rigid() && !is_device_world() && !toy->box3d_enabled()) {
            ImGui::SetNextItemWidth(180);
            ImGui::SliderInt("Iterations", &toy->iterations, 1, 40);
            ImGui::SetNextItemWidth(180);
            ImGui::SliderFloat("Friction", &toy->friction, 0, 2, "%.2f");
            auto cpu_policy = toy->cpu_policy();
            bool policy_changed = false;
            policy_changed |= ImGui::Checkbox("CPU sleep", &cpu_policy.sleeping);
            ImGui::SameLine();
            policy_changed |= ImGui::Checkbox("Adaptive iterations", &cpu_policy.adaptive_iterations);
            policy_changed |= ImGui::Checkbox("CPU preflight", &cpu_policy.preflight);
            ImGui::SameLine();
            policy_changed |= ImGui::Checkbox("CPU profiling", &cpu_policy.profiling);
            if (policy_changed)
                toy->set_cpu_policy(cpu_policy);
            if (cpu_policy.profiling) {
                const auto &profile = toy->cpu_profile();
                ImGui::Text("CPU %.3f ms: broad %.3f, prepare %.3f, primal %.3f, dual %.3f, finish %.3f",
                            profile.total_ms, profile.broadphase_ms, profile.preparation_ms,
                            profile.primal_ms, profile.dual_ms, profile.finish_ms);
                ImGui::Text("CPU: %zu/%zu awake, %zu forces, %zu contacts, %u iterations, %zu scratch growths",
                            profile.awake_bodies, profile.bodies, profile.forces, profile.contacts,
                            profile.iterations, profile.buffer_growths);
            }
            if (selected_toy >= 15)
                ImGui::Text("Interface: %.6f m / %d iterations / %s", toy->world().coupling_error(),
                            toy->world().coupling_iterations_used(),
                            toy->world().coupling_converged() ? "converged" : "budget reached");
            if (selected_toy == 16)
                ImGui::Text("Sling: %zu contacts / %zu warm starts", toy->world().surface_contact_count(),
                            toy->world().warmstarted_surface_contacts());
            const auto collision = toy->world().collision_statistics();
            const auto &step = toy->world().last_step_report();
            ImGui::Text("Step: %u attempts / %u accepted substeps", step.attempts, step.committed_substeps);
            ImGui::Text("Broadphase: %zu rigid pairs / %zu surface candidates", collision.rigid.candidates,
                        collision.surface_candidates);
        } else if (selected_toy == 13)
            ImGui::TextWrapped("Cord: 12 AVBD iterations; distance constraints only, no contacts.");
        ImGui::SetNextItemWidth(180);
        ImGui::SliderFloat("Orbit", &camera.yaw, -3.14f, 3.14f, "%.2f");
        ImGui::SetNextItemWidth(180);
        ImGui::SliderFloat("Elevation", &camera.pitch, .08f, 1.45f, "%.2f");
        ImGui::SetNextItemWidth(180);
        ImGui::SliderFloat("Distance", &camera.distance, 4, 22, "%.1f");
    }
    viewport();
    const char *solver = toy->box3d_enabled() ? "Box3D" : selected_toy==24 ? "AVBD + DEM + MPM" : selected_toy >= 22 ? "AVBD + MPM" : selected_toy == 21 ? "AVBD + XPBD + DEM" : selected_toy == 20 ? "AVBD + DEM" : selected_toy == 17   ? "Rigid AVBD"
                         : selected_toy >= 15 ? "AVBD + XPBD"
                         : is_elastic()       ? "3D XPBD"
                         : selected_toy == 11 ? "Dry DEM"
                         : selected_toy == 12 ? "Viscoelastic MPM"
                                              : "AVBD";
    ImGui::TextDisabled("%s / %s   |   %s", solver,
                        use_gpu_elastic() || (selected_toy == 13 && gpu_cord.available()) ||
                                (is_device_world() && gpu_world.ready())
                            ? "GPU"
                            : "CPU",
                        backend_name());
    if (is_device_world() && rigid_world_accumulator >= rigid_scene.world.timestep)
        ImGui::TextWrapped("Simulation catching up: %.2f seconds queued", rigid_world_accumulator);
    ImGui::End();
    if (is_device_world()) {
        try {
            fidgets::physics::compute::ComputeBatch frame_batch(gpu_world.ready() && (!sandbox_benchmark.enabled || sandbox_benchmark.batch==1));
            fidgets::physics::submit_intervals(
                rigid_world_accumulator, world_elapsed, rigid_scene.world.timestep,
                gpu_world.ready() && selected_toy == 24 ? sandbox_benchmark.profile.max_intervals
                : gpu_world.ready() && selected_toy == 21 ? 1u
                : gpu_world.ready() && selected_toy == 23 ? 8u
                : gpu_world.ready() && selected_toy == 22 ? 2u : rigid_scene.world.max_substeps,
                paused || paused_at_frame_start || !rigid_world_fault.empty(),
                [] {
                    if (gpu_world.ready())
                        gpu_world.step();
                    else if (cpu_rigid_scene.world) {
                        cpu_world_pointer.advance(float(rigid_scene.world.timestep));
                        cpu_rigid_scene.world->step();
                    }
                });
        } catch (const fidgets::physics::StepRejected &error) {
            // PhysicsWorld has restored the entire rejected interval. Keep the
            // frame loop and last accepted scene alive, including Rebuild.
            release_world_pointer();
            rigid_world_fault = error.what();
        }
    } else if (is_rigid())
        toy->advance(selected_toy==24?world_elapsed:sapp_frame_duration(), paused);
    else if (use_gpu_elastic()) {
        if (!paused) {
            cord_accumulator += std::min(sapp_frame_duration(), .05);
            while (cord_accumulator + 1e-12 >= fidgets::AvbdToy::timestep) {
                gpu_elastic.step();
                cord_accumulator -= fidgets::AvbdToy::timestep;
            }
        }
    } else if (is_elastic())
        elastic.advance(sapp_frame_duration(), paused);
    else if (selected_toy == 11)
        sand.advance(sapp_frame_duration(), paused);
    else if (selected_toy == 12)
        slime.advance(sapp_frame_duration(), paused);
    else if (!paused) {
        cord_accumulator += std::min(sapp_frame_duration(), .1);
        while (cord_accumulator + 1e-12 >= fidgets::AvbdToy::timestep) {
            if (gpu_cord.available())
                gpu_cord.step(cord);
            else
                cord.step();
            cord_accumulator -= fidgets::AvbdToy::timestep;
        }
    }
    audio.frame(selected_toy == 10, toy->gear_angle(), paused);
    if (renderer_ready && target_ready) {
        if (gpu_world.ready() && gpu_world.has_mpm())
            renderer.prepare_device_mpm(gpu_world.mpm_particles(),gpu_world.mpm_metadata());
        scene_target.begin();
        draw_world();
        sg_end_pass();
        if(scene_target.transparency()){
            scene_target.begin_transparency();renderer.device_mpm_surface(true);sg_end_pass();
            scene_target.begin(false);renderer.composite_mpm_transparency(scene_target.accumulation(),scene_target.weight());sg_end_pass();
        }
    }
    sg_pass pass{};
    pass.action.colors[0].load_action = SG_LOADACTION_CLEAR;
    pass.action.colors[0].clear_value = {.055f, .08f, .11f, 1};
    pass.action.depth.load_action = SG_LOADACTION_CLEAR;
    pass.action.depth.clear_value = 1;
    pass.swapchain = sglue_swapchain();
    sg_begin_pass(&pass);
    simgui_render();
    sg_end_pass();
    sg_commit();
    if (audit_frames) {
        if (++rendered_frames == 30)
            gpu_trace.begin();
        else if (gpu_trace.sample().frames >= static_cast<std::uint64_t>(audit_frames)) {
            gpu_trace.report(backend_name(), selected_toy);
            sapp_request_quit();
        }
    }
}
void cleanup() {
    release_world_pointer();
    audio.shutdown();
    gpu_elastic.shutdown();
    gpu_world.shutdown();
    cpu_rigid_scene = {};
    gpu_cord.shutdown();
    scene_target.shutdown();
    renderer.shutdown();
    simgui_shutdown();
    if (audit_frames)
        gpu_trace.uninstall();
    sg_shutdown();
}
void input(const sapp_event *event) {
    simgui_handle_event(event);
    if (event->type == SAPP_EVENTTYPE_UNFOCUSED || event->type == SAPP_EVENTTYPE_SUSPENDED) {
        release_grab();
        paused = true;
    }
}
} // namespace

sapp_desc sokol_main(int argc, char **argv) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--physics") == 0) {
            if (std::strcmp(argv[i + 1], "box3d") == 0) {
#ifdef FIDGETS_HAS_BOX3D
                box3d_backend = true;
#else
                std::fprintf(stderr, "Configure FIDGETS_BOX3D=ON to use --physics box3d\n");
                std::exit(1);
#endif
            } else if (std::strcmp(argv[i + 1], "avbd") == 0) box3d_backend = false;
            else { std::fprintf(stderr, "--physics expects box3d or avbd\n"); std::exit(1); }
        } else if (std::strcmp(argv[i], "--gpu-policy") == 0) {
            if (std::strcmp(argv[i + 1], "validated") == 0) gpu_policy = 0;
            else if (std::strcmp(argv[i + 1], "resident") == 0) gpu_policy = 1;
            else if (std::strcmp(argv[i + 1], "derivatives") == 0) gpu_policy = 2;
            else if (std::strcmp(argv[i + 1], "parallel") == 0) gpu_policy = 3;
            else { std::fprintf(stderr, "--gpu-policy expects validated, resident, derivatives or parallel\n"); std::exit(1); }
        } else if (std::strcmp(argv[i], "--scene") == 0)
            selected_toy = std::clamp(std::atoi(argv[i + 1]), 0, 24);
        else if (std::strcmp(argv[i], "--lattice-shape") == 0)
            elastic.lattice_shape = static_cast<fidgets::ElasticToy::LatticeShape>(std::clamp(
                std::atoi(argv[i + 1]), 0, static_cast<int>(fidgets::ElasticToy::LatticeShape::count) - 1));
        else if (std::strcmp(argv[i], "--gpu-audit-frames") == 0) {
#if defined(FIDGETS_ENABLE_GPU_TRACE)
            audit_frames = std::clamp(std::atoi(argv[i + 1]), 60, 100000);
#else
            std::fprintf(stderr, "Rebuild with FIDGETS_ENABLE_GPU_TRACE=ON to run a GPU audit\n");
            std::exit(1);
#endif
        }
    bool scene_given = false;
    for (int i = 1; i < argc; ++i) scene_given |= std::strcmp(argv[i], "--scene") == 0;
    if (box3d_backend && !scene_given) selected_toy = 14;
    sapp_desc app{};
    app.init_cb = init;
    app.frame_cb = frame;
    app.cleanup_cb = cleanup;
    app.event_cb = input;
    app.width = 1100;
    app.height = 800;
    app.window_title = "Fidgets - 3D physics playground";
    app.high_dpi = true;
    app.sample_count = 4;
    app.enable_clipboard = true;
    app.logger.func = report_log;
    return app;
}
