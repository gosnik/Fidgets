#include "rigid_recipes.hpp"
#include <cmath>
#include <stdexcept>

namespace fidgets::scenes {
void apply_playground_gpu_profile(physics::SceneDescription &scene, const PlaygroundGpuProfile &profile) {
    scene.world.timestep=profile.timestep;
    scene.world.iterations=profile.iterations;
    scene.world.max_step_halvings=profile.retry_halvings;
    scene.world.max_substeps=profile.max_intervals;
    for(auto &domain:scene.mpm) {
        // Give the dish a visible, grabbable slab on the GPU grid. Keep mass
        // proportional to rest volume rather than stretching the render mesh.
        if(profile.coarse_material && !domain.points.empty()) {
            auto sample=domain.points.front();
            const float density=sample.mass/sample.rest_volume;
            constexpr float horizontal_spacing=.12f, vertical_spacing=.08f;
            sample.rest_volume=horizontal_spacing*horizontal_spacing*vertical_spacing;
            sample.mass=density*sample.rest_volume;
            domain.points.clear();
            for(int z=0;z<3;++z)for(int y=0;y<4;++y)for(int x=0;x<4;++x) {
                sample.position={(x-1.5f)*horizontal_spacing,10+(y-1.5f)*horizontal_spacing,.22f+z*vertical_spacing};
                domain.points.push_back(sample);
            }
        }
        for(auto &point:domain.points) {
            point.material.shear_modulus*=profile.material_scale;
            point.material.lame_lambda*=profile.material_scale;
        }
        if(profile.coarse_material) {
            domain.grid.size={13,13,13};domain.grid.spacing=.10f;
            // Keep the support plane just inside the floor's half-cell contact skin.
            domain.grid.origin={-.60f,9.40f,-.1401f};
        }
    }
    // Preserve the dish's interior; pad its solids outside that interior so
    // coarse-grid interpolation does not sample through thin walls or the floor.
    // The floor footprint also covers nodes beyond the wall interior; otherwise
    // material pulled into a corner can flow around its side face.
    if(profile.coarse_material)for(auto &body:scene.bodies) {
        auto &d=body.description;
        if(d.motion!=physics::Motion::fixed||std::abs(d.position.x)>1||std::abs(d.position.y-10)>1)continue;
        if(std::abs(d.size.z-.12f)<1e-5f&&std::abs(d.size.x-1.2f)<1e-5f){d.size={2.f,2.f,1.12f};d.position.z=-.44f;}
        else if(std::abs(d.size.x-.08f)<1e-5f){d.size.x=.32f;d.position.x=d.position.x<0?-.68f:.68f;}
        else if(std::abs(d.size.y-.08f)<1e-5f){d.size.y=.32f;d.position.y=d.position.y<10?9.32f:10.68f;}
    }
    if(profile.grain_scale>1)for(unsigned i=0;i<scene.grains.size();++i) {
        const float scale=profile.grain_scale;
        auto &g=scene.grains[i].description;
        g.radius*=scale;
        g.position={12.75f+(int(i%6)-2.5f)*.18f*scale,
                    6.5f+(int(i/6)-1.5f)*.18f*scale,profile.grain_drop+g.radius};
        g.material.normal_stiffness*=.5f*scale;
        g.material.tangent_stiffness*=.5f*scale;
        g.material.normal_damping*=scale*scale*profile.grain_damping;
        g.material.tangent_damping*=scale*scale*profile.grain_damping;
    }
}

physics::SceneDescription material_press(bool driven) {
    using namespace physics;
    SceneDescription scene;
    scene.world.timestep = .001;
    scene.world.gravity_z = 0;
    scene.world.damping = 2;
    scene.world.max_step_halvings = 0;
    SceneMpm material;
    material.name = "Press material";
    for (unsigned z = 0; z < 3; ++z)
        for (unsigned y = 0; y < 3; ++y)
            for (unsigned x = 0; x < 3; ++x) {
                MpmPoint p;
                p.position = {1.3f + .12f*x, 1.3f + .12f*y, 1.5f + .12f*z};
                p.mass = .13824f;
                p.rest_volume = .001728f;
                p.material = {80, 1000, .65f};
                material.points.push_back(p);
            }
    scene.mpm.push_back(std::move(material));
    BodyDesc base;
    base.motion = Motion::fixed;
    base.position = {1.42f, 1.42f, 1.15f};
    base.size = {2, 2, .4f};
    scene.bodies.push_back({"Press base", base});
    auto platen = base;
    platen.motion = Motion::kinematic;
    platen.position.z = 2;
    platen.size.z = .2f;
    platen.velocity.z = driven ? -.12f : 0;
    scene.bodies.push_back({"Driven platen", platen});
    return scene;
}
physics::SceneDescription material_press_cycle() {
    auto scene = material_press(true);
    scene.kinematic_velocities = {{1,1000,{},{}}, {1,1250,{0,0,.12f},{}}, {1,2250,{},{}}};
    return scene;
}
physics::SceneDescription material_mechanism_press(bool coupled) {
    using namespace physics;
    auto scene = material_press_cycle();
    scene.bodies[1].description.motion = Motion::dynamic;
    if (!coupled) scene.bodies[1].description.filter.mask = 0;
    auto driver = scene.bodies[1].description;
    driver.motion = Motion::kinematic;
    driver.position.z += .6f;
    driver.size = {.1f,.1f,.1f};
    driver.filter.mask = 0;
    scene.bodies.push_back({"Press driver",driver});
    for(auto &command:scene.kinematic_velocities)command.body=2;
    scene.constraints.push_back(SceneJoint{2,1,{0,0,-.6f},{},2000,2000});
    return scene;
}
physics::SceneDescription material_spring_plate() {
    using namespace physics;
    SceneDescription scene;
    scene.world.timestep = .001;
    scene.world.max_substeps = 32;
    scene.world.max_step_halvings = 1;
    scene.world.gravity_z = -.2f;
    scene.world.damping = 1;
    scene.world.iterations = 8;
    BodyDesc plate;
    plate.position = {0, 0, .25f};
    plate.size = {1.2f, 1.2f, .12f};
    plate.density = 20;
    plate.friction = .3f;
    scene.bodies.push_back({"Material spring plate", plate});
    scene.constraints.push_back(SceneJoint{-1, 0, {0, 0, .25f}, {}, 40, 40});
    BodyDesc floor;
    floor.motion = Motion::fixed;
    floor.position = {0, 0, -.2f};
    floor.size = {1.5f, 1.5f, .1f};
    scene.bodies.push_back({"Catch floor", floor});
    SceneMpm material;
    material.name = "Colourful soft material";
    material.grid.origin = {-1, -1, -.5f};
    material.grid.size = {9, 9, 9};
    material.grid.spacing = .25f;
    for (unsigned z = 0; z < 3; ++z)
        for (unsigned y = 0; y < 3; ++y)
            for (unsigned x = 0; x < 3; ++x) {
                MpmPoint point;
                point.position = {(float(x)-1)*.12f, (float(y)-1)*.12f, .5f+float(z)*.12f};
                point.rest_volume = .12f*.12f*.12f;
                point.mass = 100*point.rest_volume;
                point.material = {8,45,.65f};
                material.points.push_back(point);
            }
    scene.mpm.push_back(std::move(material));
    return scene;
}
physics::SceneDescription granular_platform() {
    using namespace physics;
    SceneDescription scene;
    scene.world.timestep = 1.0 / 480;
    scene.world.max_step_halvings = 0;
    scene.world.max_substeps = 12;
    scene.world.gravity_z = -.4f;
    scene.world.damping = .8f;
    scene.world.iterations = 4;
    scene.world.granular.max_grains = 24;
    scene.world.granular.max_contacts = 192;
    scene.world.granular.max_neighbors = 256;
    BodyDesc plate;
    plate.position = {0, 0, .3f};
    plate.size = {3, 2.3f, .16f};
    plate.density = 100;
    plate.filter = {2, 1, 0};
    scene.bodies.push_back({"Spring tray", plate});
    scene.constraints.push_back(SceneJoint{-1, 0, {0, 0, .3f}, {}, 3000, 3000});
    const auto fixed = [&](const char *name, avbd::float3 p, avbd::float3 size) {
        BodyDesc b;
        b.motion = Motion::fixed;
        b.density = 0;
        b.position = p;
        b.size = size;
        b.filter = {2, 1, 0};
        scene.bodies.push_back({name, b});
    };
    fixed("Catch floor", {0, 0, 0}, {3.2f, 2.5f, .16f});
    fixed("Left rim", {-1.1f, 0, .5f}, {.12f, 1.72f, .5f});
    fixed("Right rim", {1.1f, 0, .5f}, {.12f, 1.72f, .5f});
    fixed("Back rim", {0, .8f, .5f}, {2.3f, .12f, .5f});
    fixed("Front rim", {0, -.8f, .5f}, {2.3f, .12f, .5f});
    for (unsigned i = 0; i < 24; ++i) {
        GrainDesc g;
        g.radius = .11f + .01f * float(i % 3);
        g.density = 1000;
        g.position = {(float(i % 6) - 2.5f) * .28f, (float(i / 6) - 1.5f) * .28f, .38f + g.radius};
        g.material = {250, 100, 3, 1, .6f};
        g.filter = {1, 3, 0};
        scene.grains.push_back({"Grain " + std::to_string(i + 1), g});
    }
    return scene;
}
std::vector<physics::BodyId> tower(physics::PhysicsWorld &world, avbd::float3 base, int count) {
    if (count < 1 || count > 1000)
        throw std::invalid_argument("Tower block count must be between 1 and 1000");
    std::vector<physics::BodyId> result;
    physics::BodyDesc desc;
    desc.size = {.85f, .85f, .6f};
    for (int i = 0; i < count; ++i) {
        desc.position = base + avbd::float3{0, 0, .3f + .6f * i};
        result.push_back(world.create_body(desc));
    }
    return result;
}
std::vector<physics::BodyId> pendulum(physics::PhysicsWorld &world, avbd::float3 pivot, float length) {
    if (!std::isfinite(length) || length <= .1f)
        throw std::invalid_argument("Pendulum length must exceed 0.1 metres");
    physics::BodyDesc desc;
    desc.shape = physics::Shape::sphere;
    desc.size = {.46f, .46f, .46f};
    desc.density = 3;
    desc.position = pivot - avbd::float3{0, 0, length};
    auto bob = world.create_body(desc);
    world.create_joint({{}, bob, pivot, {0, 0, length}});
    return {bob};
}
physics::BodyId elastic_platform(physics::PhysicsWorld &world) {
    physics::BodyDesc platform;
    platform.size = {2, 1.4f, .18f};
    platform.position = {0, 0, 1.8f};
    platform.density = 2;
    auto plate = world.create_body(platform);
    for (float x : {-.85f, .85f})
        for (float y : {-.55f, .55f}) {
            physics::DeformableDesc strand;
            strand.edge_compliance = .02f;
            for (int i = 0; i < 5; ++i) {
                strand.nodes.push_back({{x, y, 3.2f + (1.89f - 3.2f) * i / 4}, {}, i == 0 ? 0.f : .03f});
                if (i > 0)
                    strand.edges.push_back({static_cast<unsigned>(i - 1), static_cast<unsigned>(i)});
            }
            auto mesh = world.create_deformable(strand);
            world.attach(mesh, 4, plate, {x, y, .09f});
        }
    platform.motion = physics::Motion::fixed;
    for (float y : {-.55f, .55f}) {
        platform.position = {0, y, 3.2f};
        platform.size = {2.4f, .1f, .1f};
        world.create_body(platform);
        for (float x : {-1.15f, 1.15f}) {
            platform.position = {x, y, 1.6f};
            platform.size = {.12f, .12f, 3.2f};
            world.create_body(platform);
        }
    }
    return plate;
}
ElasticSling elastic_sling(physics::PhysicsWorld &world) {
    ElasticSling result;
    physics::DeformableDesc mesh;
    mesh.collision = physics::DeformableDesc::Collision::frictional_shapes;
    // Attached edge vertices lie inside their rails; the attachment owns that
    // connection.
    mesh.filter.category = 2;
    mesh.filter.mask = ~std::uint32_t{4};
    mesh.edge_compliance = .002f;
    constexpr unsigned side = 5;
    for (unsigned y = 0; y < side; ++y)
        for (unsigned x = 0; x < side; ++x) {
            float px = (float(x) - 2) * .55f, py = (float(y) - 2) * .55f;
            mesh.nodes.push_back({{px, py, 2 + .15f * (px * px + py * py) / 1.21f}, {}, .025f});
            unsigned i = y * side + x;
            if (x > 0)
                mesh.edges.push_back({i - 1, i});
            if (y > 0)
                mesh.edges.push_back({i - side, i});
            if (x > 0 && y > 0) {
                mesh.edges.push_back({i - side - 1, i});
                mesh.edges.push_back({i - side, i - 1});
                mesh.surface.push_back({i - side - 1, i - side, i});
                mesh.surface.push_back({i - side - 1, i, i - 1});
            }
        }
    result.mesh = world.create_deformable(mesh);
    for (int i = 0; i < 2; ++i) {
        float x = i == 0 ? -1.1f : 1.1f;
        physics::BodyDesc rail;
        rail.size = {.12f, 2.6f, .12f};
        rail.position = {x, 0, 2.3f};
        rail.density = 30;
        rail.filter.category = 4;
        result.supports[i] = world.create_body(rail);
        // Two remote anchors leave the rail free to swing inward/outward about
        // the line between them. Elastic load must change this rigid motion.
        for (float y : {-1.1f, 1.1f})
            world.create_joint({{}, result.supports[i], {x, y, 3.6f}, {0, y, 1.3f}});
        unsigned column = i == 0 ? 0 : side - 1;
        world.attach(result.mesh, column, result.supports[i], {0, -1.1f, 0});
        world.attach(result.mesh, (side - 1) * side + column, result.supports[i], {0, 1.1f, 0});
    }
    physics::BodyDesc ball;
    ball.shape = physics::Shape::sphere;
    ball.size = {.48f, .48f, .48f};
    ball.density = 6;
    ball.position = {0, 0, 3.2f};
    result.ball = world.create_body(ball);
    physics::BodyDesc frame;
    frame.motion = physics::Motion::fixed;
    for (float y : {-1.1f, 1.1f}) {
        frame.size = {3.2f, .1f, .1f};
        frame.position = {0, y, 3.6f};
        world.create_body(frame);
        for (float x : {-1.55f, 1.55f}) {
            frame.size = {.1f, .1f, 3.6f};
            frame.position = {x, y, 1.8f};
            world.create_body(frame);
        }
    }
    return result;
}
physics::SceneDescription rigid_collision_board() {
    using namespace physics;
    SceneDescription scene;
    scene.world.max_step_halvings = 0;
    scene.world.damping = .15f;
    scene.world.iterations = 12;
    const auto add = [&](const char *name, Shape shape, Motion motion, avbd::float3 size,
                         avbd::float3 position, float density = 1.f) {
        BodyDesc d;
        d.shape = shape;
        d.motion = motion;
        d.size = size;
        d.position = position;
        d.density = density;
        scene.bodies.push_back({name, d});
        return int(scene.bodies.size() - 1);
    };
    add("tray", Shape::box, Motion::fixed, {7, 4, .4f}, {0, 0, -.2f});
    // Put the tower in the lower part of the swing; a farther pivot lets the
    // bob rise above the stack before its swept path reaches the blocks.
    int pivot = add("pivot", Shape::box, Motion::fixed, {.3f, .3f, .3f}, {-1.f, 0, 2.5f});
    int rod = add("pendulum arm", Shape::box, Motion::dynamic, {.12f, .12f, 1.4f}, {-1.f, 0, 1.8f}, 100);
    int weight =
        add("pendulum weight", Shape::sphere, Motion::dynamic, {.55f, .55f, .55f}, {-1.f, 0, .9f}, 8);
    scene.constraints.push_back(SceneJoint{pivot, rod, {0, 0, 0}, {0, 0, .7f}, INFINITY, 0});
    scene.constraints.push_back(SceneJoint{rod, weight, {0, 0, -.7f}, {0, 0, .2f}, INFINITY, 0});
    for (int row = 0; row < 2; ++row)
        for (int layer = 0; layer < 3; ++layer)
            add("tower block", Shape::box, Motion::dynamic, {.5f, .5f, .4f},
                {.15f + row * .7f, 0, .2f + layer * .405f}, 3);
    scene.impulses.push_back({unsigned(weight), 0, {3.4f, 0, 0}, {-1.f, 0, .9f}});
    return scene;
}
physics::SceneDescription elastic_mechanism_board() {
    using namespace physics;
    SceneDescription scene;
    scene.world.max_step_halvings = 0;
    scene.world.gravity_z = -4;
    scene.world.damping = .15f;
    scene.world.iterations = 4;
    scene.coupling_iterations = 4;
    const auto add = [&](const char *name, Shape shape, Motion motion, avbd::float3 size,
                         avbd::float3 position, float density = 1.f) {
        BodyDesc d;
        d.shape = shape;
        d.motion = motion;
        d.size = size;
        d.position = position;
        d.density = density;
        scene.bodies.push_back({name, d});
        return unsigned(scene.bodies.size() - 1);
    };
    add("tray", Shape::box, Motion::fixed, {7, 4, .4f}, {0, 0, -.2f});
    const auto plate =
        add("suspended platform", Shape::box, Motion::dynamic, {2, 1.4f, .18f}, {0, 0, 1.3f}, 2);
    add("light ball", Shape::sphere, Motion::dynamic, {.42f, .42f, .42f}, {-.35f, 0, 1.8f}, 2);
    add("heavy ball", Shape::sphere, Motion::dynamic, {.54f, .54f, .54f}, {.35f, 0, 2.1f}, 4);
    const auto bob = add("pendulum", Shape::sphere, Motion::dynamic, {.5f, .5f, .5f}, {-1.9f, 0, 1.1f}, 4);
    const auto arm =
        add("pendulum arm", Shape::box, Motion::dynamic, {.1f, .1f, 1.65f}, {-1.9f, 0, 2.175f}, 30);
    for (float y : {-.55f, .55f}) {
        add("crossbar", Shape::box, Motion::fixed, {2.5f, .1f, .1f}, {0, y, 3});
        for (float x : {-1.2f, 1.2f})
            add("upright", Shape::box, Motion::fixed, {.1f, .1f, 3}, {x, y, 1.5f});
    }
    const auto pivot = add("pendulum pivot", Shape::sphere, Motion::fixed, {.16f, .16f, .16f}, {-1.9f, 0, 3});
    // Connect to the actual pivot so the joint also excludes the overlapping
    // arm/pivot collider pair. A world anchor here would fight that contact.
    scene.constraints.push_back(SceneJoint{int(pivot), int(arm), {}, {0, 0, .825f}, INFINITY, 0});
    scene.constraints.push_back(SceneJoint{int(arm), int(bob), {0, 0, -.825f}, {0, 0, .25f}, INFINITY, 0});
    for (float y : {-1.95f, 1.95f})
        add("tray rim", Shape::box, Motion::fixed, {7, .1f, .8f}, {0, y, .4f});
    for (float x : {-3.45f, 3.45f})
        add("tray rim", Shape::box, Motion::fixed, {.1f, 3.8f, .8f}, {x, 0, .4f});
    for (float x : {-.85f, .85f})
        for (float y : {-.55f, .55f}) {
            DeformableDesc strand;
            strand.edge_compliance = .003f;
            for (unsigned i = 0; i < 4; ++i) {
                strand.nodes.push_back({{x, y, 3 + (1.39f - 3) * float(i) / 3}, {}, i ? .03f : 0});
                if (i)
                    strand.edges.push_back({i - 1, i});
            }
            const auto mesh = unsigned(scene.deformables.size());
            scene.deformables.push_back({"platform support", strand});
            scene.attachments.push_back({mesh, 3, plate, {x, y, .09f}});
        }
    DeformableDesc link;
    link.edge_compliance = .002f;
    link.nodes = {{{-1.9f, 0, 1.1f}, {}, .02f}, {{-1.425f, 0, 1.2f}, {}, .02f}, {{-.95f, 0, 1.3f}, {}, .02f}};
    link.edges = {{0, 1}, {1, 2}};
    scene.deformables.push_back({"pendulum link", link});
    scene.attachments.push_back({4, 0, bob, {}});
    scene.attachments.push_back({4, 2, plate, {-.95f, 0, 0}});
    scene.impulses.push_back({bob, 0, {.12f, 0, 0}, {-1.9f, 0, 1.1f}});
    return scene;
}
physics::SceneDescription elastic_contact_tray() {
    using namespace physics;
    SceneDescription scene;
    scene.world.max_step_halvings = 0;
    scene.world.gravity_z = -4;
    scene.world.damping = .4f;
    scene.world.iterations = 4;
    scene.coupling_iterations = 4;
    const auto add = [&](const char *name, Shape shape, Motion motion, avbd::float3 size,
                         avbd::float3 position, float density = 1.f) {
        BodyDesc d;
        d.shape = shape;
        d.motion = motion;
        d.size = size;
        d.position = position;
        d.density = density;
        d.friction = .4f;
        scene.bodies.push_back({name, d});
        return unsigned(scene.bodies.size() - 1);
    };
    add("catch tray", Shape::box, Motion::fixed, {5, 3.5f, .3f}, {0, 0, -.15f});
    for (float y : {-.8f, .8f}) {
        const auto bar =
            add("floating support", Shape::box, Motion::dynamic, {2.2f, .15f, .15f}, {0, y, 1.8f}, 8);
        // World-space proximal springs permit visible translation and rotation.
        scene.constraints.push_back(SceneJoint{-1, int(bar), {0, y, 1.8f}, {}, 50, 10});
    }
    add("light ball", Shape::sphere, Motion::dynamic, {.42f, .42f, .42f}, {-.35f, 0, 2.2f}, 3);
    add("heavy ball", Shape::sphere, Motion::dynamic, {.5f, .5f, .5f}, {.35f, .1f, 2.8f}, 4);
    for (float y : {-1.7f, 1.7f})
        add("tray rim", Shape::box, Motion::fixed, {5, .1f, .7f}, {0, y, .35f});
    for (float x : {-2.45f, 2.45f})
        add("tray rim", Shape::box, Motion::fixed, {.1f, 3.3f, .7f}, {x, 0, .35f});
    DeformableDesc net;
    net.edge_compliance = .0008f;
    net.collision = DeformableDesc::Collision::frictional_shapes;
    net.friction = .4f;
    // The slight bowl channels the two loads toward a shared centre vertex.
    for (unsigned row = 0; row < 3; ++row)
        for (unsigned col = 0; col < 3; ++col)
            net.nodes.push_back(
                {{float(col) - 1, (float(row) - 1) * .8f, row == 1 && col == 1 ? 1.5f : 1.8f}, {}, .04f});
    for (unsigned row = 0; row < 3; ++row)
        for (unsigned col = 0; col < 3; ++col) {
            const unsigned a = row * 3 + col;
            if (col < 2)
                net.edges.push_back({a, a + 1});
            if (row < 2)
                net.edges.push_back({a, a + 3});
            if (row < 2 && col < 2) {
                net.edges.push_back({a, a + 4});
                net.edges.push_back({a + 1, a + 3});
                net.surface.push_back({a, a + 1, a + 4});
                net.surface.push_back({a, a + 4, a + 3});
            }
        }
    scene.deformables.push_back({"woven elastic bowl", net});
    for (unsigned col = 0; col < 3; ++col) {
        scene.attachments.push_back({0, col, 1, {float(col) - 1, 0, 0}});
        scene.attachments.push_back({0, 6 + col, 2, {float(col) - 1, 0, 0}});
    }
    // Supports carry the mesh by attachments; only loads/floor should contact it.
    scene.bodies[1].description.filter.category = 2;
    scene.bodies[2].description.filter.category = 2;
    scene.deformables[0].description.filter.mask = ~2u;
    return scene;
}
physics::SceneDescription granular_contact_tray() {
    auto scene = elastic_contact_tray();
    scene.bodies.erase(scene.bodies.begin() + 3, scene.bodies.begin() + 5);
    scene.world.timestep = .001;
    scene.world.max_substeps = 64;
    scene.world.max_step_halvings = 6;
    for (unsigned i = 0; i < 4; ++i) {
        physics::GrainDesc g;
        g.radius = .1f;
        g.density = 30;
        g.position = {i % 2 ? .35f : -.35f, i / 2 ? .2f : -.2f, 1.85f};
        g.material = {1000, 400, 3, 1, .6f};
        scene.grains.push_back({"coloured grain", g});
    }
    return scene;
}
physics::SceneDescription mixed_granular_tray() {
    // Resolve the summed DEM stiffness at shared membrane nodes with a fixed GPU step.
    auto scene = granular_contact_tray();
    scene.world.timestep = .000125;
    scene.world.max_step_halvings = 0;
    scene.world.granular.max_grains = 4;
    scene.world.granular.max_contacts = 128;
    return scene;
}
physics::SceneDescription elastic_granular_sieve(float grain_radius) {
    using namespace physics;
    SceneDescription scene;
    scene.world.timestep = .000125;
    scene.world.gravity_z = -4;
    scene.world.damping = 2;
    scene.world.iterations = 8;
    scene.world.max_step_halvings = 1;
    DeformableDesc mesh;
    mesh.collision = DeformableDesc::Collision::frictional_shapes;
    mesh.edge_compliance = .0001f;
    // A resolved square opening: no triangle spans the central 0.16 m hole.
    const float coordinates[]{-.5f, -.12f, -.08f, .08f, .12f, .5f};
    for (unsigned y = 0; y < 6; ++y)
        for (unsigned x = 0; x < 6; ++x)
            mesh.nodes.push_back({{coordinates[x], coordinates[y], .5f}, {},
                                  x == 0 || x == 5 || y == 0 || y == 5 ? 0.f : .02f});
    for (unsigned y = 0; y < 6; ++y)
        for (unsigned x = 0; x < 6; ++x) {
            const unsigned a = y * 6 + x;
            if (x < 5)
                mesh.edges.push_back({a, a + 1});
            if (y < 5)
                mesh.edges.push_back({a, a + 6});
            if (x == 5 || y == 5 || (x == 2 && y == 2))
                continue;
            mesh.edges.push_back({a, a + 7});
            mesh.edges.push_back({a + 1, a + 6});
            mesh.surface.push_back({a, a + 1, a + 7});
            mesh.surface.push_back({a, a + 7, a + 6});
        }
    scene.deformables.push_back({"elastic sieve with resolved opening", mesh});
    BodyDesc floor;
    floor.motion = Motion::fixed;
    floor.position = {0, 0, -.05f};
    floor.size = {2, 2, .1f};
    scene.bodies.push_back({"sieve catch floor", floor});
    if (grain_radius > 0) {
        GrainDesc grain;
        grain.radius = grain_radius;
        grain.density = 60;
        grain.position = {0, 0, .8f};
        grain.material = {1000, 400, 3, 1, .6f};
        scene.grains.push_back({"sieve test grain", grain});
    }
    return scene;
}
} // namespace fidgets::scenes
