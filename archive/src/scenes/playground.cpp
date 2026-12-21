#include "../avbd_toy.hpp"
#include <cmath>

namespace fidgets {
physics::WorldConfig AvbdToy::playground_config() {
    physics::WorldConfig config;
    config.timestep=.001; config.max_substeps=2; config.max_step_halvings=4;
    config.gravity_z=-4; config.damping=.4f;
    return config;
}
void AvbdToy::build_playground() {
    using avbd::float3;
    // Reuse mechanisms in one authoritative world. Translate their world anchors
    // together with the newly authored bodies before the first step.
    const Scene stations[] = {Scene::elastic_lattice, Scene::chain_curtain,
        Scene::spring_platform, Scene::collapsing_tower, Scene::folding_shapes,
        Scene::suspension_bridge, Scene::ball_bowl_tray, Scene::pendulum_sculpture,
        Scene::elastic_lattice, Scene::chain_reaction_table, Scene::gear_board};
    body({36,24,.4f},0,{0,0,-.2f},0,4);
    for (unsigned i=0;i<11;++i) {
        const float3 offset{(int(i%4)-1.5f)*8.5f,(int(i/4)-1)*6.5f,0};
        auto *old_body=solver_.bodies; auto *old_force=solver_.forces;
        scene_=stations[i]; dropped_=0;
        switch(scene_) {
        case Scene::elastic_lattice: build_lattice(); break;
        case Scene::chain_curtain: build_curtain(); break;
        case Scene::collapsing_tower: build_tower(); break;
        case Scene::pendulum_sculpture: build_pendulums(); break;
        default: build_mechanism(); break;
        }
        if(i==8) { // Soft block press: a weighted platen compresses a spring volume.
            auto *plate=body({2,2,.18f},1,{0,0,3},0,3);
            nudge_body_=plate;
        }
        for(auto *b=solver_.bodies;b!=old_body;b=b->next) {
            b->positionLin+=offset; b->initialLin+=offset; b->inertialLin+=offset;
        }
        for(auto *f=solver_.forces;f!=old_force;f=f->next) {
            if(auto *j=dynamic_cast<avbd::Joint*>(f)) {
                if(!j->bodyA)j->rA+=offset;
                if(!j->bodyB)j->rB+=offset;
            }
            if(auto *spring=dynamic_cast<avbd::Spring*>(f)) {
                if(!spring->bodyA)spring->rA+=offset;
                if(!spring->bodyB)spring->rB+=offset;
            }
        }
        // A low tile identifies the station without separating collision worlds.
        body({7.6f,5.8f,.06f},0,offset+float3{0,0,-.025f},0,int(i%6));
    }
    scene_=Scene::playground;
    // Rainbow grains share the same world and can be carried to the material.
    for (unsigned i=0;i<24;++i) {
        physics::GrainDesc grain;
        grain.radius=.08f; grain.density=100;
        grain.position={12.75f+(int(i%6)-2.5f)*.18f,6.5f+(int(i/6)-1.5f)*.18f,.3f};
        grain.material.normal_stiffness=2000;grain.material.tangent_stiffness=800;
        grain.material.normal_damping=5;grain.material.tangent_damping=1;
        world_.create_grain(grain);
    }
    const float3 dish{0,10,0};
    body({1.2f,1.2f,.12f},0,dish+float3{0,0,.06f},0,1);
    for(float sign:{-1.f,1.f}) {
        body({.08f,1.2f,.6f},0,dish+float3{sign*.56f,0,.3f},0,1);
        body({1.2f,.08f,.6f},0,dish+float3{0,sign*.56f,.3f},0,1);
    }
    physics::MpmGridDescription grid;grid.size={25,25,25};grid.spacing=.04f;
    grid.origin=dish+float3{-.48f,-.48f,.04f};
    std::vector<physics::MpmPoint> points;
    for(int z=0;z<3;++z)for(int y=0;y<3;++y)for(int x=0;x<3;++x) {
        physics::MpmPoint p;p.position=dish+float3{(x-1)*.04f,(y-1)*.04f,.22f+z*.04f};
        p.rest_volume=.04f*.04f*.04f;p.mass=100*p.rest_volume;p.material={8,45,.65f};
        points.push_back(p);
    }
    world_.create_mpm(grid,std::move(points));
    damping_=.4f;
}
} // namespace fidgets

#include "../gear_constraint.hpp"
#include "../mounted_spring.hpp"
#include <unordered_map>
namespace fidgets {
physics::SceneDescription AvbdToy::authored_scene() const {
    if (world_.step_count()) throw std::logic_error("Scene export requires an initial creation boundary");
    physics::SceneDescription result;
    result.world=world_.config();result.world.damping=damping_;
    std::unordered_map<const avbd::Rigid *,int> index;
    for(auto id:world_.bodies()) {
        const auto &b=world_.reference_body(id);physics::BodyDesc d;
        d.motion=b.mass>0?physics::Motion::dynamic:physics::Motion::fixed;
        d.shape=b.shape==avbd::Rigid::Shape::sphere?physics::Shape::sphere:physics::Shape::box;
        d.size=b.size;d.position=b.positionLin;d.rotation=b.positionAng;d.velocity=b.velocityLin;d.angular_velocity=b.velocityAng;d.friction=b.friction;
        const float volume=d.shape==physics::Shape::sphere?4.f/3.f*3.14159265359f*std::pow(b.size.x*.5f,3):b.size.x*b.size.y*b.size.z;
        d.density=b.mass>0?b.mass/volume:1;d.filter=world_.collision_filter(id);
        index[&b]=int(result.bodies.size());result.bodies.push_back({"playground body",d});
    }
    const auto endpoint=[&](const avbd::Rigid *b){return b?index.at(b):-1;};
    for(auto *f=solver_.forces;f;f=f->next) {
        if(auto *g=dynamic_cast<GearConstraint *>(f))result.constraints.push_back(physics::SceneJoint{endpoint(g->bodyA),endpoint(g->bodyB),{},{},0,0,g->ratio});
        else if(auto *s=dynamic_cast<avbd::Spring *>(f)) {
            physics::SceneSpring d{endpoint(s->bodyA),endpoint(s->bodyB),s->rA,s->rB,s->stiffness,s->rest};
            if(auto *m=dynamic_cast<MountedSpring *>(s)){d.shear_stiffness=m->shear_stiffness();d.damping=m->damping();}
            result.constraints.push_back(d);
        } else if(auto *j=dynamic_cast<avbd::Joint *>(f))result.constraints.push_back(physics::SceneJoint{endpoint(j->bodyA),endpoint(j->bodyB),j->rA,j->rB,j->stiffnessLin,j->stiffnessAng});
        else if(dynamic_cast<avbd::IgnoreCollision *>(f))result.constraints.push_back(physics::SceneJoint{endpoint(f->bodyA),endpoint(f->bodyB),{},{},0,0});
        else throw std::invalid_argument("Unsupported authored playground force");
    }
    for(auto id:world_.grains()) {
        const auto g=world_.state(id);physics::GrainDesc d;
        d.position=g.position;d.velocity=g.velocity;d.angular_velocity=g.angular_velocity;d.rotation=g.rotation;d.radius=g.radius;
        d.density=g.mass/(4.f/3.f*3.14159265359f*g.radius*g.radius*g.radius);
        d.material=world_.grain_material(id);d.filter=world_.collision_filter(id);
        result.grains.push_back({"playground grain",d});
    }
    for(auto id:world_.mpm_domains())result.mpm.push_back({"playground material",world_.mpm(id).description(),world_.mpm(id).points()});
    return result;
}
int AvbdToy::trigger_constraint() const {
    int i=0;for(auto *f=solver_.forces;f;f=f->next,++i)if(f==trigger_)return i;return -1;
}
}

namespace fidgets {
std::vector<AvbdToy::NudgeImpulse> AvbdToy::nudge_impulses() const {
    std::vector<NudgeImpulse> result;
    const auto bodies=world_.bodies();
    const auto index=[&](const avbd::Rigid *body) {
        for(unsigned i=0;i<bodies.size();++i)if(&world_.reference_body(bodies[i])==body)return i;
        throw std::logic_error("Missing nudge body");
    };
    if(!gears_.empty()) {
        const auto *g=gears_[0];
        result.push_back({index(g),{0,0,g->moment.z},{},true});
    }
    for(const auto *weight:pendulum_weights_)result.push_back({index(weight),{0,weight->mass*.5f,0},{}});
    return result;
}
}
