#include "avbd_toy.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
int main(){
    fidgets::AvbdToy toy(fidgets::AvbdToy::playground_config());
    toy.set_scene(fidgets::AvbdToy::Scene::playground);
    if(toy.world().bodies().size()<150 || toy.world().grains().size()!=24 || toy.world().mpm_domains().size()!=1)
        throw std::runtime_error("Playground families missing");
    const auto encoded=fidgets::physics::write_scene(toy.authored_scene());
    const auto decoded=fidgets::physics::read_scene(encoded);
    if(fidgets::physics::write_scene(decoded)!=encoded)throw std::runtime_error("Playground scene round trip");
    unsigned gears=0,mounts=0;
    for(const auto &constraint:decoded.constraints){
        if(const auto *joint=std::get_if<fidgets::physics::SceneJoint>(&constraint))gears+=joint->gear_ratio!=0;
        if(const auto *spring=std::get_if<fidgets::physics::SceneSpring>(&constraint))mounts+=spring->shear_stiffness!=0||spring->damping!=0;
    }
    if(gears!=2 || mounts==0)throw std::runtime_error("Export lost custom constraint laws");
    auto replay=fidgets::physics::instantiate_scene(decoded);replay.world->step();
    // Intersect visible geometry directly, without synthetic handles.
    for(unsigned station=0;station<11;++station){
        const fidgets::avbd::float3 centre{(int(station%4)-1.5f)*8.5f,(int(station/4)-1)*6.5f,0};
        bool grabbed=false;
        for(auto id:toy.world().bodies()){
            const auto &body=toy.world().reference_body(id);
            if(body.mass<=0||std::abs(body.positionLin.x-centre.x)>3.8f||std::abs(body.positionLin.y-centre.y)>2.9f)continue;
            const auto origin=body.positionLin+fidgets::avbd::float3{0,-2,1};
            const auto direction=fidgets::avbd::normalize(body.positionLin-origin);
            if(!toy.begin_grab(origin,direction))continue;
            toy.move_grab(origin+fidgets::avbd::float3{.02f,.02f,0},direction);
            for(unsigned i=0;i<40;++i)toy.advance(.001,false);
            toy.release_grab();grabbed=true;break;
        }
        if(!grabbed)throw std::runtime_error("No ray-draggable geometry at station "+std::to_string(station));
        if(!toy.physics_fault().empty())throw std::runtime_error(toy.physics_fault());
    }
    {
    const auto material=toy.world().mpm_domains()[0];
    const auto point=toy.world().mpm(material).points().back().position;
    const auto origin=point+fidgets::avbd::float3{0,0,2};
    if(!toy.begin_grab(origin,{0,0,-1}))throw std::runtime_error("Material ray grab failed");
    toy.move_grab(origin+fidgets::avbd::float3{.02f,0,0},{0,0,-1});
    for(unsigned i=0;i<100;++i)toy.advance(.001,false);
    toy.release_grab();
    if(!toy.physics_fault().empty())throw std::runtime_error(toy.physics_fault());
    }
    toy.reset();
    for(unsigned i=0;i<10000;++i){
        toy.advance(.001,false);
        if(!toy.physics_fault().empty()){std::cerr<<"Stopped at "<<toy.world().step_count()<<" intervals\n";throw std::runtime_error(toy.physics_fault());}
    }
    if(toy.world().step_count()!=10000)throw std::runtime_error("Playground clock did not advance");
    for(auto id:toy.world().bodies()){
        const auto state=toy.world().state(id);
        if(!std::isfinite(state.position.z)||state.position.z<-.5f||state.position.z>10)
            throw std::runtime_error("Unbounded playground body");
    }
    for(auto id:toy.world().grains()) {
        const auto grain=toy.world().state(id);
        if(!std::isfinite(grain.position.z)||grain.position.z<0||grain.position.z>2)
            throw std::runtime_error("Unbounded playground grain");
    }
    for(auto id:toy.world().mpm_domains())for(const auto &point:toy.world().mpm(id).points())
        if(!std::isfinite(point.position.z)||point.position.z<.08f||point.position.z>1)
            throw std::runtime_error("Unbounded playground material");
    const auto grain=toy.world().state(toy.world().grains()[0]);
    const auto origin=grain.position+fidgets::avbd::float3{0,0,1};
    if(!toy.begin_grab(origin,{0,0,-1}))throw std::runtime_error("Playground grain picking failed");
    toy.move_grab(origin+fidgets::avbd::float3{.02f,0,0},{0,0,-1});
    for(unsigned i=0;i<10;++i)toy.advance(.001,false);
    toy.release_grab();
    if(!toy.physics_fault().empty()||toy.world().state(toy.world().grains()[0]).velocity.x<=0)
        throw std::runtime_error("Playground grain drag did not respond safely");
    std::cout<<"Playground shared clock, families and 10000 stable intervals passed\n";
    toy.reset();
    if(toy.world().step_count()!=0||toy.world().mpm_domains().size()!=1)throw std::runtime_error("Playground rebuild failed");
}
