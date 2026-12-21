#include "avbd_toy.hpp"
#include "avbd_cord.hpp"
#include "engine/orbit_camera.hpp"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <iomanip>
#include <string>

namespace {
void check(bool condition, const char* message) {
    if (!condition) { std::cerr << message << '\n'; std::exit(1); }
}
bool finite(const fidgets::avbd::Rigid& body) {
    const auto p = body.positionLin;
    const auto q = body.positionAng;
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) &&
           std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z) && std::isfinite(q.w);
}
}

int main(int argc,char** argv) {
    using namespace fidgets;
    if(argc==3 && std::string(argv[1])=="--dump-cord") {
        const int steps=std::stoi(argv[2]);
        check(steps>=0 && steps<=20000,"Invalid reference step count");
        AvbdCord cord;
        for(int i=0;i<steps;++i) cord.step();
        std::cout << std::setprecision(9) << '[';
        for(int i=0;i<AvbdCord::count;++i) {
            const auto p=cord.position(i);
            if(i) std::cout << ',';
            std::cout << '[' << p.x << ',' << p.y << ',' << p.z << ']';
        }
        std::cout << "]\n";
        return 0;
    }
    // Adjacency traversal must find constraints even when another
    // body's force was inserted between two constraints in the global list.
    avbd::Solver solver;
    auto* a = new avbd::Rigid(&solver, {1,1,1}, 1, .5f, {0,0,2});
    auto* b = new avbd::Rigid(&solver, {1,1,1}, 1, .5f, {2,0,2});
    auto* c = new avbd::Rigid(&solver, {1,1,1}, 1, .5f, {4,0,2});
    new avbd::Joint(&solver, a, b, {1,0,0}, {-1,0,0});
    new avbd::Joint(&solver, b, c, {1,0,0}, {-1,0,0});
    check(a->constrainedTo(b) && b->constrainedTo(a), "Joint adjacency must be symmetric");
    check(!a->constrainedTo(c), "Unconnected bodies must remain eligible for contact");
    solver.clear();
    check(!solver.bodies && !solver.forces, "Clearing a scene must release bodies and constraints");

    AvbdToy toy;
    for (int i = 0; i < 600; ++i) toy.advance(1.0/60, false);
    for (auto* body=toy.solver().bodies; body; body=body->next) {
        check(finite(*body), "AVBD chain must remain finite");
        if (body->mass > 0) check(body->positionLin.z > -.15f, "Chain bodies must not fall through the floor");
    }
    for (auto* force=toy.solver().forces; force; force=force->next) {
        if (auto* joint=dynamic_cast<avbd::Joint*>(force)) {
            const auto pa=avbd::transform(joint->bodyA->positionLin,joint->bodyA->positionAng,joint->rA);
            const auto pb=avbd::transform(joint->bodyB->positionLin,joint->bodyB->positionAng,joint->rB);
            check(avbd::length(pa-pb) < .08f, "Articulated links must retain their joint anchors");
        }
    }
    toy.set_scene(AvbdToy::Scene::contact_stack);
    for (int i=0; i<600; ++i) toy.advance(1.0/60, false);
    for (auto* body=toy.solver().bodies; body; body=body->next) {
        check(finite(*body), "Contact stack must remain finite");
        if (body->mass > 0) check(body->positionLin.z > .2f && body->positionLin.z < 4, "Contact stack must remain above the floor");
    }
    const auto position=toy.solver().bodies->positionLin;
    toy.advance(10, true);
    check(avbd::length(toy.solver().bodies->positionLin-position)==0, "Pause must freeze AVBD");
    toy.reset();
    check(toy.begin_grab({0,-10,2.88f},{0,1,0}), "Ray picking must find the upper stack body");
    toy.move_grab({1,-10,3.5f},{0,1,0});
    for (int i=0; i<60; ++i) toy.advance(1.0/60, false);
    check(toy.solver().bodies->positionLin.x > .5f, "Grab joint must pull the picked body");
    toy.reset();
    check(!toy.grabbing(), "Reset must clear the grab joint");

    AvbdToy sixty, high_refresh;
    for (int i=0; i<60; ++i) sixty.advance(1.0/60, false);
    for (int i=0; i<144; ++i) high_refresh.advance(1.0/144, false);
    auto* l=sixty.solver().bodies; auto* r=high_refresh.solver().bodies;
    for (; l && r; l=l->next,r=r->next) check(avbd::length(l->positionLin-r->positionLin)<1e-5f, "AVBD must be independent of render frequency");
    const auto unchanged=sixty.solver().bodies->positionLin;
    sixty.advance(std::numeric_limits<double>::quiet_NaN(),false);
    check(avbd::length(sixty.solver().bodies->positionLin-unchanged)==0, "Invalid durations must not enter the solver");
    AvbdCord cord;
    for(int i=0;i<1200;++i) cord.step();
    check(cord.position(0).x==-2.4f && cord.position(0).z==2.8f && cord.position(32).z==2.8f,"Cord anchors must stay fixed");
    for(int i=0;i<AvbdCord::count;++i) {
        const auto p=cord.position(i);
        check(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) && p.z>1,"AVBD cord must stay finite and suspended");
    }
    cord.held=true;cord.target={0,1,2.4f};
    for(int i=0;i<240;++i) cord.step();
    check(cord.position(16).y>.3f,"AVBD cord must respond in the third spatial dimension");
    cord.reset();check(!cord.held && cord.position(16).z==2.8f,"Cord reset must clear deformation and grab");
    engine::OrbitCamera camera;
    const auto center_ray=camera.ray(0,0,1.6f);
    check(engine::dot(center_ray.direction,engine::normalized(camera.target-camera.eye()))>.99999f,"Center picking ray must point at camera target");
    for(bool gl:{false,true}) for(float aspect:{.6f,1.6f}) {
        const auto vp=camera.view_projection(aspect,gl);
        const auto ray=camera.ray(.4f,-.3f,aspect);
        const auto p=ray.origin+ray.direction*7;
        const float x=vp.m[0]*p.x+vp.m[4]*p.y+vp.m[8]*p.z+vp.m[12];
        const float y=vp.m[1]*p.x+vp.m[5]*p.y+vp.m[9]*p.z+vp.m[13];
        const float w=vp.m[3]*p.x+vp.m[7]*p.y+vp.m[11]*p.z+vp.m[15];
        check(std::abs(x/w-.4f)<1e-5f && std::abs(y/w+.3f)<1e-5f,"Picking must invert perspective projection on every depth convention");
    }
    std::cout << "AVBD and 3D camera checks passed\n";
}
