#include "avbd_cord.hpp"
#include <algorithm>
#include <cmath>

namespace fidgets {
using namespace engine;
namespace {
Vec3 xyz(const std::array<float,4>& a) {return {a[0],a[1],a[2]};}
void set(std::array<float,4>& a,Vec3 v) {a[0]=v.x;a[1]=v.y;a[2]=v.z;}
float length(Vec3 v) {return std::sqrt(dot(v,v));}
}
void AvbdCord::reset() {
    held=false;
    for(int i=0;i<count;++i) {
        const float x=-2.4f+.15f*i;
        nodes[i]={{x,0,2.8f,(i==0 || i==count-1) ? 0.0f : .1f},{x,0,2.8f,0},{},{x,0,2.8f,0}};
    }
    for(auto& edge:edges) edge.state={0,1,0,.1545f};
}
void AvbdCord::step() {
    constexpr float alpha=.95f;
    for(int c=0;c<count-1;++c) {
        auto& e=edges[c].state;
        e[0]*=alpha*.99f; e[1]=std::clamp(e[1]*.99f,1.0f,1e6f);
        e[2]=length(position(c)-position(c+1))-e[3];
    }
    for(auto& n:nodes) {
        n.initial=n.position;
        if(n.position[3]==0) continue;
        const Vec3 velocity=xyz(n.velocity)*std::exp(-.2f*dt);
        const Vec3 predicted=xyz(n.position)+velocity*dt+Vec3{0,0,-4}*(dt*dt);
        set(n.inertial,predicted); set(n.position,predicted);
    }
    for(int it=0;it<iterations;++it) {
        for(int color=0;color<2;++color) for(int i=color;i<count;i+=2) {
            auto& node=nodes[i];
            if(node.position[3]==0) continue;
            const float mass_dt=node.position[3]/(dt*dt);
            Vec3 rhs=(position(i)-xyz(node.inertial))*mass_dt;
            Vec3 rows[3]={{mass_dt,0,0},{0,mass_dt,0},{0,0,mass_dt}};
            for(int c=std::max(0,i-1);c<=std::min(i,count-2);++c) {
                const auto& e=edges[c].state;
                const Vec3 delta=position(c)-position(c+1);
                const float len=std::max(length(delta),1e-6f);
                const Vec3 n=delta*(1/len);
                const float residual=len-e[3]-alpha*e[2];
                const float force=e[1]*residual+e[0];
                rhs=rhs+n*((i==c ? 1.0f : -1.0f)*force);
                const float geom=std::abs(force)/len;
                rows[0]=rows[0]+n*(e[1]*n.x)+Vec3{geom,0,0};
                rows[1]=rows[1]+n*(e[1]*n.y)+Vec3{0,geom,0};
                rows[2]=rows[2]+n*(e[1]*n.z)+Vec3{0,0,geom};
            }
            if(held && i==count/2) {
                rhs=rhs+(position(i)-target)*300;
                rows[0].x+=300; rows[1].y+=300; rows[2].z+=300;
            }
            const Vec3 a=cross(rows[1],rows[2]),b=cross(rows[2],rows[0]),c=cross(rows[0],rows[1]);
            const float det=dot(rows[0],a);
            set(node.position,position(i)-(a*rhs.x+b*rhs.y+c*rhs.z)*(1/det));
        }
        for(int c=0;c<count-1;++c) {
            auto& e=edges[c].state;
            const float residual=length(position(c)-position(c+1))-e[3]-alpha*e[2];
            e[0]+=e[1]*residual;
            e[1]=std::min(e[1]+std::abs(residual)*5000,1e6f);
        }
    }
    for(auto& node:nodes) set(node.velocity,(xyz(node.position)-xyz(node.initial))*(1/dt));
}
} // namespace fidgets
