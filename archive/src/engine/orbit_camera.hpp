#pragma once
#include "scene_math.hpp"
#include <algorithm>

namespace fidgets::engine {
struct Ray { Vec3 origin, direction; };
class OrbitCamera {
public:
    Vec3 target{0,0,1.1f};
    float yaw=-1.0f, pitch=.5f, distance=10.5f, max_distance=22.f;
    static constexpr float fov=.7853981634f;
    Vec3 eye() const {
        return target+Vec3{std::cos(yaw)*std::cos(pitch),std::sin(yaw)*std::cos(pitch),std::sin(pitch)}*distance;
    }
    void orbit(float dx,float dy) {
        yaw -= dx*.007f;
        pitch = std::clamp(pitch+dy*.007f,.08f,1.45f);
    }
    void zoom(float wheel) { distance=std::clamp(distance*std::exp(-wheel*.12f),4.0f,max_distance); }
    float tan_half_fov(float aspect) const {return std::tan(fov*.5f)/std::min(1.0f,aspect);}
    Mat4 view_projection(float aspect,bool gl_depth) const { return perspective(2*std::atan(tan_half_fov(aspect)),aspect,gl_depth)*look_at(eye(),target); }
    // x/y are normalized device coordinates, Y up. Matches perspective projection.
    Ray ray(float x,float y,float aspect) const {
        const auto e=eye(), forward=normalized(target-e), right=normalized(cross(forward,{0,0,1})), up=cross(right,forward);
        return {e,normalized(forward+right*(x*aspect*tan_half_fov(aspect))+up*(y*tan_half_fov(aspect)))};
    }
};
} // namespace fidgets::engine
