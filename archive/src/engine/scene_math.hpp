#pragma once
#include <array>
#include <cmath>

namespace fidgets::engine {
struct Vec3 { float x=0, y=0, z=0; };
struct Quat { float x=0, y=0, z=0, w=1; };
inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
inline Vec3 operator*(Vec3 a, float s) { return {a.x*s,a.y*s,a.z*s}; }
inline float dot(Vec3 a, Vec3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
inline Vec3 normalized(Vec3 v) { const float l=std::sqrt(dot(v,v)); return l>1e-7f ? v*(1/l) : Vec3{}; }
inline Quat rotation_from_z(Vec3 direction) {
    const Vec3 d=normalized(direction);
    if(d.z<-.99999f) return {1,0,0,0};
    const float inverse_length=1/std::sqrt(d.x*d.x+d.y*d.y+(1+d.z)*(1+d.z));
    return {-d.y*inverse_length,d.x*inverse_length,0,(1+d.z)*inverse_length};
}

// Column-major matrices, column vectors, right-handed world with Z up.
struct Mat4 { std::array<float,16> m{}; };
inline Mat4 operator*(const Mat4& a, const Mat4& b) {
    Mat4 out;
    for (int c=0;c<4;++c) for(int r=0;r<4;++r) for(int k=0;k<4;++k)
        out.m[c*4+r] += a.m[k*4+r]*b.m[c*4+k];
    return out;
}
inline Mat4 transform(Vec3 p, Quat q, Vec3 scale) {
    return {{
        (1-2*(q.y*q.y+q.z*q.z))*scale.x, 2*(q.x*q.y+q.w*q.z)*scale.x, 2*(q.x*q.z-q.w*q.y)*scale.x, 0,
        2*(q.x*q.y-q.w*q.z)*scale.y, (1-2*(q.x*q.x+q.z*q.z))*scale.y, 2*(q.y*q.z+q.w*q.x)*scale.y, 0,
        2*(q.x*q.z+q.w*q.y)*scale.z, 2*(q.y*q.z-q.w*q.x)*scale.z, (1-2*(q.x*q.x+q.y*q.y))*scale.z, 0,
        p.x,p.y,p.z,1
    }};
}
inline Mat4 look_at(Vec3 eye, Vec3 target) {
    const auto f=normalized(target-eye), right=normalized(cross(f,{0,0,1})), up=cross(right,f);
    return {{right.x,up.x,-f.x,0, right.y,up.y,-f.y,0, right.z,up.z,-f.z,0,
        -dot(right,eye),-dot(up,eye),dot(f,eye),1}};
}
inline Mat4 perspective(float fov, float aspect, bool gl_depth) {
    constexpr float near=.1f, far=100;
    const float f=1/std::tan(fov*.5f);
    Mat4 m;
    m.m[0]=f/aspect; m.m[5]=f;
    m.m[10]=gl_depth ? (far+near)/(near-far) : far/(near-far);
    m.m[11]=-1;
    m.m[14]=gl_depth ? 2*far*near/(near-far) : far*near/(near-far);
    return m;
}
} // namespace fidgets::engine
