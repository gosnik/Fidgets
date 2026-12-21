@block collider_types
struct ColliderRecord {uvec4 data;};
@end

@cs collider_generate_cs
@include_block collider_types
layout(binding=0) buffer collider_proxies {ColliderRecord proxies[];};
layout(binding=1) buffer collider_geometry {ColliderRecord geometry[];};
layout(binding=2) buffer collider_current {ColliderRecord current_state[];};
layout(binding=3) buffer collider_previous {ColliderRecord previous_state[];};
layout(binding=4) buffer collider_minimum {ColliderRecord minimums[];};
layout(binding=5) buffer collider_maximum {ColliderRecord maximums[];};
layout(binding=6) buffer collider_meta {ColliderRecord counters[];};
layout(binding=7) readonly buffer collider_settings {ColliderRecord settings[];};
layout(local_size_x=128) in;

// A declared coordinate/dimension range avoids relying on runtime Inf/NaN
// propagation, which is not portable to WGSL. |value| <= 2^60 leaves ample
// headroom for squared radii, matrix products and conservative padding.
bool bounded(uint bits) {return (bits&0x7fffffffu)<=0x5d800000u;}
bool nonnegative(uint bits) {return bounded(bits) && ((bits&0x80000000u)==0u || (bits&0x7fffffffu)==0u);}
bool positive(uint bits) {return nonnegative(bits) && (bits&0x7fffffffu)!=0u;}
vec3 position(uint index,bool previous,inout uint error) {
    uvec3 bits=previous ? previous_state[index].data.xyz : current_state[index].data.xyz;
    for(int k=0;k<3;++k) if(!bounded(bits[k])) {error|=32u;return vec3(0.0);}
    return uintBitsToFloat(bits);
}
vec3 box_extent(uint index,vec3 half_size,inout uint error) {
    uvec4 bits=current_state[settings[0].data.y+index].data;
    for(int k=0;k<4;++k) if((bits[k]&0x7f800000u)==0x7f800000u) {error|=32u;return vec3(0.0);}
    vec4 q=uintBitsToFloat(bits);
    float scale=max(max(abs(q.x),abs(q.y)),max(abs(q.z),abs(q.w)));
    if(scale<uintBitsToFloat(0x00800000u)) {error|=32u;return vec3(0.0);}
    q/=scale;q/=sqrt(dot(q,q));
    vec3 a=vec3(1.0-2.0*(q.y*q.y+q.z*q.z),2.0*(q.x*q.y+q.z*q.w),2.0*(q.x*q.z-q.y*q.w));
    vec3 b=vec3(2.0*(q.x*q.y-q.z*q.w),1.0-2.0*(q.x*q.x+q.z*q.z),2.0*(q.y*q.z+q.x*q.w));
    vec3 c=vec3(2.0*(q.x*q.z+q.y*q.w),2.0*(q.y*q.z-q.x*q.w),1.0-2.0*(q.x*q.x+q.y*q.y));
    return abs(a)*half_size.x+abs(b)*half_size.y+abs(c)*half_size.z;
}
void main() {
    uint i=gl_GlobalInvocationID.x;
    if(i>=settings[0].data.x) return;
    uint error=counters[0].data.z;
    if(counters[0].data.x>settings[0].data.x || counters[0].data.w>settings[0].data.y) error|=1u;
    vec3 low=vec3(0.0),high=vec3(0.0);
    if(error==0u && i<counters[0].data.x) {
        uvec4 proxy=proxies[i].data,g=geometry[i].data;
        uint kind=proxy.x&255u;
        bool swept=(proxy.x&256u)!=0u;
        if((proxy.x&~259u)!=0u) error|=256u;
        if(!nonnegative(g.w)) error|=32u;
        if(kind==0u && !positive(g.x)) error|=32u;
        if(kind==1u && (!positive(g.x) || !positive(g.y) || !positive(g.z))) error|=32u;
        if(kind==3u && !nonnegative(g.x)) error|=32u;
        uint samples=kind==2u?3u:kind==3u?2u:1u;
        for(uint j=0u;j<samples;++j) if(proxy[j+1u]>=counters[0].data.w) error|=4u;
        if(error==0u) {
            for(uint j=0u;j<samples;++j) {
                vec3 p=position(proxy[j+1u],false,error);
                if(j==0u) {low=p;high=p;} else {low=min(low,p);high=max(high,p);}
                if(swept) {p=position(proxy[j+1u],true,error);low=min(low,p);high=max(high,p);}
            }
            vec3 extent=vec3(0.0);
            if(kind==0u || kind==3u) extent=vec3(uintBitsToFloat(g.x));
            if(kind==1u) {
                vec3 half_size=uintBitsToFloat(g.xyz);
                extent=swept ? vec3(length(half_size)) : box_extent(proxy.y,half_size,error);
            }
            extent+=vec3(uintBitsToFloat(g.w));
            // Covers normal FP32 evaluation error (including quaternion
            // normalisation) and subnormal FTZ displacement conservatively.
            float magnitude=max(max(abs(low.x),abs(high.x)),max(max(abs(low.y),abs(high.y)),max(abs(low.z),abs(high.z))));
            magnitude+=max(extent.x,max(extent.y,extent.z));
            float padding=magnitude*0.00000762939453125+uintBitsToFloat(0x00800000u);
            low-=extent+vec3(padding);high+=extent+vec3(padding);
        }
    }
    minimums[i].data=uvec4(floatBitsToUint(low),error);
    maximums[i].data=uvec4(floatBitsToUint(high),0u);
}
@end
@program collider_generate collider_generate_cs

@cs collider_reduce_cs
@include_block collider_types
layout(binding=0) buffer collider_reduce_input {ColliderRecord source[];};
layout(binding=1) buffer collider_reduce_output {ColliderRecord destination[];};
layout(binding=7) readonly buffer collider_reduce_settings {ColliderRecord settings[];};
layout(local_size_x=128) in;
shared uint flags[128];
void main() {
    uint i=gl_GlobalInvocationID.x,lane=gl_LocalInvocationID.x;
    flags[lane]=i<settings[0].data.x?source[i].data.w:0u;
    barrier();
    for(uint stride=64u;stride>0u;stride>>=1u) {if(lane<stride) flags[lane]|=flags[lane+stride];barrier();}
    if(lane==0u) destination[gl_WorkGroupID.x].data=uvec4(0u,0u,0u,flags[0]);
}
@end
@program collider_reduce collider_reduce_cs

@cs collider_publish_cs
@include_block collider_types
layout(binding=0) buffer collider_publish_input {ColliderRecord root[];};
layout(binding=1) buffer collider_publish_meta {ColliderRecord counters[];};
layout(local_size_x=32) in;
void main() {
    if(gl_GlobalInvocationID.x!=0u) return;
    counters[0].data.z|=root[0].data.w;
    counters[0].data.y=counters[0].data.z==0u?counters[0].data.x:0u;
}
@end
@program collider_publish collider_publish_cs
