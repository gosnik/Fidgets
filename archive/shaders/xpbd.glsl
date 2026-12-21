// GPU counterpart of src/xpbd.cpp. Each dispatch is a global synchronization
// boundary; chain constraints are coloured even/odd to avoid write races.
@block common
struct Particle { vec4 position; vec4 velocity; };
@end

@cs predict_cs
@include_block common
layout(binding=0) uniform predict_params { vec4 interaction; };
layout(binding=0) buffer particles { Particle p[]; };
layout(local_size_x=64) in;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= 33) return;
    float dt = 1.0/120.0;
    p[i].position.zw = p[i].position.xy;
    if (p[i].velocity.z == 0.0) return;
    p[i].velocity.xy *= exp(-1.5*dt);
    p[i].velocity.y -= 0.8*dt;
    if (i == 16 && interaction.z > 0.5) {
        p[i].velocity.xy += (120.0*(interaction.xy-p[i].position.xy)-8.0*p[i].velocity.xy)*dt;
    }
    p[i].position.xy += p[i].velocity.xy*dt;
}
@end
@program predict predict_cs

@cs solve_cs
@include_block common
layout(binding=0) uniform solve_params { vec4 settings; };
layout(binding=0) buffer particles { Particle p[]; };
struct Multiplier { float value; };
layout(binding=1) buffer multipliers { Multiplier lambda[]; };
layout(local_size_x=64) in;
void main() {
    uint c = gl_GlobalInvocationID.x*2 + uint(settings.x);
    if (c >= 32) return;
    if (settings.y < 0.5) lambda[c].value = 0.0;
    vec2 delta = p[c+1].position.xy-p[c].position.xy;
    float len = length(delta);
    if (len < 0.0000001) return;
    float alpha = settings.z*120.0*120.0;
    float wa = p[c].velocity.z, wb = p[c+1].velocity.z;
    float dl = (-(len-0.05)-alpha*lambda[c].value)/(wa+wb+alpha);
    lambda[c].value += dl;
    p[c].position.xy -= wa*dl*delta/len;
    p[c+1].position.xy += wb*dl*delta/len;
}
@end
@program solve solve_cs

@cs finish_cs
@include_block common
layout(binding=0) buffer particles { Particle p[]; };
layout(local_size_x=64) in;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < 33) p[i].velocity.xy = (p[i].position.xy-p[i].position.zw)*120.0;
}
@end
@program finish finish_cs

@vs chain_vs
@include_block common
layout(binding=0) readonly buffer render_particles { Particle p[]; };
out vec2 uv;
void main() {
    const vec2 corners[6] = vec2[6](vec2(0,-1),vec2(1,-1),vec2(1,1),vec2(0,-1),vec2(1,1),vec2(0,1));
    vec2 corner = corners[gl_VertexIndex];
    vec2 a = p[gl_InstanceIndex].position.xy;
    vec2 b = p[gl_InstanceIndex+1].position.xy;
    vec2 delta = b-a;
    vec2 normal = vec2(-delta.y,delta.x)/max(length(delta),0.000001);
    gl_Position = vec4(mix(a,b,corner.x)+normal*corner.y*0.014,0,1);
    uv = corner;
}
@end
@fs chain_fs
in vec2 uv;
out vec4 frag_color;
void main() {
    float shade = 0.65+0.35*(1.0-abs(uv.y));
    frag_color = vec4(vec3(1.0,0.72,0.38)*shade,1);
}
@end
@program chain chain_vs chain_fs
