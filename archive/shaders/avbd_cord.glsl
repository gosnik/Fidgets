@block cord_data
struct CordNode {vec4 position;vec4 initial;vec4 velocity;vec4 inertial;};
struct CordEdge {vec4 state;};
@end
@block cord_buffers
@include_block cord_data
layout(binding=0) buffer cord_nodes {CordNode nodes[];};
layout(binding=1) buffer cord_edges {CordEdge edges[];};
@end

@cs warm_cs
@include_block cord_buffers
layout(local_size_x=64) in;
void main() {
    uint c=gl_GlobalInvocationID.x;
    if(c>=32) return;
    edges[c].state.x*=0.95*0.99;
    edges[c].state.y=clamp(edges[c].state.y*0.99,1.0,1000000.0);
    edges[c].state.z=length(nodes[c].position.xyz-nodes[c+1].position.xyz)-edges[c].state.w;
}
@end
@program cord_warm warm_cs

@cs predict_cs
@include_block cord_buffers
layout(local_size_x=64) in;
void main() {
    uint i=gl_GlobalInvocationID.x;
    if(i>=33) return;
    nodes[i].initial=nodes[i].position;
    if(nodes[i].position.w==0.0) return;
    float dt=1.0/120.0;
    nodes[i].inertial.xyz=nodes[i].position.xyz+nodes[i].velocity.xyz*exp(-0.2*dt)*dt+vec3(0,0,-4)*dt*dt;
    nodes[i].position.xyz=nodes[i].inertial.xyz;
}
@end
@program cord_predict predict_cs

@cs primal_cs
@include_block cord_buffers
layout(binding=0) uniform cord_primal_params {vec4 grab;vec4 options;};
layout(local_size_x=64) in;
void main() {
    uint i=gl_GlobalInvocationID.x*2+uint(options.x);
    if(i>=33 || nodes[i].position.w==0.0) return;
    float mass_dt=nodes[i].position.w*120.0*120.0;
    mat3 lhs=mat3(mass_dt);
    vec3 rhs=(nodes[i].position.xyz-nodes[i].inertial.xyz)*mass_dt;
    for(int c=max(0,int(i)-1);c<=min(int(i),31);++c) {
        vec4 e=edges[c].state;
        vec3 delta=nodes[c].position.xyz-nodes[c+1].position.xyz;
        float len=max(length(delta),0.000001);
        vec3 n=delta/len;
        float residual=len-e.w-0.95*e.z;
        float force=e.y*residual+e.x;
        rhs+=n*(int(i)==c ? force : -force);
        lhs+=e.y*outerProduct(n,n)+mat3(abs(force)/len);
    }
    if(i==16 && grab.w>0.5) {rhs+=300.0*(nodes[i].position.xyz-grab.xyz);lhs+=mat3(300.0);}
    nodes[i].position.xyz-=inverse(lhs)*rhs;
}
@end
@program cord_primal primal_cs

@cs dual_cs
@include_block cord_buffers
layout(local_size_x=64) in;
void main() {
    uint c=gl_GlobalInvocationID.x;
    if(c>=32) return;
    float residual=length(nodes[c].position.xyz-nodes[c+1].position.xyz)-edges[c].state.w-0.95*edges[c].state.z;
    edges[c].state.x+=edges[c].state.y*residual;
    edges[c].state.y=min(edges[c].state.y+abs(residual)*5000.0,1000000.0);
}
@end
@program cord_dual dual_cs

@cs finish_cs
@include_block cord_buffers
layout(local_size_x=64) in;
void main() {
    uint i=gl_GlobalInvocationID.x;
    if(i<33) nodes[i].velocity.xyz=(nodes[i].position.xyz-nodes[i].initial.xyz)*120.0;
}
@end
@program cord_finish finish_cs

@vs cord_vs
@include_block cord_data
layout(binding=0) readonly buffer cord_render_nodes {CordNode nodes[];};
layout(binding=0) uniform cord_render_params {mat4 view_projection;vec4 eye;};
in vec3 position;
in vec3 normal;
out vec3 world_normal;
out vec3 view_direction;
void main() {
    vec3 a=nodes[gl_InstanceIndex].position.xyz,b=nodes[gl_InstanceIndex+1].position.xyz;
    vec3 w=normalize(b-a);
    vec3 u=normalize(cross(w,abs(w.z)>0.9 ? vec3(0,1,0) : vec3(0,0,1)));
    vec3 v=cross(w,u);
    vec3 world=(a+b)*0.5+u*position.x*0.10+v*position.y*0.10+w*position.z*length(b-a);
    gl_Position=view_projection*vec4(world,1);
    world_normal=u*normal.x+v*normal.y+w*normal.z;
    view_direction=eye.xyz-world;
}
@end
@fs cord_fs
in vec3 world_normal;
in vec3 view_direction;
out vec4 frag_color;
void main() {
    vec3 n=normalize(world_normal),light=normalize(vec3(-0.4,-0.5,1));
    float diffuse=max(dot(n,light),0.0);
    float spec=pow(max(dot(n,normalize(light+normalize(view_direction))),0.0),48.0);
    frag_color=vec4(vec3(0.7,0.6,1)*(0.25+0.75*diffuse)+vec3(0.22)*spec,1);
}
@end
@program cord_display cord_vs cord_fs
