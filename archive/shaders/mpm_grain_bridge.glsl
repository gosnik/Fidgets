@block mgb_types
struct R {uvec4 data;};
struct Gate {uint count;uint valid;uint error;uint opaque;};
bool finite4(vec4 v){return all(lessThanEqual(floatBitsToUint(v)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu)));}
@end
@cs mgb_prepare_cs
@include_block mgb_types
layout(binding=0) buffer mgb_prepare_input {R source[];};
layout(binding=1) buffer mgb_prepare_shapes {R shapes[];};
layout(binding=2) buffer mgb_prepare_meta {R metadata[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uint n=uint(shapes.length()),error=source[0].data.z;if(source[0].data.x>n)error|=1u;metadata[0].data=uvec4(n,min(source[0].data.x,n),error,source[0].data.w);}
@end
@program mgb_prepare mgb_prepare_cs
@cs mgb_geometry_cs
@include_block mgb_types
layout(binding=0) buffer mgb_geometry_spheres {R spheres[];};
layout(binding=1) buffer mgb_geometry_rotation {R rotation[];};
layout(binding=2) buffer mgb_geometry_ids {R ids[];};
layout(binding=3) buffer mgb_geometry_grid {R grid[];};
layout(binding=4) buffer mgb_geometry_meta {Gate metadata[];};
layout(binding=5) buffer mgb_geometry_poses {R poses[];};
layout(binding=6) buffer mgb_geometry_shapes {R shapes[];};
layout(binding=7) buffer mgb_geometry_motion {R motion[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,n=uint(shapes.length());if(i>=n)return;poses[i].data=uvec4(0u);poses[n+i].data=floatBitsToUint(vec4(0,0,0,1));shapes[i].data=uvec4(0u,0u,0u,2u);if(i>=metadata[0].valid||ids[i].data.y==0u)return;
vec4 s=uintBitsToFloat(spheres[i].data),q=uintBitsToFloat(rotation[i].data);float h=uintBitsToFloat(grid[0].data.w),norm=dot(q,q);
float mass=uintBitsToFloat(motion[2u*i].data.w),inertia=uintBitsToFloat(motion[2u*i+1u].data.w),expected=.4*mass*s.w*s.w;
if(ids[i].data.x==0u||ids[i].data.y!=1u||!finite4(s)||!finite4(q)||!finite4(vec4(h))||h<=0.0||s.w<h||s.w<.00001||s.w>100.0||any(greaterThan(abs(s.xyz),vec3(1024)))||abs(norm-1.0)>1e-3||!finite4(vec4(expected,inertia,mass,0))||expected<=0.0||abs(inertia-expected)>1e-4*expected){atomicOr(metadata[0].error,4194304u);return;}
poses[i].data=uvec4(spheres[i].data.xyz,0u);poses[n+i].data=rotation[i].data;shapes[i].data=uvec4(floatBitsToUint(vec3(2.0*s.w)),0u);}
@end
@program mgb_geometry mgb_geometry_cs
@cs mgb_motion_cs
@include_block mgb_types
layout(binding=0) buffer mgb_motion_motion {R motion[];};
layout(binding=1) buffer mgb_motion_material {R material[];};
layout(binding=2) buffer mgb_motion_ids {R ids[];};
layout(binding=3) buffer mgb_motion_meta {Gate metadata[];};
layout(binding=4) buffer mgb_motion_velocities {R velocities[];};
layout(binding=5) buffer mgb_motion_properties {R properties[];};
layout(binding=6) buffer mgb_motion_materials {R materials[];};
layout(binding=7) buffer mgb_motion_saved {R saved[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,n=uint(properties.length());if(i>=n)return;for(uint k=0u;k<3u;++k)velocities[k*n+i].data=uvec4(0u);properties[i].data=uvec4(0u);materials[i].data=uvec4(0u);saved[i].data=ids[i].data;if(i>=metadata[0].valid||ids[i].data.y==0u)return;
vec4 v=uintBitsToFloat(motion[2u*i].data),w=uintBitsToFloat(motion[2u*i+1u].data);float mu=uintBitsToFloat(material[2u*i+1u].data.x);
if(ids[i].data.x==0u||ids[i].data.y!=1u||!finite4(v)||!finite4(w)||!finite4(vec4(mu))||v.w<1e-12||v.w>1e9||w.w<1e-16||w.w>1e12||mu<0.0){atomicOr(metadata[0].error,4194304u);return;}
velocities[i].data=uvec4(motion[2u*i].data.xyz,1u);velocities[n+i].data=uvec4(motion[2u*i+1u].data.xyz,0u);properties[i].data=uvec4(motion[2u*i].data.w,uvec3(motion[2u*i+1u].data.w));materials[i].data=uvec4(material[2u*i+1u].data.x,0u,0u,0u);}
@end
@program mgb_motion mgb_motion_cs
@cs mgb_scatter_cs
@include_block mgb_types
layout(binding=0) buffer mgb_scatter_velocity {R velocity[];};
layout(binding=1) buffer mgb_scatter_motion {R motion[];};
layout(binding=2) buffer mgb_scatter_ids {R ids[];};
layout(binding=3) buffer mgb_scatter_saved {R saved[];};
layout(binding=4) buffer mgb_scatter_meta {R metadata[];};
layout(binding=5) buffer mgb_scatter_trial {R trial[];};
layout(binding=6) buffer mgb_scatter_gate {Gate gate[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,n=uint(saved.length());if(i>=n)return;trial[2u*i].data=motion[2u*i].data;trial[2u*i+1u].data=motion[2u*i+1u].data;uint error=metadata[0].data.z;
if(any(notEqual(ids[i].data,saved[i].data)))error|=4194304u;
if(i<metadata[0].data.y&&saved[i].data.y==1u){
vec3 v=uintBitsToFloat(velocity[i].data.xyz),w=uintBitsToFloat(velocity[n+i].data.xyz);
if(velocity[i].data.w!=1u||!finite4(vec4(v,0))||!finite4(vec4(w,0)))error|=4194304u;
trial[2u*i].data=uvec4(velocity[i].data.xyz,motion[2u*i].data.w);trial[2u*i+1u].data=uvec4(velocity[n+i].data.xyz,motion[2u*i+1u].data.w);}
if(error!=0u)atomicOr(gate[0].error,error);}
@end
@program mgb_scatter mgb_scatter_cs
@cs mgb_commit_cs
@include_block mgb_types
layout(binding=0) buffer mgb_commit_trial {R trial[];};
layout(binding=1) buffer mgb_commit_motion {R motion[];};
layout(binding=2) buffer mgb_commit_gate {R gate[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(motion.length())||gate[0].data.z!=0u)return;motion[i].data=trial[i].data;}
@end
@program mgb_commit mgb_commit_cs
