// Recycled storage is read/write for Sokol GL write-after-read ordering.
@block gsp_types
struct GspRecord {uvec4 data;};
struct GspAtomic {uint proxies;uint contacts;uint flags;uint samples;};
bool finite1(float v){return (floatBitsToUint(v)&0x7fffffffu)<=0x7f7fffffu;}
bool finite3(vec3 v){return all(lessThanEqual(floatBitsToUint(v)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)));}
@end
@cs gsp_begin_cs
@include_block gsp_types
layout(binding=0) buffer gspb_grains {GspRecord grains[];};
layout(binding=1) buffer gspb_nodes {GspRecord nodes[];};
layout(binding=2) buffer gspb_meta {GspRecord metadata[];};
layout(binding=3) readonly buffer gspb_parameters {GspRecord parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 p=parameters[0].data,g=grains[0].data,e=nodes[0].data;uint error=g.z|e.z;
 if(g.x!=p.x||e.x!=p.y)error|=1u;metadata[0].data=uvec4(p.z,0u,error,p.x+p.y);}
@end
@program gsp_begin gsp_begin_cs
@cs gsp_grains_cs
@include_block gsp_types
layout(binding=0) buffer gspg_spheres {GspRecord spheres[];};
layout(binding=1) buffer gspg_motion {GspRecord motion[];};
layout(binding=2) buffer gspg_rotations {GspRecord rotations[];};
layout(binding=3) buffer gspg_ids {GspRecord identities[];};
layout(binding=4) buffer gspg_current {GspRecord current[];};
layout(binding=5) buffer gspg_sample_motion {GspRecord sample_motion[];};
layout(binding=6) buffer gspg_grain_motion {GspRecord grain_motion[];};
layout(binding=7) buffer gspg_meta {GspAtomic metadata[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,s=uint(current.length())/2u;if(i>=uint(spheres.length()))return;
 uvec4 id=identities[i].data;if(id.x==0u||id.y!=1u||id.z!=0u||id.w!=0u){atomicOr(metadata[0].flags,4u);return;}
 vec4 p=uintBitsToFloat(spheres[i].data),v=uintBitsToFloat(motion[2u*i].data),w=uintBitsToFloat(motion[2u*i+1u].data),q=uintBitsToFloat(rotations[i].data);
 if(!finite3(p.xyz)||!finite1(p.w)||p.w<=0.0||!finite3(v.xyz)||!finite1(v.w)||v.w<=0.0||!finite3(w.xyz)||!finite1(w.w)||w.w<=0.0||!finite3(q.xyz)||!finite1(q.w)||abs(dot(q,q)-1.0)>.001){atomicOr(metadata[0].flags,4194304u);return;}
 vec2 inverse=vec2(1.0/v.w,1.0/w.w);if(!finite1(inverse.x)||!finite1(inverse.y)||inverse.x<=0.0||inverse.y<=0.0){atomicOr(metadata[0].flags,4194304u);return;}
 current[i].data=uvec4(floatBitsToUint(p.xyz),0u);current[s+i].data=rotations[i].data;
 sample_motion[i].data=floatBitsToUint(vec4(v.xyz,inverse.x));grain_motion[2u*i].data=sample_motion[i].data;
 grain_motion[2u*i+1u].data=floatBitsToUint(vec4(w.xyz,inverse.y));}
@end
@program gsp_grains gsp_grains_cs
@cs gsp_descriptors_cs
@include_block gsp_types
layout(binding=0) buffer gspd_spheres {GspRecord spheres[];};
layout(binding=1) buffer gspd_ids {GspRecord ids[];};
layout(binding=2) buffer gspd_materials {GspRecord source_materials[];};
layout(binding=3) buffer gspd_filters {GspRecord source_filters[];};
layout(binding=4) buffer gspd_geometry {GspRecord geometry[];};
layout(binding=5) buffer gspd_output_materials {GspRecord materials[];};
layout(binding=6) buffer gspd_proxy_ids {GspRecord proxy_ids[];};
layout(binding=7) buffer gspd_output_filters {GspRecord filters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(spheres.length()))return;
 geometry[i].data=uvec4(spheres[i].data.w,0u,0u,0u);materials[2u*i].data=source_materials[2u*i].data;materials[2u*i+1u].data=source_materials[2u*i+1u].data;
 proxy_ids[i].data=uvec4(i,ids[i].data.x,0u,ids[i].data.y);filters[i].data=source_filters[i].data;}
@end
@program gsp_descriptors gsp_descriptors_cs
@cs gsp_nodes_cs
@include_block gsp_types
layout(binding=0) buffer gspn_nodes {GspRecord nodes[];};
layout(binding=1) buffer gspn_velocities {GspRecord velocities[];};
layout(binding=2) buffer gspn_current {GspRecord current[];};
layout(binding=3) buffer gspn_sample_motion {GspRecord sample_motion[];};
layout(binding=4) buffer gspn_grain_motion {GspRecord grain_motion[];};
layout(binding=5) buffer gspn_meta {GspAtomic metadata[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,n=uint(nodes.length()),s=uint(current.length())/2u;if(i>=n)return;uint index=s-n+i;
 vec4 p=uintBitsToFloat(nodes[i].data);vec3 v=uintBitsToFloat(velocities[i].data.xyz);
 if(!finite3(p.xyz)||!finite1(p.w)||p.w<0.0||!finite3(v)){atomicOr(metadata[0].flags,4194304u);return;}
 current[index].data=uvec4(floatBitsToUint(p.xyz),0u);current[s+index].data=floatBitsToUint(vec4(0,0,0,1));
 sample_motion[index].data=floatBitsToUint(vec4(v,p.w));grain_motion[2u*index].data=uvec4(0u);grain_motion[2u*index+1u].data=uvec4(0u);}
@end
@program gsp_nodes gsp_nodes_cs
@cs gsp_merge_cs
@include_block gsp_types
layout(binding=0) buffer gspm_meta {GspRecord metadata[];};
layout(binding=1) buffer gspm_grains {GspRecord grains[];};
layout(binding=2) buffer gspm_nodes {GspRecord nodes[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uint error=metadata[0].data.z|grains[0].data.z|nodes[0].data.z;
 metadata[0].data.z=error;grains[0].data.z=error;nodes[0].data.z=error;if(error!=0u){metadata[0].data.y=0u;grains[0].data.y=0u;nodes[0].data.y=0u;}}
@end
@program gsp_merge gsp_merge_cs
