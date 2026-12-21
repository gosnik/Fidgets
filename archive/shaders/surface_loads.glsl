@block surface_load_types
struct LoadRecord {uvec4 data;};
struct LoadAtomic {uint count;uint valid;uint flags;uint reserved_word;};
bool valid_load(vec4 f,vec4 t,vec4 kd){
 return all(lessThanEqual(floatBitsToUint(f)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu))) &&
 all(lessThanEqual(floatBitsToUint(t)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu))) &&
 all(lessThanEqual(floatBitsToUint(kd)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu))) &&
 f.w==0.0 && t.w==0.0 && kd.x>=0.0 && kd.y>=0.0 && kd.z==0.0 && kd.w==0.0;
}
@end
@cs surface_load_prepare_cs
@include_block surface_load_types
layout(binding=0) buffer slp_shared {LoadRecord shared_meta[];};
layout(binding=1) buffer slp_control {LoadRecord control[];};
layout(binding=2) buffer slp_errors {LoadRecord errors[];};
layout(binding=3) buffer slp_forces {LoadRecord forces[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 m=shared_meta[0].data;
 if(m.w>uint(forces.length()))m.z|=1u;
 control[0].data=m;errors[0].data=uvec4(0,0,m.z,0);}
@end
@program surface_load_prepare surface_load_prepare_cs
@cs surface_load_grains_cs
@include_block surface_load_types
layout(binding=0) buffer slg_forces {LoadRecord forces[];};
layout(binding=1) buffer slg_torques {LoadRecord torques[];};
layout(binding=2) buffer slg_stability {LoadRecord stability[];};
layout(binding=3) readonly buffer slg_map {LoadRecord mapping[];};
layout(binding=4) buffer slg_control {LoadRecord control[];};
layout(binding=5) buffer slg_errors {LoadAtomic errors[];};
layout(binding=6) buffer slg_output {LoadRecord result[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(mapping.length()))return;
 for(uint k=0u;k<3u;k++)result[3u*i+k].data=uvec4(0);
 uvec4 m=control[0].data;uint s=mapping[i].data.x;if(m.z!=0u||s>=m.w)return;
 vec4 f=uintBitsToFloat(forces[s].data),t=uintBitsToFloat(torques[s].data),kd=uintBitsToFloat(stability[s].data);
 if(!valid_load(f,t,kd)){atomicOr(errors[0].flags,4194304u);return;}
 result[3u*i].data=forces[s].data;result[3u*i+1u].data=torques[s].data;result[3u*i+2u].data=stability[s].data;}
@end
@program surface_load_grains surface_load_grains_cs
@cs surface_load_nodes_cs
@include_block surface_load_types
layout(binding=0) buffer sln_forces {LoadRecord forces[];};
layout(binding=1) buffer sln_torques {LoadRecord torques[];};
layout(binding=2) buffer sln_stability {LoadRecord stability[];};
layout(binding=3) readonly buffer sln_map {LoadRecord mapping[];};
layout(binding=4) buffer sln_control {LoadRecord control[];};
layout(binding=5) buffer sln_errors {LoadAtomic errors[];};
layout(binding=6) buffer sln_output {LoadRecord result[];};
layout(binding=7) buffer sln_bounds {LoadRecord bounds[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(mapping.length()))return;
 result[i].data=uvec4(0);bounds[i].data=uvec4(0);
 uvec4 m=control[0].data;uint s=mapping[i].data.x;if(m.z!=0u||s>=m.w)return;
 vec4 f=uintBitsToFloat(forces[s].data),t=uintBitsToFloat(torques[s].data),kd=uintBitsToFloat(stability[s].data);
 if(!valid_load(f,t,kd)||any(notEqual(t.xyz,vec3(0)))){atomicOr(errors[0].flags,4194304u);return;}
 result[i].data=forces[s].data;bounds[i].data=stability[s].data;}
@end
@program surface_load_nodes surface_load_nodes_cs
@cs surface_load_finish_cs
@include_block surface_load_types
layout(binding=0) buffer slf_shared {LoadRecord shared_meta[];};
layout(binding=1) buffer slf_errors {LoadRecord errors[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uint e=shared_meta[0].data.z|errors[0].data.z;
 shared_meta[0].data.z=e;if(e!=0u)shared_meta[0].data.y=0u;}
@end
@program surface_load_finish surface_load_finish_cs
