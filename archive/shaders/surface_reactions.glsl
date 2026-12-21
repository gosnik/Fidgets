@block surface_reaction_types
struct ReactionRecord {uvec4 data;};
struct ReactionAtomic {uint count;uint valid;uint flags;uint reserved_word;};
bool finite3(vec3 v){return all(lessThanEqual(floatBitsToUint(v)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)));}
@end
@cs surface_reaction_prepare_cs
@include_block surface_reaction_types
layout(binding=0) buffer srp_shared {ReactionRecord shared_meta[];};
layout(binding=1) buffer srp_control {ReactionRecord control[];};
layout(binding=2) buffer srp_meta {ReactionRecord metadata[];};
layout(binding=3) buffer srp_contacts {ReactionRecord contacts[];};
layout(binding=4) buffer srp_current {ReactionRecord current[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 m=shared_meta[0].data;uint capacity=uint(contacts.length())/6u;
 if(m.y>capacity||m.w>uint(current.length())/2u)m.z|=1u;
 control[0].data=m;metadata[0].data=uvec4(4u*capacity,m.z==0u?4u*m.y:0u,m.z,0);}
@end
@program surface_reaction_prepare surface_reaction_prepare_cs
@cs surface_reaction_evaluate_cs
@include_block surface_reaction_types
layout(binding=0) buffer sre_contacts {ReactionRecord contacts[];};
layout(binding=1) buffer sre_current {ReactionRecord current[];};
layout(binding=2) buffer sre_forces {ReactionRecord forces[];};
layout(binding=3) buffer sre_control {ReactionRecord control[];};
layout(binding=4) buffer sre_meta {ReactionAtomic metadata[];};
layout(binding=5) buffer sre_keys {ReactionRecord keys[];};
layout(binding=6) buffer sre_linear {ReactionRecord linear[];};
layout(binding=7) buffer sre_angular {ReactionRecord angular[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(forces.length()))return;
 for(uint k=0u;k<4u;k++){keys[4u*i+k].data=uvec4(0);linear[4u*i+k].data=uvec4(0);angular[4u*i+k].data=uvec4(0);}
 uvec4 m=control[0].data;if(m.z!=0u||i>=m.y)return;
 uvec4 ids=contacts[6u*i+1u].data;vec3 w=uintBitsToFloat(contacts[6u*i+2u].data.xyz);
 vec3 force=uintBitsToFloat(forces[i].data.xyz),point=uintBitsToFloat(contacts[6u*i+5u].data.xyz);
 if(any(greaterThanEqual(ids,uvec4(m.w)))||contacts[6u*i+4u].data.w!=1u||!finite3(w)||any(lessThan(w,vec3(0)))||abs(dot(w,vec3(1))-1.0)>1e-4||!finite3(force)||!finite3(point)){
  atomicOr(metadata[0].flags,4194304u);return;}
 vec3 center=uintBitsToFloat(current[ids.x].data.xyz),torque=cross(point-center,force);
 if(!finite3(center)||!finite3(torque)){atomicOr(metadata[0].flags,4194304u);return;}
 for(uint k=0u;k<4u;k++){uint j=4u*i+k;vec3 value=force;if(k>0u)value=-force*w[k-1u];
  if(!finite3(value)){atomicOr(metadata[0].flags,4194304u);return;}
  keys[j].data=uvec4(ids[k],j,0,0);linear[j].data=floatBitsToUint(vec4(value,0));}
 angular[4u*i].data=floatBitsToUint(vec4(torque,0));}
@end
@program surface_reaction_evaluate surface_reaction_evaluate_cs
@cs surface_reaction_finish_cs
@include_block surface_reaction_types
layout(binding=0) buffer srf_shared {ReactionRecord shared_meta[];};
layout(binding=1) buffer srf_control {ReactionRecord control[];};
layout(binding=2) buffer srf_meta {ReactionRecord metadata[];};
layout(binding=3) buffer srf_reduce {ReactionRecord reduce_meta[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uint e=reduce_meta[0].data.z|shared_meta[0].data.z|control[0].data.z|metadata[0].data.z;
 shared_meta[0].data.z=e;metadata[0].data.z=e;if(e!=0u){shared_meta[0].data.y=0u;metadata[0].data.y=0u;}}
@end
@program surface_reaction_finish surface_reaction_finish_cs

@cs surface_reaction_reduce_cs
@include_block surface_reaction_types
layout(binding=0) buffer srr_metadata {ReactionRecord metadata[];};
layout(binding=1) buffer srr_reduce {ReactionRecord reduce_meta[];};
layout(binding=2) buffer srr_forces {ReactionRecord forces[];};
layout(binding=3) buffer srr_torques {ReactionRecord torques[];};
layout(binding=4) buffer srr_stability {ReactionRecord stability[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<uint(forces.length())){forces[i].data=uvec4(0);torques[i].data=uvec4(0);stability[i].data=uvec4(0);}
 if(i==0u){uvec4 m=metadata[0].data;reduce_meta[0].data=uvec4(m.z==0u?m.y:0u,0,m.z,0);}}
@end
@program surface_reaction_reduce surface_reaction_reduce_cs
@cs surface_reaction_scatter_cs
@include_block surface_reaction_types
layout(binding=0) buffer srs_segments {ReactionRecord segments[];};
layout(binding=1) buffer srs_sums {ReactionRecord sums[];};
layout(binding=2) buffer srs_reduce {ReactionRecord reduce_meta[];};
layout(binding=3) buffer srs_metadata {ReactionAtomic metadata[];};
layout(binding=4) buffer srs_output {ReactionRecord result[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;uvec4 m=reduce_meta[0].data;if(m.z!=0u||i>=m.y)return;
 uint owner=segments[i].data.x;if(owner>=uint(result.length())){atomicOr(metadata[0].flags,4u);return;}
 result[owner].data=sums[i].data;}
@end
@program surface_reaction_scatter surface_reaction_scatter_cs

@cs surface_reaction_stability_cs
@include_block surface_reaction_types
layout(binding=0) buffer srt_contacts {ReactionRecord contacts[];};
layout(binding=1) buffer srt_bounds {ReactionRecord bounds[];};
layout(binding=2) buffer srt_motion {ReactionRecord motion[];};
layout(binding=3) buffer srt_control {ReactionRecord control[];};
layout(binding=4) buffer srt_metadata {ReactionAtomic metadata[];};
layout(binding=5) buffer srt_values {ReactionRecord values[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(bounds.length()))return;
 for(uint k=0u;k<4u;k++)values[4u*i+k].data=uvec4(0);
 uvec4 m=control[0].data;if(m.z!=0u||i>=m.y)return;
 uvec4 ids=contacts[6u*i+1u].data;vec3 weights=uintBitsToFloat(contacts[6u*i+2u].data.xyz);
 vec4 b=uintBitsToFloat(bounds[i].data);
 if(any(greaterThanEqual(ids,uvec4(m.w)))||!finite3(weights)||any(lessThan(weights,vec3(0)))||abs(dot(weights,vec3(1))-1.0)>1e-4||!finite3(b.xyz)||b.x<0.0||b.y<0.0||b.z!=0.0||b.w!=0.0){atomicOr(metadata[0].flags,4194304u);return;}
 for(uint k=0u;k<4u;k++){
  float inverse_mass=uintBitsToFloat(motion[ids[k]].data.w);
  if((floatBitsToUint(inverse_mass)&0x7fffffffu)>0x7f7fffffu||inverse_mass<0.0){atomicOr(metadata[0].flags,4194304u);return;}
  if(inverse_mass>0.0&&(k==0u||weights[k-1u]>0.0))values[4u*i+k].data=floatBitsToUint(b);
 }
}
@end
@program surface_reaction_stability surface_reaction_stability_cs
