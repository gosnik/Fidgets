@block apply_types
struct ApplyRecord {uvec4 data;};
bool apply_finite(vec4 v){return all(lessThanEqual(floatBitsToUint(v)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu)));}
vec3 apply_rotate(vec4 q,vec3 v){vec3 t=2.0*cross(q.xyz,v);return v+q.w*t+cross(q.xyz,t);}
@end
@cs mca_grid_cs
@include_block apply_types
layout(binding=0) buffer mca_grid_source{ApplyRecord nodes[];};
layout(binding=1) buffer mca_grid_impulses{ApplyRecord impulses[];};
layout(binding=2) buffer mca_grid_metadata{ApplyRecord metadata[];};
layout(binding=3) buffer mca_grid_trial{ApplyRecord trial[];};
layout(binding=4) buffer mca_grid_errors{ApplyRecord errors[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(nodes.length()))return;trial[i].data=nodes[i].data;errors[i].data=uvec4(0u);errors[uint(errors.length())/2u+i].data=uvec4(0u);if(metadata[0].data.z!=0u)return;
 vec4 node=uintBitsToFloat(nodes[i].data),impulse=uintBitsToFloat(impulses[i].data);
 if(!apply_finite(node)||!apply_finite(impulse)||node.w<0.0||(node.w==0.0&&any(notEqual(impulse.xyz,vec3(0.0))))){errors[i].data.z=16777216u;return;}
 if(node.w==0.0)return;vec3 velocity=node.xyz+impulse.xyz/node.w;
 if(!apply_finite(vec4(velocity,0.0))){errors[i].data.z=16777216u;return;}
 float change=0.5*node.w*dot(velocity-node.xyz,velocity+node.xyz);
 if(!apply_finite(vec4(change,0.0,0.0,0.0))){errors[i].data.z=16777216u;return;}
 errors[uint(errors.length())/2u+i].data=floatBitsToUint(vec4(change,0.0,0.0,abs(change)));
 trial[i].data=uvec4(floatBitsToUint(velocity),nodes[i].data.w);
}
@end
@program mca_grid mca_grid_cs
@cs mca_body_cs
@include_block apply_types
layout(binding=0) buffer mca_body_poses{ApplyRecord poses[];};
layout(binding=1) buffer mca_body_source{ApplyRecord velocities[];};
layout(binding=2) buffer mca_body_properties{ApplyRecord properties[];};
layout(binding=3) buffer mca_body_linear{ApplyRecord linear[];};
layout(binding=4) buffer mca_body_angular{ApplyRecord angular[];};
layout(binding=5) buffer mca_body_metadata{ApplyRecord metadata[];};
layout(binding=6) buffer mca_body_trial{ApplyRecord trial[];};
layout(binding=7) buffer mca_body_errors{ApplyRecord errors[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,b=uint(properties.length()),g=uint(linear.length())-b;if(i>=b)return;for(uint k=0u;k<3u;++k)trial[k*b+i].data=velocities[k*b+i].data;errors[g+i].data=uvec4(0u);errors[2u*g+b+i].data=uvec4(0u);if(metadata[0].data.z!=0u)return;
 uint mode=velocities[i].data.w;if(mode>2u){errors[g+i].data.z=16777216u;return;}vec4 j=uintBitsToFloat(linear[g+i].data),l=uintBitsToFloat(angular[g+i].data);
 if(!apply_finite(j)||!apply_finite(l)||j.w<0.0||(mode==1u&&l.w!=0.0)){errors[g+i].data.z=16777216u;return;}
 errors[2u*g+b+i].data=floatBitsToUint(vec4(0.0,l.w,j.w,0.0));if(mode!=1u)return;
 vec4 props=uintBitsToFloat(properties[i].data),q=uintBitsToFloat(poses[b+i].data);vec3 v=uintBitsToFloat(velocities[i].data.xyz),w=uintBitsToFloat(velocities[b+i].data.xyz);
 float scale=max(max(abs(q.x),abs(q.y)),max(abs(q.z),abs(q.w)));
 if(!apply_finite(props)||any(lessThanEqual(props,vec4(0.0)))||!apply_finite(q)||scale<=0.0||!apply_finite(j)||!apply_finite(l)||!apply_finite(vec4(v,0.0))||!apply_finite(vec4(w,0.0))){errors[g+i].data.z=16777216u;return;}
 q=normalize(q/scale);vec3 old_v=v,old_w=w;v+=j.xyz/props.x;w+=apply_rotate(q,apply_rotate(vec4(-q.xyz,q.w),l.xyz)/props.yzw);
 if(!apply_finite(vec4(v,0.0))||!apply_finite(vec4(w,0.0))){errors[g+i].data.z=16777216u;return;}
 vec4 inverse_q=vec4(-q.xyz,q.w);
 float linear_change=0.5*props.x*dot(v-old_v,v+old_v),angular_change=0.5*dot(props.yzw*apply_rotate(inverse_q,w-old_w),apply_rotate(inverse_q,w+old_w));
 vec4 metric=vec4(linear_change+angular_change,l.w,j.w,abs(linear_change)+abs(angular_change));
 if(!apply_finite(metric)){errors[g+i].data.z=16777216u;return;}errors[2u*g+b+i].data=floatBitsToUint(metric);
 trial[i].data=uvec4(floatBitsToUint(v),velocities[i].data.w);trial[b+i].data=uvec4(floatBitsToUint(w),velocities[b+i].data.w);
}
@end
@program mca_body mca_body_cs
@cs mca_reduce_cs
@include_block apply_types
layout(binding=0) buffer mca_errors{ApplyRecord errors[];};
layout(binding=1) buffer mca_reduced{ApplyRecord reduced[];};
layout(local_size_x=128) in;
shared uint flags[128];
shared vec4 metrics[128];
void main(){uint i=gl_GlobalInvocationID.x,lane=gl_LocalInvocationID.x,n=uint(errors.length())/2u;flags[lane]=i<n?errors[i].data.z:0u;metrics[lane]=i<n?uintBitsToFloat(errors[n+i].data):vec4(0.0);barrier();for(uint s=64u;s>0u;s>>=1u){if(lane<s){flags[lane]|=flags[lane+s];metrics[lane]+=metrics[lane+s];}barrier();}if(lane==0u){reduced[2u*gl_WorkGroupID.x].data=uvec4(0u,0u,flags[0],0u);reduced[2u*gl_WorkGroupID.x+1u].data=floatBitsToUint(metrics[0]);}}
@end
@program mca_reduce mca_reduce_cs
@cs mca_publish_cs
@include_block apply_types
layout(binding=0) buffer mca_publish_reduced{ApplyRecord reduced[];};
layout(binding=1) buffer mca_publish_metadata{ApplyRecord metadata[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uint error=metadata[0].data.z;vec4 totals=vec4(0.0);for(uint i=0u;i<uint(reduced.length())/2u;++i){error|=reduced[2u*i].data.z;totals+=uintBitsToFloat(reduced[2u*i+1u].data);}if(!apply_finite(totals))error|=16777216u;else if(error==0u&&totals.x>totals.y-totals.z+2e-5*(1.0+abs(totals.y)+totals.z+totals.w))error|=33554432u;metadata[0].data.z=error;if(error!=0u)metadata[0].data.y=0u;}
@end
@program mca_publish mca_publish_cs
@cs mca_merge_cs
@include_block apply_types
struct ApplyGate {uint count;uint valid;uint error;uint opaque;};
layout(binding=0) buffer mca_merge_local{ApplyRecord metadata[];};
layout(binding=1) buffer mca_merge_world{ApplyGate world_gate[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u)atomicOr(world_gate[0].error,metadata[0].data.z);}
@end
@program mca_merge mca_merge_cs
@cs mca_commit_cs
@include_block apply_types
layout(binding=0) buffer mca_commit_grid_trial{ApplyRecord grid_trial[];};
layout(binding=1) buffer mca_commit_body_trial{ApplyRecord body_trial[];};
layout(binding=2) buffer mca_commit_grid{ApplyRecord grid_state[];};
layout(binding=3) buffer mca_commit_body{ApplyRecord body_state[];};
layout(binding=4) buffer mca_commit_metadata{ApplyRecord metadata[];};
layout(binding=5) buffer mca_commit_world{ApplyRecord world_gate[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(metadata[0].data.z!=0u||world_gate[0].data.z!=0u)return;if(i<uint(grid_state.length()))grid_state[i].data=grid_trial[i].data;if(i<uint(body_state.length()))body_state[i].data=body_trial[i].data;}
@end
@program mca_commit mca_commit_cs
