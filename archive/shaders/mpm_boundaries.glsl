@block mb_types
struct MbRecord {uvec4 data;};
struct MbAtomic {uint count;uint valid;uint error;uint bodies;};
bool mb_finite(vec4 v){return all(lessThanEqual(floatBitsToUint(v)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu)));}
vec3 mb_rotate(vec4 q,vec3 v){vec3 t=2.0*cross(q.xyz,v);return v+q.w*t+cross(q.xyz,t);}
@end
@cs mb_prepare_cs
@include_block mb_types
layout(binding=0) buffer mb_body_meta{MbRecord body_meta[];};
layout(binding=1) buffer mb_mpm_meta{MbRecord material_meta[];};
layout(binding=2) buffer mb_grid{MbRecord geometry[];};
layout(binding=3) buffer mb_poses{MbRecord poses[];};
layout(binding=4) buffer mb_meta{MbRecord metadata[];};
layout(binding=5) buffer mb_nodes{MbRecord nodes[];};
layout(binding=6) buffer mb_active_metadata{MbRecord active_metadata[];};
layout(binding=7) readonly buffer mb_parameters{MbRecord parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 b=body_meta[0].data,d=geometry[1].data;vec4 g=uintBitsToFloat(geometry[0].data);uint error=b.z|material_meta[0].data.z;
 if(b.x>uint(poses.length())/2u)error|=1u;
 if(!mb_finite(g)||g.w<=0.0||any(lessThan(d.xyz,uvec3(3u)))||any(greaterThan(d.xyz,uvec3(128u))))error|=16777216u;
 else if(d.x*d.y*d.z!=uint(nodes.length()))error|=1u;
 bool sparse=parameters[0].data.x!=0u;uint active_count=sparse?active_metadata[0].data.y:uint(nodes.length());
 if(sparse){error|=active_metadata[0].data.z;if(active_count>parameters[0].data.y)error|=1u;}
 metadata[0].data=uvec4(error==0u?active_count*b.x:0u,sparse?0x80000000u:0u,error,b.x);
}
@end
@program mb_prepare mb_prepare_cs
@cs mb_candidates_cs
@include_block mb_types
layout(binding=0) buffer mb_candidate_nodes{MbRecord nodes[];};
layout(binding=1) buffer mb_candidate_grid{MbRecord geometry[];};
layout(binding=2) buffer mb_candidate_poses{MbRecord poses[];};
layout(binding=3) buffer mb_candidate_shapes{MbRecord shapes[];};
layout(binding=4) buffer mb_candidate_filters{MbRecord filters[];};
layout(binding=5) buffer mb_candidate_meta{MbAtomic metadata[];};
layout(binding=6) buffer mb_candidate_pairs{MbRecord pairs[];};
layout(binding=7) buffer mb_candidate_normals{MbRecord normals[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(pairs.length()))return;pairs[i].data=uvec4(0u);normals[i].data=uvec4(0u);if(i>=metadata[0].count)return;
 uint slot=i/metadata[0].bodies;bool sparse=metadata[0].valid!=0u;uint node=sparse?nodes[slot].data.x:slot,body=i%metadata[0].bodies,bcapacity=uint(poses.length())/2u;vec4 state=sparse?vec4(0,0,0,1):uintBitsToFloat(nodes[node].data);
 if(!mb_finite(state)||state.w<0.0){atomicOr(metadata[0].error,16777216u);return;}if(state.w==0.0)return;
 uvec4 mask_bits=filters[body].data;uint kind=shapes[body].data.w;if(kind==2u||(mask_bits.x==0u)||((mask_bits.y&1u)==0u))return;
 vec3 center=uintBitsToFloat(poses[body].data.xyz),size=uintBitsToFloat(shapes[body].data.xyz);vec4 q=uintBitsToFloat(poses[bcapacity+body].data),g=uintBitsToFloat(geometry[0].data);uvec3 dims=geometry[1].data.xyz;
 float scale=max(max(abs(q.x),abs(q.y)),max(abs(q.z),abs(q.w)));
 if(kind>1u||!mb_finite(vec4(center,0.0))||!mb_finite(vec4(size,0.0))||any(lessThanEqual(size,vec3(0.0)))||!mb_finite(q)||scale<=0.0||(kind==0u&&(size.x!=size.y||size.x!=size.z))){atomicOr(metadata[0].error,16777216u);return;}
 q=normalize(q/scale);vec3 point=g.xyz+vec3(node%dims.x,(node/dims.x)%dims.y,node/(dims.x*dims.y))*g.w;vec3 local=mb_rotate(vec4(-q.xyz,q.w),point-center),normal=vec3(0.0);float distance=0.0;
 if(kind==0u){float radius=length(local);distance=radius-size.x*0.5;normal=radius>1e-8?local/radius:vec3(0.0,0.0,1.0);}
 else{vec3 half_size=size*0.5,nearest=clamp(local,-half_size,half_size),delta=local-nearest;distance=length(delta);if(distance>0.0)normal=delta/distance;else{uint axis=0u;for(uint a=1u;a<3u;++a)if(half_size[a]-abs(local[a])<half_size[axis]-abs(local[axis]))axis=a;distance=abs(local[axis])-half_size[axis];normal[axis]=local[axis]>=0.0?1.0:-1.0;}}
 normal=mb_rotate(q,normal);if(!mb_finite(vec4(normal,distance))){atomicOr(metadata[0].error,16777216u);return;}
 if(distance>0.5*g.w)return;if(distance< -2.0*g.w){atomicOr(metadata[0].error,33554432u);return;}
 pairs[i].data=uvec4(node,body,i,1u);normals[i].data=floatBitsToUint(vec4(normal,distance));
}
@end
@program mb_candidates mb_candidates_cs

@cs mb_active_reset_cs
@include_block mb_types
layout(binding=0) readonly buffer mbar_nodes{MbRecord nodes[];};
layout(binding=1) buffer mbar_meta{MbRecord metadata[];};
layout(binding=2) readonly buffer mbar_source{MbRecord source[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u)metadata[0].data=uvec4(uint(nodes.length()),0u,source[0].data.z,0u);}
@end
@program mb_active_reset mb_active_reset_cs
@cs mb_active_cs
@include_block mb_types
layout(binding=0) readonly buffer mba_nodes{MbRecord nodes[];};
layout(binding=1) buffer mba_output{MbRecord output_data[];};
layout(binding=2) buffer mba_meta{MbAtomic metadata[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(nodes.length()))return;vec4 v=uintBitsToFloat(nodes[i].data);bool valid=mb_finite(v)&&v.w>=0.0;if(!valid)atomicOr(metadata[0].error,16777216u);output_data[i].data=uvec4(i,0u,0u,valid&&v.w>0.0?1u:0u);}
@end
@program mb_active mb_active_cs
