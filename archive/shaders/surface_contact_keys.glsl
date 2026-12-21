@block surface_key_types
struct SkRecord{uvec4 data;};
struct SkAtomic{uint count;uint valid;uint flags;uint reserved_word;};
bool finite3(vec3 v){return all(lessThanEqual(floatBitsToUint(v)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)));}
@end
@cs surface_key_prepare_cs
@include_block surface_key_types
layout(binding=0) buffer skp_shared{SkRecord shared_meta[];};
layout(binding=1) buffer skp_control{SkRecord control[];};
layout(binding=2) buffer skp_meta{SkRecord metadata[];};
layout(binding=3) buffer skp_contacts{SkRecord contacts[];};
layout(binding=4) buffer skp_current{SkRecord current[];};
layout(binding=5) buffer skp_ids{SkRecord identities[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 m=shared_meta[0].data;uint capacity=uint(contacts.length())/6u;
 if(m.y>capacity||m.w>uint(current.length())/2u||m.x>uint(identities.length()))m.z|=1u;
 control[0].data=m;metadata[0].data=uvec4(capacity,m.z==0u?m.y:0u,m.z,0);}
@end
@program surface_key_prepare surface_key_prepare_cs
@cs surface_key_evaluate_cs
@include_block surface_key_types
layout(binding=0) buffer ske_contacts{SkRecord contacts[];};
layout(binding=1) buffer ske_current{SkRecord current[];};
layout(binding=2) buffer ske_ids{SkRecord identities[];};
layout(binding=3) buffer ske_nodes{SkRecord nodes[];};
layout(binding=4) buffer ske_control{SkRecord control[];};
layout(binding=5) buffer ske_meta{SkAtomic metadata[];};
layout(binding=6) buffer ske_keys{SkRecord keys[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(keys.length())/3u)return;
 for(uint k=0u;k<3u;k++)keys[3u*i+k].data=uvec4(0);uvec4 m=control[0].data;if(m.z!=0u||i>=m.y)return;
 uvec2 proxy=contacts[6u*i].data.xy;uvec4 samples=contacts[6u*i+1u].data;
 vec3 weights=uintBitsToFloat(contacts[6u*i+2u].data.xyz),normal=uintBitsToFloat(contacts[6u*i+3u].data.xyz);
 if(any(greaterThanEqual(proxy,uvec2(m.x)))||any(greaterThanEqual(samples,uvec4(m.w)))||contacts[6u*i+4u].data.w!=1u||!finite3(weights)||any(lessThan(weights,vec3(0)))||abs(dot(weights,vec3(1))-1.0)>1e-4||!finite3(normal)||abs(dot(normal,normal)-1.0)>1e-4){atomicOr(metadata[0].flags,4u);return;}
 uvec4 grain=identities[proxy.x].data,face=identities[proxy.y].data;uint absent=0xffffffffu;
 if(grain.x==absent||grain.y==0u||grain.z!=0u||grain.w!=1u||face.x==absent||face.y==0u||face.z!=2u||face.w!=1u){atomicOr(metadata[0].flags,4u);return;}
 uvec3 local_ids;vec3 positions[3];uvec3 feature=uvec3(absent);uint count=0u;
 for(uint k=0u;k<3u;k++){uvec4 n=nodes[samples[k+1u]].data;
  if(n.x==absent||n.y!=face.x||n.z!=face.y||n.w!=1u){atomicOr(metadata[0].flags,4u);return;}
  local_ids[k]=n.x;positions[k]=uintBitsToFloat(current[samples[k+1u]].data.xyz);
  if(!finite3(positions[k])){atomicOr(metadata[0].flags,4u);return;}
  if(weights[k]>1e-6)feature[count++]=n.x;}
 if(local_ids.x==local_ids.y||local_ids.x==local_ids.z||local_ids.y==local_ids.z||count==0u){atomicOr(metadata[0].flags,4u);return;}
 for(uint a=0u;a<2u;a++)for(uint b=a+1u;b<3u;b++){
  if(feature[b]<feature[a]){uint x=feature[a];feature[a]=feature[b];feature[b]=x;}
  if(local_ids[b]<local_ids[a]){uint x=local_ids[a];local_ids[a]=local_ids[b];local_ids[b]=x;vec3 p=positions[a];positions[a]=positions[b];positions[b]=p;}}
 uint side=0u;if(count==3u){vec3 n=cross(positions[1]-positions[0],positions[2]-positions[0]);
  if(!finite3(n)){atomicOr(metadata[0].flags,4u);return;}side=dot(n,normal)<0.0?1u:0u;}
 keys[3u*i].data=uvec4(grain.xy,2u,face.x);keys[3u*i+1u].data=uvec4(face.y,feature);keys[3u*i+2u].data=uvec4(side,0,0,0);}
@end
@program surface_key_evaluate surface_key_evaluate_cs
@cs surface_key_finish_cs
@include_block surface_key_types
layout(binding=0) buffer skf_shared{SkRecord shared_meta[];};
layout(binding=1) buffer skf_control{SkRecord control[];};
layout(binding=2) buffer skf_meta{SkRecord metadata[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uint e=shared_meta[0].data.z|control[0].data.z|metadata[0].data.z;
 shared_meta[0].data.z=e;metadata[0].data.z=e;if(e!=0u){shared_meta[0].data.y=0u;metadata[0].data.y=0u;}}
@end
@program surface_key_finish surface_key_finish_cs
