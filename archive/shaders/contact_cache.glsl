@block cache_types
struct CacheRecord { uvec4 data; };
@end
@block cache_math
bool finite_bound(float x,float limit) { return (floatBitsToUint(x)&0x7fffffffu)<=floatBitsToUint(limit); }
bool bound3(vec3 x,float limit) { return finite_bound(x.x,limit)&&finite_bound(x.y,limit)&&finite_bound(x.z,limit); }
bool positive_range(float x,float lo,float hi) { return floatBitsToUint(x)>=floatBitsToUint(lo)&&floatBitsToUint(x)<=floatBitsToUint(hi); }
bool nonnegative(float x,float hi) { return floatBitsToUint(x)<=floatBitsToUint(hi)||floatBitsToUint(x)==0x80000000u; }
bool quaternion(uvec4 bits,out vec4 q) {
 q=uintBitsToFloat(bits);for(int k=0;k<4;++k) if(!finite_bound(q[k],uintBitsToFloat(0x7f7fffffu))) return false;
 float m=max(max(abs(q.x),abs(q.y)),max(abs(q.z),abs(q.w)));
 if(m<uintBitsToFloat(0x00800000u))return false;
 q/=m;q/=sqrt(dot(q,q));return true;
}
vec3 rotate_vector(vec4 q,vec3 v) {vec3 t=2.0*cross(q.xyz,v);return v+q.w*t+cross(q.xyz,t);}
vec3 tangent(vec3 n) {
 vec3 axis=abs(n.x)<0.577350269?vec3(1,0,0):(abs(n.y)<0.577350269?vec3(0,1,0):vec3(0,0,1));
 return normalize(cross(n,axis));
}
@end
@cs cache_prepare_cs
@include_block cache_types
@include_block cache_math
layout(binding=0) buffer prepare_physics {CacheRecord physics[];};
layout(binding=1) buffer prepare_collision {CacheRecord collision[];};
layout(binding=2) buffer prepare_settings {CacheRecord settings[];};
layout(binding=3) buffer prepare_control {CacheRecord control[];};
layout(binding=4) buffer prepare_old {CacheRecord old_metadata[];};
layout(binding=7) readonly buffer prepare_parameters {CacheRecord parameters[];};
layout(local_size_x=32) in;
void main() {
 if(gl_GlobalInvocationID.x!=0u)return;
 uvec4 p=parameters[0].data,m=physics[0].data,c=collision[0].data;vec4 s=uintBitsToFloat(settings[0].data);
 uint error=m.z|c.z;
 // Empty-set sorting may only be elided when the device agrees with the hint.
 if((p.w&1u)!=0u&&c.y!=0u)error|=1u;
 if(m.x>p.x||c.x>p.y||c.y>p.z||old_metadata[0].data.x>p.z)error|=1u;
 if(!positive_range(s.x,exp2(-20.0),1024.0)||!nonnegative(s.y,1.0))error|=8192u;
 control[0].data=uvec4(m.x,c.x,c.y,error);
 control[1].data=settings[0].data;control[2].data=p;
}
@end
@program cache_prepare cache_prepare_cs
@cs cache_initialize_cs
@include_block cache_types
@include_block cache_math
layout(binding=0) buffer initialize_contacts {CacheRecord contacts[];};
layout(binding=1) buffer initialize_owners {CacheRecord owners[];};
layout(binding=2) buffer initialize_poses {CacheRecord poses[];};
layout(binding=3) buffer initialize_materials {CacheRecord materials[];};
layout(binding=4) buffer initialize_working {CacheRecord working[];};
layout(binding=5) buffer initialize_edges {CacheRecord edges[];};
layout(binding=6) buffer initialize_errors {CacheRecord errors[];};
layout(binding=7) buffer initialize_control {CacheRecord control[];};
layout(local_size_x=128) in;
uint initialize_contact(uint i) {
 uvec4 key=contacts[4u*i].data;uint n=control[2].data.x,base=11u*i;
 if(key.x>=key.y||key.y>=control[0].data.y||key.w!=0u)return 4u;
 uvec4 a=owners[key.x].data,b=owners[key.y].data;
 if(a.x>=control[0].data.x||b.x>=control[0].data.x||a.x==b.x||a.y==0u||a.z==0u||b.y==0u||b.z==0u)return 4u;
 if(a.w>1u||b.w>1u)return 1024u;
 vec4 qa,qb;vec3 pa=uintBitsToFloat(poses[a.x].data.xyz),pb=uintBitsToFloat(poses[b.x].data.xyz);
 vec3 wa=uintBitsToFloat(contacts[4u*i+1u].data.xyz),wb=uintBitsToFloat(contacts[4u*i+2u].data.xyz);
 vec4 normal=uintBitsToFloat(contacts[4u*i+3u].data),ma=uintBitsToFloat(materials[key.x].data),mb=uintBitsToFloat(materials[key.y].data);
 if(!bound3(pa,exp2(20.0))||!bound3(pb,exp2(20.0))||!bound3(wa,exp2(20.0))||!bound3(wb,exp2(20.0))||!quaternion(poses[n+a.x].data,qa)||!quaternion(poses[n+b.x].data,qb))return 8192u;
 if(!bound3(normal.xyz,1.001)||!finite_bound(normal.w,2048.0)||abs(dot(normal.xyz,normal.xyz)-1.0)>0.0001)return 8192u;
 if(!nonnegative(ma.x,4.0)||!nonnegative(mb.x,4.0)||!nonnegative(ma.y,1.0)||!nonnegative(mb.y,1.0))return 8192u;
 vec3 ra=rotate_vector(vec4(-qa.xyz,qa.w),wa-pa),rb=rotate_vector(vec4(-qb.xyz,qb.w),wb-pb);
 if(!bound3(ra,1024.0)||!bound3(rb,1024.0))return 8192u;
 vec3 nrm=-normalize(normal.xyz);
 working[base].data=uvec4(key.xy,a.z,b.z);
 working[base+1u].data=uvec4(a.x,b.x,a.y,b.y);
 working[base+2u].data=uvec4(floatBitsToUint(ra),a.w);
 working[base+3u].data=uvec4(floatBitsToUint(rb),b.w);
 working[base+4u].data=uvec4(floatBitsToUint(ra),0u);
 working[base+5u].data=uvec4(floatBitsToUint(rb),0u);
 working[base+6u].data=uvec4(floatBitsToUint(nrm),0u);
 working[base+7u].data=uvec4(floatBitsToUint(tangent(nrm)),0u);
 working[base+8u].data=uvec4(0u);working[base+9u].data=uvec4(0u);
 working[base+10u].data=uvec4(floatBitsToUint(vec2(sqrt(ma.x*mb.x),ma.y+mb.y)),0u,0u);
 edges[i].data=uvec4(a.x,b.x,0u,0u);return 0u;
}
void main() {
 uint i=gl_GlobalInvocationID.x;if(i>=control[2].data.z)return;
 uint error=control[0].data.w;
 if(error==0u&&i<control[0].data.z)error=initialize_contact(i);
 errors[i].data=uvec4(0u,0u,0u,error);
}
@end
@program cache_initialize cache_initialize_cs
@cs cache_keys_cs
@include_block cache_types
layout(binding=0) buffer keys_input {CacheRecord input_keys[];};
layout(binding=1) buffer keys_working {CacheRecord working[];};
layout(binding=2) buffer keys_output {CacheRecord output_keys[];};
layout(binding=3) buffer keys_metadata {CacheRecord sort_metadata[];};
layout(binding=4) buffer keys_control {CacheRecord control[];};
layout(binding=7) readonly buffer keys_parameters {CacheRecord parameters[];};
layout(local_size_x=128) in;
void main() {
 uint i=gl_GlobalInvocationID.x;uvec4 c=control[0].data;
 if(i==0u)sort_metadata[0].data=uvec4(c.z,0u,c.w|(parameters[0].data.w==0u?0u:sort_metadata[0].data.z),0u);
 if(i>=control[2].data.z)return;uvec4 outkey=uvec4(0u);
 if(c.w==0u&&i<c.z) {
  if(parameters[0].data.w==0u){uvec4 k=working[11u*i].data;outkey=control[2].data.y<=65536u?uvec4((k.x<<16u)|k.y,k.y,i,1u):uvec4(k.y,k.x,i,1u);}
  else {uvec4 k=input_keys[i].data;outkey=uvec4(k.y,k.x,k.z,1u);}
 }
 output_keys[i].data=outkey;
}
@end
@program cache_keys cache_keys_cs
@block cache_score
float score(uint a,uint b) {
 uint ai=11u*a,bi=11u*b;
 if(any(notEqual(working[ai].data,history[bi].data))||any(notEqual(working[ai+1u].data,history[bi+1u].data)))return -1.0;
 if(working[ai+2u].data.w!=history[bi+2u].data.w||working[ai+3u].data.w!=history[bi+3u].data.w||any(notEqual(working[ai+10u].data,history[bi+10u].data)))return -1.0;
 vec3 n=uintBitsToFloat(working[ai+6u].data.xyz),oldn=uintBitsToFloat(history[bi+6u].data.xyz);
 if(!bound3(oldn,1.001)||abs(dot(oldn,oldn)-1.0)>0.0001||dot(n,oldn)<uintBitsToFloat(control[1].data.y))return -1.0;
 vec3 da=uintBitsToFloat(working[ai+2u].data.xyz)-uintBitsToFloat(history[bi+2u].data.xyz),db=uintBitsToFloat(working[ai+3u].data.xyz)-uintBitsToFloat(history[bi+3u].data.xyz);
 float limit=uintBitsToFloat(control[1].data.x);
 if(!bound3(da,limit)||!bound3(db,limit))return -1.0;
 float a2=dot(da,da),b2=dot(db,db);if(max(a2,b2)>limit*limit)return -1.0;return a2+b2;
}
@end
@cs cache_match_cs
@include_block cache_types
@include_block cache_math
layout(binding=0) buffer match_keys {CacheRecord new_keys[];};
layout(binding=1) buffer match_old_keys {CacheRecord old_keys[];};
layout(binding=2) buffer match_history {CacheRecord history[];};
layout(binding=3) buffer match_working {CacheRecord working[];};
layout(binding=4) buffer match_output {CacheRecord matches[];};
layout(binding=5) buffer match_control {CacheRecord control[];};
layout(binding=6) buffer match_old_metadata {CacheRecord old_metadata[];};
layout(binding=7) buffer match_sort_metadata {CacheRecord sort_metadata[];};
layout(local_size_x=128) in;
uvec2 pair_key(uint i,bool old) {if(old)return old_keys[i].data.xy;
 uvec2 key=new_keys[i].data.xy;
 if(control[2].data.y<=65536u)key.x>>=16u;
 return key;}
bool less_key(uvec2 a,uvec2 b) {return a.x<b.x||(a.x==b.x&&a.y<b.y);}
uvec2 pair_range(uvec2 key,uint count,bool old) {
 uint lo=0u,hi=count;
 while(lo<hi){uint mid=lo+(hi-lo)/2u;if(less_key(pair_key(mid,old),key))lo=mid+1u;else hi=mid;}
 uint first=lo;hi=count;
 while(lo<hi){uint mid=lo+(hi-lo)/2u;if(!less_key(key,pair_key(mid,old)))lo=mid+1u;else hi=mid;}
 return uvec2(first,lo);
}
@include_block cache_score
void main() {
 uint i=gl_GlobalInvocationID.x;if(i>=control[2].data.z)return;
 uint chosen=0xffffffffu,error=control[0].data.w|sort_metadata[0].data.z;float distance=0.0;
 if(error==0u&&i<control[0].data.z) {
  uvec2 key=working[11u*i].data.xy;
  uvec2 nr=pair_range(key,control[0].data.z,false),oldr=pair_range(key,old_metadata[0].data.x,true);
  if(nr.y-nr.x>8u||oldr.y-oldr.x>8u)error=2048u;
  else {
   for(uint j=oldr.x;j<oldr.y;++j){uint index=old_keys[j].data.z;if(index>=old_metadata[0].data.x){error=4u;break;}
    float d=score(i,index);if(d>=0.0&&(chosen==0xffffffffu||d<distance||(d==distance&&index<chosen))){chosen=index;distance=d;}}
   if(chosen!=0xffffffffu)for(uint j=nr.x;j<nr.y;++j){uint candidate=new_keys[j].data.z;if(candidate>=control[0].data.z){error=4u;break;}
    float d=score(candidate,chosen);if(d>=0.0&&(d<distance||(d==distance&&candidate<i))){chosen=0xffffffffu;break;}}
  }
 }
 matches[i].data=uvec4(chosen,floatBitsToUint(distance),0u,error);
}
@end
@program cache_match cache_match_cs
@block cache_transport
uint apply_match(uint i,uint old) {
 uint a=11u*i,b=11u*old;
 vec3 n=uintBitsToFloat(working[a+6u].data.xyz),on=uintBitsToFloat(history[b+6u].data.xyz),ot=uintBitsToFloat(history[b+7u].data.xyz);
 vec3 lambda=uintBitsToFloat(history[b+8u].data.xyz),penalty=uintBitsToFloat(history[b+9u].data.xyz);
 if(!bound3(ot,1.001)||abs(dot(ot,ot)-1.0)>0.0001||abs(dot(on,ot))>0.0001||history[b+7u].data.w>1u||!bound3(lambda,exp2(40.0))||!bound3(penalty,1e10)||any(lessThan(penalty,vec3(0.0))))return 8192u;
 vec3 v=cross(on,n);float c=dot(on,n);
 vec3 t=ot+cross(v,ot)+cross(v,cross(v,ot))/(1.0+c);t=normalize(t-n*dot(n,t));
 if(!bound3(t,1.001))return 8192u;
 working[a+7u].data=uvec4(floatBitsToUint(t),history[b+7u].data.w);
 working[a+8u].data=uvec4(floatBitsToUint(lambda),0u);working[a+9u].data=uvec4(floatBitsToUint(penalty),0u);
 if(history[b+7u].data.w==1u&&working[a+2u].data.w==1u&&working[a+3u].data.w==1u) {
  if(!bound3(uintBitsToFloat(history[b+4u].data.xyz),1024.0)||!bound3(uintBitsToFloat(history[b+5u].data.xyz),1024.0))return 8192u;
  working[a+4u].data=uvec4(history[b+4u].data.xyz,0u);working[a+5u].data=uvec4(history[b+5u].data.xyz,0u);
 }
 return 0u;
}
@end
@cs cache_apply_cs
@include_block cache_types
@include_block cache_math
layout(binding=0) buffer apply_history {CacheRecord history[];};
layout(binding=1) buffer apply_working {CacheRecord working[];};
layout(binding=2) buffer apply_matches {CacheRecord matches[];};
layout(binding=3) buffer apply_errors {CacheRecord errors[];};
layout(binding=4) buffer apply_control {CacheRecord control[];};
layout(local_size_x=128) in;
@include_block cache_transport
void main() {
 uint i=gl_GlobalInvocationID.x;if(i>=control[2].data.z)return;uint error=matches[i].data.w;
 if(error==0u&&i<control[0].data.z&&matches[i].data.x!=0xffffffffu)error=apply_match(i,matches[i].data.x);
 errors[i].data=uvec4(0u,0u,0u,error);matches[i].data.w=error;
}
@end
@program cache_apply cache_apply_cs
@cs cache_reduce_cs
@include_block cache_types
layout(binding=0) buffer reduce_source {CacheRecord source[];};
layout(binding=1) buffer reduce_output {CacheRecord destination[];};
layout(binding=7) readonly buffer reduce_parameters {CacheRecord parameters[];};
layout(local_size_x=128) in;
shared uint flags[128];
void main(){uint i=gl_GlobalInvocationID.x,lane=gl_LocalInvocationID.x;flags[lane]=i<parameters[0].data.x?source[i].data.w:0u;barrier();for(uint stride=64u;stride>0u;stride>>=1u){if(lane<stride)flags[lane]|=flags[lane+stride];barrier();}if(lane==0u)destination[gl_WorkGroupID.x].data=uvec4(0u,0u,0u,flags[0]);}
@end
@program cache_reduce cache_reduce_cs
@block cache_publish_result
void publish_error(uint flags){
 uint error=flags|control[0].data.w|physics[0].data.z;
 control[0].data.w=error;
 physics[0].data.z=error;physics[0].data.y=error==0u?physics[0].data.x:0u;
 graph[0].data=uvec4(control[0].data.x,error==0u?control[0].data.z:0u,error,physics[0].data.w);
}
@end
@cs cache_publish_cs
@include_block cache_types
layout(binding=0) buffer publish_root {CacheRecord root[];};
layout(binding=1) buffer publish_control {CacheRecord control[];};
layout(binding=2) buffer publish_physics {CacheRecord physics[];};
layout(binding=3) buffer publish_graph {CacheRecord graph[];};
layout(local_size_x=32) in;
@include_block cache_publish_result
void main(){if(gl_GlobalInvocationID.x==0u)publish_error(root[0].data.w);}
@end
@program cache_publish cache_publish_cs
@cs cache_commit_cs
@include_block cache_types
layout(binding=0) buffer commit_working {CacheRecord working[];};
layout(binding=1) buffer commit_sorted {CacheRecord sorted_keys[];};
layout(binding=2) buffer commit_history {CacheRecord history[];};
layout(binding=3) buffer commit_keys {CacheRecord history_keys[];};
layout(binding=4) buffer commit_old_metadata {CacheRecord old_metadata[];};
layout(binding=5) buffer commit_control {CacheRecord control[];};
layout(binding=6) buffer commit_physics {CacheRecord physics[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;uvec4 c=control[0].data;if(physics[0].data.z!=0u||c.w!=0u)return;if(i==0u)old_metadata[0].data=uvec4(c.z,0u,0u,0u);if(i>=control[2].data.z)return;
 if(i<c.z)for(uint k=0u;k<11u;++k)history[11u*i+k].data=working[11u*i+k].data;
 if((control[2].data.w&2u)!=0u){history_keys[i].data=sorted_keys[i].data;return;}
 if(i>=c.z)return;
 uvec4 key=sorted_keys[i].data;
 if(control[2].data.y<=65536u)key.x>>=16u;
 history_keys[i].data=key;}
@end
@program cache_commit cache_commit_cs

// For bounded contact sets each contact has a link and each bucket a head.
// Zero is the empty link. Full proxy IDs resolve collisions; generation,
// geometry and material acceptance are checked by the common score function.
@block cache_pair_bucket
uint pair_bucket(uvec2 key,uint capacity){
 uint hash=key.x*0x9e3779b9u+key.y;
 hash^=hash>>16u;hash*=0x7feb352du;hash^=hash>>15u;
 return hash%capacity;
}
@end
@cs cache_index_build_cs
@include_block cache_types
@include_block cache_pair_bucket
struct PairLink {uint head;uint next_link;uint pad0;uint pad1;};
layout(binding=0) readonly buffer index_working {CacheRecord working[];};
layout(binding=1) buffer index_links {PairLink links[];};
layout(binding=2) readonly buffer index_control {CacheRecord control[];};
layout(local_size_x=128) in;
void main(){
 uint i=gl_GlobalInvocationID.x;
 if(control[0].data.w!=0u||i>=control[0].data.z)return;
 uint bucket=pair_bucket(working[11u*i].data.xy,control[2].data.z);
 links[i].next_link=atomicExchange(links[bucket].head,i+1u);
}
@end
@program cache_index_build cache_index_build_cs

@cs cache_index_match_cs
@include_block cache_types
@include_block cache_math
@include_block cache_pair_bucket
layout(binding=0) readonly buffer indexed_links {CacheRecord links[];};
layout(binding=1) readonly buffer indexed_old_links {CacheRecord old_links[];};
layout(binding=2) readonly buffer indexed_history {CacheRecord history[];};
layout(binding=3) buffer indexed_working {CacheRecord working[];};
layout(binding=4) buffer indexed_matches {CacheRecord matches[];};
layout(binding=5) readonly buffer indexed_control {CacheRecord control[];};
layout(binding=6) readonly buffer indexed_old_meta {CacheRecord old_metadata[];};
@include_block cache_score
@include_block cache_transport
layout(local_size_x=128) in;
void main(){
 uint i=gl_GlobalInvocationID.x,capacity=control[2].data.z;
 if(i>=capacity)return;
 uint chosen=0xffffffffu,error=control[0].data.w;float distance=0.0;
 if(error==0u&&i<control[0].data.z){
  uvec2 pair=working[11u*i].data.xy;
  uint bucket=pair_bucket(pair,capacity),old_count=0u,new_count=0u;
  // Bucket insertion order may vary. Minimize (score,index) just as in the
  // stable sorted path, then test every contender for that same history slot.
  uint link=old_metadata[0].data.x==0u?0u:old_links[bucket].data.x;
  while(link!=0u){
   uint j=link-1u;link=old_links[j].data.y;
   if(any(notEqual(pair,history[11u*j].data.xy)))continue;
   if(++old_count>8u){error=2048u;break;}
   float d=score(i,j);
   if(d>=0.0&&(chosen==0xffffffffu||d<distance||(d==distance&&j<chosen))){chosen=j;distance=d;}
  }
  link=links[bucket].data.x;
  bool lost=false;
  while(link!=0u&&error==0u){
   uint j=link-1u;link=links[j].data.y;
   if(any(notEqual(pair,working[11u*j].data.xy)))continue;
   if(++new_count>8u){error=2048u;break;}
   if(chosen!=0xffffffffu&&!lost&&j!=i){
    float d=score(j,chosen);
    lost=d>=0.0&&(d<distance||(d==distance&&j<i));
   }
  }
  if(lost||error!=0u)chosen=0xffffffffu;
  if(error!=0u)distance=0.0;
 }
 // Matching reads current records 0,1,2,3,6,10. Transport writes only
 // records 4,5,7,8,9 of this invocation, so other lanes can still score it.
 if(chosen!=0xffffffffu&&error==0u)error=apply_match(i,chosen);
 matches[i].data=uvec4(chosen,floatBitsToUint(distance),0u,error);
}
@end
@program cache_index_match cache_index_match_cs

@cs cache_index_publish_cs
@include_block cache_types
layout(binding=0) readonly buffer index_errors {CacheRecord errors[];};
layout(binding=1) buffer index_publish_control {CacheRecord control[];};
layout(binding=2) buffer index_publish_physics {CacheRecord physics[];};
layout(binding=3) buffer index_publish_graph {CacheRecord graph[];};
layout(binding=4) buffer index_clear {CacheRecord links[];};
layout(binding=7) readonly buffer index_publish_parameters {CacheRecord parameters[];};
@include_block cache_publish_result
layout(local_size_x=128) in;
shared uint flags[128];
void main(){
 uint lane=gl_LocalInvocationID.x,combined=0u;
 for(uint i=lane;i<parameters[0].data.z;i+=128u){
  combined|=errors[i].data.w;
  if((parameters[0].data.w&1u)==0u)links[i].data=uvec4(0u);
 }
 flags[lane]=combined;barrier();
 for(uint stride=64u;stride>0u;stride/=2u){if(lane<stride)flags[lane]|=flags[lane+stride];barrier();}
 if(lane==0u)publish_error(flags[0]);
}
@end
@program cache_index_publish cache_index_publish_cs

// No contact records are read. cache_prepare validates the empty assertion first.
@cs cache_empty_cs
@include_block cache_types
layout(binding=0) buffer empty_keys {CacheRecord keys[];};
layout(binding=1) buffer empty_matches {CacheRecord matches[];};
layout(binding=2) buffer empty_errors {CacheRecord errors[];};
layout(binding=3) buffer empty_control {CacheRecord control[];};
layout(binding=4) buffer empty_physics {CacheRecord physics[];};
layout(binding=5) buffer empty_graph {CacheRecord graph[];};
layout(binding=6) buffer empty_sort {CacheRecord sort_metadata[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;uvec4 c=control[0].data;
 if(i==0u){uvec4 m=physics[0].data;m.y=c.w==0u?m.x:0u;m.z=c.w;physics[0].data=m;
  graph[0].data=uvec4(c.x,0u,c.w,m.w);sort_metadata[0].data=uvec4(c.z,0u,c.w,0u);}
 if(i>=control[2].data.z)return;
 keys[i].data=uvec4(0u);matches[i].data=uvec4(0xffffffffu,0u,0u,c.w);
 errors[i].data=uvec4(0u,0u,0u,c.w);
}
@end
@program cache_empty cache_empty_cs
