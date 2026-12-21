@block dem_history_types
struct DemHistoryRecord {uvec4 data;};
struct DemHistoryAtomic {uint count;uint valid;uint flags;uint reserved_word;};
@end
@block dem_history_hash
uint history_hash(uvec4 a,uvec4 b,uvec4 c){uint h=2166136261u;for(int k=0;k<4;++k)h=(h^a[k])*16777619u;for(int k=0;k<4;++k)h=(h^b[k])*16777619u;h=(h^c.x)*16777619u;return h;}
@end
@cs dem_history_prepare_cs
@include_block dem_history_types
layout(binding=0) readonly buffer dh_prepare_meta {DemHistoryRecord metadata[];};
layout(binding=1) readonly buffer dh_prepare_old {DemHistoryRecord previous_meta[];};
layout(binding=2) buffer dh_prepare_control {DemHistoryRecord control[];};
layout(binding=3) buffer dh_prepare_errors {DemHistoryRecord errors[];};
layout(binding=7) readonly buffer dh_prepare_params {DemHistoryRecord parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 m=metadata[0].data,p=parameters[0].data;uint old=previous_meta[0].data.x,error=m.z;if(m.x!=p.x||m.y>p.x||old>p.x)error|=1u;control[0].data=uvec4(min(m.y,p.x),min(old,p.x),error,p.y);errors[0].data=uvec4(0u,0u,error,0u);}
@end
@program dem_history_prepare dem_history_prepare_cs
@cs dem_history_keys_cs
@include_block dem_history_types
@include_block dem_history_hash
layout(binding=0) readonly buffer dh_keys_input {DemHistoryRecord input_keys[];};
layout(binding=1) readonly buffer dh_keys_control {DemHistoryRecord control[];};
layout(binding=2) buffer dh_keys_output {DemHistoryRecord sort_keys[];};
layout(binding=3) buffer dh_keys_errors {DemHistoryAtomic errors[];};
layout(binding=7) readonly buffer dh_keys_params {DemHistoryRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=parameters[0].data.x)return;sort_keys[i].data=uvec4(0xffffffffu,i,0u,0u);if(i>=control[0].data.x||control[0].data.z!=0u)return;
 uvec4 a=input_keys[3u*i].data,b=input_keys[3u*i+1u].data,c=input_keys[3u*i+2u].data;uint absent=0xffffffffu;
 bool valid=a.y!=0u&&a.z<=2u&&b.x!=0u&&c.x<=1u&&all(equal(c.yzw,uvec3(0u)));
 if(a.z==0u)valid=valid&&a.x<a.w&&all(equal(b.yzw,uvec3(absent)))&&c.x==0u;
 if(a.z==1u)valid=valid&&b.z==absent&&b.w==absent&&c.x==0u;
 if(a.z==2u)valid=valid&&b.y<absent&&(b.z==absent||b.y<b.z)&&(b.w==absent||b.z<b.w)&&(b.w!=absent||c.x==0u);
 if(!valid){atomicOr(errors[0].flags,4u);return;}sort_keys[i].data=uvec4(history_hash(a,b,c),i,0u,0u);
}
@end
@program dem_history_keys dem_history_keys_cs
@cs dem_history_control_cs
@include_block dem_history_types
layout(binding=0) buffer dh_control_control {DemHistoryRecord control[];};
layout(binding=1) readonly buffer dh_control_errors {DemHistoryRecord errors[];};
layout(binding=2) buffer dh_control_sort {DemHistoryRecord sort_meta[];};
layout(binding=7) readonly buffer dh_control_params {DemHistoryRecord parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;control[0].data.z=errors[0].data.z;sort_meta[0].data=uvec4(control[0].data.x,0u,control[0].data.z,0u);}
@end
@program dem_history_control dem_history_control_cs
@cs dem_history_match_cs
@include_block dem_history_types
layout(binding=0) readonly buffer dh_match_new {DemHistoryRecord input_keys[];};
layout(binding=1) readonly buffer dh_match_sorted {DemHistoryRecord sorted_keys[];};
layout(binding=2) readonly buffer dh_match_old {DemHistoryRecord previous_keys[];};
layout(binding=3) readonly buffer dh_match_old_sorted {DemHistoryRecord previous_sorted[];};
layout(binding=4) readonly buffer dh_match_control {DemHistoryRecord control[];};
layout(binding=5) buffer dh_match_matches {DemHistoryRecord matches[];};
layout(binding=6) buffer dh_match_errors {DemHistoryAtomic errors[];};
layout(binding=7) readonly buffer dh_match_params {DemHistoryRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint at=gl_GlobalInvocationID.x;if(at>=parameters[0].data.x)return;matches[at].data=uvec4(0xffffffffu,0u,0u,0u);if(at>=control[0].data.x||control[0].data.z!=0u)return;
 // Write matches by sorted position, gathered back to contact order later.
 uint hash=sorted_keys[at].data.x,i=sorted_keys[at].data.y,n=control[0].data.x,visits=0u,budget=control[0].data.w;
 uvec4 a=input_keys[3u*i].data,b=input_keys[3u*i+1u].data,c=input_keys[3u*i+2u].data;
 uint lo=0u,hi=at;while(lo<hi){uint m=lo+(hi-lo)/2u;if(sorted_keys[m].data.x<hash)lo=m+1u;else hi=m;}
 for(uint k=lo;k<at;++k){if(visits>=budget){atomicOr(errors[0].flags,128u);return;}++visits;uint j=sorted_keys[k].data.y;
  if(all(equal(a,input_keys[3u*j].data))&&all(equal(b,input_keys[3u*j+1u].data))&&all(equal(c,input_keys[3u*j+2u].data))){atomicOr(errors[0].flags,4u);return;}}
 lo=0u;hi=control[0].data.y;while(lo<hi){uint m=lo+(hi-lo)/2u;if(previous_sorted[m].data.x<hash)lo=m+1u;else hi=m;}
 for(uint k=lo;k<control[0].data.y;++k){if(previous_sorted[k].data.x!=hash)break;if(visits>=budget){atomicOr(errors[0].flags,128u);return;}++visits;uint j=previous_sorted[k].data.y;
  if(all(equal(a,previous_keys[3u*j].data))&&all(equal(b,previous_keys[3u*j+1u].data))&&all(equal(c,previous_keys[3u*j+2u].data))){matches[at].data.x=j;break;}}
}
@end
@program dem_history_match dem_history_match_cs
@cs dem_history_finish_cs
@include_block dem_history_types
layout(binding=0) buffer dh_finish_control {DemHistoryRecord control[];};
layout(binding=1) readonly buffer dh_finish_errors {DemHistoryRecord errors[];};
layout(binding=2) readonly buffer dh_finish_sort {DemHistoryRecord sort_meta[];};
layout(binding=3) buffer dh_finish_meta {DemHistoryRecord metadata[];};
layout(binding=7) readonly buffer dh_finish_params {DemHistoryRecord parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uint flags=errors[0].data.z|sort_meta[0].data.z;control[0].data.z=flags;metadata[0].data.z|=flags;if(flags!=0u)metadata[0].data.y=0u;}
@end
@program dem_history_finish dem_history_finish_cs
@cs dem_history_gather_cs
@include_block dem_history_types
layout(binding=0) readonly buffer dh_gather_matches {DemHistoryRecord matches[];};
layout(binding=1) readonly buffer dh_gather_previous {DemHistoryRecord previous_history[];};
layout(binding=2) readonly buffer dh_gather_control {DemHistoryRecord control[];};
layout(binding=3) buffer dh_gather_working {DemHistoryRecord working[];};
layout(binding=4) readonly buffer dh_gather_sorted {DemHistoryRecord sorted_keys[];};
layout(binding=7) readonly buffer dh_gather_params {DemHistoryRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint at=gl_GlobalInvocationID.x;if(at>=parameters[0].data.x)return;
 if(control[0].data.z!=0u||at>=control[0].data.x){working[2u*at].data=uvec4(0u);working[2u*at+1u].data=uvec4(0u);return;}
 uint i=sorted_keys[at].data.y,j=matches[at].data.x;working[2u*i].data=j==0xffffffffu?uvec4(0u):previous_history[2u*j].data;working[2u*i+1u].data=j==0xffffffffu?uvec4(0u):previous_history[2u*j+1u].data;
}
@end
@program dem_history_gather dem_history_gather_cs
@cs dem_history_validate_cs
@include_block dem_history_types
layout(binding=0) readonly buffer dh_validate_working {DemHistoryRecord working[];};
layout(binding=1) readonly buffer dh_validate_control {DemHistoryRecord control[];};
layout(binding=2) readonly buffer dh_validate_meta {DemHistoryRecord metadata[];};
layout(binding=3) buffer dh_validate_errors {DemHistoryAtomic errors[];};
layout(binding=7) readonly buffer dh_validate_params {DemHistoryRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;uvec4 m=metadata[0].data,c=control[0].data;
 if(i==0u&&(m.x!=parameters[0].data.x||(m.z==0u&&m.y!=c.x)))atomicOr(errors[0].flags,1u);
 if(i>=c.x||c.z!=0u||m.z!=0u)return;uvec4 h=working[2u*i].data;uint error=0u;
 if(h.w>1u)error=4194304u;
 if(h.w==1u){uvec4 d=working[2u*i+1u].data;vec3 n=uintBitsToFloat(h.xyz),v=uintBitsToFloat(d.xyz);
  if(any(greaterThan(h.xyz&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)))||any(greaterThan(d.xyz&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)))||abs(dot(n,n)-1.0)>1e-4||abs(dot(n,v))>1e-5*(1.0+length(v)))error=4194304u;
 }if(error!=0u)atomicOr(errors[0].flags,error);
}
@end
@program dem_history_validate dem_history_validate_cs
@cs dem_history_commit_gate_cs
@include_block dem_history_types
layout(binding=0) buffer dh_gate_control {DemHistoryRecord control[];};
layout(binding=1) readonly buffer dh_gate_errors {DemHistoryRecord errors[];};
layout(binding=2) buffer dh_gate_meta {DemHistoryRecord metadata[];};
layout(binding=7) readonly buffer dh_gate_params {DemHistoryRecord parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uint flags=metadata[0].data.z|errors[0].data.z|control[0].data.z;control[0].data.z=flags;metadata[0].data.z=flags;if(flags!=0u)metadata[0].data.y=0u;}
@end
@program dem_history_commit_gate dem_history_commit_gate_cs
@cs dem_history_publish_cs
@include_block dem_history_types
layout(binding=0) readonly buffer dh_publish_keys {DemHistoryRecord input_keys[];};
layout(binding=1) readonly buffer dh_publish_sorted {DemHistoryRecord sorted_keys[];};
layout(binding=2) readonly buffer dh_publish_working {DemHistoryRecord working[];};
layout(binding=3) readonly buffer dh_publish_control {DemHistoryRecord control[];};
layout(binding=4) buffer dh_publish_old_keys {DemHistoryRecord previous_keys[];};
layout(binding=5) buffer dh_publish_old_sorted {DemHistoryRecord previous_sorted[];};
layout(binding=6) buffer dh_publish_old_history {DemHistoryRecord previous_history[];};
layout(binding=7) readonly buffer dh_publish_params {DemHistoryRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=parameters[0].data.x||control[0].data.z!=0u)return;
 for(uint k=0u;k<3u;++k)previous_keys[3u*i+k].data=i<control[0].data.x?input_keys[3u*i+k].data:uvec4(0u);
 for(uint k=0u;k<2u;++k)previous_history[2u*i+k].data=i<control[0].data.x?working[2u*i+k].data:uvec4(0u);
 previous_sorted[i].data=i<control[0].data.x?sorted_keys[i].data:uvec4(0u);
}
@end
@program dem_history_publish dem_history_publish_cs
@cs dem_history_publish_count_cs
@include_block dem_history_types
layout(binding=0) readonly buffer dh_count_control {DemHistoryRecord control[];};
layout(binding=1) buffer dh_count_old_meta {DemHistoryRecord previous_meta[];};
layout(binding=7) readonly buffer dh_count_params {DemHistoryRecord parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u&&control[0].data.z==0u)previous_meta[0].data=uvec4(control[0].data.x,0u,0u,0u);}
@end
@program dem_history_publish_count dem_history_publish_count_cs
