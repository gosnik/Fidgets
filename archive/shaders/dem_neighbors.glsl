@block dem_neighbor_types
struct DemNeighborRecord {uvec4 data;};
struct DemNeighborAtomic {uint radius;uint unused_word;uint flags;uint reserved_word;};
@end
@block dem_neighbor_hash
uint cell_hash(ivec3 cell){uvec3 c=uvec3(cell);return ((c.x*73856093u)^(c.y*19349663u)^(c.z*83492791u))&0x7fffffffu;}
@end
@cs dem_neighbor_prepare_cs
@include_block dem_neighbor_types
layout(binding=0) readonly buffer dn_prepare_meta {DemNeighborRecord metadata[];};
layout(binding=1) buffer dn_prepare_control {DemNeighborRecord control[];};
layout(binding=2) buffer dn_prepare_errors {DemNeighborRecord errors[];};
layout(binding=7) readonly buffer dn_prepare_params {DemNeighborRecord parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 m=metadata[0].data;uint error=m.z;if(m.x>parameters[0].data.x)error|=1u;control[0].data=uvec4(min(m.x,parameters[0].data.x),0u,error,0u);errors[0].data=uvec4(0u,0u,error,0u);}
@end
@program dem_neighbor_prepare dem_neighbor_prepare_cs
@cs dem_neighbor_validate_cs
@include_block dem_neighbor_types
layout(binding=0) readonly buffer dn_validate_spheres {DemNeighborRecord spheres[];};
layout(binding=1) readonly buffer dn_validate_ids {DemNeighborRecord identities[];};
layout(binding=2) readonly buffer dn_validate_control {DemNeighborRecord control[];};
layout(binding=3) buffer dn_validate_errors {DemNeighborAtomic errors[];};
layout(binding=7) readonly buffer dn_validate_params {DemNeighborRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=control[0].data.x||control[0].data.z!=0u)return;
 uvec4 id=identities[i].data;if(id.y==0u)return;
 uvec4 s=spheres[i].data;bool valid=id.y==1u&&id.x!=0u;
 for(int k=0;k<3;++k)valid=valid&&((s[k]&0x7fffffffu)<=floatBitsToUint(1024.0));
 valid=valid&&s.w>=floatBitsToUint(0.00001)&&s.w<=floatBitsToUint(100.0);
 if(!valid){atomicOr(errors[0].flags,4194304u);return;}
 atomicMax(errors[0].radius,s.w);
}
@end
@program dem_neighbor_validate dem_neighbor_validate_cs
@cs dem_neighbor_control_cs
@include_block dem_neighbor_types
layout(binding=0) buffer dn_control_control {DemNeighborRecord control[];};
layout(binding=1) readonly buffer dn_control_errors {DemNeighborRecord errors[];};
layout(binding=2) buffer dn_control_sort {DemNeighborRecord sort_meta[];};
layout(binding=3) buffer dn_control_scan {DemNeighborRecord scan_meta[];};
layout(binding=7) readonly buffer dn_control_params {DemNeighborRecord parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 e=errors[0].data;uint width=floatBitsToUint(1.0);if(e.x!=0u){uint diameter=floatBitsToUint(2.0*uintBitsToFloat(e.x));width=(diameter+0x007fffffu)&0xff800000u;}
 control[0].data.y=width;control[0].data.z=e.z;
 sort_meta[0].data=uvec4(control[0].data.x,0u,e.z,0u);scan_meta[0].data=sort_meta[0].data;
}
@end
@program dem_neighbor_control dem_neighbor_control_cs
@cs dem_neighbor_keys_cs
@include_block dem_neighbor_types
@include_block dem_neighbor_hash
layout(binding=0) readonly buffer dn_keys_spheres {DemNeighborRecord spheres[];};
layout(binding=1) readonly buffer dn_keys_ids {DemNeighborRecord identities[];};
layout(binding=2) readonly buffer dn_keys_control {DemNeighborRecord control[];};
layout(binding=3) buffer dn_keys_keys {DemNeighborRecord keys[];};
layout(binding=4) buffer dn_keys_cells {DemNeighborRecord cells[];};
layout(binding=7) readonly buffer dn_keys_params {DemNeighborRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=parameters[0].data.x)return;keys[i].data=uvec4(0xffffffffu,i,0u,0u);cells[i].data=uvec4(0u);
 if(i>=control[0].data.x||control[0].data.z!=0u||identities[i].data.y==0u)return;
 // A power-of-two width makes scaling exact in FP32, avoiding division-rounding
 // gaps between neighbouring cells at small radii and large world coordinates.
 ivec3 cell=ivec3(floor(uintBitsToFloat(spheres[i].data.xyz)/uintBitsToFloat(control[0].data.y)));
 cells[i].data=uvec4(uvec3(cell),identities[i].data.x);keys[i].data=uvec4(cell_hash(cell),i,0u,0u);
}
@end
@program dem_neighbor_keys dem_neighbor_keys_cs
@block dem_neighbor_query
bool filter_pair(uvec4 a,uvec4 b){if(a.z!=0u&&a.z==b.z)return (a.z&0x80000000u)==0u;return (a.x&b.y)!=0u&&(b.x&a.y)!=0u;}
uvec2 query(uint i){
 if(i>=control[0].data.x||control[0].data.z!=0u||cells[i].data.w==0u)return uvec2(0u);
 ivec3 origin=ivec3(cells[i].data.xyz);uint count=0u,visits=0u,n=control[0].data.x;
 vec4 a=uintBitsToFloat(spheres[i].data);
 for(int z=-1;z<=1;++z)for(int y=-1;y<=1;++y)for(int x=-1;x<=1;++x){
  ivec3 cell=origin+ivec3(x,y,z);uint hash=cell_hash(cell),lo=0u,hi=n;
  while(lo<hi){uint m=lo+(hi-lo)/2u;if(sorted_keys[m].data.x<hash)lo=m+1u;else hi=m;}
  for(uint k=lo;k<n;++k){if(sorted_keys[k].data.x!=hash)break;
   if(visits>=parameters[0].data.z)return uvec2(count,128u);++visits;
   uint j=sorted_keys[k].data.y;if(j<=i||any(notEqual(ivec3(cells[j].data.xyz),cell)))continue;
   if(!filter_pair(filters[i].data,filters[j].data))continue;
   vec4 b=uintBitsToFloat(spheres[j].data);vec3 delta=a.xyz-b.xyz;float radius=a.w+b.w;
   // Use the same rounded distance as contact geometry. Squared-distance
   // comparison alone can admit a pair whose computed overlap is exactly zero.
   if(length(delta)>=radius)continue;
   emit_pair(i,j,count);++count;
  }
 }
 return uvec2(count,0u);
}
@end
@cs dem_neighbor_count_cs
@include_block dem_neighbor_types
@include_block dem_neighbor_hash
layout(binding=0) readonly buffer dn_count_spheres {DemNeighborRecord spheres[];};
layout(binding=1) readonly buffer dn_count_filters {DemNeighborRecord filters[];};
layout(binding=2) readonly buffer dn_count_cells {DemNeighborRecord cells[];};
layout(binding=3) readonly buffer dn_count_sorted {DemNeighborRecord sorted_keys[];};
layout(binding=4) readonly buffer dn_count_control {DemNeighborRecord control[];};
layout(binding=7) readonly buffer dn_count_params {DemNeighborRecord parameters[];};
layout(local_size_x=128) in;
layout(binding=5) buffer dn_count_counts {DemNeighborRecord counts[];};
layout(binding=6) buffer dn_count_errors {DemNeighborAtomic errors[];};
void emit_pair(uint i,uint j,uint ordinal){}
@include_block dem_neighbor_query
void main(){uint i=gl_GlobalInvocationID.x;if(i>=parameters[0].data.x)return;uvec2 result=query(i);counts[i].data=uvec4(0u,0u,result.x,0u);if(result.y!=0u)atomicOr(errors[0].flags,result.y);}
@end
@program dem_neighbor_count dem_neighbor_count_cs
@cs dem_neighbor_scatter_cs
@include_block dem_neighbor_types
@include_block dem_neighbor_hash
layout(binding=0) readonly buffer dn_scatter_spheres {DemNeighborRecord spheres[];};
layout(binding=1) readonly buffer dn_scatter_filters {DemNeighborRecord filters[];};
layout(binding=2) readonly buffer dn_scatter_cells {DemNeighborRecord cells[];};
layout(binding=3) readonly buffer dn_scatter_sorted {DemNeighborRecord sorted_keys[];};
layout(binding=4) readonly buffer dn_scatter_control {DemNeighborRecord control[];};
layout(binding=7) readonly buffer dn_scatter_params {DemNeighborRecord parameters[];};
layout(local_size_x=128) in;
layout(binding=5) readonly buffer dn_scatter_offsets {DemNeighborRecord offsets[];};
layout(binding=6) buffer dn_scatter_pairs {DemNeighborRecord pairs[];};
void emit_pair(uint i,uint j,uint ordinal){uint dst=offsets[i].data.x+ordinal;if(dst<parameters[0].data.y)pairs[dst].data=uvec4(i,j,cells[i].data.w,cells[j].data.w);}
@include_block dem_neighbor_query
void main(){uint i=gl_GlobalInvocationID.x;if(i>=parameters[0].data.x)return;query(i);}
@end
@program dem_neighbor_scatter dem_neighbor_scatter_cs
@cs dem_neighbor_finish_cs
@include_block dem_neighbor_types
layout(binding=0) buffer dn_finish_control {DemNeighborRecord control[];};
layout(binding=1) readonly buffer dn_finish_errors {DemNeighborRecord errors[];};
layout(binding=2) readonly buffer dn_finish_sort {DemNeighborRecord sort_meta[];};
layout(binding=3) readonly buffer dn_finish_scan {DemNeighborRecord scan_meta[];};
layout(binding=4) buffer dn_finish_meta {DemNeighborRecord metadata[];};
layout(binding=5) buffer dn_finish_diag {DemNeighborRecord diagnostics[];};
layout(binding=7) readonly buffer dn_finish_params {DemNeighborRecord parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uint error=errors[0].data.z|sort_meta[0].data.z|scan_meta[0].data.z;uint total=scan_meta[0].data.y;
 uint required=error==0u?total:0u;if(total>parameters[0].data.y)error|=512u;
 metadata[0].data.y=error==0u?total:0u;metadata[0].data.z=error;control[0].data.z=error;
 diagnostics[0].data=uvec4(control[0].data.y,required,error,parameters[0].data.z);
}
@end
@program dem_neighbor_finish dem_neighbor_finish_cs
