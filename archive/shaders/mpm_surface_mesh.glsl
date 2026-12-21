@block mesh_types
struct MeshRecord{uvec4 data;};
struct MeshAtomic{uint count;uint valid;uint error;uint opaque;};
bool mesh_finite(float v){return (floatBitsToUint(v)&0x7f800000u)!=0x7f800000u;}
bool mesh_finite3(vec3 v){return mesh_finite(v.x)&&mesh_finite(v.y)&&mesh_finite(v.z);}
@end
@cs msm_begin_cs
@include_block mesh_types
layout(binding=0) buffer msmb_metadata{MeshRecord metadata[];};
layout(binding=1) readonly buffer msmb_settings{MeshRecord settings[];};
layout(binding=2) buffer msmb_field_metadata{MeshRecord field_metadata[];};
layout(binding=3) readonly buffer msmb_geometry{MeshRecord geometry[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 d=settings[0].data,f=field_metadata[0].data;uint n=d.x*d.y*d.z,error=f.z;
 vec4 origin=uintBitsToFloat(geometry[0].data);
 if(any(notEqual(d.xyz,geometry[1].data.xyz))||(f.z==0u&&(f.x!=n||f.y!=n))||!mesh_finite3(origin.xyz)||!mesh_finite(origin.w)||origin.w<=0.0)error|=16777216u;
 metadata[0].data=uvec4(d.w,0u,error,0u);}
@end
@program msm_begin msm_begin_cs
@cs msm_extract_cs
@include_block mesh_types
layout(binding=0) buffer msme_field{MeshRecord field[];};
layout(binding=1) readonly buffer msme_geometry{MeshRecord geometry[];};
layout(binding=2) readonly buffer msme_settings{MeshRecord settings[];};
layout(binding=3) buffer msme_triangles{MeshRecord triangles[];};
layout(binding=4) buffer msme_flags{MeshRecord flags[];};
layout(binding=5) buffer msme_metadata{MeshAtomic metadata[];};
layout(local_size_x=128) in;
void main(){uint id=gl_GlobalInvocationID.x;if(id>=uint(flags.length())/2u)return;uint first=2u*id;
 flags[first].data=uvec4(0u);flags[first+1u].data=uvec4(0u);
 for(uint j=0u;j<12u;++j)triangles[6u*first+j].data=uvec4(0u);
 if(metadata[0].error!=0u)return;
 uvec3 dims=settings[0].data.xyz,extent=dims-1u;uint cell=id/6u,tet=id%6u;
 uvec3 coord=uvec3(cell%extent.x,(cell/extent.x)%extent.y,cell/(extent.x*extent.y));
 const uvec4 tetra[6]=uvec4[6](uvec4(0,1,3,7),uvec4(0,3,2,7),uvec4(0,2,6,7),uvec4(0,6,4,7),uvec4(0,4,5,7),uvec4(0,5,1,7));
 vec4 origin=uintBitsToFloat(geometry[0].data);float iso=uintBitsToFloat(settings[1].data.x);
 vec3 p[4],g[4];float value[4];uint node_id[4],inside[4],outside[4],ni=0u,no=0u;
 for(uint k=0u;k<4u;++k){uint corner=tetra[tet][k];uvec3 node=coord+uvec3(corner&1u,(corner>>1u)&1u,(corner>>2u)&1u);
  uint index=node.x+dims.x*(node.y+dims.y*node.z);node_id[k]=index;vec4 sample_value=uintBitsToFloat(field[index].data);
  p[k]=origin.xyz+origin.w*vec3(node);g[k]=sample_value.yzw;value[k]=sample_value.x;
  if(!mesh_finite3(p[k])||!mesh_finite3(g[k])||!mesh_finite(value[k])){flags[first].data=uvec4(0u,0u,16777216u,0u);return;}
  if(value[k]>=iso)inside[ni++]=k;else outside[no++]=k;
 }
 if(ni==0u||ni==4u)return;
 vec3 outward=vec3(0);for(uint k=0u;k<no;++k)outward+=p[outside[k]]/float(no);for(uint k=0u;k<ni;++k)outward-=p[inside[k]]/float(ni);
 uvec2 edges[4];uint intersections=ni==2u?4u:3u;
 if(ni==2u){edges[0]=uvec2(inside[0],outside[0]);edges[1]=uvec2(inside[0],outside[1]);edges[2]=uvec2(inside[1],outside[0]);edges[3]=uvec2(inside[1],outside[1]);}
 else for(uint k=0u;k<3u;++k)edges[k]=ni==1u?uvec2(inside[0],outside[k]):uvec2(outside[0],inside[k]);
 vec3 v[4],normal_value[4];
 for(uint k=0u;k<intersections;++k){uint a=edges[k].x,b=edges[k].y;
  // Every cell evaluates a shared edge in the same global endpoint order.
  if(node_id[a]>node_id[b]){uint swap_index=a;a=b;b=swap_index;}
  float numerator=iso-value[a],denominator=value[b]-value[a];
  if(!mesh_finite(numerator)||!mesh_finite(denominator)||denominator==0.0){flags[first].data=uvec4(0u,0u,16777216u,0u);return;}
  float t=clamp(numerator/denominator,0.0,1.0);
  v[k]=mix(p[a],p[b],t);normal_value[k]=-mix(g[a],g[b],t);
  if(!mesh_finite3(v[k])||!mesh_finite3(normal_value[k])){flags[first].data=uvec4(0u,0u,16777216u,0u);return;}
 }
 for(uint k=0u;k<(ni==2u?2u:1u);++k){uvec3 indices=k==0u?uvec3(0,1,2):uvec3(1,3,2);
  vec3 face=cross(v[indices.y]-v[indices.x],v[indices.z]-v[indices.x]);float area2=dot(face,face);
  if(!mesh_finite(area2)){flags[first].data=uvec4(0u,0u,16777216u,0u);return;}if(area2==0.0)continue;
  if(dot(face,outward)<0.0){uint swap_index=indices.y;indices.y=indices.z;indices.z=swap_index;face=-face;}
  face/=sqrt(area2);
  for(uint j=0u;j<3u;++j){uint vertex=indices[j];vec3 n=normal_value[vertex];float length2=dot(n,n);
   if(!mesh_finite(length2)){flags[first].data=uvec4(0u,0u,16777216u,0u);return;}n=length2>0.0?n/sqrt(length2):face;
   triangles[6u*(first+k)+2u*j].data=floatBitsToUint(vec4(v[vertex],1));
   triangles[6u*(first+k)+2u*j+1u].data=floatBitsToUint(vec4(n,0));
  }
  flags[first+k].data=uvec4(first+k,0u,0u,1u);
 }
}
@end
@program msm_extract msm_extract_cs
@cs msm_errors_cs
@include_block mesh_types
layout(binding=0) buffer msmerr_flags{MeshRecord flags[];};
layout(binding=1) buffer msmerr_metadata{MeshAtomic metadata[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<uint(flags.length())&&flags[i].data.z!=0u)atomicOr(metadata[0].error,flags[i].data.z);}
@end
@program msm_errors msm_errors_cs
@cs msm_pack_cs
@include_block mesh_types
layout(binding=0) buffer msmp_source{MeshRecord source_data[];};
layout(binding=1) buffer msmp_selected{MeshRecord selected[];};
layout(binding=2) buffer msmp_vertices{MeshRecord vertices[];};
layout(binding=3) buffer msmp_metadata{MeshRecord metadata[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(vertices.length())/6u)return;
 bool enabled=metadata[0].data.z==0u&&i<metadata[0].data.y;
 for(uint k=0u;k<6u;++k)vertices[6u*i+k].data=enabled?source_data[6u*selected[i].data.x+k].data:uvec4(0u);}
@end
@program msm_pack msm_pack_cs
