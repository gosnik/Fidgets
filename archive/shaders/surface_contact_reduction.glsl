@block surface_reduce_types
struct SurfaceReduceRecord {uvec4 data;};
struct SurfaceReduceAtomic {uint count;uint valid;uint flags;uint visits;};
@end
@cs surface_reduce_prepare_cs
@include_block surface_reduce_types
layout(binding=0) buffer srp_meta {SurfaceReduceRecord metadata[];};
layout(binding=1) readonly buffer srp_parameters {SurfaceReduceRecord parameters[];};
layout(binding=2) buffer srp_control {SurfaceReduceRecord control[];};
layout(binding=3) buffer srp_diag {SurfaceReduceRecord diagnostics[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 m=metadata[0].data,p=parameters[0].data;
 if(m.x>p.y||m.y>p.x)m.z|=1u;control[0].data=m;diagnostics[0].data=uvec4(m.y,0u,m.z,0u);}
@end
@program surface_reduce_prepare surface_reduce_prepare_cs
@cs surface_reduce_keys_cs
@include_block surface_reduce_types
layout(binding=0) buffer srk_contacts {SurfaceReduceRecord contacts[];};
layout(binding=1) buffer srk_owners {SurfaceReduceRecord owners[];};
layout(binding=2) buffer srk_control {SurfaceReduceRecord control[];};
layout(binding=3) buffer srk_keys {SurfaceReduceRecord keys[];};
layout(binding=4) buffer srk_keep {SurfaceReduceRecord keep[];};
layout(binding=5) buffer srk_errors {SurfaceReduceAtomic diagnostics[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(keys.length()))return;
 keys[i].data=uvec4(0u);keep[i].data=uvec4(i,0u,0u,0u);
 uint flags=control[0].data.z,n=control[0].data.y,proxies=control[0].data.x;
 if(flags!=0u||i>=n)return;
 uvec4 p=contacts[6u*i].data;
 if(p.x>=proxies||p.y>=proxies||p.x==p.y){atomicOr(diagnostics[0].flags,4u);return;}
 uvec3 owner=owners[p.y].data.xyz;
 uint key=(p.x*73856093u)^(owner.x*19349663u)^(owner.y*83492791u)^(owner.z*2654435761u);
 keys[i].data=uvec4(p.y,i,key,1u);}
@end
@program surface_reduce_keys surface_reduce_keys_cs
@cs surface_reduce_control_cs
@include_block surface_reduce_types
layout(binding=0) buffer src_control {SurfaceReduceRecord control[];};
layout(binding=1) buffer src_work {SurfaceReduceRecord work[];};
layout(binding=2) buffer src_errors {SurfaceReduceRecord diagnostics[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u){control[0].data.z|=diagnostics[0].data.z;work[0].data=uvec4(control[0].data.y,0u,control[0].data.z,0u);}}
@end
@program surface_reduce_control surface_reduce_control_cs
@cs surface_reduce_groups_cs
@include_block surface_reduce_types
layout(binding=0) buffer srg_contacts {SurfaceReduceRecord contacts[];};
layout(binding=1) buffer srg_owners {SurfaceReduceRecord owners[];};
layout(binding=2) buffer srg_sorted {SurfaceReduceRecord sorted[];};
layout(binding=3) buffer srg_control {SurfaceReduceRecord control[];};
layout(binding=4) buffer srg_keep {SurfaceReduceRecord keep[];};
layout(binding=5) readonly buffer srg_parameters {SurfaceReduceRecord parameters[];};
layout(binding=6) buffer srg_diag {SurfaceReduceAtomic diagnostics[];};
layout(local_size_x=128) in;
void main(){uint first=gl_GlobalInvocationID.x,n=control[0].data.y;
 uint flags=control[0].data.z;if(flags!=0u||first>=n)return;
 uint key=sorted[first].data.x;if(first>0u&&sorted[first-1u].data.x==key)return;
 uint visits=0u,budget=parameters[0].data.z;
 // Each sorted bucket has exactly one writer; accepted predecessors implement
 // the CPU greedy rule even when approximate coincidence is non-transitive.
 for(uint at=first;at<n&&sorted[at].data.x==key;++at){
  if(visits>=budget){atomicOr(diagnostics[0].flags,128u);break;}++visits;
  uint i=sorted[at].data.y;uvec4 p=contacts[6u*i].data;uvec3 owner=owners[p.y].data.xyz;
  vec3 point=uintBitsToFloat(contacts[6u*i+5u].data.xyz),normal=uintBitsToFloat(contacts[6u*i+3u].data.xyz);
  bool duplicate=false,exhausted=false;
  for(uint before=first;before<at;++before){
   if(visits>=budget){atomicOr(diagnostics[0].flags,128u);exhausted=true;break;}++visits;
   uint j=sorted[before].data.y;if(keep[j].data.w==0u)continue;uvec4 q=contacts[6u*j].data;
   if(p.x!=q.x||any(notEqual(owner,owners[q.y].data.xyz)))continue;
   vec3 delta=point-uintBitsToFloat(contacts[6u*j+5u].data.xyz);
   if(dot(delta,delta)<1e-12&&dot(normal,uintBitsToFloat(contacts[6u*j+3u].data.xyz))>.99999){duplicate=true;break;}
  }
  if(exhausted)break;if(!duplicate)keep[i].data.w=1u;
 }
 atomicMax(diagnostics[0].visits,visits);
}
@end
@program surface_reduce_groups surface_reduce_groups_cs
@cs surface_reduce_scatter_cs
@include_block surface_reduce_types
layout(binding=0) buffer srs_contacts {SurfaceReduceRecord contacts[];};
layout(binding=1) buffer srs_compacted {SurfaceReduceRecord compacted[];};
layout(binding=2) buffer srs_work {SurfaceReduceRecord work[];};
layout(binding=3) buffer srs_output {SurfaceReduceRecord output_contacts[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(output_contacts.length())/6u)return;
 for(uint k=0u;k<6u;++k)output_contacts[6u*i+k].data=uvec4(0u);
 if(work[0].data.z!=0u||i>=work[0].data.y)return;uint source=compacted[i].data.x;
 for(uint k=0u;k<6u;++k)output_contacts[6u*i+k].data=contacts[6u*source+k].data;
}
@end
@program surface_reduce_scatter surface_reduce_scatter_cs
@cs surface_reduce_publish_cs
@include_block surface_reduce_types
layout(binding=0) buffer sru_control {SurfaceReduceRecord control[];};
layout(binding=1) buffer sru_work {SurfaceReduceRecord work[];};
layout(binding=2) buffer sru_meta {SurfaceReduceRecord metadata[];};
layout(binding=3) buffer sru_diag {SurfaceReduceRecord diagnostics[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 c=control[0].data,w=work[0].data;c.z|=w.z;
 c.y=c.z==0u?w.y:0u;metadata[0].data=c;diagnostics[0].data.y=c.y;diagnostics[0].data.z=c.z;}
@end
@program surface_reduce_publish surface_reduce_publish_cs

@cs surface_reduce_rekey_cs
@include_block surface_reduce_types
layout(binding=0) buffer srr_faces {SurfaceReduceRecord faces[];};
layout(binding=1) buffer srr_control {SurfaceReduceRecord control[];};
layout(binding=2) buffer srr_keys {SurfaceReduceRecord keys[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(keys.length()))return;keys[i].data=uvec4(0);
 if(control[0].data.z!=0u||i>=control[0].data.y)return;uvec4 p=faces[i].data;keys[i].data=uvec4(p.z,p.y,0u,1u);}
@end
@program surface_reduce_rekey surface_reduce_rekey_cs
