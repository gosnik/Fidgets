@block surface_types
struct SurfaceRecord {uvec4 data;};
struct SurfaceAtomic {uint count;uint valid;uint flags;uint reserved_word;};
bool surface_finite(float x){return (floatBitsToUint(x)&0x7fffffffu)<=0x7f7fffffu;}
bool surface_finite3(vec3 x){return all(lessThanEqual(floatBitsToUint(x)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)));}
vec3 surface_rotate(vec4 q,vec3 x){vec3 t=2.0*cross(q.xyz,x);return x+q.w*t+cross(q.xyz,t);}
bool surface_pose(vec3 p,vec4 q){return surface_finite3(p)&&all(lessThanEqual(abs(p),vec3(exp2(20.0))))&&surface_finite3(q.xyz)&&surface_finite(q.w)&&abs(dot(q,q)-1.0)<.001;}
vec3 surface_disk(vec3 x,float bound){float size=length(x);if(!surface_finite(size))return x*size;if(!surface_finite(bound))return vec3(bound);return size>bound&&size>0.0?x*(bound/size):x;}
@end
@block surface_gate_bindings
layout(binding=0) buffer sc_gate_rigid {SurfaceRecord rigid_meta[];};
layout(binding=1) buffer sc_gate_elastic {SurfaceRecord elastic_meta[];};
layout(binding=2) readonly buffer sc_gate_parameters {SurfaceRecord parameters[];};
layout(binding=3) buffer sc_gate_control {SurfaceRecord control[];};
layout(binding=4) readonly buffer sc_gate_settings {SurfaceRecord settings[];};
layout(binding=5) readonly buffer sc_gate_diagnostics {SurfaceRecord diagnostics[];};
void surface_gate(bool finish){uvec4 p=parameters[0].data,r=rigid_meta[0].data,e=elastic_meta[0].data;uint error=r.z|e.z;vec4 s=uintBitsToFloat(settings[0].data);float dt2=s.x*s.x;
 if(r.x!=p.x||e.x!=p.y)error|=1u;
 if(!surface_finite(s.x)||s.x<=0.0||!surface_finite(dt2)||dt2<=0.0||!surface_finite(s.y)||s.y<0.0)error|=524288u;
 if(finish&&s.y>0.0&&(uintBitsToFloat(diagnostics[0].data.x)>s.y||uintBitsToFloat(diagnostics[0].data.y)>s.y))error|=2097152u;
 r.z=error;e.z=error;r.y=error==0u?r.x:0u;e.y=error==0u?e.x:0u;rigid_meta[0].data=r;elastic_meta[0].data=e;control[0].data=uvec4(p.xyz,error);control[1].data=settings[0].data;
}
@end
@cs surface_gate_cs
@include_block surface_types
@include_block surface_gate_bindings
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u)surface_gate(false);}
@end
@program surface_gate surface_gate_cs
@cs surface_finish_cs
@include_block surface_types
@include_block surface_gate_bindings
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u)surface_gate(true);}
@end
@program surface_finish surface_finish_cs
@cs surface_begin_cs
@include_block surface_types
layout(binding=0) readonly buffer sc_begin_poses {SurfaceRecord poses[];};
layout(binding=1) readonly buffer sc_begin_nodes {SurfaceRecord nodes[];};
layout(binding=2) readonly buffer sc_begin_properties {SurfaceRecord properties[];};
layout(binding=3) readonly buffer sc_begin_definitions {SurfaceRecord definitions[];};
layout(binding=4) readonly buffer sc_begin_patches {SurfaceRecord patches[];};
layout(binding=5) buffer sc_begin_state {SurfaceRecord state[];};
layout(binding=6) buffer sc_begin_metadata {SurfaceAtomic metadata[];};
layout(binding=7) readonly buffer sc_begin_control {SurfaceRecord control[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=control[0].data.z||control[0].data.w!=0u)return;
 uint base=8u*i;for(uint k=0u;k<8u;++k)state[base+k].data=uvec4(0u);
 uint enabled=patches[3u*i+2u].data.w;if(enabled>1u){atomicOr(metadata[0].flags,524288u);return;}if(enabled==0u)return;
 uvec4 ids=definitions[i].data;vec4 w=uintBitsToFloat(patches[3u*i].data),plane=uintBitsToFloat(patches[3u*i+1u].data);vec3 local=uintBitsToFloat(patches[3u*i+2u].data.xyz);
 if(!surface_finite3(w.xyz)||any(lessThan(w.xyz,vec3(0.0)))||abs(w.x+w.y+w.z-1.0)>1e-4||!surface_finite(w.w)||w.w<0.0||
    !surface_finite3(plane.xyz)||abs(dot(plane.xyz,plane.xyz)-1.0)>1e-4||!surface_finite(plane.w)||plane.w<0.0||!surface_finite3(local)){
  atomicOr(metadata[0].flags,524288u);return;}
 vec3 point=vec3(0.0);float inverse_mass=0.0;
 for(uint k=0u;k<3u;++k){vec4 node=uintBitsToFloat(nodes[ids[k+1u]].data);
  if(!surface_finite3(node.xyz)||!surface_finite(node.w)||node.w<0.0){atomicOr(metadata[0].flags,524288u);return;}
  point+=node.xyz*w[k];inverse_mass+=node.w*w[k]*w[k];}
 vec3 p=uintBitsToFloat(poses[ids.x].data.xyz);vec4 q=uintBitsToFloat(poses[control[0].data.x+ids.x].data);
 float mass=uintBitsToFloat(properties[ids.x].data.x),dt=uintBitsToFloat(control[1].data.x);
 if(!surface_pose(p,q)||!surface_finite(mass)||mass<0.0||!surface_finite(inverse_mass)||!surface_finite3(point)){atomicOr(metadata[0].flags,524288u);return;}
 if(mass==0.0&&inverse_mass==0.0)return;
 float effective_mass=inverse_mass>0.0?1.0/inverse_mass:mass;if(mass>0.0&&inverse_mass>0.0)effective_mass=sqrt(effective_mass*mass);
 float rho=effective_mass/(dt*dt);vec3 rigid_point=p+surface_rotate(q,local);
 if(!surface_finite(rho)||rho<=0.0||!surface_finite3(rigid_point)){atomicOr(metadata[0].flags,524288u);return;}
 state[base+1u].data=uvec4(floatBitsToUint(rho),floatBitsToUint(dt*dt),1u,0u);
 state[base+2u].data=uvec4(floatBitsToUint(point),0u);state[base+3u].data=uvec4(floatBitsToUint(rigid_point),0u);
 state[base+4u].data=uvec4(floatBitsToUint(point),0u);
 for(uint k=0u;k<3u;++k)state[base+5u+k].data=patches[3u*i+k].data;
}
@end
@program surface_begin surface_begin_cs
@cs surface_assemble_cs
@include_block surface_types
layout(binding=0) readonly buffer sc_assemble_poses {SurfaceRecord poses[];};
layout(binding=1) readonly buffer sc_assemble_nodes {SurfaceRecord nodes[];};
layout(binding=2) readonly buffer sc_assemble_definitions {SurfaceRecord definitions[];};
layout(binding=3) readonly buffer sc_assemble_state {SurfaceRecord state[];};
layout(binding=4) readonly buffer sc_assemble_adjacency {SurfaceRecord adjacency[];};
layout(binding=5) buffer sc_assemble_forces {SurfaceRecord forces[];};
layout(binding=6) buffer sc_assemble_metadata {SurfaceAtomic metadata[];};
layout(binding=7) readonly buffer sc_assemble_control {SurfaceRecord control[];};
layout(local_size_x=128) in;
float h[36],g[6];
void main(){uint body=gl_GlobalInvocationID.x,n=control[0].data.x;if(body>=n)return;
 for(uint k=0u;k<7u;++k)forces[k*n+body].data=uvec4(0u);if(control[0].data.w!=0u)return;
 vec3 p=uintBitsToFloat(poses[body].data.xyz);vec4 q=uintBitsToFloat(poses[n+body].data);
 if(!surface_pose(p,q)){atomicOr(metadata[0].flags,8192u);return;}
 for(int k=0;k<36;++k)h[k]=0.0;for(int k=0;k<6;++k)g[k]=0.0;
 uvec2 range=adjacency[body].data.xy;
 for(uint entry=range.x;entry<range.y;++entry){uint slot=adjacency[entry].data.x,base=8u*slot;if(state[base+1u].data.z==0u)continue;
  uvec4 ids=definitions[slot].data;vec4 w=uintBitsToFloat(state[base+5u].data),plane=uintBitsToFloat(state[base+6u].data),dual=uintBitsToFloat(state[base].data);
  vec3 r=surface_rotate(q,uintBitsToFloat(state[base+7u].data.xyz)),point=vec3(0.0);float rho=uintBitsToFloat(state[base+1u].data.x);
  for(uint k=0u;k<3u;++k)point+=uintBitsToFloat(nodes[ids[k+1u]].data.xyz)*w[k];
  float gap=dot(p+(plane.w>0.0?vec3(0.0):r)-point,plane.xyz)-plane.w,separation=gap+dual.x;
  if(!surface_finite3(r)||!surface_finite3(point)||!surface_finite(separation)){atomicOr(metadata[0].flags,8192u);return;}
  if(separation<0.0){vec3 angular=plane.w>0.0?vec3(0.0):cross(r,plane.xyz);float j[6];
   for(int k=0;k<3;++k){j[k]=plane[k];j[k+3]=angular[k];}
   for(int row=0;row<6;++row){g[row]+=j[row]*(rho*separation);for(int col=0;col<=row;++col)h[row*6+col]+=rho*j[row]*j[col];}
  }
  float bound=w.w*(-dual.x);if(!surface_finite(bound)){atomicOr(metadata[0].flags,524288u);return;}
  if(bound>0.0){
   vec3 slip=(p+r-uintBitsToFloat(state[base+3u].data.xyz))-(point-uintBitsToFloat(state[base+2u].data.xyz));
   slip-=plane.xyz*dot(slip,plane.xyz);vec3 force=surface_disk(slip+dual.yzw,bound)*rho;
   vec3 j[6];for(int k=0;k<3;++k){vec3 axis=vec3(0.0);axis[k]=1.0;j[k]=axis;j[k+3]=cross(axis,r);}
   for(int row=0;row<6;++row){g[row]+=dot(j[row],force);vec3 tangent=j[row]-plane.xyz*dot(j[row],plane.xyz);
    for(int col=0;col<=row;++col)h[row*6+col]+=rho*dot(tangent,j[col]-plane.xyz*dot(j[col],plane.xyz));}
  }
 }
 float packed[28];int at=0;
 for(int row=0;row<6;++row)for(int col=0;col<=row;++col)packed[at++]=h[row*6+col];
 for(int k=0;k<6;++k)packed[21+k]=g[k];packed[27]=0.0;
 for(int k=0;k<27;++k)if(!surface_finite(packed[k])||abs(packed[k])>exp2(60.0)){atomicOr(metadata[0].flags,8192u);return;}
 for(uint k=0u;k<7u;++k)forces[k*n+body].data=floatBitsToUint(vec4(packed[4u*k],packed[4u*k+1u],packed[4u*k+2u],packed[4u*k+3u]));
}
@end
@program surface_assemble surface_assemble_cs
@cs surface_targets_cs
@include_block surface_types
layout(binding=0) readonly buffer sc_targets_poses {SurfaceRecord poses[];};
layout(binding=1) readonly buffer sc_targets_nodes {SurfaceRecord nodes[];};
layout(binding=2) readonly buffer sc_targets_definitions {SurfaceRecord definitions[];};
layout(binding=3) buffer sc_targets_state {SurfaceRecord state[];};
layout(binding=4) buffer sc_targets_output {SurfaceRecord target_values[];};
layout(binding=5) buffer sc_targets_metadata {SurfaceAtomic metadata[];};
layout(binding=6) readonly buffer sc_targets_control {SurfaceRecord control[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=control[0].data.z)return;
 for(uint k=0u;k<4u;++k)target_values[4u*i+k].data=uvec4(0u);
 uint base=8u*i;if(control[0].data.w!=0u||state[base+1u].data.z==0u)return;uvec4 ids=definitions[i].data;
 vec3 p=uintBitsToFloat(poses[ids.x].data.xyz);vec4 q=uintBitsToFloat(poses[control[0].data.x+ids.x].data),dual=uintBitsToFloat(state[base].data),w=uintBitsToFloat(state[base+5u].data),plane=uintBitsToFloat(state[base+6u].data);
 vec3 r=surface_rotate(q,uintBitsToFloat(state[base+7u].data.xyz)),old=vec3(0.0);
 for(uint k=0u;k<3u;++k)old+=uintBitsToFloat(nodes[ids[k+1u]].data.xyz)*w[k];
 float limit=dot(p+(plane.w>0.0?vec3(0.0):r),plane.xyz)-plane.w+dual.x,rho=uintBitsToFloat(state[base+1u].data.x),dt2=uintBitsToFloat(state[base+1u].data.y);
 vec3 tangent=uintBitsToFloat(state[base+2u].data.xyz)+(p+r-uintBitsToFloat(state[base+3u].data.xyz))+dual.yzw;
 float bound=w.w*(-dual.x)*rho*dt2;
 if(!surface_pose(p,q)||!surface_finite3(old)||!surface_finite3(tangent)||!surface_finite(limit)||!surface_finite(bound)){atomicOr(metadata[0].flags,524288u);return;}
 target_values[4u*i].data=floatBitsToUint(vec4(w.xyz,rho));target_values[4u*i+1u].data=floatBitsToUint(vec4(plane.xyz,limit));
 target_values[4u*i+2u].data=floatBitsToUint(vec4(tangent,bound));target_values[4u*i+3u].data=uvec4(1u,0u,0u,0u);
 state[base+4u].data=uvec4(floatBitsToUint(old),0u);
}
@end
@program surface_targets surface_targets_cs
@cs surface_reset_residual_cs
@include_block surface_types
layout(binding=0) buffer sc_reset_diagnostics {SurfaceRecord diagnostics[];};
layout(binding=1) readonly buffer sc_reset_control {SurfaceRecord control[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u&&control[0].data.w==0u)diagnostics[0].data=uvec4(0u,0u,diagnostics[0].data.z+1u,0u);}
@end
@program surface_reset_residual surface_reset_residual_cs
@cs surface_dual_cs
@include_block surface_types
layout(binding=0) readonly buffer sc_dual_poses {SurfaceRecord poses[];};
layout(binding=1) readonly buffer sc_dual_nodes {SurfaceRecord nodes[];};
layout(binding=2) readonly buffer sc_dual_definitions {SurfaceRecord definitions[];};
layout(binding=3) buffer sc_dual_state {SurfaceRecord state[];};
layout(binding=4) buffer sc_dual_diagnostics {SurfaceAtomic diagnostics[];};
layout(binding=5) buffer sc_dual_metadata {SurfaceAtomic metadata[];};
layout(binding=6) readonly buffer sc_dual_control {SurfaceRecord control[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,base=8u*i;if(i>=control[0].data.z||control[0].data.w!=0u||state[base+1u].data.z==0u)return;
 uvec4 ids=definitions[i].data;vec3 p=uintBitsToFloat(poses[ids.x].data.xyz);vec4 q=uintBitsToFloat(poses[control[0].data.x+ids.x].data),dual=uintBitsToFloat(state[base].data),w=uintBitsToFloat(state[base+5u].data),plane=uintBitsToFloat(state[base+6u].data);
 vec3 r=surface_rotate(q,uintBitsToFloat(state[base+7u].data.xyz)),point=vec3(0.0);
 for(uint k=0u;k<3u;++k)point+=uintBitsToFloat(nodes[ids[k+1u]].data.xyz)*w[k];
 float gap=dot(p+(plane.w>0.0?vec3(0.0):r)-point,plane.xyz)-plane.w,next_normal=min(0.0,dual.x+gap);
 vec3 slip=(p+r-uintBitsToFloat(state[base+3u].data.xyz))-(point-uintBitsToFloat(state[base+2u].data.xyz));slip-=plane.xyz*dot(slip,plane.xyz);
 vec3 next_tangent=surface_disk(dual.yzw+slip,w.w*(-next_normal));
 float primal=max(abs(min(gap,-next_normal)),length(next_tangent-dual.yzw)),change=length(point-uintBitsToFloat(state[base+4u].data.xyz));
 if(!surface_pose(p,q)||!surface_finite3(next_tangent)||!surface_finite(next_normal)||!surface_finite(primal)||!surface_finite(change)){atomicOr(metadata[0].flags,524288u);return;}
 state[base].data=floatBitsToUint(vec4(next_normal,next_tangent));atomicMax(diagnostics[0].count,floatBitsToUint(primal));atomicMax(diagnostics[0].valid,floatBitsToUint(change));
}
@end
@program surface_dual surface_dual_cs
@cs surface_commit_cs
@include_block surface_types
layout(binding=0) readonly buffer sc_commit_state {SurfaceRecord state[];};
layout(binding=1) buffer sc_commit_history {SurfaceRecord history[];};
layout(binding=2) readonly buffer sc_commit_control {SurfaceRecord control[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<control[0].data.z&&control[0].data.w==0u){history[2u*i].data=state[8u*i].data;history[2u*i+1u].data=state[8u*i+1u].data;}}
@end
@program surface_commit surface_commit_cs
@cs surface_clear_cs
@include_block surface_types
layout(binding=0) buffer sc_clear_diagnostics {SurfaceRecord diagnostics[];};
layout(binding=1) readonly buffer sc_clear_control {SurfaceRecord control[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u&&control[0].data.w==0u)diagnostics[0].data=uvec4(0u);}
@end
@program surface_clear surface_clear_cs

@cs surface_slot_prepare_cs
@include_block surface_types
layout(binding=0) readonly buffer ss_prepare_source {SurfaceRecord source_meta[];};
layout(binding=1) readonly buffer ss_prepare_control {SurfaceRecord control[];};
layout(binding=2) readonly buffer ss_prepare_parameters {SurfaceRecord parameters[];};
layout(binding=3) buffer ss_prepare_snapshot {SurfaceRecord snapshot_meta[];};
layout(binding=4) buffer ss_prepare_sort {SurfaceRecord sort_meta[];};
layout(binding=5) buffer ss_prepare_diagnostics {SurfaceRecord diagnostics[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 m=source_meta[0].data,p=parameters[0].data;
 uint error=m.z|control[0].data.w;if(m.x!=p.x||m.w!=p.y)error|=4u;if(m.y>p.z)error|=1u;
 snapshot_meta[0].data=uvec4(p.x,m.y,error,p.y);sort_meta[0].data=uvec4(error==0u?m.y:0u,0u,error,0u);
 diagnostics[0].data=uvec4(m.y,0u,error,p.z);
}
@end
@program surface_slot_prepare surface_slot_prepare_cs
@cs surface_slot_snapshot_cs
@include_block surface_types
layout(binding=0) readonly buffer ss_snapshot_source {SurfaceRecord source[];};
layout(binding=1) readonly buffer ss_snapshot_values {SurfaceRecord values[];};
layout(binding=2) readonly buffer ss_snapshot_meta {SurfaceRecord metadata[];};
layout(binding=3) buffer ss_snapshot_definitions {SurfaceRecord definitions[];};
layout(binding=4) buffer ss_snapshot_patches {SurfaceRecord patches[];};
layout(binding=5) buffer ss_snapshot_keys {SurfaceRecord keys[];};
layout(binding=6) buffer ss_snapshot_sort {SurfaceAtomic sort_meta[];};
layout(binding=7) buffer ss_snapshot_elastic {SurfaceRecord topology[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(definitions.length()))return;uvec4 m=metadata[0].data;
 definitions[i].data=uvec4(0u);keys[i].data=uvec4(0xffffffffu);topology[i].data=uvec4(0xffffffffu);
 for(uint k=0u;k<3u;++k)patches[3u*i+k].data=uvec4(0u);
 if(m.z!=0u||i>=m.y)return;
 uint enabled=values[3u*i+2u].data.w;if(enabled>1u){atomicOr(sort_meta[0].flags,524288u);return;}if(enabled==0u)return;
 uvec4 ids=source[i].data;
 if(ids.x>=m.x||any(greaterThanEqual(ids.yzw,uvec3(m.w)))||ids.y==ids.z||ids.y==ids.w||ids.z==ids.w){atomicOr(sort_meta[0].flags,4u);return;}
 definitions[i].data=ids;topology[i].data=uvec4(ids.yzw,0xffffffffu);keys[i].data=uvec4(ids.x,i,0u,0u);
 for(uint k=0u;k<3u;++k)patches[3u*i+k].data=values[3u*i+k].data;
}
@end
@program surface_slot_snapshot surface_slot_snapshot_cs
@cs surface_slot_ranges_cs
@include_block surface_types
layout(binding=0) readonly buffer ss_ranges_keys {SurfaceRecord keys[];};
layout(binding=1) readonly buffer ss_ranges_meta {SurfaceRecord metadata[];};
layout(binding=2) buffer ss_ranges_graph {SurfaceRecord graph[];};
layout(binding=3) readonly buffer ss_ranges_parameters {SurfaceRecord parameters[];};
layout(binding=4) buffer ss_ranges_diagnostics {SurfaceAtomic diagnostics[];};
layout(local_size_x=128) in;
uint lower_bound(uint key,uint count){uint lo=0u,hi=count;
 for(uint step=0u;step<17u&&lo<hi;++step){uint mid=lo+(hi-lo)/2u;if(keys[mid].data.x<key)lo=mid+1u;else hi=mid;}
 return lo;
}
void main(){uint i=gl_GlobalInvocationID.x;uvec4 p=parameters[0].data,m=metadata[0].data;
 if(i<p.x){uvec4 range=uvec4(0u);
  if(m.z==0u){uint start=lower_bound(i,m.x),end=lower_bound(i+1u,m.x);
   range=uvec4(p.x+start,p.x+end,0u,0u);atomicMax(diagnostics[0].valid,end-start);
   if(end-start>p.w)atomicOr(diagnostics[0].flags,262144u);}
  graph[i].data=range;
 }
 if(i<p.z)graph[p.x+i].data=uvec4(m.z==0u&&i<m.x?keys[i].data.y:0xffffffffu,0u,0u,0u);
}
@end
@program surface_slot_ranges surface_slot_ranges_cs
@cs surface_slot_publish_cs
@include_block surface_types
layout(binding=0) readonly buffer ss_publish_source {SurfaceRecord source_meta[];};
layout(binding=1) readonly buffer ss_publish_sort {SurfaceRecord sort_meta[];};
layout(binding=2) buffer ss_publish_diagnostics {SurfaceRecord diagnostics[];};
layout(binding=3) readonly buffer ss_publish_snapshot {SurfaceRecord snapshot_meta[];};
layout(binding=4) buffer ss_publish_elastic {SurfaceRecord elastic_meta[];};
layout(binding=5) buffer ss_publish_rigid {SurfaceAtomic rigid_meta[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 m=snapshot_meta[0].data;
 uint error=source_meta[0].data.z|sort_meta[0].data.z|diagnostics[0].data.z;
 diagnostics[0].data.z=error;elastic_meta[0].data=uvec4(m.w,m.y,error,0u);atomicOr(rigid_meta[0].flags,error);
}
@end
@program surface_slot_publish surface_slot_publish_cs
