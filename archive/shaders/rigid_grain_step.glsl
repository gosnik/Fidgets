// Recycled data bindings remain read/write for Sokol GL WAR ordering.
@block rg_types
struct RgRecord {uvec4 data;};
struct RgAtomic {uint count;uint valid;uint flags;uint reserved_word;};
@end
@block rg_math
bool finite_scalar(float v){return (floatBitsToUint(v)&0x7fffffffu)<=0x7f7fffffu;}
bool finite3(vec3 v){return all(lessThanEqual(floatBitsToUint(v)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)));}
bool finite4(vec4 v){return all(lessThanEqual(floatBitsToUint(v)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu)));}
float norm3(vec3 v){float m=max(abs(v.x),max(abs(v.y),abs(v.z)));return m>0.0?m*sqrt(dot(v/m,v/m)):0.0;}
bool quaternion(vec4 v,out vec4 q){if(!finite4(v))return false;float m=max(max(abs(v.x),abs(v.y)),max(abs(v.z),abs(v.w)));if(m<uintBitsToFloat(0x00800000u))return false;q=m>=.5&&m<=1.0?v:v/m;q/=sqrt(dot(q,q));return true;}
vec3 rotateq(vec4 q,vec3 v){vec3 t=2.0*cross(q.xyz,v);return v+q.w*t+cross(q.xyz,t);}
vec4 cayley(vec4 q,vec3 d){vec4 n=vec4(q.xyz+.5*(q.w*d+cross(d,q.xyz)),q.w-.5*dot(d,q.xyz));return n/sqrt(dot(n,n));}
@end
@cs rg_initialize_cs
@include_block rg_types
layout(binding=0) buffer rg_initialize_grains {RgRecord grain_meta[];};
layout(binding=1) buffer rg_initialize_bodies {RgRecord body_meta[];};
layout(binding=2) buffer rg_initialize_joints {RgRecord joint_meta[];};
layout(binding=3) buffer rg_initialize_contacts {RgRecord contact_meta[];};
layout(binding=4) buffer rg_initialize_settings {RgRecord settings[];};
layout(binding=5) buffer rg_initialize_control {RgRecord control[];};
layout(binding=6) buffer rg_initialize_errors {RgRecord errors[];};
layout(binding=7) readonly buffer rg_initialize_parameters {RgRecord parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 g=grain_meta[0].data,b=body_meta[0].data,j=joint_meta[0].data,c=contact_meta[0].data,p=parameters[0].data;uint e=g.z|b.z|j.z|c.z;
 if(g.x>p.x||b.x>p.y||j.x!=b.x||c.x!=b.x||j.y>p.z||c.y>p.w)e|=1u;
 control[0].data=uvec4(g.x,b.x,e,0u);control[1].data=settings[0].data;control[2].data=settings[1].data;control[3].data=uvec4(j.y,c.y,0u,0u);errors[0].data=uvec4(0u,0u,e,0u);grain_meta[0].data.z=e;body_meta[0].data.z=e;}
@end
@program rg_initialize rg_initialize_cs
@cs rg_bodies_cs
@include_block rg_types
@include_block rg_math
layout(binding=0) buffer rg_bodies_poses {RgRecord poses[];};
layout(binding=1) buffer rg_bodies_velocities {RgRecord velocities[];};
layout(binding=2) buffer rg_bodies_properties {RgRecord properties[];};
layout(binding=3) buffer rg_bodies_identities {RgRecord identities[];};
layout(binding=4) buffer rg_bodies_control {RgRecord control[];};
layout(binding=5) buffer rg_bodies_trial_poses {RgRecord trial_poses[];};
layout(binding=6) buffer rg_bodies_trial_velocities {RgRecord trial_velocities[];};
layout(binding=7) buffer rg_bodies_trial_properties {RgRecord trial_properties[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,n=uint(properties.length());if(i>=n)return;
 // Holes are neutral fixed vertices only inside the private rigid solve. Constraints
 // referencing them are rejected separately, and their authoritative bits stay intact.
 for(uint k=0u;k<3u;++k)trial_velocities[k*n+i].data=uvec4(0u);trial_poses[i].data=uvec4(0u);trial_poses[n+i].data=floatBitsToUint(vec4(0,0,0,1));trial_properties[i].data=floatBitsToUint(vec4(0,1,1,1));
 if(i>=control[0].data.y||identities[i].data.y!=1u)return;
 for(uint k=0u;k<2u;++k)trial_poses[k*n+i].data=poses[k*n+i].data;
 uint mode=velocities[i].data.w;
 if(mode==1u){trial_properties[i].data=properties[i].data;for(uint k=0u;k<3u;++k)trial_velocities[k*n+i].data=velocities[k*n+i].data;}
 else if(mode==2u&&control[0].data.z==0u){float dt=uintBitsToFloat(control[1].data.x);vec4 q;
  if(quaternion(uintBitsToFloat(poses[n+i].data),q)){q=cayley(q,uintBitsToFloat(velocities[n+i].data.xyz)*dt);trial_poses[n+i].data=floatBitsToUint(q);}
  trial_poses[i].data.xyz=floatBitsToUint(uintBitsToFloat(poses[i].data.xyz)+uintBitsToFloat(velocities[i].data.xyz)*dt);
 }
}
@end
@program rg_bodies rg_bodies_cs
@cs rg_ownership_cs
@include_block rg_types
layout(binding=0) buffer rg_ownership_ids {RgRecord identities[];};
layout(binding=1) buffer rg_ownership_velocities {RgRecord velocities[];};
layout(binding=2) buffer rg_ownership_edges {RgRecord edges[];};
layout(binding=3) buffer rg_ownership_cache {RgRecord cache[];};
layout(binding=4) buffer rg_ownership_control {RgRecord control[];};
layout(binding=5) buffer rg_ownership_errors {RgAtomic errors[];};
layout(binding=7) readonly buffer rg_ownership_parameters {RgRecord parameters[];};
layout(local_size_x=128) in;
bool live(uint i){return i<control[0].data.y&&i<parameters[0].data.y&&identities[i].data.y==1u&&identities[i].data.x!=0u;}
void main(){uint i=gl_GlobalInvocationID.x;if(control[0].data.z!=0u)return;
 if(i<control[0].data.y&&i<parameters[0].data.y){uvec4 id=identities[i].data;if(id.y>1u||(id.y==1u&&(id.x==0u||velocities[i].data.w>2u)))atomicOr(errors[0].flags,4194304u);}
 if(i<control[3].data.x&&i<parameters[0].data.z){uvec4 e=edges[i].data;if(!live(e.x)||!live(e.y))atomicOr(errors[0].flags,4u);}
 if(i<control[3].data.y&&i<parameters[0].data.w){uvec4 e=cache[11u*i+1u].data;if(!live(e.x)||!live(e.y)){atomicOr(errors[0].flags,4u);return;}if(identities[e.x].data.x!=e.z||identities[e.y].data.x!=e.w)atomicOr(errors[0].flags,4u);}}
@end
@program rg_ownership rg_ownership_cs
@cs rg_motion_cs
@include_block rg_types
@include_block rg_math
layout(binding=0) buffer rg_motion_poses {RgRecord poses[];};
layout(binding=1) buffer rg_motion_velocities {RgRecord velocities[];};
layout(binding=2) buffer rg_motion_shapes {RgRecord shapes[];};
layout(binding=3) buffer rg_motion_ids {RgRecord identities[];};
layout(binding=4) buffer rg_motion_settings {RgRecord settings[];};
layout(binding=5) buffer rg_motion_boundary {RgRecord boundary_control[];};
layout(binding=6) buffer rg_motion_control {RgRecord control[];};
layout(binding=7) buffer rg_motion_errors {RgAtomic errors[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,n=uint(identities.length());
 if(i>=n||i>=control[0].data.y||control[0].data.z!=0u||boundary_control[0].data.z!=0u||identities[i].data.y!=1u)return;
 uint mode=velocities[i].data.w;if(mode==0u||mode>2u)return;
 vec3 p=uintBitsToFloat(poses[i].data.xyz),v=uintBitsToFloat(velocities[i].data.xyz),w=uintBitsToFloat(velocities[n+i].data.xyz),size=uintBitsToFloat(shapes[i].data.xyz);vec4 q;
 if(!finite3(p)||!finite3(v)||!finite3(w)||!finite3(size)||any(lessThanEqual(size,vec3(0)))||!quaternion(uintBitsToFloat(poses[n+i].data),q)){atomicOr(errors[0].flags,4194304u);return;}
 float dt=uintBitsToFloat(control[1].data.x);
 // Collision-shape travel is checked by DemRigidContacts using swept reach.
 // Hidden pointer anchors have no collision shape and need no DEM travel bound.
 if(mode==2u){vec4 limits=uintBitsToFloat(settings[1].data);vec3 predicted=p+v*dt;
  if(any(greaterThan(abs(p),vec3(exp2(30.0))))||!finite3(predicted)||any(greaterThan(abs(predicted),vec3(exp2(30.0))))||norm3(v)>limits.z||norm3(w)>limits.w)atomicOr(errors[0].flags,8192u);
  if(norm3(w*dt)>limits.x)atomicOr(errors[0].flags,131072u);
 }
}
@end
@program rg_motion rg_motion_cs
@cs rg_kick_cs
@include_block rg_types
@include_block rg_math
layout(binding=0) buffer rg_kick_poses {RgRecord poses[];};
layout(binding=1) buffer rg_kick_velocities {RgRecord velocities[];};
layout(binding=2) buffer rg_kick_properties {RgRecord properties[];};
layout(binding=3) buffer rg_kick_loads {RgRecord loads[];};
layout(binding=4) buffer rg_kick_boundary {RgRecord boundary_control[];};
layout(binding=5) buffer rg_kick_control {RgRecord control[];};
layout(binding=6) buffer rg_kick_errors {RgAtomic errors[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,n=uint(properties.length());if(i>=n||i>=control[0].data.y||control[0].data.z!=0u||boundary_control[0].data.z!=0u||velocities[i].data.w!=1u)return;
 vec4 f=uintBitsToFloat(loads[3u*i].data),t=uintBitsToFloat(loads[3u*i+1u].data),bound=uintBitsToFloat(loads[3u*i+2u].data),p=uintBitsToFloat(properties[i].data);float dt=uintBitsToFloat(control[1].data.x),limit=uintBitsToFloat(control[2].data.y);vec4 q;
 if(!finite4(f)||!finite4(t)||!finite4(bound)||any(lessThan(bound.xy,vec2(0)))||!finite4(p)||any(lessThanEqual(p,vec4(0)))||!quaternion(uintBitsToFloat(poses[n+i].data),q)){atomicOr(errors[0].flags,4194304u);return;}
 if(dt*sqrt(2.0*bound.x)>limit||2.0*dt*bound.y>limit){atomicOr(errors[0].flags,8388608u);return;}
 vec3 v=uintBitsToFloat(velocities[i].data.xyz)+f.xyz*dt/p.x;
 vec3 impulse=rotateq(vec4(-q.xyz,q.w),t.xyz*dt)/p.yzw,w=uintBitsToFloat(velocities[n+i].data.xyz)+rotateq(q,impulse);
 if(!finite3(v)||!finite3(w)){atomicOr(errors[0].flags,4194304u);return;}velocities[i].data.xyz=floatBitsToUint(v);velocities[n+i].data.xyz=floatBitsToUint(w);}
@end
@program rg_kick rg_kick_cs
@cs rg_gate_cs
@include_block rg_types
layout(binding=0) buffer rg_gate_control {RgRecord control[];};
layout(binding=1) buffer rg_gate_errors {RgRecord errors[];};
layout(binding=2) buffer rg_gate_grains {RgRecord grain_meta[];};
layout(binding=3) buffer rg_gate_bodies {RgRecord body_meta[];};
layout(binding=4) buffer rg_gate_joints {RgRecord joint_meta[];};
layout(binding=5) buffer rg_gate_contacts {RgRecord contact_meta[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 g=grain_meta[0].data,b=body_meta[0].data,j=joint_meta[0].data,c=contact_meta[0].data;uint e=control[0].data.z|errors[0].data.z|g.z|b.z|j.z|c.z;
 if(g.x!=control[0].data.x||b.x!=control[0].data.y||j.x!=b.x||c.x!=b.x||j.y!=control[3].data.x||c.y!=control[3].data.y)e|=1u;
 control[0].data.z=e;grain_meta[0].data.z=e;body_meta[0].data.z=e;grain_meta[0].data.y=e==0u?g.x:0u;body_meta[0].data.y=e==0u?b.x:0u;}
@end
@program rg_gate rg_gate_cs
@cs rg_post_cs
@include_block rg_types
@include_block rg_math
layout(binding=0) buffer rg_post_solved {RgRecord solved[];};
layout(binding=1) buffer rg_post_initial {RgRecord initial[];};
layout(binding=2) buffer rg_post_velocities {RgRecord velocities[];};
layout(binding=3) buffer rg_post_ids {RgRecord identities[];};
layout(binding=4) buffer rg_post_boundary {RgRecord boundary_control[];};
layout(binding=5) buffer rg_post_control {RgRecord control[];};
layout(binding=6) buffer rg_post_errors {RgAtomic errors[];};
layout(binding=7) buffer rg_post_raw {RgRecord raw[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(identities.length())||i>=control[0].data.y||control[0].data.z!=0u||identities[i].data.y!=1u||velocities[i].data.w!=1u)return;
 float radius=uintBitsToFloat(boundary_control[3].data.x);if(radius==0.0)return;
 float travel=norm3(uintBitsToFloat(solved[i].data.xyz)-uintBitsToFloat(initial[i].data.xyz));
 if(!finite_scalar(travel)){atomicOr(errors[0].flags,8388608u);return;}
 if(travel<=radius*uintBitsToFloat(control[2].data.w))return;
 uint n=boundary_control[4].data.x,at=5u*(n+i);
 if(raw[at+3u].data.w==0u)return;
 vec3 half_size=uintBitsToFloat(raw[at+2u].data.xyz);
 float body_radius=raw[at+2u].data.w==0u?half_size.x:norm3(half_size);
 uvec4 body_filter=raw[at+4u].data;
 for(uint g=0u;g<control[0].data.x;++g){
  if(raw[5u*g+3u].data.w==0u)continue;
  uvec4 other=raw[5u*g+4u].data;
  bool allowed=body_filter.z==other.z&&body_filter.z!=0u?int(body_filter.z)>0:(body_filter.x&other.y)!=0u&&(other.x&body_filter.y)!=0u;
  if(!allowed)continue;
  vec4 sphere=uintBitsToFloat(raw[5u*g].data);
  float reach=body_radius+travel+sphere.w*(1.0+uintBitsToFloat(control[2].data.w));
  if(norm3(uintBitsToFloat(initial[i].data.xyz)-sphere.xyz)<=reach){atomicOr(errors[0].flags,8388608u);return;}
 }
}
@end
@program rg_post rg_post_cs
@cs rg_publish_cs
@include_block rg_types
layout(binding=0) buffer rg_publish_poses {RgRecord poses[];};
layout(binding=1) buffer rg_publish_velocities {RgRecord velocities[];};
layout(binding=2) buffer rg_publish_trial_poses {RgRecord trial_poses[];};
layout(binding=3) buffer rg_publish_trial_velocities {RgRecord trial_velocities[];};
layout(binding=4) buffer rg_publish_ids {RgRecord identities[];};
layout(binding=5) buffer rg_publish_control {RgRecord control[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,n=uint(identities.length());if(i>=n||i>=control[0].data.y||control[0].data.z!=0u||identities[i].data.y!=1u)return;uint mode=velocities[i].data.w;if(mode==0u)return;
 for(uint k=0u;k<2u;++k)poses[k*n+i].data=trial_poses[k*n+i].data;
 if(mode==1u){float decay=control[3].data.z==1u?1.0:exp(-uintBitsToFloat(control[2].data.x)*uintBitsToFloat(control[1].data.x));for(uint k=0u;k<3u;++k){uvec4 v=trial_velocities[k*n+i].data;if(k<2u)v.xyz=floatBitsToUint(uintBitsToFloat(v.xyz)*decay);velocities[k*n+i].data=v;}}
}
@end
@program rg_publish rg_publish_cs

@cs rg_loads_cs
@include_block rg_types
@include_block rg_math
layout(binding=0) buffer rg_loads_boundary {RgRecord boundary[];};
layout(binding=1) buffer rg_loads_external {RgRecord external_loads[];};
layout(binding=2) buffer rg_loads_output {RgRecord result[];};
layout(binding=3) buffer rg_loads_ids {RgRecord identities[];};
layout(binding=4) buffer rg_loads_control {RgRecord control[];};
layout(binding=5) buffer rg_loads_errors {RgAtomic errors[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(identities.length()))return;
 for(uint k=0u;k<3u;k++)result[3u*i+k].data=uvec4(0);
 if(control[0].data.z!=0u||i>=control[0].data.x||identities[i].data.y!=1u)return;
 vec4 a[3],b[3],sum[3];
 for(uint k=0u;k<3u;k++){
  a[k]=uintBitsToFloat(boundary[3u*i+k].data);b[k]=uintBitsToFloat(external_loads[3u*i+k].data);
  if(!finite4(a[k])||!finite4(b[k])){atomicOr(errors[0].flags,4194304u);return;}
  // Reject overflowing additions before arithmetic; do not rely on infinity.
  for(int j=0;j<4;j++)if(a[k][j]*sign(b[k][j])>0.0&&abs(a[k][j])>3.402823e38-abs(b[k][j])){atomicOr(errors[0].flags,4194304u);return;}
  sum[k]=a[k]+b[k];if(!finite4(sum[k])){atomicOr(errors[0].flags,4194304u);return;}
 }
 if(b[0].w<0.0||b[1].w!=0.0||any(lessThan(b[2].xy,vec2(0)))||any(notEqual(b[2].zw,vec2(0)))){atomicOr(errors[0].flags,4194304u);return;}
 for(uint k=0u;k<3u;k++)result[3u*i+k].data=floatBitsToUint(sum[k]);}
@end
@program rg_loads rg_loads_cs

@cs rg_elastic_bridge_cs
@include_block rg_types
layout(binding=0) buffer rg_bridge_control {RgRecord control[];};
layout(binding=1) buffer rg_bridge_errors {RgAtomic errors[];};
layout(binding=2) buffer rg_bridge_elastic_meta {RgRecord elastic_meta[];};
layout(binding=3) buffer rg_bridge_grain_settings {RgRecord grain_settings[];};
layout(binding=4) buffer rg_bridge_elastic_settings {RgRecord elastic_settings[];};
layout(binding=5) buffer rg_bridge_identities {RgRecord identities[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(identities.length()))return;
 if(i==0u){uint e=elastic_meta[0].data.z;
  if(control[0].data.y!=uint(identities.length()))e|=1u;
  if(grain_settings[0].data.x!=elastic_settings[0].data.x||grain_settings[1].data.x!=elastic_settings[1].data.x)e|=524288u;
  atomicOr(errors[0].flags,e);control[3].data.z=1u;
 }
 // Elastic topology currently uses the full authored body set. Do not turn a
 // removed body into an implicit fixed anchor for an attachment or surface.
 if(identities[i].data.y!=1u)atomicOr(errors[0].flags,4u);
}
@end
@program rg_elastic_bridge rg_elastic_bridge_cs
