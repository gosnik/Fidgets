@block world_types
struct RigidWorldRecord {uvec4 data;};
@end
@cs rigid_world_begin_cs
@include_block world_types
layout(binding=0) buffer begin_clock {RigidWorldRecord clock_state[];};
layout(binding=1) buffer begin_physics {RigidWorldRecord physics[];};
layout(binding=2) buffer begin_collision {RigidWorldRecord collision[];};
layout(binding=3) buffer begin_control {RigidWorldRecord control[];};
layout(binding=4) buffer begin_live {RigidWorldRecord live_commands[];};
layout(binding=5) buffer begin_integration {RigidWorldRecord integration_settings[];};
layout(binding=6) buffer begin_primal {RigidWorldRecord primal_settings[];};
layout(binding=7) readonly buffer begin_parameters {RigidWorldRecord parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 c=clock_state[0].data,p=parameters[0].data;uint error=c.z|physics[0].data.z|live_commands[0].data.z;
 uint bits=integration_settings[0].data.x;float dt=uintBitsToFloat(bits),dt2=dt*dt;
 if(!(dt>0.0)||!(dt2>0.0)||(bits&0x7fffffffu)>0x7f7fffffu||
    (floatBitsToUint(dt2)&0x7fffffffu)>0x7f7fffffu){
  error|=524288u;
  // Keep rejected dispatches numerically well-defined; the error remains sticky.
  bits=parameters[2].data.w;integration_settings[0].data.x=bits;
 }
 primal_settings[0].data.x=bits;
 if(c.x==0xffffffffu&&c.y==0xffffffffu)error|=1u;
 physics[0].data=uvec4(p.x,0u,error,physics[0].data.w);collision[0].data=uvec4(p.y,0u,error,p.x);
 control[0].data=uvec4(c.xy,control[1].data.z!=0u?parameters[1].data.x:0u,error);
}
@end
@program rigid_world_begin rigid_world_begin_cs
@cs rigid_world_stage_cs
@include_block world_types
layout(binding=0) buffer stage_pose {RigidWorldRecord poses[];};
layout(binding=1) buffer stage_velocity {RigidWorldRecord velocities[];};
layout(binding=2) buffer stage_properties {RigidWorldRecord properties[];};
layout(binding=3) buffer stage_trial_pose {RigidWorldRecord trial_poses[];};
layout(binding=4) buffer stage_trial_velocity {RigidWorldRecord trial_velocities[];};
layout(binding=5) buffer stage_commands {RigidWorldRecord commands[];};
layout(binding=6) buffer stage_control {RigidWorldRecord control[];};
struct WorldAtomic {uint count;uint valid;uint flags;uint reserved_word;};
layout(binding=7) buffer stage_physics {WorldAtomic physics[];};
layout(local_size_x=128) in;
vec3 rotate_vector(vec4 q,vec3 v){vec3 t=2.0*cross(q.xyz,v);return v+q.w*t+cross(q.xyz,t);}
bool finite3(vec3 v){return all(lessThanEqual(floatBitsToUint(v)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)));}
bool before(uvec4 key,uvec3 command_key){return key.z<command_key.z||(key.z==command_key.z&&(key.y<command_key.y||(key.y==command_key.y&&key.x<command_key.x)));}
void main(){uint i=gl_GlobalInvocationID.x,n=uint(properties.length());if(i>=n)return;
 for(uint k=0u;k<2u;++k)trial_poses[k*n+i].data=poses[k*n+i].data;
 for(uint k=0u;k<3u;++k)trial_velocities[k*n+i].data=velocities[k*n+i].data;
 uvec4 c=control[0].data;if(c.w!=0u)return;
 uvec3 key=uvec3(i,c.x,c.y);uint lo=0u,hi=c.z;
 while(lo<hi){uint mid=lo+(hi-lo)/2u;if(before(commands[3u*mid].data,key))lo=mid+1u;else hi=mid;}
 vec3 v=uintBitsToFloat(velocities[i].data.xyz),w=uintBitsToFloat(velocities[n+i].data.xyz);
 vec3 position=uintBitsToFloat(poses[i].data.xyz);vec4 q=uintBitsToFloat(poses[n+i].data),m=uintBitsToFloat(properties[i].data);
 for(uint k=lo;k<c.z;++k){uvec4 command=commands[3u*k].data;if(command.x!=i||command.y!=c.x||command.z!=c.y)break;
  vec3 impulse=uintBitsToFloat(commands[3u*k+1u].data.xyz),point=uintBitsToFloat(commands[3u*k+2u].data.xyz);
  uint mode=velocities[i].data.w;
  if(command.w==1u && mode==2u){v=impulse;w=point;}
  else if((command.w==0u||command.w==2u) && mode==1u){v+=impulse/m.x;vec3 torque=cross(command.w==2u?rotate_vector(q,point):point-position,impulse);w+=rotate_vector(q,rotate_vector(vec4(-q.xyz,q.w),torque)/m.yzw);}
  else {atomicOr(physics[0].flags,8192u);return;}
 }
 if(!finite3(v)||!finite3(w)){atomicOr(physics[0].flags,8192u);return;}
 trial_velocities[i].data.xyz=floatBitsToUint(v);trial_velocities[n+i].data.xyz=floatBitsToUint(w);
}
@end
@program rigid_world_stage rigid_world_stage_cs
@cs rigid_world_filter_cs
@include_block world_types
layout(binding=0) buffer filter_pairs {RigidWorldRecord pairs[];};
layout(binding=1) buffer filter_exclusions {RigidWorldRecord exclusions[];};
layout(binding=2) buffer filter_collision {RigidWorldRecord collision[];};
layout(binding=3) buffer filter_entries {RigidWorldRecord entries[];};
layout(binding=4) buffer filter_metadata {RigidWorldRecord metadata[];};
layout(binding=5) readonly buffer filter_owners {RigidWorldRecord owners[];};
layout(binding=6) readonly buffer filter_motion {RigidWorldRecord velocities[];};
layout(binding=7) readonly buffer filter_parameters {RigidWorldRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,count=collision[0].data.y;if(i==0u)metadata[0].data=uvec4(count,0u,collision[0].data.z,0u);
 if(i>=uint(entries.length()))return;entries[i].data=uvec4(0u);if(collision[0].data.z!=0u||i>=count)return;
 uvec2 pair=pairs[i].data.xy;uint lo=0u,hi=parameters[1].data.y;
 while(lo<hi){uint mid=lo+(hi-lo)/2u;uvec2 e=exclusions[mid].data.xy;if(e.x<pair.x||(e.x==pair.x&&e.y<pair.y))lo=mid+1u;else hi=mid;}
 bool excluded=lo<parameters[1].data.y&&all(equal(exclusions[lo].data.xy,pair));
 // Contacts between two prescribed rigid bodies have no writable participant.
 // Retain rigid/surface candidates, including fixed supports for deformables.
 uvec4 a=owners[pair.x].data,b=owners[pair.y].data;
 if(a.w<2u&&b.w<2u&&velocities[a.x].data.w!=1u&&velocities[b.x].data.w!=1u)excluded=true;
 entries[i].data=uvec4(pair,0u,excluded?0u:1u);
}
@end
@program rigid_world_filter rigid_world_filter_cs
@cs rigid_world_pairs_cs
@include_block world_types
layout(binding=0) buffer pairs_compacted {RigidWorldRecord compacted[];};
layout(binding=1) buffer pairs_metadata {RigidWorldRecord metadata[];};
layout(binding=2) buffer pairs_output {RigidWorldRecord pairs[];};
layout(binding=3) buffer pairs_collision {RigidWorldRecord collision[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;uvec4 m=metadata[0].data;if(i==0u){collision[0].data.z|=m.z;collision[0].data.y=m.z==0u?m.y:0u;}
 if(i<uint(pairs.length())&&m.z==0u&&i<m.y)pairs[i].data=uvec4(compacted[i].data.xy,0u,0u);
}
@end
@program rigid_world_pairs rigid_world_pairs_cs
@cs rigid_world_commit_cs
@include_block world_types
layout(binding=0) buffer commit_pose {RigidWorldRecord poses[];};
layout(binding=1) buffer commit_previous {RigidWorldRecord previous[];};
layout(binding=2) buffer commit_velocity {RigidWorldRecord velocities[];};
layout(binding=3) buffer commit_trial_pose {RigidWorldRecord trial_poses[];};
layout(binding=4) buffer commit_trial_velocity {RigidWorldRecord trial_velocities[];};
layout(binding=5) buffer commit_physics {RigidWorldRecord physics[];};
layout(binding=6) buffer commit_settings {RigidWorldRecord integration_settings[];};
layout(binding=7) readonly buffer commit_parameters {RigidWorldRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,n=parameters[0].data.x;if(i>=n||physics[0].data.z!=0u)return;
 for(uint k=0u;k<2u;++k){previous[k*n+i].data=poses[k*n+i].data;poses[k*n+i].data=trial_poses[k*n+i].data;}
 for(uint k=0u;k<3u;++k){uvec4 v=trial_velocities[k*n+i].data;
  if(k==2u&&trial_velocities[i].data.w==2u)v.xyz=trial_velocities[i].data.xyz;
  if(k<2u&&trial_velocities[i].data.w==1u)v.xyz=floatBitsToUint(uintBitsToFloat(v.xyz)*exp(-uintBitsToFloat(parameters[1].data.z)*uintBitsToFloat(integration_settings[0].data.x)));
  velocities[k*n+i].data=v;
 }
}
@end
@program rigid_world_commit rigid_world_commit_cs
@cs rigid_world_clock_cs
@include_block world_types
layout(binding=0) buffer clock_physics {RigidWorldRecord physics[];};
layout(binding=1) buffer clock_output {RigidWorldRecord clock_state[];};
layout(binding=2) buffer clock_live {RigidWorldRecord live_commands[];};
layout(binding=3) buffer clock_control {RigidWorldRecord control[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 c=clock_state[0].data;c.z|=physics[0].data.z;c.w=c.z==0u&&control[1].data.w!=0u?1u:0u;
 if(c.z==0u){if(control[1].data.w!=0u){c.x+=1u;if(c.x==0u)c.y+=1u;}live_commands[0].data.y=live_commands[0].data.x;live_commands[0].data.x=0u;}clock_state[0].data=c;
}
@end
@program rigid_world_clock rigid_world_clock_cs

@block rigid_world_upload_logic
void upload_commands(uint packet_capacity){if(gl_GlobalInvocationID.x!=0u)return;
 uvec4 h=uvec4(command_header),q=live_commands[0].data;uint capacity=(uint(live_commands.length())-1u)/3u;
 if(q.z!=0u)return;
#if STAGED_UPLOAD
 uint source=h.w;
 bool invalid_source=source>uint(staged.length())||3u*h.x>uint(staged.length())-source;
#else
 bool invalid_source=h.w!=capacity;
#endif
 if(h.x==0u||h.x>packet_capacity||h.y>capacity||h.z>h.y||h.x>h.y-h.z||invalid_source||
    q.x>capacity||h.x>capacity-q.x||(h.z==0u&&h.y>capacity-q.x)){
  live_commands[0].data.z|=1u;return;
 }
 for(uint k=0u;k<3u*h.x;++k){
#if STAGED_UPLOAD
  live_commands[1u+3u*q.x+k].data=staged[source+k].data;
#else
  live_commands[1u+3u*q.x+k].data=uvec4(command_records[k]);
#endif
 }
 live_commands[0].data.x=q.x+h.x;
}
@end

@cs rigid_world_upload_cs
@include_block world_types
layout(binding=0) buffer upload_live {RigidWorldRecord live_commands[];};
layout(binding=0) uniform rigid_world_upload_params {ivec4 command_header;ivec4 command_records[96];};
layout(local_size_x=32) in;
@include_block rigid_world_upload_logic
void main(){upload_commands(32u);}
@end
@program rigid_world_upload rigid_world_upload_cs

// Size-class packets keep click-sized input small without increasing the dispatch
// count for a partial batch. Full 32-command chunks use rigid_world_upload above.
@cs rigid_world_upload_one_cs
@include_block world_types
layout(binding=0) buffer upload_one_live {RigidWorldRecord live_commands[];};
layout(binding=0) uniform rigid_world_upload_one_params {ivec4 command_header;ivec4 command_records[3];};
layout(local_size_x=32) in;
@include_block rigid_world_upload_logic
void main(){upload_commands(1u);}
@end
@program rigid_world_upload_one rigid_world_upload_one_cs

@cs rigid_world_upload_four_cs
@include_block world_types
layout(binding=0) buffer upload_four_live {RigidWorldRecord live_commands[];};
layout(binding=0) uniform rigid_world_upload_four_params {ivec4 command_header;ivec4 command_records[12];};
layout(local_size_x=32) in;
@include_block rigid_world_upload_logic
void main(){upload_commands(4u);}
@end
@program rigid_world_upload_four rigid_world_upload_four_cs

@cs rigid_world_upload_eight_cs
@include_block world_types
layout(binding=0) buffer upload_eight_live {RigidWorldRecord live_commands[];};
layout(binding=0) uniform rigid_world_upload_eight_params {ivec4 command_header;ivec4 command_records[24];};
layout(local_size_x=32) in;
@include_block rigid_world_upload_logic
void main(){upload_commands(8u);}
@end
@program rigid_world_upload_eight rigid_world_upload_eight_cs

@cs rigid_world_upload_sixteen_cs
@include_block world_types
layout(binding=0) buffer upload_sixteen_live {RigidWorldRecord live_commands[];};
layout(binding=0) uniform rigid_world_upload_sixteen_params {ivec4 command_header;ivec4 command_records[48];};
layout(local_size_x=32) in;
@include_block rigid_world_upload_logic
void main(){upload_commands(16u);}
@end
@program rigid_world_upload_sixteen rigid_world_upload_sixteen_cs

@cs rigid_world_upload_staged_cs
#define STAGED_UPLOAD 1
@include_block world_types
layout(binding=0) buffer staged_live {RigidWorldRecord live_commands[];};
layout(binding=1) readonly buffer staged_input {RigidWorldRecord staged[];};
layout(binding=0) uniform staged_upload_params {ivec4 command_header;};
layout(local_size_x=32) in;
@include_block rigid_world_upload_logic
void main(){upload_commands(32u);}
@end
@program rigid_world_upload_staged rigid_world_upload_staged_cs

@cs rigid_world_live_cs
@include_block world_types
layout(binding=0) buffer live_pose {RigidWorldRecord poses[];};
layout(binding=1) buffer live_properties {RigidWorldRecord properties[];};
layout(binding=2) buffer live_velocity {RigidWorldRecord velocities[];};
layout(binding=3) buffer live_input {RigidWorldRecord commands[];};
layout(binding=4) buffer live_owners {RigidWorldRecord owners[];};
struct LiveAtomic {uint count;uint valid;uint flags;uint reserved_word;};
layout(binding=5) buffer live_physics {LiveAtomic physics[];};
layout(binding=7) readonly buffer live_parameters {RigidWorldRecord parameters[];};
layout(local_size_x=128) in;
vec3 rotate_live(vec4 q,vec3 v){vec3 t=2.0*cross(q.xyz,v);return v+q.w*t+cross(q.xyz,t);}
bool finite_live(vec3 v){return all(lessThanEqual(floatBitsToUint(v)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)));}
void main(){uint i=gl_GlobalInvocationID.x,n=parameters[0].data.x;uvec4 h=commands[0].data;
 // Other invocations may publish failures in this dispatch. Use an atomic
 // load-equivalent on every backend, including GLSL and Metal.
 if(i>=n||h.z!=0u||atomicOr(physics[0].flags,0u)!=0u)return;
 if(h.x>(uint(commands.length())-1u)/3u){atomicOr(physics[0].flags,1u);return;}
 if(i==0u)for(uint k=0u;k<h.x;++k){uvec4 key=commands[1u+3u*k].data;
  if(key.w==2u){if(key.x>=parameters[0].data.z||key.z!=parameters[0].data.w){atomicOr(physics[0].flags,4u);return;}continue;}
  if(key.x>=parameters[0].data.y){atomicOr(physics[0].flags,4u);return;}
  if(key.y!=owners[key.x].data.y||key.z!=parameters[0].data.w||key.w>3u||uintBitsToFloat(properties[key.x].data.x)<=0.0){atomicOr(physics[0].flags,4u);return;}
 }
 if(velocities[i].data.w!=1u||h.x==0u)return;
 vec3 v=uintBitsToFloat(velocities[i].data.xyz),w=uintBitsToFloat(velocities[n+i].data.xyz);
 vec3 position=uintBitsToFloat(poses[i].data.xyz);vec4 q=uintBitsToFloat(poses[n+i].data),m=uintBitsToFloat(properties[i].data);
 for(uint k=0u;k<h.x;++k){uvec4 key=commands[1u+3u*k].data;if(key.x!=i||key.w==2u)continue;
  vec3 impulse=uintBitsToFloat(commands[2u+3u*k].data.xyz),point=uintBitsToFloat(commands[3u+3u*k].data.xyz);
  vec3 arm=key.w==0u?rotate_live(q,point):point-position;
  if(key.w!=3u)v+=impulse/m.x;vec3 torque=key.w==3u?impulse:cross(arm,impulse);w+=rotate_live(q,rotate_live(vec4(-q.xyz,q.w),torque)/m.yzw);
 }
 if(!finite_live(v)||!finite_live(w)){atomicOr(physics[0].flags,8192u);return;}
 velocities[i].data.xyz=floatBitsToUint(v);velocities[n+i].data.xyz=floatBitsToUint(w);
}
@end
@program rigid_world_live rigid_world_live_cs
@cs rigid_world_nodes_stage_cs
@include_block world_types
layout(binding=0) readonly buffer nodes_current {RigidWorldRecord nodes[];};
layout(binding=1) buffer nodes_trial_previous {RigidWorldRecord previous[];};
layout(binding=2) buffer nodes_integration {RigidWorldRecord integration_settings[];};
layout(binding=3) buffer nodes_elastic_settings {RigidWorldRecord elastic_settings[];};
layout(binding=4) buffer nodes_interface_settings {RigidWorldRecord interface_settings[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<uint(nodes.length()))previous[i].data=nodes[i].data;
 if(i==0u){elastic_settings[0].data.x=integration_settings[0].data.x;
 interface_settings[0].data.x=integration_settings[0].data.x;}}
@end
@program rigid_world_nodes_stage rigid_world_nodes_stage_cs
@cs rigid_world_nodes_previous_cs
@include_block world_types
layout(binding=0) readonly buffer nodes_previous_trial {RigidWorldRecord trial[];};
layout(binding=1) buffer nodes_previous_output {RigidWorldRecord previous[];};
layout(binding=2) readonly buffer nodes_previous_meta {RigidWorldRecord metadata[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<uint(previous.length())&&metadata[0].data.z==0u)previous[i].data=trial[i].data;}
@end
@program rigid_world_nodes_previous rigid_world_nodes_previous_cs

@cs rigid_world_collision_samples_cs
@include_block world_types
layout(binding=0) readonly buffer rcs_poses {RigidWorldRecord poses[];};
layout(binding=1) readonly buffer rcs_previous {RigidWorldRecord previous[];};
layout(binding=2) readonly buffer rcs_nodes {RigidWorldRecord nodes[];};
layout(binding=3) readonly buffer rcs_previous_nodes {RigidWorldRecord previous_nodes[];};
layout(binding=4) buffer rcs_current {RigidWorldRecord current[];};
layout(binding=5) buffer rcs_old {RigidWorldRecord old[];};
layout(binding=6) buffer rcs_metadata {RigidWorldRecord metadata[];};
layout(binding=7) readonly buffer rcs_parameters {RigidWorldRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,n=parameters[0].data.x,m=uint(nodes.length()),s=n+m;
 if(i==0u){metadata[0].data.x=parameters[2].data.x;metadata[0].data.w=s;}
 if(i<n){current[i].data=poses[i].data;current[s+i].data=poses[n+i].data;
  old[i].data=previous[i].data;old[s+i].data=previous[n+i].data;}
 if(i<m){current[n+i].data=nodes[i].data;old[n+i].data=previous_nodes[i].data;
  current[s+n+i].data=uvec4(0u,0u,0u,0x3f800000u);old[s+n+i].data=uvec4(0u,0u,0u,0x3f800000u);}
}
@end
@program rigid_world_collision_samples rigid_world_collision_samples_cs
@cs rigid_world_route_cs
@include_block world_types
layout(binding=0) readonly buffer route_pairs {RigidWorldRecord pairs[];};
layout(binding=1) readonly buffer route_metadata {RigidWorldRecord metadata[];};
layout(binding=2) readonly buffer route_owners {RigidWorldRecord owners[];};
layout(binding=3) buffer route_rigid {RigidWorldRecord rigid_entries[];};
layout(binding=4) buffer route_rigid_meta {RigidWorldRecord rigid_meta[];};
layout(binding=5) buffer route_surface {RigidWorldRecord surface_entries[];};
layout(binding=6) buffer route_surface_meta {RigidWorldRecord surface_meta[];};
layout(binding=7) buffer route_collision_meta {RigidWorldRecord collision_meta[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;uvec4 m=metadata[0].data;
 if(i==0u){rigid_meta[0].data=uvec4(m.y,0u,m.z,0u);surface_meta[0].data=uvec4(m.y,0u,m.z,0u);collision_meta[0].data=m;}
 if(i>=uint(rigid_entries.length()))return;rigid_entries[i].data=uvec4(0u);surface_entries[i].data=uvec4(0u);
 if(m.z!=0u||i>=m.y)return;uvec2 pair=pairs[i].data.xy;
 uint a=owners[pair.x].data.w,b=owners[pair.y].data.w;
 if(a<2u&&b<2u)rigid_entries[i].data=uvec4(pair,0u,1u);
 else if((a==0u&&b>=2u)||(b==0u&&a>=2u)||(a==1u&&b==3u)||(b==1u&&a==3u))surface_entries[i].data=uvec4(pair,0u,1u);
}
@end
@program rigid_world_route rigid_world_route_cs

// Granular worlds build rigid contacts at the same preadvanced prescribed poses
// used by RigidGrainStep, while retaining original poses for its one advancement.
@cs rigid_world_grain_collision_cs
@include_block world_types
struct WorldGrainAtomic {uint count;uint valid;uint flags;uint reserved_word;};
layout(binding=0) buffer grain_collision_poses {RigidWorldRecord poses[];};
layout(binding=1) buffer grain_collision_velocities {RigidWorldRecord velocities[];};
layout(binding=2) buffer grain_collision_settings {RigidWorldRecord settings[];};
layout(binding=3) buffer grain_collision_output {RigidWorldRecord output_poses[];};
layout(binding=4) buffer grain_collision_physics {WorldGrainAtomic physics[];};
layout(local_size_x=128) in;
bool finite4(vec4 v){return all(lessThanEqual(floatBitsToUint(v)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu)));}
void main(){uint i=gl_GlobalInvocationID.x,n=uint(poses.length())/2u;if(i>=n)return;
 for(uint k=0u;k<2u;++k)output_poses[k*n+i].data=poses[k*n+i].data;
 if(velocities[i].data.w!=2u)return;
 vec3 p=uintBitsToFloat(poses[i].data.xyz),v=uintBitsToFloat(velocities[i].data.xyz),w=uintBitsToFloat(velocities[n+i].data.xyz);vec4 q=uintBitsToFloat(poses[n+i].data);float dt=uintBitsToFloat(settings[0].data.x);
 float m=max(max(abs(q.x),abs(q.y)),max(abs(q.z),abs(q.w)));
 if(!finite4(vec4(p,dt))||!finite4(vec4(v,0))||!finite4(vec4(w,0))||!finite4(q)||m<uintBitsToFloat(0x00800000u)){atomicOr(physics[0].flags,4194304u);return;}
 q=m>=.5&&m<=1.0?q:q/m;q/=sqrt(dot(q,q));vec3 d=w*dt;
 vec4 next=vec4(q.xyz+.5*(q.w*d+cross(d,q.xyz)),q.w-.5*dot(d,q.xyz));next/=sqrt(dot(next,next));p+=v*dt;
 if(!finite4(vec4(p,0))||!finite4(next)){atomicOr(physics[0].flags,4194304u);return;}
 output_poses[i].data.xyz=floatBitsToUint(p);output_poses[n+i].data=floatBitsToUint(next);
}
@end
@program rigid_world_grain_collision rigid_world_grain_collision_cs

@cs rigid_world_grain_stage_cs
@include_block world_types
layout(binding=0) buffer grain_stage_spheres {RigidWorldRecord spheres[];};
layout(binding=1) buffer grain_stage_previous {RigidWorldRecord previous[];};
layout(binding=2) buffer grain_stage_metadata {RigidWorldRecord grains[];};
layout(binding=3) buffer grain_stage_physics {RigidWorldRecord physics[];};
layout(binding=4) buffer grain_stage_collision {RigidWorldRecord collision[];};
layout(binding=5) buffer grain_stage_integration {RigidWorldRecord integration_settings[];};
layout(binding=6) buffer grain_stage_settings {RigidWorldRecord grain_settings[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<uint(spheres.length()))previous[i].data=spheres[i].data;
 if(i==0u){grain_settings[0].data.x=integration_settings[0].data.x;uint e=grains[0].data.z|physics[0].data.z;if(grains[0].data.x>uint(spheres.length()))e|=1u;
 grains[0].data.y=0u;grains[0].data.z=e;physics[0].data.z=e;collision[0].data.z|=e;}
}
@end
@program rigid_world_grain_stage rigid_world_grain_stage_cs

@cs rigid_world_grain_previous_cs
@include_block world_types
layout(binding=0) buffer grain_previous_trial {RigidWorldRecord trial[];};
layout(binding=1) buffer grain_previous_saved {RigidWorldRecord previous[];};
layout(binding=2) buffer grain_previous_physics {RigidWorldRecord physics[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<uint(trial.length())&&physics[0].data.z==0u)previous[i].data=trial[i].data;}
@end
@program rigid_world_grain_previous rigid_world_grain_previous_cs

@cs rigid_world_grain_limit_cs
@include_block world_types
layout(binding=0) buffer grain_limit_metadata {RigidWorldRecord grains[];};
layout(binding=1) buffer grain_limit_physics {RigidWorldRecord physics[];};
layout(binding=2) buffer grain_limit_internal {RigidWorldRecord internal_contacts[];};
layout(binding=3) buffer grain_limit_boundary {RigidWorldRecord boundary_contacts[];};
layout(binding=4) readonly buffer grain_limit_parameters {RigidWorldRecord limits[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 a=internal_contacts[0].data,b=boundary_contacts[0].data;
 uint e=grains[0].data.z|physics[0].data.z|a.z|b.z,limit=limits[0].data.x;
 if(a.y>limit||b.y>limit-min(a.y,limit))e|=64u;
 grains[0].data.z=e;physics[0].data.z=e;if(e!=0u){grains[0].data.y=0u;physics[0].data.y=0u;}}
@end
@program rigid_world_grain_limit rigid_world_grain_limit_cs

@cs rigid_world_grain_surface_limit_cs
@include_block world_types
layout(binding=0) buffer gsl_grains {RigidWorldRecord grains[];};
layout(binding=1) buffer gsl_physics {RigidWorldRecord physics[];};
layout(binding=2) buffer gsl_internal {RigidWorldRecord internal_contacts[];};
layout(binding=3) buffer gsl_boundary {RigidWorldRecord boundary_contacts[];};
layout(binding=4) readonly buffer gsl_limits {RigidWorldRecord limits[];};
layout(binding=5) buffer gsl_surface {RigidWorldRecord surface_contacts[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;
 uvec4 a=internal_contacts[0].data,b=boundary_contacts[0].data,c=surface_contacts[0].data;
 uint e=grains[0].data.z|physics[0].data.z|a.z|b.z|c.z,limit=limits[0].data.x;
 if(a.y>limit||b.y>limit-min(a.y,limit))e|=64u;
 uint remaining=limit-min(a.y,limit);remaining-=min(b.y,remaining);if(c.y>remaining)e|=64u;
 grains[0].data.z=e;physics[0].data.z=e;surface_contacts[0].data.z=e;
 if(e!=0u){grains[0].data.y=0u;physics[0].data.y=0u;surface_contacts[0].data.y=0u;}}
@end
@program rigid_world_grain_surface_limit rigid_world_grain_surface_limit_cs

// Inactive bounded submissions are discarded through the per-attempt checkpoint.
@cs rigid_world_attempt_cs
@include_block world_types
layout(binding=0) buffer rwa_attempt {RigidWorldRecord attempt[];};
layout(binding=1) buffer rwa_settings {RigidWorldRecord settings[];};
layout(binding=2) buffer rwa_control {RigidWorldRecord control[];};
layout(binding=3) buffer rwa_metadata {RigidWorldRecord metadata[];};
layout(binding=4) buffer rwa_inactive {RigidWorldRecord inactive_meta[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 a=attempt[0].data;
 settings[0].data.x=a.x;control[1].data=a;inactive_meta[0].data=uvec4(0u,0u,a.y==0u?1u:0u,0u);
 if(a.y==0u)metadata[0].data.z|=0x80000000u;}
@end
@program rigid_world_attempt rigid_world_attempt_cs
@cs rigid_world_retry_finish_cs
@include_block world_types
layout(binding=0) buffer rwrf_state {RigidWorldRecord state[];};
layout(binding=1) buffer rwrf_metadata {RigidWorldRecord metadata[];};
layout(binding=2) buffer rwrf_clock {RigidWorldRecord clock_state[];};
layout(binding=3) buffer rwrf_settings {RigidWorldRecord settings[];};
layout(binding=7) readonly buffer rwrf_parameters {RigidWorldRecord parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uint error=state[0].data.z==1u?0u:state[1].data.z;
 metadata[0].data.z|=error;if(error!=0u)metadata[0].data.y=0u;
 clock_state[0].data.z|=error;clock_state[0].data.w=error==0u?1u:0u;
 settings[0].data.x=parameters[2].data.w;}
@end
@program rigid_world_retry_finish rigid_world_retry_finish_cs
@cs rigid_world_retry_previous_cs
@include_block world_types
layout(binding=0) buffer rwrp_initial {RigidWorldRecord initial[];};
layout(binding=1) buffer rwrp_previous {RigidWorldRecord previous[];};
layout(binding=2) buffer rwrp_state {RigidWorldRecord state[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<uint(previous.length())&&state[0].data.z==1u)previous[i].data=initial[i].data;}
@end
@program rigid_world_retry_previous rigid_world_retry_previous_cs
@cs rigid_world_retry_error_cs
@include_block world_types
layout(binding=0) buffer rwre_metadata {RigidWorldRecord metadata[];};
layout(binding=1) buffer rwre_domain {RigidWorldRecord domain_meta[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;domain_meta[0].data.z|=metadata[0].data.z;if(domain_meta[0].data.z!=0u)domain_meta[0].data.y=0u;}
@end
@program rigid_world_retry_error rigid_world_retry_error_cs
@cs rigid_world_mpm_prepare_cs
@include_block world_types
layout(binding=0) buffer rwmp_world{RigidWorldRecord world_metadata[];};
layout(binding=1) buffer rwmp_integration{RigidWorldRecord integration[];};
layout(binding=2) buffer rwmp_grid{RigidWorldRecord geometry[];};
layout(binding=3) buffer rwmp_settings{RigidWorldRecord settings[];};
layout(binding=4) buffer rwmp_metadata{RigidWorldRecord metadata[];};
layout(binding=5) buffer rwmp_points{RigidWorldRecord points[];};
layout(binding=6) buffer rwmp_previous{RigidWorldRecord previous[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<uint(points.length()))previous[i].data=points[i].data;if(i==0u){settings[0].data=integration[0].data;metadata[0].data=uvec4(geometry[1].data.w,0u,world_metadata[0].data.z,0u);}}
@end
@program rigid_world_mpm_prepare rigid_world_mpm_prepare_cs
@cs rigid_world_mpm_previous_cs
@include_block world_types
layout(binding=0) buffer rwmu_trial{RigidWorldRecord trial[];};
layout(binding=1) buffer rwmu_previous{RigidWorldRecord previous[];};
layout(binding=2) buffer rwmu_metadata{RigidWorldRecord metadata[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<uint(previous.length())&&metadata[0].data.z==0u)previous[i].data=trial[i].data;}
@end
@program rigid_world_mpm_previous rigid_world_mpm_previous_cs

@cs rigid_world_constraint_settings_cs
@include_block world_types
layout(binding=0) buffer rwcs_definitions{RigidWorldRecord definitions[];};
layout(binding=1) readonly buffer rwcs_settings{RigidWorldRecord settings[];};
layout(binding=2) readonly buffer rwcs_commands{RigidWorldRecord commands[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(3u*i+2u>=uint(definitions.length()))return;
 if(definitions[3u*i+2u].data.z==2u)definitions[3u*i+2u].data.w=settings[0].data.x;
 uint count=min(commands[0].data.x,(uint(commands.length())-1u)/3u);
 for(uint k=0u;k<count;++k){uvec4 key=commands[1u+3u*k].data;
  if(key.w==2u&&key.x==i&&definitions[3u*i+2u].data.z==0u){definitions[3u*i].data.w=0u;definitions[3u*i+1u].data.w=0u;}}
}
@end
@program rigid_world_constraint_settings rigid_world_constraint_settings_cs
