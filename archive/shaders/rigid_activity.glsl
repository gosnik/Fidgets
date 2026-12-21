@block activity_types
struct ActivityRecord {uvec4 data;};
@end
@cs activity_prepare_cs
@include_block activity_types
layout(binding=0) buffer activity_state {ActivityRecord activity[];};
layout(binding=1) readonly buffer activity_properties {ActivityRecord properties[];};
layout(binding=2) readonly buffer activity_velocity {ActivityRecord velocities[];};
layout(binding=3) readonly buffer activity_joints {ActivityRecord joints[];};
layout(binding=4) readonly buffer activity_contacts {ActivityRecord contacts[];};
layout(binding=5) readonly buffer activity_contact_meta {ActivityRecord contact_meta[];};
layout(binding=6) buffer activity_metadata {ActivityRecord metadata[];};
layout(binding=7) readonly buffer activity_commands {ActivityRecord live[];};
layout(local_size_x=128) in;
shared uint parent[512];
shared uint hook[512];
shared uint awake[512];
shared uint changed[512];
shared uint scan[512];
shared uint graph_changed[1];
shared uint error_state[1];
bool dynamic_body(uint i) {return (properties[i].data.x&0x7fffffffu)!=0u&&velocities[i].data.w==1u;}
bool moving(uint i) {return any(notEqual(velocities[i].data.xyz&uvec3(0x7fffffffu),uvec3(0u)))||any(notEqual(velocities[activity[1].data.x+i].data.xyz&uvec3(0x7fffffffu),uvec3(0u)));}
void main(){
 uint n=min(activity[1].data.x,512u);
 uint lane=gl_LocalInvocationID.x;
 barrier();
 for(uint i=lane;i<n;i+=128u){parent[i]=i;hook[i]=i;awake[i]=0u;changed[i]=0u;
 }
 barrier();
 // One owner preserves unrelated error bits while avoiding shared buffer races.
 if(lane==0u){for(uint i=0u;i<n;++i)if(velocities[i].data.w>2u||
  (velocities[i].data.w==1u&&(!all(greaterThanEqual(uintBitsToFloat(properties[i].data),vec4(exp2(-20.0))))||
   !all(lessThanEqual(uintBitsToFloat(properties[i].data),vec4(exp2(20.0)))))))metadata[0].data.z|=8192u;
  error_state[0]=metadata[0].data.z;}
 barrier();
 // Root-owned min hooking: a root scans edges incident to any member of its
 // component. Components only merge towards a lower root and never split.
 // Four parallel rounds handle the usual case; a lane-0 completion below keeps
 // arbitrary long or adversarial graphs exact without charging every frame for
 // thousands of workgroup barriers.
 uint count=min(contact_meta[0].data.y,uint(contacts.length())/11u);
 if(lane==0u)graph_changed[0]=1u;
 barrier();
 for(uint phase=0u;phase<4u;++phase){
  for(uint r=lane;r<n;r+=128u){uint best=parent[r];if(graph_changed[0]!=0u&&parent[r]==r&&dynamic_body(r)){
   for(uint q=0u;q<uint(joints.length());++q){uvec4 e=joints[q].data;if(e.z==0u)continue;
    if(e.x<n&&e.y<n&&dynamic_body(e.x)&&dynamic_body(e.y)&&parent[e.x]==r)best=min(best,parent[e.y]);
    if(e.x<n&&e.y<n&&dynamic_body(e.x)&&dynamic_body(e.y)&&parent[e.y]==r)best=min(best,parent[e.x]);}
   for(uint q=0u;q<count;++q){uvec4 e=contacts[11u*q+1u].data;
    if(e.x<n&&e.y<n&&dynamic_body(e.x)&&dynamic_body(e.y)&&parent[e.x]==r)best=min(best,parent[e.y]);
    if(e.x<n&&e.y<n&&dynamic_body(e.x)&&dynamic_body(e.y)&&parent[e.y]==r)best=min(best,parent[e.x]);}
  }hook[r]=best;}
  barrier();
  if(lane==0u){graph_changed[0]=0u;for(uint i=0u;i<n;++i)if(hook[i]!=parent[i]){graph_changed[0]=1u;break;}}
  barrier();
  for(uint i=lane;i<n;i+=128u)parent[i]=hook[i];
  barrier();
  // Fully flatten before the next root-owned edge pass.  hook is the second
  // parent buffer, so every read completes before its corresponding write.
  for(uint jump=0u;jump<9u;++jump){for(uint i=lane;i<n;i+=128u)hook[i]=parent[parent[i]];barrier();for(uint i=lane;i<n;i+=128u)parent[i]=hook[i];barrier();}
 }
 // Long chains which still changed after four parallel phases are completed by
 // one lane.  This path remains deterministic and preserves the minimum body
 // index as the canonical component label.
 if(lane==0u&&graph_changed[0]!=0u){
  for(uint q=0u;q<uint(joints.length());++q){uvec4 e=joints[q].data;if(e.z==0u||e.x>=n||e.y>=n||!dynamic_body(e.x)||!dynamic_body(e.y))continue;
   uint x=e.x,y=e.y;for(uint k=0u;k<512u;++k){uint p=parent[x];if(p==x)break;x=p;}for(uint k=0u;k<512u;++k){uint p=parent[y];if(p==y)break;y=p;}if(x!=y)parent[max(x,y)]=min(x,y);}
  for(uint q=0u;q<count;++q){uvec4 e=contacts[11u*q+1u].data;if(e.x>=n||e.y>=n||!dynamic_body(e.x)||!dynamic_body(e.y))continue;
   uint x=e.x,y=e.y;for(uint k=0u;k<512u;++k){uint p=parent[x];if(p==x)break;x=p;}for(uint k=0u;k<512u;++k){uint p=parent[y];if(p==y)break;y=p;}if(x!=y)parent[max(x,y)]=min(x,y);}
  for(uint i=0u;i<n;++i){uint r=i;for(uint k=0u;k<512u;++k){uint p=parent[r];if(p==r)break;r=p;}parent[i]=r;}
 }
 barrier();
 bool all_awake=activity[1].data.y==0u||(activity[2].data.w&1u)!=0u||activity[1].data.z!=0u||error_state[0]!=0u;
 barrier();
 // Any live impulse wakes its whole island, even below sleep thresholds.
 // Joint releases conservatively wake every island: joint edges remain a safe
 // superset until the topology producer edits/removes them.
 uint commands=min(live[0].data.x,(uint(live.length())-1u)/3u);
 // Each root is owned by exactly one lane.  It gathers every wake source for
 // its island, so awake/changed have no concurrent writers.
 for(uint r=lane;r<n;r+=128u){if(parent[r]!=r||!dynamic_body(r))continue;uint aw=0u,ch=0u;
  for(uint i=0u;i<n;++i)if(dynamic_body(i)&&parent[i]==r){uvec4 old=activity[4u+i].data;
   if(all_awake||old.x==0u)aw=1u;
   if(activity[1].data.w!=0u){aw=1u;ch=1u;}
   if(old.z!=r||(old.x!=0u&&moving(i))){aw=1u;ch=1u;}
  }
  for(uint i=0u;i<commands;++i){uvec4 cmd=live[1u+3u*i].data;if(cmd.w==2u){aw=1u;ch=1u;}else if(cmd.x<n&&dynamic_body(cmd.x)&&parent[cmd.x]==r){aw=1u;ch=1u;}}
  for(uint i=0u;i<count;++i){uvec4 e=contacts[11u*i+1u].data;if(e.x>=n||e.y>=n)continue;
   if(dynamic_body(e.x)&&parent[e.x]==r&&velocities[e.y].data.w==2u&&moving(e.y)){aw=1u;ch=1u;}
   if(dynamic_body(e.y)&&parent[e.y]==r&&velocities[e.x].data.w==2u&&moving(e.x)){aw=1u;ch=1u;}}
  for(uint i=0u;i<uint(joints.length());++i){uvec4 e=joints[i].data;if(e.z==0u||e.x>=n||e.y>=n)continue;
   if(dynamic_body(e.x)&&parent[e.x]==r&&velocities[e.y].data.w==2u&&moving(e.y)){aw=1u;ch=1u;}
   if(dynamic_body(e.y)&&parent[e.y]==r&&velocities[e.x].data.w==2u&&moving(e.x)){aw=1u;ch=1u;}}
  awake[r]=aw;changed[r]=ch;
 }
 barrier();
 for(uint i=lane;i<n;i+=128u){uint r=parent[i];activity[4u+i].data.z=r;activity[4u+i].data.w=velocities[i].data.w;
  activity[4u+2u*n+i].data=uvec4(awake[i],changed[i],0u,0u);
  uint enabled=dynamic_body(i)&&awake[r]!=0u?1u:0u;scan[i]=enabled;
 }
 barrier();
 // Inclusive Hillis-Steele scan keeps the compact active stream in body order.
 for(uint offset=1u;offset<512u;offset*=2u){for(uint i=lane;i<n;i+=128u)hook[i]=scan[i]+(i>=offset?scan[i-offset]:0u);barrier();for(uint i=lane;i<n;i+=128u)scan[i]=hook[i];barrier();}
 for(uint i=lane;i<n;i+=128u)if(dynamic_body(i)&&awake[parent[i]]!=0u)activity[4u+n+scan[i]-1u].data=uvec4(i,0u,0u,0u);
 barrier();
 if(lane==0u){uint total=0u,awake_count=0u,islands=0u;for(uint i=0u;i<n;++i)if(dynamic_body(i)){total++;if(parent[i]==i)islands++;if(awake[parent[i]]!=0u)awake_count++;}activity[0].data=uvec4((awake_count+127u)/128u,1u,1u,awake_count);activity[3].data=uvec4(total,awake_count,total-awake_count,islands);}
}
@end
@program activity_prepare activity_prepare_cs

@cs activity_mask_cs
@include_block activity_types
layout(binding=0) readonly buffer mask_state {ActivityRecord activity[];};
layout(binding=1) readonly buffer mask_original {ActivityRecord original[];};
layout(binding=2) buffer mask_velocity {ActivityRecord velocities[];};
layout(binding=3) buffer mask_properties {ActivityRecord properties[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,n=activity[1].data.x;if(i>=n)return;
 bool dynamic=activity[4u+i].data.w==1u;
 properties[i].data=dynamic?uvec4(0u):original[i].data;
 if(dynamic){velocities[i].data.w=0u;uint r=activity[4u+i].data.z;
  if(activity[4u+2u*n+r].data.x==0u){
   velocities[i].data.xyz=uvec3(0u);velocities[n+i].data.xyz=uvec3(0u);velocities[2u*n+i].data.xyz=uvec3(0u);
  }
 }
}
@end
@program activity_mask activity_mask_cs

@cs activity_apply_cs
@include_block activity_types
layout(binding=0) readonly buffer apply_state {ActivityRecord activity[];};
layout(binding=1) readonly buffer apply_original {ActivityRecord original[];};
layout(binding=2) buffer apply_velocity {ActivityRecord velocities[];};
layout(binding=3) buffer apply_properties {ActivityRecord properties[];};
layout(local_size_x=128) in;
void main(){uint k=gl_GlobalInvocationID.x,n=activity[1].data.x;if(k>=activity[0].data.w)return;
 uint i=activity[4u+n+k].data.x;if(i>=n)return;
 properties[i].data=original[i].data;velocities[i].data.w=activity[4u+i].data.w;
}
@end
@program activity_apply activity_apply_cs

@cs activity_finish_cs
@include_block activity_types
layout(binding=0) buffer finish_state {ActivityRecord activity[];};
layout(binding=1) buffer finish_velocity {ActivityRecord velocities[];};
layout(binding=2) readonly buffer finish_metadata {ActivityRecord metadata[];};
layout(binding=3) readonly buffer finish_settings {ActivityRecord settings[];};
layout(local_size_x=128) in;
shared uint quiet[512];
shared uint elapsed[512];
shared uint asleep_flag[512];
void main(){
 uint n=activity[1].data.x;float dt=uintBitsToFloat(settings[0].data.x);
 vec3 limits=uintBitsToFloat(activity[2].data.xyz);
 uint lane=gl_LocalInvocationID.x;
 for(uint i=lane;i<n;i+=128u){quiet[i]=1u;elapsed[i]=floatBitsToUint(limits.z);}
 barrier();
 for(uint r=lane;r<n;r+=128u){if(metadata[0].data.z!=0u||activity[4u+r].data.z!=r)continue;
  uint q=1u,age=floatBitsToUint(limits.z);for(uint i=0u;i<n;++i){uvec4 s=activity[4u+i].data;if(s.w!=1u||s.z!=r)continue;
   vec3 v=uintBitsToFloat(velocities[i].data.xyz),w=uintBitsToFloat(velocities[n+i].data.xyz);
   if(!(dot(v,v)<=limits.x*limits.x)||!(dot(w,w)<=limits.y*limits.y)||activity[4u+2u*n+r].data.y!=0u)q=0u;
   age=min(age,s.y);
  }quiet[r]=q;elapsed[r]=age;
 }
 barrier();
 for(uint i=lane;i<n;i+=128u){asleep_flag[i]=0u;if(metadata[0].data.z!=0u)continue;uvec4 s=activity[4u+i].data;if(s.w!=1u)continue;
  float time=quiet[s.z]!=0u?min(limits.z,uintBitsToFloat(elapsed[s.z])+dt):0.0;
  bool asleep=activity[1].data.y!=0u&&(activity[2].data.w&1u)==0u&&activity[1].data.z==0u&&time>=limits.z;
  asleep_flag[i]=asleep?1u:0u;
  activity[4u+i].data.x=asleep?1u:0u;activity[4u+i].data.y=floatBitsToUint(time);
  velocities[i].data.w=s.w;
  if(asleep){velocities[i].data.xyz=uvec3(0u);velocities[n+i].data.xyz=uvec3(0u);velocities[2u*n+i].data.xyz=uvec3(0u);}
 }
 barrier();
 if(lane==0u&&metadata[0].data.z==0u){uint count=0u;for(uint i=0u;i<n;++i)count+=asleep_flag[i];activity[3].data.y=activity[3].data.x-count;activity[3].data.z=count;}
}
@end
@program activity_finish activity_finish_cs

// Field changes wake every island; timestep changes during retries do not.
@cs activity_fields_cs
@include_block activity_types
layout(binding=0) buffer fields_state {ActivityRecord activity[];};
layout(binding=1) readonly buffer fields_settings {ActivityRecord settings[];};
layout(binding=2) readonly buffer fields_pointer {ActivityRecord pointer[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uint base=4u+3u*activity[1].data.x;
 uvec4 field=settings[0].data;field.x=0u;uvec4 policy=settings[1].data;
 bool held=(activity[2].data.w&2u)!=0u&&pointer[0].data.x!=0u;
 bool changed=activity[base+2u].data.x==0u||any(notEqual(activity[base].data,field))||any(notEqual(activity[base+1u].data,policy))||(activity[1].data.z!=uint(held));
 activity[1].data.z=held?1u:0u;activity[1].data.w=changed?1u:0u;activity[base].data=field;activity[base+1u].data=policy;activity[base+2u].data.x=1u;
}
@end
@program activity_fields activity_fields_cs
