// Recycled state uses read/write bindings so Sokol GL tracks write-after-read ordering.
// Only setup-time immutable parameters/topology retain read-only bindings.
@block attachment_types
struct AttachmentRecord {uvec4 data;};
struct AttachmentAtomic {uint count;uint valid;uint flags;uint reserved_word;};
bool attachment_finite(float x){return (floatBitsToUint(x)&0x7fffffffu)<=0x7f7fffffu;}
bool attachment_finite3(vec3 x){return all(lessThanEqual(floatBitsToUint(x)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)));}
vec3 attachment_rotate(vec4 q,vec3 x){vec3 t=2.0*cross(q.xyz,x);return x+q.w*t+cross(q.xyz,t);}
bool attachment_pose(vec3 p,vec4 q){return attachment_finite3(p)&&all(lessThanEqual(abs(p),vec3(exp2(20.0))))&&attachment_finite3(q.xyz)&&attachment_finite(q.w)&&abs(dot(q,q)-1.0)<.001;}
@end
@block attachment_gate_bindings
layout(binding=0) buffer gate_rigid {AttachmentRecord rigid_meta[];};
layout(binding=1) buffer gate_elastic {AttachmentRecord elastic_meta[];};
layout(binding=2) readonly buffer gate_parameters {AttachmentRecord parameters[];};
layout(binding=3) buffer gate_control {AttachmentRecord control[];};
layout(binding=4) buffer gate_settings {AttachmentRecord settings[];};
layout(binding=5) buffer gate_diagnostics {AttachmentRecord diagnostics[];};
void attachment_gate(bool finish){uvec4 p=parameters[0].data,r=rigid_meta[0].data,e=elastic_meta[0].data;uint error=r.z|e.z;vec4 s=uintBitsToFloat(settings[0].data);float dt2=s.x*s.x;
 if(r.x!=p.x||e.x!=p.y)error|=1u;
 if(!attachment_finite(s.x)||s.x<=0.0||!attachment_finite(dt2)||dt2<=0.0||!attachment_finite(s.y)||s.y<0.0)error|=524288u;
 if(finish&&s.y>0.0&&(uintBitsToFloat(diagnostics[0].data.x)>s.y||uintBitsToFloat(diagnostics[0].data.y)>s.y))error|=2097152u;
 r.z=error;e.z=error;r.y=error==0u?r.x:0u;e.y=error==0u?e.x:0u;rigid_meta[0].data=r;elastic_meta[0].data=e;control[0].data=uvec4(p.xyz,error);
}
@end
@cs attachment_gate_cs
@include_block attachment_types
@include_block attachment_gate_bindings
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u)attachment_gate(false);}
@end
@program attachment_gate attachment_gate_cs
@cs attachment_finish_cs
@include_block attachment_types
@include_block attachment_gate_bindings
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u)attachment_gate(true);}
@end
@program attachment_finish attachment_finish_cs
@cs attachment_begin_cs
@include_block attachment_types
layout(binding=0) buffer begin_properties {AttachmentRecord properties[];};
layout(binding=1) buffer begin_nodes {AttachmentRecord nodes[];};
layout(binding=2) readonly buffer begin_definitions {AttachmentRecord definitions[];};
layout(binding=3) buffer begin_state {AttachmentRecord state[];};
layout(binding=4) buffer begin_settings {AttachmentRecord settings[];};
layout(binding=5) buffer begin_metadata {AttachmentAtomic metadata[];};
layout(binding=6) buffer begin_control {AttachmentRecord control[];};
layout(binding=7) buffer begin_diagnostics {AttachmentRecord diagnostics[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(control[0].data.w!=0u)return;if(i==0u)diagnostics[0].data=uvec4(0u);if(i>=control[0].data.z)return;
 uvec2 ids=definitions[2u*i].data.xy;vec4 node=uintBitsToFloat(nodes[ids.y].data);float mass=uintBitsToFloat(properties[ids.x].data.x),dt=uintBitsToFloat(settings[0].data.x);
 if(!attachment_finite3(node.xyz)||!attachment_finite(node.w)||node.w<=0.0||!attachment_finite(mass)||mass<0.0){atomicOr(metadata[0].flags,524288u);return;}
 float node_mass=1.0/node.w,rho=(mass>0.0?sqrt(node_mass*mass):node_mass)/(dt*dt);
 if(!attachment_finite(rho)||rho<=0.0){atomicOr(metadata[0].flags,524288u);return;}
 state[2u*i].data=floatBitsToUint(vec4(0.0,0.0,0.0,rho));state[2u*i+1u].data=uvec4(floatBitsToUint(node.xyz),0u);
}
@end
@program attachment_begin attachment_begin_cs
@cs attachment_assemble_cs
@include_block attachment_types
layout(binding=0) buffer assemble_poses {AttachmentRecord poses[];};
layout(binding=1) buffer assemble_nodes {AttachmentRecord nodes[];};
layout(binding=2) readonly buffer assemble_definitions {AttachmentRecord definitions[];};
layout(binding=3) buffer assemble_state {AttachmentRecord state[];};
layout(binding=4) readonly buffer assemble_adjacency {AttachmentRecord adjacency[];};
layout(binding=5) buffer assemble_forces {AttachmentRecord forces[];};
layout(binding=6) buffer assemble_metadata {AttachmentAtomic metadata[];};
layout(binding=7) buffer assemble_control {AttachmentRecord control[];};
layout(local_size_x=128) in;
float h[36],g[6];
void main(){uint body=gl_GlobalInvocationID.x,n=control[0].data.x;if(body>=n)return;
 for(uint k=0u;k<7u;++k)forces[k*n+body].data=uvec4(0u);if(control[0].data.w!=0u)return;
 vec3 p=uintBitsToFloat(poses[body].data.xyz);vec4 q=uintBitsToFloat(poses[n+body].data);
 if(!attachment_pose(p,q)){atomicOr(metadata[0].flags,8192u);return;}
 for(int k=0;k<36;++k)h[k]=0.0;for(int k=0;k<6;++k)g[k]=0.0;
 uvec2 range=adjacency[body].data.xy;
 for(uint entry=range.x;entry<range.y;++entry){uint a=adjacency[entry].data.x,node=definitions[2u*a].data.y;
  vec3 local=uintBitsToFloat(definitions[2u*a+1u].data.xyz),r=attachment_rotate(q,local),point=uintBitsToFloat(nodes[node].data.xyz);vec4 dual=uintBitsToFloat(state[2u*a].data);
  vec3 c=(point-dual.xyz)-(p+r),force=dual.w*c;
  if(!attachment_finite3(r)||!attachment_finite3(point)||!attachment_finite3(force)){atomicOr(metadata[0].flags,8192u);return;}
  for(int axis=0;axis<3;++axis){vec3 unit_axis=vec3(0.0);unit_axis[axis]=1.0;vec3 angular=-cross(r,unit_axis);float j[6];
   for(int k=0;k<3;++k){j[k]=-unit_axis[k];j[3+k]=angular[k];}
   for(int row=0;row<6;++row){g[row]+=j[row]*force[axis];for(int col=0;col<=row;++col)h[row*6+col]+=dual.w*j[row]*j[col];}
   vec3 column=-r*force[axis];column[axis]-=dot(-r,force);h[(axis+3)*6+axis+3]+=length(column);
  }
 }
 float packed[28];int at=0;
 for(int row=0;row<6;++row)for(int col=0;col<=row;++col)packed[at++]=h[row*6+col];
 for(int k=0;k<6;++k)packed[21+k]=g[k];packed[27]=0.0;
 for(int k=0;k<27;++k)if(!attachment_finite(packed[k])||abs(packed[k])>exp2(60.0)){atomicOr(metadata[0].flags,8192u);return;}
 for(uint k=0u;k<7u;++k)forces[k*n+body].data=floatBitsToUint(vec4(packed[4u*k],packed[4u*k+1u],packed[4u*k+2u],packed[4u*k+3u]));
}
@end
@program attachment_assemble attachment_assemble_cs
@cs attachment_targets_cs
@include_block attachment_types
layout(binding=0) buffer targets_poses {AttachmentRecord poses[];};
layout(binding=1) buffer targets_nodes {AttachmentRecord nodes[];};
layout(binding=2) readonly buffer targets_definitions {AttachmentRecord definitions[];};
layout(binding=3) buffer targets_state {AttachmentRecord state[];};
layout(binding=4) buffer targets_output {AttachmentRecord target_values[];};
layout(binding=5) buffer targets_metadata {AttachmentAtomic metadata[];};
layout(binding=6) buffer targets_control {AttachmentRecord control[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=control[0].data.z||control[0].data.w!=0u)return;uvec2 ids=definitions[2u*i].data.xy;
 vec3 p=uintBitsToFloat(poses[ids.x].data.xyz);vec4 q=uintBitsToFloat(poses[control[0].data.x+ids.x].data),dual=uintBitsToFloat(state[2u*i].data);
 vec3 point=p+attachment_rotate(q,uintBitsToFloat(definitions[2u*i+1u].data.xyz))+dual.xyz,old=uintBitsToFloat(nodes[ids.y].data.xyz);
 if(!attachment_pose(p,q)||!attachment_finite3(point)||!attachment_finite3(old)){atomicOr(metadata[0].flags,8192u);return;}
 target_values[i].data=floatBitsToUint(vec4(point,dual.w));state[2u*i+1u].data=uvec4(floatBitsToUint(old),0u);
}
@end
@program attachment_targets attachment_targets_cs
@cs attachment_reset_residual_cs
@include_block attachment_types
layout(binding=0) buffer reset_diagnostics {AttachmentRecord diagnostics[];};
layout(binding=1) buffer reset_control {AttachmentRecord control[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u&&control[0].data.w==0u)diagnostics[0].data=uvec4(0u,0u,diagnostics[0].data.z+1u,0u);}
@end
@program attachment_reset_residual attachment_reset_residual_cs
@cs attachment_dual_cs
@include_block attachment_types
layout(binding=0) buffer dual_poses {AttachmentRecord poses[];};
layout(binding=1) buffer dual_nodes {AttachmentRecord nodes[];};
layout(binding=2) readonly buffer dual_definitions {AttachmentRecord definitions[];};
layout(binding=3) buffer dual_state {AttachmentRecord state[];};
layout(binding=4) buffer dual_diagnostics {AttachmentAtomic diagnostics[];};
layout(binding=5) buffer dual_metadata {AttachmentAtomic metadata[];};
layout(binding=6) buffer dual_control {AttachmentRecord control[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=control[0].data.z||control[0].data.w!=0u)return;uvec2 ids=definitions[2u*i].data.xy;
 vec3 p=uintBitsToFloat(poses[ids.x].data.xyz);vec4 q=uintBitsToFloat(poses[control[0].data.x+ids.x].data),dual=uintBitsToFloat(state[2u*i].data);
 vec3 point=p+attachment_rotate(q,uintBitsToFloat(definitions[2u*i+1u].data.xyz)),node=uintBitsToFloat(nodes[ids.y].data.xyz),old=uintBitsToFloat(state[2u*i+1u].data.xyz);
 vec3 gap=point-node,next=dual.xyz+gap;float primal=length(gap),change=length(node-old);
 if(!attachment_pose(p,q)||!attachment_finite3(next)||!attachment_finite(primal)||!attachment_finite(change)){atomicOr(metadata[0].flags,524288u);return;}
 state[2u*i].data.xyz=floatBitsToUint(next);atomicMax(diagnostics[0].count,floatBitsToUint(primal));atomicMax(diagnostics[0].valid,floatBitsToUint(change));
}
@end
@program attachment_dual attachment_dual_cs
@cs attachment_commit_cs
@include_block attachment_types
layout(binding=0) buffer commit_state {AttachmentRecord state[];};
layout(binding=1) buffer commit_history {AttachmentRecord history[];};
layout(binding=2) buffer commit_control {AttachmentRecord control[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<control[0].data.z&&control[0].data.w==0u)history[i].data=state[2u*i].data;}
@end
@program attachment_commit attachment_commit_cs
