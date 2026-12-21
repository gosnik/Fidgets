@block rigid_solve_types
struct RigidSolveRecord {uvec4 data;};
@end
@cs rigid_solve_prepare_cs
@include_block rigid_solve_types
layout(binding=0) buffer prepare_joints {RigidSolveRecord joints[];};
layout(binding=1) buffer prepare_contacts {RigidSolveRecord contacts[];};
layout(binding=2) buffer prepare_physics {RigidSolveRecord physics[];};
layout(binding=3) buffer prepare_control {RigidSolveRecord control[];};
layout(binding=4) buffer prepare_joint_meta {RigidSolveRecord joint_meta[];};
layout(binding=5) buffer prepare_contact_meta {RigidSolveRecord contact_meta[];};
layout(binding=6) buffer prepare_union_meta {RigidSolveRecord union_meta[];};
layout(binding=7) readonly buffer prepare_parameters {RigidSolveRecord parameters[];};
layout(local_size_x=32) in;
void main() {
 if(gl_GlobalInvocationID.x!=0u)return;
 uvec4 j=joints[0].data,c=contacts[0].data,m=physics[0].data,p=parameters[0].data;
 uint error=j.z|c.z|m.z;
 if(m.x>p.x||j.x!=m.x||c.x!=m.x||j.y>p.y||c.y>p.z)error|=1u;
 control[0].data=uvec4(m.x,j.y,c.y,error);
 joint_meta[0].data=uvec4(m.x,error==0u?j.y:0u,error,j.w);
 contact_meta[0].data=uvec4(m.x,error==0u?c.y:0u,error,c.w);
 union_meta[0].data=uvec4(m.x,error==0u?j.y+c.y:0u,error,m.w);
 physics[0].data.z=error;
}
@end
@program rigid_solve_prepare rigid_solve_prepare_cs
@cs rigid_solve_join_cs
@include_block rigid_solve_types
layout(binding=0) buffer join_joints {RigidSolveRecord joints[];};
layout(binding=1) buffer join_cache {RigidSolveRecord cache[];};
layout(binding=2) buffer join_properties {RigidSolveRecord properties[];};
layout(binding=3) buffer join_vertices {RigidSolveRecord vertices[];};
layout(binding=4) buffer join_edges {RigidSolveRecord edges[];};
layout(binding=5) buffer join_contact_edges {RigidSolveRecord contact_edges[];};
layout(binding=6) buffer join_control {RigidSolveRecord control[];};
layout(binding=7) readonly buffer join_parameters {RigidSolveRecord parameters[];};
layout(local_size_x=128) in;
void main() {
 uint i=gl_GlobalInvocationID.x;uvec4 p=parameters[0].data,m=control[0].data;
 if(i<p.x)vertices[i].data=uvec4(m.w==0u&&i<m.x&&(properties[i].data.x&0x7fffffffu)!=0u?1u:0u,0u,0u,0u);
 if(m.w!=0u)return;
 if(i<m.y)edges[i].data=joints[i].data;
 if(i<m.z){uvec4 e=cache[11u*i+1u].data;contact_edges[i].data=e;edges[m.y+i].data=e;}
}
@end
@program rigid_solve_join rigid_solve_join_cs
@block rigid_solve_combine_body
@include_block rigid_solve_types
layout(binding=0) buffer combine_joint_forces {RigidSolveRecord joint_forces[];};
layout(binding=1) buffer combine_contact_forces {RigidSolveRecord contact_forces[];};
layout(binding=2) buffer combine_joint_properties {RigidSolveRecord joint_properties[];};
layout(binding=3) buffer combine_contact_properties {RigidSolveRecord contact_properties[];};
layout(binding=4) buffer combine_forces {RigidSolveRecord forces[];};
layout(binding=5) buffer combine_properties {RigidSolveRecord properties[];};
layout(binding=6) buffer combine_errors {RigidSolveRecord errors[];};
layout(binding=7) buffer combine_metadata {RigidSolveRecord physics[];};
layout(local_size_x=128) in;
void combine_body(uint i) {
 uint n=uint(properties.length());if(i>=n)return;
 uvec4 a=uvec4(0u),b=uvec4(0u);
 if(physics[0].data.z==0u){a=joint_properties[i].data;b=contact_properties[i].data;}
 uint error=(any(notEqual(a,b))?4u:0u)|joint_forces[6u*n+i].data.w|contact_forces[6u*n+i].data.w;
 // Unselected family buffers can contain previous-color values or NaNs. Never
 // read them: both assemblers must agree on a complete property record mask.
 bool selected=error==0u&&(a.x&0x7fffffffu)!=0u;
 for(uint k=0u;k<7u;++k){uvec4 value=uvec4(0u);
  if(selected){vec4 x=uintBitsToFloat(joint_forces[k*n+i].data),y=uintBitsToFloat(contact_forces[k*n+i].data);
   if(k==6u){x.w=0.0;y.w=0.0;}vec4 sum=x+y;
   for(int lane=0;lane<4;++lane)if((floatBitsToUint(x[lane])&0x7fffffffu)>floatBitsToUint(exp2(60.0))||(floatBitsToUint(y[lane])&0x7fffffffu)>floatBitsToUint(exp2(60.0))||(floatBitsToUint(sum[lane])&0x7fffffffu)>floatBitsToUint(exp2(60.0)))error|=8192u;
   value=floatBitsToUint(sum);
  }forces[k*n+i].data=value;
 }
 properties[i].data=error==0u?a:uvec4(0u);errors[i].data=uvec4(0u,0u,0u,error);
}
@end
@cs rigid_solve_combine_cs
@include_block rigid_solve_combine_body
void main(){
 // The guarded sweep binds joint state here. The prepare pass has already
 // copied the common error to header 0 and set the current color in header 2.
 if (physics.length() > 1 && physics[2].data.w >= physics[3].data.x) return;
 combine_body(gl_GlobalInvocationID.x);
}
@end
@program rigid_solve_combine rigid_solve_combine_cs
@cs rigid_solve_combine_small_cs
@include_block rigid_solve_combine_body
shared uint combine_flags[128];
void main(){
 uint lane=gl_LocalInvocationID.x,error=0u;
 for(uint i=lane;i<uint(properties.length());i+=128u){combine_body(i);error|=errors[i].data.w;}
 combine_flags[lane]=error;barrier();
 for(uint stride=64u;stride>0u;stride>>=1u){if(lane<stride)combine_flags[lane]|=combine_flags[lane+stride];barrier();}
 if(lane==0u){physics[0].data.z|=combine_flags[0];physics[0].data.y=physics[0].data.z==0u?physics[0].data.x:0u;}
}
@end
@program rigid_solve_combine_small rigid_solve_combine_small_cs
@cs rigid_solve_reduce_cs
@include_block rigid_solve_types
layout(binding=0) buffer reduce_source {RigidSolveRecord source[];};
layout(binding=1) buffer reduce_output {RigidSolveRecord destination[];};
layout(binding=7) readonly buffer reduce_parameters {RigidSolveRecord parameters[];};
layout(local_size_x=128) in;
shared uint flags[128];
void main(){uint i=gl_GlobalInvocationID.x,lane=gl_LocalInvocationID.x;flags[lane]=i<parameters[0].data.x?source[i].data.w:0u;barrier();for(uint stride=64u;stride>0u;stride>>=1u){if(lane<stride)flags[lane]|=flags[lane+stride];barrier();}if(lane==0u)destination[gl_WorkGroupID.x].data=uvec4(0u,0u,0u,flags[0]);}
@end
@program rigid_solve_reduce rigid_solve_reduce_cs
@cs rigid_solve_publish_cs
@include_block rigid_solve_types
layout(binding=0) buffer publish_root {RigidSolveRecord root[];};
layout(binding=1) buffer publish_physics {RigidSolveRecord physics[];};
layout(local_size_x=128) in;
shared uint flags[128];
void main(){
 uint lane=gl_LocalInvocationID.x,error=0u;
 for(uint i=lane;i<uint(root.length());i+=128u)error|=root[i].data.w;
 flags[lane]=error;barrier();
 for(uint stride=64u;stride>0u;stride>>=1u){if(lane<stride)flags[lane]|=flags[lane+stride];barrier();}
 if(lane==0u){physics[0].data.z|=flags[0];physics[0].data.y=physics[0].data.z==0u?physics[0].data.x:0u;}
}
@end
@program rigid_solve_publish rigid_solve_publish_cs
@cs rigid_solve_timestep_cs
@include_block rigid_solve_types
layout(binding=0) buffer timestep_integration {RigidSolveRecord integration[];};
layout(binding=1) buffer timestep_primal {RigidSolveRecord primal[];};
layout(binding=2) buffer timestep_physics {RigidSolveRecord physics[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;if(integration[0].data.x!=primal[0].data.x)physics[0].data.z|=8192u;}
@end
@program rigid_solve_timestep rigid_solve_timestep_cs
@cs rigid_solve_external_cs
@include_block rigid_solve_types
struct ExternalAtomic {uint count;uint valid;uint flags;uint reserved_word;};
layout(binding=0) readonly buffer external_source {RigidSolveRecord external_forces[];};
layout(binding=1) readonly buffer external_selected {RigidSolveRecord selected[];};
layout(binding=2) buffer external_combined {RigidSolveRecord combined[];};
layout(binding=3) buffer external_metadata {ExternalAtomic metadata[];};
layout(binding=4) readonly buffer external_step {RigidSolveRecord step_data[];};
layout(local_size_x=128) in;
void main(){if(step_data.length()>1 && step_data[1].data.x==0u)return;
 uint i=gl_GlobalInvocationID.x,n=uint(selected.length());if(i>=n||(selected[i].data.x&0x7fffffffu)==0u)return;
 uint error=0u;
 for(uint k=0u;k<7u;++k){vec4 a=uintBitsToFloat(combined[k*n+i].data),b=uintBitsToFloat(external_forces[k*n+i].data);
  if(k==6u){a.w=0.0;b.w=0.0;}vec4 sum=a+b;
  for(int lane=0;lane<4;++lane)if((floatBitsToUint(b[lane])&0x7fffffffu)>floatBitsToUint(exp2(60.0))||(floatBitsToUint(sum[lane])&0x7fffffffu)>floatBitsToUint(exp2(60.0)))error|=8192u;
  combined[k*n+i].data=floatBitsToUint(sum);
 }if(error!=0u)atomicOr(metadata[0].flags,error);
}
@end
@program rigid_solve_external rigid_solve_external_cs

@cs rigid_solve_color_dispatch_cs
@include_block rigid_solve_types
layout(binding=0) readonly buffer color_schedule {RigidSolveRecord schedule[];};
layout(binding=1) writeonly buffer color_commands {RigidSolveRecord commands[];};
layout(binding=7) readonly buffer color_parameters {RigidSolveRecord parameters[];};
layout(local_size_x=64) in;
void main() {
    uint color = gl_LocalInvocationID.x;
    if (3u * color >= uint(commands.length())) return;
    uint active_groups = color < schedule[0].data.y ? 1u : 0u;
    uint body_groups = (parameters[0].data.x + 127u) / 128u;
    commands[3u * color].data = uvec4(active_groups, 1u, 1u, 0u);
    commands[3u * color + 1u].data = uvec4(active_groups * body_groups, 1u, 1u, 0u);
    commands[3u * color + 2u].data = uvec4(active_groups * ((body_groups + 127u) / 128u), 1u, 1u, 0u);
}
@end
@program rigid_solve_color_dispatch rigid_solve_color_dispatch_cs

@cs rigid_solve_color_clear_cs
@include_block rigid_solve_types
layout(binding=0) readonly buffer clear_schedule {RigidSolveRecord schedule[];};
layout(binding=1) writeonly buffer clear_forces {RigidSolveRecord forces[];};
layout(binding=2) writeonly buffer clear_selected {RigidSolveRecord selected[];};
layout(binding=7) readonly buffer clear_parameters {RigidSolveRecord parameters[];};
layout(local_size_x=128) in;
void main() {
    uint i = gl_GlobalInvocationID.x, n = uint(selected.length());
    if (schedule[0].data.y >= parameters[0].data.w || i >= n) return;
    selected[i].data = uvec4(0u);
    for (uint k=0u; k<7u; ++k) forces[k*n+i].data = uvec4(0u);
}
@end
@program rigid_solve_color_clear rigid_solve_color_clear_cs

@cs rigid_solve_guarded_steps_cs
@include_block rigid_solve_types
layout(binding=0) readonly buffer guarded_schedule {RigidSolveRecord schedule[];};
layout(binding=1) readonly buffer guarded_primal {RigidSolveRecord step_data[];};
layout(binding=2) writeonly buffer guarded_output {RigidSolveRecord output_steps[];};
layout(local_size_x=64) in;
void main() {
    uint color = gl_LocalInvocationID.x, base = 16u * color;
    if (base >= uint(output_steps.length())) return;
    output_steps[base].data = step_data[0].data;
    output_steps[base+1u].data = uvec4(color == 0u || color < schedule[0].data.y ? 1u : 0u, 0u, 0u, 0u);
}
@end
@program rigid_solve_guarded_steps rigid_solve_guarded_steps_cs
