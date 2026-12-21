@block solve_types
struct SolveRecord {uvec4 data;};
@end
@cs mcs_prepare_cs
@include_block solve_types
layout(binding=0) buffer mcs_body_metadata{SolveRecord body_metadata[];};
layout(binding=1) buffer mcs_material_metadata{SolveRecord material_metadata[];};
layout(binding=2) buffer mcs_local{SolveRecord local_gate[];};
layout(binding=3) buffer mcs_reaction_clear{SolveRecord reaction_trial[];};
layout(local_size_x=32) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<uint(reaction_trial.length()))reaction_trial[i].data=uvec4(0u);if(i==0u)local_gate[0].data=uvec4(0u,0u,body_metadata[0].data.z|material_metadata[0].data.z,0u);}
@end
@program mcs_prepare mcs_prepare_cs
@cs mcs_merge_cs
@include_block solve_types
struct SolveGate{uint count;uint valid;uint error;uint opaque;};
layout(binding=0) buffer mcs_merge_local{SolveRecord local_gate[];};
layout(binding=1) buffer mcs_merge_world{SolveGate world_gate[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u)atomicOr(world_gate[0].error,local_gate[0].data.z);}
@end
@program mcs_merge mcs_merge_cs
@cs mcs_commit_cs
@include_block solve_types
layout(binding=0) buffer mcs_grid_trial{SolveRecord grid_trial[];};
layout(binding=1) buffer mcs_body_trial{SolveRecord body_trial[];};
layout(binding=2) buffer mcs_grid_state{SolveRecord grid_state[];};
layout(binding=3) buffer mcs_body_state{SolveRecord body_state[];};
layout(binding=4) buffer mcs_commit_local{SolveRecord local_gate[];};
layout(binding=5) buffer mcs_commit_world{SolveRecord world_gate[];};
layout(binding=6) buffer mcs_reaction_proposal{SolveRecord reaction_trial[];};
layout(binding=7) buffer mcs_reaction_state{SolveRecord reactions[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(local_gate[0].data.z!=0u||world_gate[0].data.z!=0u)return;if(i<uint(grid_state.length()))grid_state[i].data=grid_trial[i].data;if(i<uint(body_state.length()))body_state[i].data=body_trial[i].data;if(i<uint(reactions.length()))reactions[i].data=reaction_trial[i].data;}
@end
@program mcs_commit mcs_commit_cs
@cs mcs_gravity_cs
@include_block solve_types
struct GravityGate{uint count;uint valid;uint error;uint opaque;};
layout(binding=0) buffer mcs_gravity_velocity{SolveRecord velocity[];};
layout(binding=1) buffer mcs_gravity_settings{SolveRecord settings[];};
layout(binding=2) buffer mcs_gravity_gate{GravityGate local_gate[];};
layout(binding=3) buffer mcs_gravity_metadata{SolveRecord body_metadata[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,b=uint(velocity.length())/3u;if(i>=b||i>=body_metadata[0].data.x||body_metadata[0].data.z!=0u)return;uint mode=velocity[i].data.w;if(mode>2u){atomicOr(local_gate[0].error,16777216u);return;}if(mode!=1u)return;
 vec4 step=uintBitsToFloat(settings[0].data);vec3 before=uintBitsToFloat(velocity[i].data.xyz),after=before+step.yzw*step.x;
 if(step.x<=0.0||any(greaterThan(floatBitsToUint(step)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu)))||any(greaterThan(floatBitsToUint(before)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)))||any(greaterThan(floatBitsToUint(after)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)))){atomicOr(local_gate[0].error,16777216u);return;}
 velocity[i].data.xyz=floatBitsToUint(after);
}
@end
@program mcs_gravity mcs_gravity_cs

@cs mcs_reaction_cs
@include_block solve_types
struct ReactionGate{uint count;uint valid;uint error;uint opaque;};
layout(binding=0) buffer mcs_reaction_linear{SolveRecord linear_impulses[];};
layout(binding=1) buffer mcs_reaction_angular{SolveRecord angular_impulses[];};
layout(binding=2) buffer mcs_reaction_sum{SolveRecord reaction_trial[];};
layout(binding=3) buffer mcs_reaction_metadata{SolveRecord metadata[];};
layout(binding=4) buffer mcs_reaction_gate{ReactionGate local_gate[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,b=uint(reaction_trial.length())/2u;
 if(i>=b||metadata[0].data.z!=0u)return;
 uint owner=uint(linear_impulses.length())-b+i;
 vec4 linear=uintBitsToFloat(reaction_trial[2u*i].data)+uintBitsToFloat(linear_impulses[owner].data);
 vec4 angular=uintBitsToFloat(reaction_trial[2u*i+1u].data)+uintBitsToFloat(angular_impulses[owner].data);
 if(any(greaterThan(floatBitsToUint(linear)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu)))||any(greaterThan(floatBitsToUint(angular)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu)))){atomicOr(local_gate[0].error,16777216u);return;}
 reaction_trial[2u*i].data=floatBitsToUint(linear);reaction_trial[2u*i+1u].data=floatBitsToUint(angular);
}
@end
@program mcs_reaction mcs_reaction_cs
