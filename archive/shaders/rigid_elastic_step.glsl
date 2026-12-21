@block rigid_elastic_types
struct RigidElasticRecord {uvec4 data;};
@end
@cs rigid_elastic_copy_cs
@include_block rigid_elastic_types
layout(binding=0) buffer copy_poses {RigidElasticRecord poses[];};
layout(binding=1) buffer copy_velocities {RigidElasticRecord velocities[];};
layout(binding=2) buffer copy_trial_poses {RigidElasticRecord trial_poses[];};
layout(binding=3) buffer copy_trial_velocities {RigidElasticRecord trial_velocities[];};
layout(binding=4) buffer copy_rigid_settings {RigidElasticRecord rigid_settings[];};
layout(binding=5) buffer copy_elastic_settings {RigidElasticRecord elastic_settings[];};
layout(binding=6) buffer copy_interface_settings {RigidElasticRecord interface_settings[];};
layout(binding=7) buffer copy_metadata {RigidElasticRecord metadata[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,n=uint(poses.length())/2u;if(i>=n)return;
 for(uint k=0u;k<2u;++k)trial_poses[k*n+i].data=poses[k*n+i].data;
 for(uint k=0u;k<3u;++k)trial_velocities[k*n+i].data=velocities[k*n+i].data;
 if(i==0u&&(rigid_settings[0].data.x!=elastic_settings[0].data.x||rigid_settings[0].data.x!=interface_settings[0].data.x))metadata[0].data.z|=524288u;
}
@end
@program rigid_elastic_copy rigid_elastic_copy_cs
@cs rigid_elastic_timestep_cs
@include_block rigid_elastic_types
layout(binding=0) buffer timestep_rigid {RigidElasticRecord rigid_settings[];};
layout(binding=1) buffer timestep_primal {RigidElasticRecord primal_settings[];};
layout(binding=2) buffer timestep_metadata {RigidElasticRecord metadata[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u&&rigid_settings[0].data.x!=primal_settings[0].data.x)metadata[0].data.z|=8192u;}
@end
@program rigid_elastic_timestep rigid_elastic_timestep_cs
@cs rigid_elastic_publish_cs
@include_block rigid_elastic_types
layout(binding=0) buffer publish_poses {RigidElasticRecord poses[];};
layout(binding=1) buffer publish_velocities {RigidElasticRecord velocities[];};
layout(binding=2) buffer publish_trial_poses {RigidElasticRecord trial_poses[];};
layout(binding=3) buffer publish_trial_velocities {RigidElasticRecord trial_velocities[];};
layout(binding=4) buffer publish_metadata {RigidElasticRecord metadata[];};
layout(binding=5) buffer publish_settings {RigidElasticRecord settings[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,n=uint(poses.length())/2u;if(i>=n||metadata[0].data.z!=0u)return;
 float decay=exp(-uintBitsToFloat(settings[1].data.x)*uintBitsToFloat(settings[0].data.x));uint mode=trial_velocities[i].data.w;
 for(uint k=0u;k<2u;++k)poses[k*n+i].data=trial_poses[k*n+i].data;
 for(uint k=0u;k<3u;++k){uvec4 value=trial_velocities[k*n+i].data;if(k==2u&&mode==2u)value.xyz=trial_velocities[i].data.xyz;if(k<2u&&mode==1u)value.xyz=floatBitsToUint(uintBitsToFloat(value.xyz)*decay);velocities[k*n+i].data=value;}
}
@end
@program rigid_elastic_publish rigid_elastic_publish_cs
@cs rigid_elastic_forces_cs
@include_block rigid_elastic_types
struct RigidElasticAtomic {uint count;uint valid;uint flags;uint reserved_word;};
layout(binding=0) buffer re_forces_attachments {RigidElasticRecord attachments[];};
layout(binding=1) buffer re_forces_surfaces {RigidElasticRecord surfaces[];};
layout(binding=2) buffer re_forces_output {RigidElasticRecord combined[];};
layout(binding=3) buffer re_forces_metadata {RigidElasticAtomic metadata[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(combined.length()))return;
 vec4 sum=uintBitsToFloat(attachments[i].data)+uintBitsToFloat(surfaces[i].data);
 if(any(greaterThan(floatBitsToUint(sum)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu)))){atomicOr(metadata[0].flags,8192u);sum=vec4(0.0);}
 combined[i].data=floatBitsToUint(sum);
}
@end
@program rigid_elastic_forces rigid_elastic_forces_cs

@cs rigid_elastic_targets_cs
@include_block rigid_elastic_types
layout(binding=0) buffer re_targets_attachments {RigidElasticRecord attachments[];};
layout(binding=1) buffer re_targets_external {RigidElasticRecord external_targets[];};
layout(binding=2) buffer re_targets_combined {RigidElasticRecord combined[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,total=uint(combined.length()),n=uint(external_targets.length());
 if(i>=total)return;uint a=total-n;combined[i].data=i<a?attachments[i].data:external_targets[i-a].data;}
@end
@program rigid_elastic_targets rigid_elastic_targets_cs

@cs rigid_elastic_commit_gate_cs
@include_block rigid_elastic_types
layout(binding=0) buffer commit_gate_rigid {RigidElasticRecord rigid_metadata[];};
layout(binding=1) buffer commit_gate_elastic {RigidElasticRecord elastic_metadata[];};
layout(binding=2) buffer commit_gate_joints {RigidElasticRecord joint_metadata[];};
layout(binding=3) buffer commit_gate_contacts {RigidElasticRecord contact_metadata[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;
 uint error=rigid_metadata[0].data.z|elastic_metadata[0].data.z|joint_metadata[0].data.z|contact_metadata[0].data.z;
 rigid_metadata[0].data.z=error;elastic_metadata[0].data.z=error;
 if(error!=0u){rigid_metadata[0].data.y=0u;elastic_metadata[0].data.y=0u;}}
@end
@program rigid_elastic_commit_gate rigid_elastic_commit_gate_cs
