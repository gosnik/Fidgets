@block coupled_fixture_types
struct CoupledFixtureRecord {uvec4 data;};
@end
@cs coupled_capture_cs
@include_block coupled_fixture_types
layout(binding=0) buffer capture_rigid_poses {CoupledFixtureRecord rigid_poses[];};
layout(binding=1) buffer capture_rigid_velocities {CoupledFixtureRecord rigid_velocities[];};
layout(binding=2) buffer capture_nodes {CoupledFixtureRecord nodes[];};
layout(binding=3) buffer capture_node_velocities {CoupledFixtureRecord node_velocities[];};
layout(binding=4) buffer capture_elastic_history {CoupledFixtureRecord elastic_history[];};
layout(binding=5) buffer capture_attachment_history {CoupledFixtureRecord attachment_history[];};
layout(binding=6) buffer capture_output {CoupledFixtureRecord frozen[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,n=uint(rigid_poses.length())/2u,m=uint(nodes.length()),h=uint(elastic_history.length());
 if(i<2u*n)frozen[i].data=rigid_poses[i].data;if(i<3u*n)frozen[2u*n+i].data=rigid_velocities[i].data;
 if(i<m){frozen[5u*n+i].data=nodes[i].data;frozen[5u*n+m+i].data=node_velocities[i].data;}
 if(i<h)frozen[5u*n+2u*m+i].data=elastic_history[i].data;
 if(i<uint(attachment_history.length()))frozen[5u*n+2u*m+h+i].data=attachment_history[i].data;
}
@end
@program coupled_capture coupled_capture_cs
@cs coupled_fault_cs
@include_block coupled_fixture_types
layout(binding=0) buffer fault_elastic_settings {CoupledFixtureRecord elastic_settings[];};
layout(binding=1) buffer fault_rigid_metadata {CoupledFixtureRecord rigid_metadata[];};
layout(binding=2) buffer fault_elastic_metadata {CoupledFixtureRecord elastic_metadata[];};
layout(binding=3) readonly buffer fault_command {CoupledFixtureRecord command[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uint mode=command[0].data.x;if(mode==1u)elastic_settings[1].data.y=floatBitsToUint(.000001);else if(mode==2u)rigid_metadata[0].data.z|=8u;else elastic_metadata[0].data.z|=8u;}
@end
@program coupled_fault coupled_fault_cs
@cs coupled_constraints_capture_cs
@include_block coupled_fixture_types
layout(binding=0) buffer capture_joints {CoupledFixtureRecord joints[];};
layout(binding=1) buffer capture_contacts {CoupledFixtureRecord contacts[];};
layout(binding=2) buffer capture_constraints {CoupledFixtureRecord frozen[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,n=uint(joints.length());if(i<n)frozen[i].data=joints[i].data;
 if(i<uint(contacts.length()))frozen[n+i].data=contacts[i].data;}
@end
@program coupled_constraints_capture coupled_constraints_capture_cs
@cs coupled_surface_capture_cs
@include_block coupled_fixture_types
layout(binding=0) buffer csc_history {CoupledFixtureRecord history[];};
layout(binding=1) buffer csc_frozen {CoupledFixtureRecord frozen[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<uint(history.length()))frozen[i].data=history[i].data;}
@end
@program coupled_surface_capture coupled_surface_capture_cs

// Device-owned contact topology/count edits at interval boundaries.
@cs coupled_surface_edit_cs
@include_block coupled_fixture_types
layout(binding=0) buffer cse_definitions {CoupledFixtureRecord definitions[];};
layout(binding=1) buffer cse_metadata {CoupledFixtureRecord metadata[];};
layout(binding=2) buffer cse_command {CoupledFixtureRecord command[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uint mode=command[0].data.y,step=command[0].data.z++;
 if(mode==1u)metadata[0].data.y=step%2u;
 if(mode==2u)for(uint i=0u;i<uint(definitions.length());++i){uvec4 d=definitions[i].data;definitions[i].data=uvec4(1u-d.x,d.zwy);}
 if(mode==3u&&step==2u)definitions[0].data.y=metadata[0].data.w;
 if(mode==4u)metadata[0].data.y=step%3u==0u?0u:step%3u==1u?uint(definitions.length()):1u;
 if(mode==5u&&step==2u)metadata[0].data.z|=8u;
 if(mode==6u&&step==2u)definitions[1].data.x=definitions[0].data.x;
 if(mode==7u&&step==2u)for(uint i=1u;i<uint(definitions.length());++i)definitions[i].data.yzw=definitions[0].data.yzw;
}
@end
@program coupled_surface_edit coupled_surface_edit_cs

@cs coupled_late_fault_cs
@include_block coupled_fixture_types
layout(binding=0) buffer late_fault_metadata {CoupledFixtureRecord metadata[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u)metadata[0].data.z|=8u;}
@end
@program coupled_late_fault coupled_late_fault_cs
