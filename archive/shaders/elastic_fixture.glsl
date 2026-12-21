@block elastic_fixture_types
struct ElasticFixtureRecord {uvec4 data;};
@end
@cs elastic_snapshot_cs
@include_block elastic_fixture_types
layout(binding=0) readonly buffer snapshot_positions {ElasticFixtureRecord positions[];};
layout(binding=1) readonly buffer snapshot_velocities {ElasticFixtureRecord velocities[];};
layout(binding=2) readonly buffer snapshot_history {ElasticFixtureRecord history[];};
layout(binding=3) buffer snapshot_output {ElasticFixtureRecord frozen[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,n=uint(positions.length());if(i<n){frozen[i].data=positions[i].data;frozen[n+i].data=velocities[i].data;}if(i<uint(history.length()))frozen[2u*n+i].data=history[i].data;}
@end
@program elastic_snapshot elastic_snapshot_cs
@cs elastic_inject_cs
@include_block elastic_fixture_types
layout(binding=0) buffer inject_metadata {ElasticFixtureRecord metadata[];};
layout(binding=1) buffer inject_working {ElasticFixtureRecord working[];};
layout(binding=2) readonly buffer inject_command {ElasticFixtureRecord command[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;if(command[0].data.x==1u)metadata[0].data.z|=8u;else working[uint(working.length())-1u].data.x=0x7fc00011u;}
@end
@program elastic_inject elastic_inject_cs
@cs elastic_toggle_cs
@include_block elastic_fixture_types
layout(binding=0) buffer toggle_surfaces {ElasticFixtureRecord surfaces[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<uint(surfaces.length())/4u)surfaces[4u*i+3u].data.x=1u-surfaces[4u*i+3u].data.x;}
@end
@program elastic_toggle elastic_toggle_cs
@cs elastic_dynamic_edit_cs
@include_block elastic_fixture_types
layout(binding=0) buffer edfix_topology {ElasticFixtureRecord topology[];};
layout(binding=1) buffer edfix_metadata {ElasticFixtureRecord metadata[];};
layout(binding=2) readonly buffer edfix_command {ElasticFixtureRecord command[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,mode=command[0].data.y;
 if(mode==1u&&i>0u&&i<uint(topology.length()))topology[i].data.x=topology[i].data.x==3u*i?3u*i-1u:3u*i;
 if(mode==2u&&i==0u)metadata[0].data.y=metadata[0].data.y==0u?uint(topology.length()):0u;
}
@end
@program elastic_dynamic_edit elastic_dynamic_edit_cs
@cs elastic_dynamic_poison_cs
@include_block elastic_fixture_types
layout(binding=0) buffer epfix_topology {ElasticFixtureRecord topology[];};
layout(binding=1) readonly buffer epfix_metadata {ElasticFixtureRecord metadata[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u)topology[0].data.x=metadata[0].data.x;}
@end
@program elastic_dynamic_poison elastic_dynamic_poison_cs
@cs elastic_dynamic_refine_cs
@include_block elastic_fixture_types
layout(binding=0) buffer erfix_surfaces {ElasticFixtureRecord surfaces[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u)surfaces[1].data.w=floatBitsToUint(uintBitsToFloat(surfaces[1].data.w)-.002);}
@end
@program elastic_dynamic_refine elastic_dynamic_refine_cs

@cs elastic_stability_poison_cs
@include_block elastic_fixture_types
layout(binding=0) buffer stability_poison_bounds {ElasticFixtureRecord bounds[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u)bounds[uint(bounds.length())-1u].data.x=0x7fc00011u;}
@end
@program elastic_stability_poison elastic_stability_poison_cs
