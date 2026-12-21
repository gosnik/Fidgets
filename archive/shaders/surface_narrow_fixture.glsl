@block sn_fixture_types
struct SurfaceNarrowFixtureRecord {uvec4 data;};
@end
@cs surface_narrow_restore_cs
@include_block sn_fixture_types
layout(binding=0) buffer snf_metadata {SurfaceNarrowFixtureRecord counters[];};
layout(binding=1) readonly buffer snf_diagnostics {SurfaceNarrowFixtureRecord diagnostics[];};
layout(binding=2) buffer snf_state {SurfaceNarrowFixtureRecord state[];};
layout(binding=3) buffer snf_stats {SurfaceNarrowFixtureRecord stats[];};
layout(binding=4) readonly buffer snf_command {SurfaceNarrowFixtureRecord command[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;stats[0].data.x=counters[0].data.y;counters[0].data.y=diagnostics[0].data.w;
 if(counters[0].data.z==0u){
  if(command[0].data.x==1u)state[0].data.z=floatBitsToUint(uintBitsToFloat(state[0].data.z)-.6);
  if(command[0].data.x==2u)state[3].data.z=floatBitsToUint(uintBitsToFloat(state[3].data.z)+.2);
 }
}
@end
@program surface_narrow_restore surface_narrow_restore_cs
