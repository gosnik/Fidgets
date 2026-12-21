// Only the standalone graphics fixture uses these producer/capture kernels.
@block broad_fixture_types
struct BroadFixtureRecord {uvec4 data;};
@end
@cs broad_fixture_move_cs
@include_block broad_fixture_types
layout(binding=0) buffer fixture_move_min {BroadFixtureRecord minimums[];};
layout(binding=1) buffer fixture_move_max {BroadFixtureRecord maximums[];};
layout(binding=2) buffer fixture_move_meta {BroadFixtureRecord counters[];};
layout(binding=3) buffer fixture_move_stats {BroadFixtureRecord stats[];};
layout(binding=7) readonly buffer fixture_move_params {BroadFixtureRecord settings[];};
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x;
    if(i==0u) stats[0].data=uvec4(counters[0].data.y,0u,0u,0u);
    if(i>=settings[0].data.x || i>=counters[0].data.x || counters[0].data.z!=0u || settings[0].data.y==0u || (i&1u)!=0u) return;
    float delta=uintBitsToFloat(settings[0].data.z);
    i*=max(1u,settings[0].data.w);
    minimums[i].data.x=floatBitsToUint(uintBitsToFloat(minimums[i].data.x)+delta);
    maximums[i].data.x=floatBitsToUint(uintBitsToFloat(maximums[i].data.x)+delta);
}
@end
@program broad_fixture_move broad_fixture_move_cs
@cs broad_fixture_capture_cs
@include_block broad_fixture_types
layout(binding=0) buffer fixture_capture_meta {BroadFixtureRecord counters[];};
layout(binding=1) buffer fixture_capture_stats {BroadFixtureRecord stats[];};
layout(local_size_x=32) in;
void main() {
    if(gl_GlobalInvocationID.x==0u) {stats[0].data.y=counters[0].data.y;stats[0].data.z=counters[0].data.z;}
}
@end
@program broad_fixture_capture broad_fixture_capture_cs
