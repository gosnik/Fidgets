@block narrow_fixture_types
struct NarrowFixtureRecord {uvec4 data;};
@end
@cs narrow_fixture_restore_cs
@include_block narrow_fixture_types
layout(binding=0) buffer narrow_fixture_meta {NarrowFixtureRecord counters[];};
layout(binding=1) buffer narrow_fixture_diagnostic {NarrowFixtureRecord diagnostics[];};
layout(binding=2) buffer narrow_fixture_state {NarrowFixtureRecord state[];};
layout(binding=3) buffer narrow_fixture_stats {NarrowFixtureRecord stats[];};
layout(binding=7) readonly buffer narrow_fixture_settings {NarrowFixtureRecord settings[];};
layout(local_size_x=32) in;
void main() {
    if(gl_GlobalInvocationID.x!=0u) return;
    stats[0].data.x=counters[0].data.y;
    counters[0].data.y=diagnostics[0].data.w;
    if(settings[0].data.x!=0u && counters[0].data.z==0u) state[1].data.x=floatBitsToUint(uintBitsToFloat(state[1].data.x)-0.6);
}
@end
@program narrow_fixture_restore narrow_fixture_restore_cs
