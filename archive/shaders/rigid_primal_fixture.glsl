@cs primal_fixture_load_cs
struct PrimalFixtureRecord {uvec4 data;};
layout(binding=0) buffer primal_fixture_pose {PrimalFixtureRecord current_pose[];};
layout(binding=1) buffer primal_fixture_forces {PrimalFixtureRecord forces[];};
layout(binding=2) buffer primal_fixture_meta {PrimalFixtureRecord counters[];};
layout(binding=3) buffer primal_fixture_stats {PrimalFixtureRecord stats[];};
layout(binding=7) readonly buffer primal_fixture_settings {PrimalFixtureRecord settings[];};
layout(local_size_x=32) in;
void main() {
    if(gl_GlobalInvocationID.x!=0u) return;
    stats[0].data=uvec4(current_pose[0].data.z,counters[0].data.z,0u,0u);
    if(settings[0].data.x==0u || counters[0].data.z!=0u) return;
    uint capacity=settings[0].data.y;
    // Downward force 10 at world arm (0.3,0,0) gives torque +3 around Y.
    forces[5u*capacity].data.w=floatBitsToUint(10.0);
    forces[6u*capacity].data.y=floatBitsToUint(-3.0);
}
@end
@program primal_fixture_load primal_fixture_load_cs
