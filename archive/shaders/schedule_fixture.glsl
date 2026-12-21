@cs schedule_fixture_update_cs
struct ScheduleFixtureRecord {uvec4 data;};
layout(binding=0) buffer fixture_edges {ScheduleFixtureRecord edges[];};
layout(binding=1) buffer fixture_meta {ScheduleFixtureRecord counters[];};
layout(binding=2) buffer fixture_diagnostics {ScheduleFixtureRecord diagnostics[];};
layout(binding=3) buffer fixture_stats {ScheduleFixtureRecord stats[];};
layout(binding=4) buffer fixture_poses {ScheduleFixtureRecord poses[];};
layout(binding=7) readonly buffer fixture_settings {ScheduleFixtureRecord settings[];};
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x;uvec4 command=settings[0].data;
    if(command.x==1u && i+1u<command.y) edges[i].data=uvec4(i,i+1u,0x12340000u^i,0x98765432u);
    if(i==0u) {stats[0].data=uvec4(counters[0].data.y,counters[0].data.z,command.w!=0u?poses[0].data.z:0u,0u);counters[0].data.y=command.x==1u?command.y-1u:command.x==2u?command.z:diagnostics[0].data.x;}
}
@end
@program schedule_fixture_update schedule_fixture_update_cs
