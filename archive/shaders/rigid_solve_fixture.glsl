// Test-only producer: introduce a contact without a host upload or readback.
@cs rigid_solve_fixture_advance_cs
struct MixedFixtureRecord {uvec4 data;};
layout(binding=0) buffer advance_graph {MixedFixtureRecord graph[];};
layout(binding=1) buffer advance_contacts {MixedFixtureRecord contacts[];};
layout(binding=2) buffer advance_command {MixedFixtureRecord command[];};
layout(binding=3) buffer advance_snapshot {MixedFixtureRecord snapshot[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;snapshot[0].data=graph[0].data;contacts[0].data=command[0].data;}
@end
@program rigid_solve_fixture_advance rigid_solve_fixture_advance_cs
