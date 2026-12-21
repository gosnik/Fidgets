@cs fault_trace_cs
struct FaultRecord {uvec4 data;};
layout(binding=0) buffer ft_metadata {FaultRecord metadata[];};
layout(binding=1) buffer ft_clock {FaultRecord clock_state[];};
layout(binding=2) buffer ft_records {FaultRecord records[];};
layout(binding=3) readonly buffer ft_stage {FaultRecord stage[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u||records[0].data.x!=0u||metadata[0].data.z==0u||(metadata[0].data.z&0x80000000u)!=0u)return;
 records[0].data=uvec4(stage[0].data.x,clock_state[0].data.xy,metadata[0].data.z);
 records[1].data=metadata[0].data;}
@end
@program fault_trace fault_trace_cs
