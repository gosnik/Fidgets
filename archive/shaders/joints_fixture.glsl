@cs joints_fixture_probe_cs
struct JointProbeRecord {uvec4 data;};
layout(binding=0) buffer probe_poses{JointProbeRecord poses[];};
layout(binding=1) buffer probe_selected{JointProbeRecord selected[];};
layout(binding=2) buffer probe_properties{JointProbeRecord properties[];};
layout(binding=3) buffer probe_colors{JointProbeRecord colors[];};
layout(binding=4) buffer probe_snapshot{JointProbeRecord snapshot[];};
layout(binding=5) buffer probe_stats{JointProbeRecord stats[];};
layout(binding=6) buffer probe_metadata{JointProbeRecord counters[];};
layout(binding=7) readonly buffer probe_parameters{JointProbeRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;uvec4 p=parameters[0].data;if(i>=p.x)return;
 if(p.z==0u){snapshot[i].data=poses[i].data;snapshot[p.x+i].data=poses[p.x+i].data;return;}
 if(counters[0].data.z!=0u)return;
 bool chosen=i<counters[0].data.x&&(properties[i].data.x&0x7fffffffu)!=0u&&colors[i].data.x==p.y;
 bool changed=any(notEqual(snapshot[i].data,poses[i].data))||any(notEqual(snapshot[p.x+i].data,poses[p.x+i].data));
 if(!chosen&&changed)stats[i].data.x|=1u;
 uvec4 expected=chosen?properties[i].data:uvec4(0u);if(any(notEqual(selected[i].data,expected)))stats[i].data.x|=2u;
 if(chosen){stats[i].data.y+=1u;if(changed)stats[i].data.z+=1u;}
}
@end
@program joints_fixture_probe joints_fixture_probe_cs
