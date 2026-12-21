@cs mgs_prepare_cs
struct R {uvec4 data;};
layout(binding=0) buffer mgs_ms {R ms[];};
layout(binding=1) buffer mgs_finish {R finish[];};
layout(binding=2) buffer mgs_gs {R gs[];};
layout(binding=3) buffer mgs_gm {R gm[];};
layout(binding=4) buffer mgs_settings {R settings[];};
layout(binding=5) buffer mgs_meta {R metadata[];};
layout(binding=6) buffer mgs_gate {R gate[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;vec4 m=uintBitsToFloat(ms[0].data),g=uintBitsToFloat(gs[0].data);float damping=uintBitsToFloat(finish[0].data.x);uint error=gm[0].data.z|gate[0].data.z;
if(any(notEqual(m,g))||m.x<=0.0||any(greaterThan(floatBitsToUint(m)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu)))||finish[0].data.x!=gs[1].data.x||damping<0.0||((finish[0].data.x&0x7fffffffu)>0x7f7fffffu))error|=16777216u;
metadata[0].data=uvec4(gm[0].data.xy,error,gm[0].data.w);gate[0].data.z|=error;settings[0].data=uvec4(gs[0].data.x,0u,0u,0u);settings[1].data=gs[1].data;}
@end
@program mgs_prepare mgs_prepare_cs
@cs mgs_merge_cs
struct R {uvec4 data;};
layout(binding=0) buffer mgs_merge_meta {R metadata[];};
layout(binding=1) buffer mgs_merge_gate {R gate[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uint error=metadata[0].data.z|gate[0].data.z;metadata[0].data.z=error;gate[0].data.z=error;}
@end
@program mgs_merge mgs_merge_cs
@cs mgs_publish_cs
struct R {uvec4 data;};
layout(binding=0) buffer mgs_publish_trial {R trial[];};
layout(binding=1) buffer mgs_publish_motion {R motion[];};
layout(binding=2) buffer mgs_publish_gate {R gate[];};
layout(binding=3) buffer mgs_publish_meta {R metadata[];};
layout(binding=4) buffer mgs_publish_source_meta {R source_meta[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(gate[0].data.z!=0u)return;if(i<uint(motion.length()))motion[i].data=trial[i].data;if(i==0u)source_meta[0].data=metadata[0].data;}
@end
@program mgs_publish mgs_publish_cs
