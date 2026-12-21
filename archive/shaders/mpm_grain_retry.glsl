@cs mgr_prepare_cs
struct R {uvec4 data;};
layout(binding=0) buffer mgr_attempt {R attempt[];};
layout(binding=1) buffer mgr_parameters {R parameters[];};
layout(binding=2) buffer mgr_root_material {R root_material[];};
layout(binding=3) buffer mgr_root_grain {R root_grain[];};
layout(binding=4) buffer mgr_material {R material[];};
layout(binding=5) buffer mgr_grain {R grain[];};
layout(binding=6) buffer mgr_gate {R gate[];};
layout(binding=7) buffer mgr_inactive {R inactive[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;
 uint enabled=attempt[0].data.y;
 inactive[0].data=uvec4(0u,0u,enabled==0u?1u:0u,0u);
 if(enabled==0u){gate[0].data.z|=16777216u;return;}
 if(root_material[0].data.x!=parameters[0].data.x||root_grain[0].data.x!=parameters[0].data.x)gate[0].data.z|=16777216u;
 material[0].data.x=attempt[0].data.x;grain[0].data.x=attempt[0].data.x;
}
@end
@program mgr_prepare mgr_prepare_cs
@cs mgr_finish_cs
struct R {uvec4 data;};
layout(binding=0) buffer mgr_final_state {R state[];};
layout(binding=1) buffer mgr_final_gate {R gate[];};
layout(binding=2) buffer mgr_final_material_meta {R material_meta[];};
layout(binding=3) buffer mgr_final_grain_meta {R grain_meta[];};
layout(binding=4) buffer mgr_final_clock {R clock[];};
layout(binding=5) buffer mgr_final_material {R material[];};
layout(binding=6) buffer mgr_final_grain {R grain[];};
layout(binding=7) buffer mgr_final_parameters {R parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;
 bool accepted=state[0].data.z==1u;
 uint error=accepted?0u:state[1].data.z;
 gate[0].data.z|=error;material_meta[0].data.z|=error;grain_meta[0].data.z|=error;
 clock[0].data.z=gate[0].data.z;clock[0].data.w=accepted?1u:0u;
 if(accepted){uint old=clock[0].data.x;clock[0].data.x=old+1u;if(old==0xffffffffu)clock[0].data.y+=1u;
 material[0].data.x=parameters[0].data.x;grain[0].data.x=parameters[0].data.x;}
}
@end
@program mgr_finish mgr_finish_cs
