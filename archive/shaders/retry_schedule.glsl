@block retry_types
struct RetryRecord {uvec4 data;};
@end
@cs retry_begin_cs
@include_block retry_types
layout(binding=0) buffer rb_state {RetryRecord state[];};
layout(binding=1) buffer rb_attempt {RetryRecord attempt[];};
layout(binding=2) buffer rb_rewind {RetryRecord rewind_meta[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;state[0].data=uvec4(0u);state[1].data=uvec4(0u);attempt[0].data=uvec4(0u);attempt[1].data=uvec4(0u);rewind_meta[0].data=uvec4(0u);}
@end
@program retry_begin retry_begin_cs
@cs retry_prepare_cs
@include_block retry_types
layout(binding=0) buffer rp_state {RetryRecord state[];};
layout(binding=1) readonly buffer rp_parameters {RetryRecord parameters[];};
layout(binding=2) buffer rp_attempt {RetryRecord attempt[];};
layout(binding=3) buffer rp_rewind {RetryRecord rewind_meta[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 s=state[0].data;uint count=1u<<s.x,enabled=s.z==0u?1u:0u;
 float dt=uintBitsToFloat(parameters[0].data.x)/float(count);
 attempt[0].data=uvec4(floatBitsToUint(dt),enabled,enabled!=0u&&s.y==0u?1u:0u,enabled!=0u&&s.y+1u==count?1u:0u);
 attempt[1].data=uvec4(s.xy,0u,0u);rewind_meta[0].data=uvec4(0u);}
@end
@program retry_prepare retry_prepare_cs
@cs retry_finish_cs
@include_block retry_types
layout(binding=0) buffer rf_state {RetryRecord state[];};
layout(binding=1) readonly buffer rf_parameters {RetryRecord parameters[];};
layout(binding=2) buffer rf_attempt {RetryRecord attempt[];};
layout(binding=3) buffer rf_rewind {RetryRecord rewind_meta[];};
layout(binding=4) buffer rf_metadata {RetryRecord metadata[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u||attempt[0].data.y==0u)return;
 uvec4 s=state[0].data,d=state[1].data,p=parameters[0].data;uint error=metadata[0].data.z;s.w+=1u;
 if(error!=0u){d.y|=error;rewind_meta[0].data=uvec4(0u,0u,error,0u);
  if(s.x>=p.y||(error&~p.z)!=0u){s.z=2u;d.z=error;}
  else{s.x+=1u;s.y=0u;d.x+=1u;}
 }else{s.y+=1u;if(s.y==(1u<<s.x))s.z=1u;}
 state[0].data=s;state[1].data=d;}
@end
@program retry_finish retry_finish_cs
