@cs surface_key_edit_cs
struct SurfaceKeyEditRecord{uvec4 data;};
layout(binding=0) buffer skef_identities{SurfaceKeyEditRecord identities[];};
layout(binding=1) buffer skef_nodes{SurfaceKeyEditRecord nodes[];};
layout(binding=2) readonly buffer skef_command{SurfaceKeyEditRecord command[];};
layout(binding=3) buffer skef_history{SurfaceKeyEditRecord history[];};
layout(binding=4) buffer skef_baseline{SurfaceKeyEditRecord baseline[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,kind=command[0].data.x;
 if(kind==3u&&i<uint(baseline.length()))baseline[i].data=history[i].data;
 if(i<uint(identities.length())){
  if(kind==1u&&identities[i].data.z==0u)identities[i].data.y++;
  if(kind==3u&&identities[i].data.z==0u)identities[i].data.w=0u;
  if(kind==2u&&identities[i].data.z==2u)identities[i].data.y++;}
 if(kind==2u&&i<uint(nodes.length()))nodes[i].data.z++;}
@end
@program surface_key_edit surface_key_edit_cs
