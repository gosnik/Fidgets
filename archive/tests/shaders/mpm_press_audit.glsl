@cs press_audit_cs
struct R {uvec4 data;};
layout(binding=0) buffer press_points{R points[];};
layout(binding=1) readonly buffer press_initial{R initial_points[];};
layout(binding=2) buffer press_clock{R clock_data[];};
layout(binding=3) buffer press_world{R world_data[];};
layout(binding=4) buffer press_reactions{R reactions[];};
layout(binding=5) buffer press_poses{R poses[];};
layout(binding=6) buffer press_history{R history[];};
layout(binding=7) buffer press_joints{R joints[];};
layout(local_size_x=32) in;
bool finite4(vec4 v){return all(lessThanEqual(floatBitsToUint(v)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu)));}
void main(){if(gl_GlobalInvocationID.x!=0u)return;
 uint sample_index=history[0].data.x;if(sample_index>=(uint(history.length())-1u)/9u)return;
 uint error=world_data[0].data.z,n=uint(points.length())/9u;
 vec4 lo=vec4(1e30),hi=vec4(-1e30);float speed=0.0,volume=0.0;
 for(uint i=0u;i<n;++i){for(uint k=0u;k<9u;++k)if(!finite4(uintBitsToFloat(points[9u*i+k].data)))error|=16777216u;
  if(points[9u*i].data.w!=initial_points[9u*i].data.w||points[9u*i+1u].data.w!=initial_points[9u*i+1u].data.w)error|=16777216u;
  vec4 p=uintBitsToFloat(points[9u*i].data),v=uintBitsToFloat(points[9u*i+1u].data);float j=uintBitsToFloat(points[9u*i+8u].data.x);
  lo=min(lo,vec4(p.xyz,j));hi=max(hi,vec4(p.xyz,j));speed=max(speed,length(v.xyz));volume+=v.w*j;
 }
 uint o=1u+9u*sample_index;
 history[o].data=uvec4(clock_data[0].data.xy,error,n);
 history[o+1u].data=floatBitsToUint(lo);history[o+2u].data=floatBitsToUint(hi);
 history[o+3u].data=floatBitsToUint(vec4(speed,volume,0,0));
 history[o+4u].data=reactions[2].data;history[o+5u].data=reactions[3].data;history[o+6u].data=poses[1].data;
 history[o+7u].data=uvec4(0u);history[o+8u].data=uvec4(0u);
 uint bodies=uint(poses.length())/2u;
 if(bodies>=4u){
  vec3 driver=uintBitsToFloat(poses[2].data.xyz),platen=uintBitsToFloat(poses[1].data.xyz);
  vec4 q=uintBitsToFloat(poses[bodies+2u].data);vec3 arm=vec3(0,0,-.6),t=2.0*cross(q.xyz,arm);
  vec3 separation=driver+arm+q.w*t+cross(q.xyz,t)-platen;
  vec3 force=uintBitsToFloat(joints[3].data.xyz)*separation+uintBitsToFloat(joints[1].data.xyz);
  history[o+7u].data=poses[2].data;history[o+8u].data=floatBitsToUint(vec4(force,length(separation)));
 }
 history[0].data.x=sample_index+1u;
}
@end
@program press_audit press_audit_cs
