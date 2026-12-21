@block exchange_types
struct ExchangeRecord {uvec4 data;};
bool exchange_finite(vec4 v){return all(lessThanEqual(floatBitsToUint(v)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu)));}
vec3 exchange_rotate(vec4 q,vec3 v){vec3 t=2.0*cross(q.xyz,v);return v+q.w*t+cross(q.xyz,t);}
vec3 exchange_response(vec3 impulse,vec3 arm,vec3 inertia,vec4 rotation,float mass,float rigid_mass){
 vec3 torque=cross(arm,impulse*mass),spin=vec3(0.0);
 if(rigid_mass>0.0){vec4 inv=vec4(-rotation.xyz,rotation.w);spin=exchange_rotate(rotation,exchange_rotate(inv,torque)/inertia);}
 return impulse*(1.0+(rigid_mass>0.0?mass/rigid_mass:0.0))+cross(spin,arm);
}
@end
@cs mpm_exchange_cs
@include_block exchange_types
layout(binding=0) buffer exchange_input{ExchangeRecord inputs[];};
layout(binding=1) buffer exchange_metadata{ExchangeRecord metadata[];};
layout(binding=2) buffer exchange_output{ExchangeRecord outputs[];};
layout(binding=3) buffer exchange_errors{ExchangeRecord errors[];};
layout(local_size_x=128) in;
void main(){
 uint i=gl_GlobalInvocationID.x,capacity=uint(inputs.length())/8u;if(i>=capacity)return;
 errors[i].data=uvec4(0u);for(uint k=0u;k<3u;++k)outputs[3u*i+k].data=uvec4(0u);
 if(metadata[0].data.x>capacity){errors[i].data.z=1u;return;}
 if(i>=metadata[0].data.x||metadata[0].data.z!=0u)return;
 vec4 grid=uintBitsToFloat(inputs[8u*i].data),body=uintBitsToFloat(inputs[8u*i+1u].data),angular=uintBitsToFloat(inputs[8u*i+2u].data),center=uintBitsToFloat(inputs[8u*i+3u].data),point=uintBitsToFloat(inputs[8u*i+4u].data),normal=uintBitsToFloat(inputs[8u*i+5u].data),inertia=uintBitsToFloat(inputs[8u*i+6u].data),rotation=uintBitsToFloat(inputs[8u*i+7u].data);
 uint error=0u;for(uint k=0u;k<8u;++k)if(!exchange_finite(uintBitsToFloat(inputs[8u*i+k].data)))error=16777216u;
 if(grid.w<=0.0||body.w<0.0||angular.w<0.0||abs(dot(normal.xyz,normal.xyz)-1.0)>1e-4)error=16777216u;
 float orientation_scale=max(max(abs(rotation.x),abs(rotation.y)),max(abs(rotation.z),abs(rotation.w)));
 if(body.w>0.0&&(any(lessThanEqual(inertia.xyz,vec3(0.0)))||orientation_scale<=0.0))error=16777216u;
 if(center.w!=0.0||point.w!=0.0||normal.w!=0.0||inertia.w!=0.0)error=16777216u;
 if(error!=0u){errors[i].data.z=error;return;}
 rotation=body.w>0.0?normalize(rotation/orientation_scale):vec4(0.0,0.0,0.0,1.0);
 vec3 n=normalize(normal.xyz),arm=point.xyz-center.xyz,boundary=body.xyz+cross(angular.xyz,arm),relative=grid.xyz-boundary;
 vec3 response=exchange_response(n,arm,inertia.xyz,rotation,grid.w,body.w);float effective=dot(n,response),closing=dot(relative,n);
 if(!exchange_finite(vec4(response,effective))||!exchange_finite(vec4(relative,closing))||effective<=0.0){errors[i].data.z=16777216u;return;}
 if(closing>=0.0)return;
 float normal_impulse=-closing/effective;vec3 impulse=n*normal_impulse;
 vec3 velocity=relative+exchange_response(impulse,arm,inertia.xyz,rotation,grid.w,body.w),tangent=velocity-n*dot(velocity,n);float slip=length(tangent);
 if(slip>0.0&&angular.w>0.0){vec3 direction=tangent/slip;float tangent_mass=dot(direction,exchange_response(direction,arm,inertia.xyz,rotation,grid.w,body.w));
  if(!exchange_finite(vec4(tangent_mass,0.0,0.0,0.0))||tangent_mass<=0.0){errors[i].data.z=16777216u;return;}
  float amount=min(angular.w*normal_impulse,slip/tangent_mass);impulse-=direction*amount;
  velocity=relative+exchange_response(impulse,arm,inertia.xyz,rotation,grid.w,body.w);
  float repair=max(0.0,-dot(velocity,n)/effective);impulse+=n*repair;normal_impulse+=repair;
 }
 float energy=dot(relative,impulse)+0.5*dot(impulse,exchange_response(impulse,arm,inertia.xyz,rotation,grid.w,body.w));
 vec3 j=impulse*grid.w,torque=-cross(arm,j);float work=body.w==0.0?dot(j,boundary):0.0;
 vec4 a=vec4(j,normal_impulse*grid.w),b=vec4(-j,-energy*grid.w),c=vec4(torque,work);
 if(!exchange_finite(a)||!exchange_finite(b)||!exchange_finite(c)||energy>1e-6*(1.0+abs(dot(relative,impulse)))){errors[i].data.z=16777216u;return;}
 outputs[3u*i].data=floatBitsToUint(a);outputs[3u*i+1u].data=floatBitsToUint(b);outputs[3u*i+2u].data=floatBitsToUint(c);
}
@end
@program mpm_exchange mpm_exchange_cs
@cs mpm_exchange_reduce_cs
@include_block exchange_types
layout(binding=0) buffer exchange_reduce_input{ExchangeRecord errors[];};
layout(binding=1) buffer exchange_reduce_output{ExchangeRecord reduced[];};
layout(local_size_x=128) in;
shared uint flags[128];
void main(){uint i=gl_GlobalInvocationID.x,lane=gl_LocalInvocationID.x;flags[lane]=i<uint(errors.length())?errors[i].data.z:0u;barrier();for(uint s=64u;s>0u;s>>=1u){if(lane<s)flags[lane]|=flags[lane+s];barrier();}if(lane==0u)reduced[gl_WorkGroupID.x].data=uvec4(0u,0u,flags[0],0u);}
@end
@program mpm_exchange_reduce mpm_exchange_reduce_cs
@cs mpm_exchange_publish_cs
@include_block exchange_types
layout(binding=0) buffer exchange_publish_input{ExchangeRecord reduced[];};
layout(binding=1) buffer exchange_publish_metadata{ExchangeRecord metadata[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uint error=metadata[0].data.z;for(uint i=0u;i<uint(reduced.length());++i)error|=reduced[i].data.z;metadata[0].data.z=error;metadata[0].data.y=error==0u?metadata[0].data.x:0u;}
@end
@program mpm_exchange_publish mpm_exchange_publish_cs
