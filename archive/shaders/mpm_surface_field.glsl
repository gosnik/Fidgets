@block surface_field_types
struct SurfaceRecord {uvec4 data;};
struct SurfaceAtomic {uint count;uint valid;uint error;uint particles;};
@end
@cs msf_begin_cs
@include_block surface_field_types
layout(binding=0) buffer msfb_metadata {SurfaceRecord metadata[];};
layout(binding=1) readonly buffer msfb_geometry {SurfaceRecord geometry[];};
layout(binding=2) buffer msfb_material {SurfaceRecord material[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 d=geometry[1].data;uint n=material[0].data.x;
 // Last-attempt errors do not invalidate accepted particles used for rendering.
 metadata[0].data=uvec4(d.x*d.y*d.z,0u,n>d.w?1u:0u,n);}
@end
@program msf_begin msf_begin_cs
@cs msf_build_cs
@include_block surface_field_types
layout(binding=0) buffer msf_points {SurfaceRecord points[];};
layout(binding=1) buffer msf_material {SurfaceRecord material[];};
layout(binding=2) readonly buffer msf_geometry {SurfaceRecord geometry[];};
layout(binding=3) buffer msf_field {SurfaceRecord field[];};
layout(binding=4) buffer msf_metadata {SurfaceAtomic metadata[];};
layout(local_size_x=128) in;
bool finite1(float v){return (floatBitsToUint(v)&0x7f800000u)!=0x7f800000u;}
bool finite4(vec4 v){return finite1(v.x)&&finite1(v.y)&&finite1(v.z)&&finite1(v.w);}
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(field.length()))return;field[i].data=uvec4(0u);
 uvec4 dims=geometry[1].data;uint count=material[0].data.x;if(count>dims.w)return;
 vec4 origin=uintBitsToFloat(geometry[0].data),kernel=uintBitsToFloat(geometry[2].data);
 vec3 location=origin.xyz+origin.w*vec3(i%dims.x,(i/dims.x)%dims.y,i/(dims.x*dims.y));
 vec4 sum=vec4(0);
 for(uint p=0u;p<count;++p){
  vec4 particle=uintBitsToFloat(points[9u*p].data);
  float rest=uintBitsToFloat(points[9u*p+1u].data.w),J=uintBitsToFloat(points[9u*p+8u].data.x),volume=rest*J;
  if(!finite4(particle)||particle.w<=0.0||!finite1(volume)||rest<=0.0||J<=0.0||volume<=0.0){atomicOr(metadata[0].error,16777216u);return;}
  vec3 delta=location-particle.xyz;float q=dot(delta,delta)/kernel.z;
  if(!finite1(q)){atomicOr(metadata[0].error,16777216u);return;}
  if(q>=1.0)continue;
  float t=1.0-q,weight=volume*kernel.x*t*t;
  sum+=vec4(weight*t,-kernel.y*weight*delta);
 }
 if(!finite4(sum)){atomicOr(metadata[0].error,16777216u);return;}
 field[i].data=floatBitsToUint(sum);
}
@end
@program msf_build msf_build_cs
@cs msf_finish_cs
@include_block surface_field_types
layout(binding=0) buffer msff_field {SurfaceRecord field[];};
layout(binding=1) buffer msff_metadata {SurfaceAtomic metadata[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;uint error=metadata[0].error;
 if(i==0u)metadata[0].valid=error==0u?metadata[0].count:0u;
 if(i<uint(field.length())&&error!=0u)field[i].data=uvec4(0u);}
@end
@program msf_finish msf_finish_cs
