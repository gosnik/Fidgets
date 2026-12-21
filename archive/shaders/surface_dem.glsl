@block surface_dem_types
struct SdRecord{uvec4 data;};
struct SdAtomic{uint count;uint valid;uint flags;uint reserved_word;};
bool finite1(float v){return (floatBitsToUint(v)&0x7fffffffu)<=0x7f7fffffu;}
bool finite3(vec3 v){return all(lessThanEqual(floatBitsToUint(v)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)));}
@end
@cs surface_dem_prepare_cs
@include_block surface_dem_types
layout(binding=0) buffer sdp_shared{SdRecord shared_meta[];};
layout(binding=1) buffer sdp_control{SdRecord control[];};
layout(binding=2) buffer sdp_meta{SdRecord metadata[];};
layout(binding=3) buffer sdp_contacts{SdRecord contacts[];};
layout(binding=4) buffer sdp_current{SdRecord current[];};
layout(binding=5) buffer sdp_material{SdRecord materials[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 m=shared_meta[0].data;uint capacity=uint(contacts.length())/6u;
 if(m.y>capacity||m.w>uint(current.length())/2u||m.x>uint(materials.length())/2u)m.z|=1u;
 control[0].data=m;metadata[0].data=uvec4(capacity,m.z==0u?m.y:0u,m.z,0);}
@end
@program surface_dem_prepare surface_dem_prepare_cs
@cs surface_dem_motion_cs
@include_block surface_dem_types
layout(binding=0) buffer sdm_contacts{SdRecord contacts[];};
layout(binding=1) buffer sdm_current{SdRecord current[];};
layout(binding=2) buffer sdm_grains{SdRecord grains[];};
layout(binding=3) buffer sdm_surface{SdRecord surface[];};
layout(binding=4) buffer sdm_control{SdRecord control[];};
layout(binding=5) buffer sdm_meta{SdAtomic metadata[];};
layout(binding=6) buffer sdm_kinematics{SdRecord kinematics[];};
layout(binding=7) buffer sdm_response{SdRecord response[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(response.length()))return;
 kinematics[2u*i].data=uvec4(0);kinematics[2u*i+1u].data=uvec4(0);response[i].data=uvec4(0);
 uvec4 m=control[0].data;if(m.z!=0u||i>=m.y)return;uint id=contacts[6u*i+1u].data.x;
 vec4 n=uintBitsToFloat(contacts[6u*i+3u].data);float gap=uintBitsToFloat(contacts[6u*i+2u].data.w);
 if(id>=m.w||contacts[6u*i+4u].data.w!=1u||!finite3(n.xyz)||!finite1(n.w)||n.w<=0.0||abs(dot(n.xyz,n.xyz)-1.0)>1e-4||!finite1(gap)){
  atomicOr(metadata[0].flags,4194304u);return;}
 vec3 center=uintBitsToFloat(current[id].data.xyz),point=uintBitsToFloat(contacts[6u*i+5u].data.xyz);
 vec4 v=uintBitsToFloat(grains[2u*id].data),w=uintBitsToFloat(grains[2u*id+1u].data),sv=uintBitsToFloat(surface[2u*i].data),sw=uintBitsToFloat(surface[2u*i+1u].data);
 if(!finite3(center)||!finite3(point)||!finite3(v.xyz)||!finite1(v.w)||v.w<=0.0||!finite3(w.xyz)||!finite1(w.w)||w.w<=0.0||!finite3(sv.xyz)||!finite1(sv.w)||sv.w<0.0||!finite3(sw.xyz)||sw.w!=0.0){atomicOr(metadata[0].flags,4194304u);return;}
 vec3 arm=point-center,relative=v.xyz+cross(w.xyz,arm)-sv.xyz;
 float twist=.5*dot(w.xyz+sw.xyz,n.xyz),r=v.w+dot(arm,arm)*w.w+sv.w;
 if(!finite3(relative)||!finite1(twist)||!finite1(r)){atomicOr(metadata[0].flags,4194304u);return;}
 kinematics[2u*i].data=floatBitsToUint(vec4(n.xyz,max(0.0,-gap)));
 kinematics[2u*i+1u].data=floatBitsToUint(vec4(relative,twist));response[i].data=floatBitsToUint(vec4(r,0,0,0));}
@end
@program surface_dem_motion surface_dem_motion_cs
@cs surface_dem_material_cs
@include_block surface_dem_types
layout(binding=0) buffer sdt_contacts{SdRecord contacts[];};
layout(binding=1) buffer sdt_input{SdRecord input_materials[];};
layout(binding=2) buffer sdt_control{SdRecord control[];};
layout(binding=3) buffer sdt_meta{SdAtomic metadata[];};
layout(binding=4) buffer sdt_material{SdRecord materials[];};
layout(binding=5) buffer sdt_response{SdRecord response[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(response.length()))return;materials[2u*i].data=uvec4(0);materials[2u*i+1u].data=uvec4(0);
 uvec4 c=control[0].data;if(c.z!=0u||i>=c.y)return;uvec2 ids=contacts[6u*i].data.xy;
 if(any(greaterThanEqual(ids,uvec2(c.x)))){atomicOr(metadata[0].flags,4194304u);return;}
 vec4 m=uintBitsToFloat(input_materials[2u*ids.x].data);
 float a=uintBitsToFloat(input_materials[2u*ids.x+1u].data.x),b=uintBitsToFloat(input_materials[2u*ids.y+1u].data.x);
 if(!finite3(m.xyz)||!finite1(m.w)||any(lessThan(m,vec4(0)))||any(greaterThan(m,vec4(1e10)))||m.x<=0.0||m.y<=0.0||!finite1(a)||!finite1(b)||a<0.0||b<0.0||a>10.0||b>10.0){atomicOr(metadata[0].flags,4194304u);return;}
 float r=uintBitsToFloat(response[i].data.x);vec2 coefficients=vec2(max(m.x,m.y),max(m.z,m.w));
 // Check before multiplying: WebGPU arithmetic may saturate an overflowing
 // intermediate to a finite value, so an is-finite check alone is insufficient.
 if(uintBitsToFloat(contacts[6u*i+2u].data.w)<0.0 &&
    (r>3.402823e38/coefficients.x || (coefficients.y>0.0 && r>3.402823e38/coefficients.y))){atomicOr(metadata[0].flags,4194304u);return;}
 vec2 kd=r*coefficients;
 // Nonpenetrating candidates carry no explicit DEM stiffness or damping load.
 if(uintBitsToFloat(contacts[6u*i+2u].data.w)>=0.0)kd=vec2(0);
 if(!finite1(kd.x)||!finite1(kd.y)){atomicOr(metadata[0].flags,4194304u);return;}
 materials[2u*i].data=floatBitsToUint(m);materials[2u*i+1u].data=floatBitsToUint(vec4(sqrt(a*b),0,0,0));response[i].data=floatBitsToUint(vec4(kd,0,0));}
@end
@program surface_dem_material surface_dem_material_cs
@cs surface_dem_finish_cs
@include_block surface_dem_types
layout(binding=0) buffer sdf_shared{SdRecord shared_meta[];};
layout(binding=1) buffer sdf_control{SdRecord control[];};
layout(binding=2) buffer sdf_meta{SdRecord metadata[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uint e=shared_meta[0].data.z|control[0].data.z|metadata[0].data.z;
 shared_meta[0].data.z=e;metadata[0].data.z=e;if(e!=0u){shared_meta[0].data.y=0u;metadata[0].data.y=0u;}}
@end
@program surface_dem_finish surface_dem_finish_cs
