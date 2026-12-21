@block dem_types
struct DemRecord{uvec4 data;};
struct DemAtomic{uint count;uint valid;uint flags;uint reserved_word;};
bool dem_scalar(float v){return (floatBitsToUint(v)&0x7fffffffu)<=0x7f7fffffu;}
bool dem_finite(vec3 v){return all(lessThanEqual(floatBitsToUint(v)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)));}
@end
@cs dem_prepare_cs
@include_block dem_types
layout(binding=0) buffer dem_prepare_metadata{DemRecord metadata[];};
layout(binding=1) readonly buffer dem_prepare_settings{DemRecord settings[];};
layout(binding=2) buffer dem_prepare_control{DemRecord control[];};
layout(binding=3) buffer dem_prepare_capacity{DemRecord forces[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 m=metadata[0].data;float dt=uintBitsToFloat(settings[0].data.x);
 if(m.x!=uint(forces.length())||m.y>m.x)m.z|=1u;
 if(!dem_scalar(dt)||dt<=0.0)m.z|=4194304u;
 if(m.z!=0u)m.y=0u;metadata[0].data=m;control[0].data=m;control[1].data=settings[0].data;
}
@end
@program dem_prepare dem_prepare_cs
@cs dem_evaluate_cs
@include_block dem_types
layout(binding=0) buffer dem_eval_kinematics{DemRecord kinematics[];};
layout(binding=1) buffer dem_eval_materials{DemRecord materials[];};
layout(binding=2) buffer dem_eval_previous{DemRecord previous[];};
layout(binding=3) buffer dem_eval_control{DemRecord control[];};
layout(binding=4) buffer dem_eval_metadata{DemAtomic metadata[];};
layout(binding=5) buffer dem_eval_forces{DemRecord forces[];};
layout(binding=6) buffer dem_eval_history{DemRecord history[];};
layout(binding=7) buffer dem_eval_diagnostics{DemRecord diagnostics[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(forces.length()))return;
 forces[i].data=uvec4(0u);history[2u*i].data=uvec4(0u);history[2u*i+1u].data=uvec4(0u);diagnostics[i].data=uvec4(0u);
 if(control[0].data.z!=0u||i>=control[0].data.y)return;
 vec4 k=uintBitsToFloat(kinematics[2u*i].data),motion=uintBitsToFloat(kinematics[2u*i+1u].data);
 vec4 m=uintBitsToFloat(materials[2u*i].data);float mu=uintBitsToFloat(materials[2u*i+1u].data.x),dt=uintBitsToFloat(control[1].data.x);
 if(!dem_finite(k.xyz)||!dem_scalar(k.w)||!dem_finite(motion.xyz)||!dem_scalar(motion.w)||abs(dot(k.xyz,k.xyz)-1.0)>1e-4||
    !dem_finite(m.xyz)||!dem_scalar(m.w)||!dem_scalar(mu)||any(lessThan(m,vec4(0)))||any(greaterThan(m,vec4(1e10)))||m.x<=0.0||m.y<=0.0||mu<0.0||mu>10.0){atomicOr(metadata[0].flags,4194304u);return;}
 if(k.w<=0.0)return;
 float twist=motion.w*dt;if(!dem_scalar(twist)||abs(twist)>.5){atomicOr(metadata[0].flags,8388608u);return;}
 vec3 displacement=vec3(0);uvec4 old_normal=previous[2u*i].data;
 if(old_normal.w>1u){atomicOr(metadata[0].flags,4194304u);return;}
 if(old_normal.w==1u){vec3 old=uintBitsToFloat(old_normal.xyz),value=uintBitsToFloat(previous[2u*i+1u].data.xyz);
  if(!dem_finite(old)||!dem_finite(value)||abs(dot(old,old)-1.0)>1e-4||abs(dot(old,value))>1e-5*(1.0+length(value))){atomicOr(metadata[0].flags,4194304u);return;}
  float cosine=clamp(dot(old,k.xyz),-1.0,1.0);if(cosine<-.999){atomicOr(metadata[0].flags,8388608u);return;}
  vec3 axis=cross(old,k.xyz);value+=cross(axis,value)+cross(axis,cross(axis,value))/(1.0+cosine);
  value-=k.xyz*dot(value,k.xyz);displacement=value*cos(twist)+cross(k.xyz,value)*sin(twist);
 }
 float vn=dot(motion.xyz,k.xyz),normal_force=max(0.0,m.x*k.w-m.z*vn);vec3 vt=motion.xyz-k.xyz*vn;
 displacement+=vt*dt;vec3 trial=-m.y*displacement-m.w*vt;float bound=mu*normal_force,magnitude=length(trial);
 bool sliding=magnitude>bound;vec3 friction=bound<=0.0?vec3(0):sliding?trial*(bound/magnitude):trial;
 if(sliding)displacement=-(friction+m.w*vt)/m.y;
 if(normal_force==0.0)displacement=vec3(0);
 vec3 force=k.xyz*normal_force+friction;float energy=.5*(m.x*k.w*k.w+m.y*dot(displacement,displacement));
 if(!dem_finite(force)||!dem_finite(displacement)||!dem_scalar(energy)){atomicOr(metadata[0].flags,4194304u);return;}
 forces[i].data=floatBitsToUint(vec4(force,normal_force));history[2u*i].data=uvec4(floatBitsToUint(k.xyz),1u);history[2u*i+1u].data=floatBitsToUint(vec4(displacement,0));diagnostics[i].data=uvec4(floatBitsToUint(energy),sliding?1u:0u,0u,0u);
}
@end
@program dem_evaluate dem_evaluate_cs
@cs dem_commit_cs
@include_block dem_types
layout(binding=0) buffer dem_commit_trial{DemRecord trial[];};
layout(binding=1) buffer dem_commit_metadata{DemRecord metadata[];};
layout(binding=2) buffer dem_commit_history{DemRecord history[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<uint(history.length())&&metadata[0].data.z==0u)history[i].data=trial[i].data;}
@end
@program dem_commit dem_commit_cs
