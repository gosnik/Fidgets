// Recycled state uses read/write bindings so Sokol GL tracks write-after-read ordering.
// Only setup-time immutable parameters/topology retain read-only bindings.
@block elastic_types
struct ElasticRecord {uvec4 data;};
struct ElasticAtomic {uint count;uint valid;uint flags;uint reserved_word;};
bool elastic_finite(vec3 v){return all(lessThanEqual(floatBitsToUint(v)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)));}
bool elastic_scalar(float v){return (floatBitsToUint(v)&0x7fffffffu)<=0x7f7fffffu;}
// Correct the hardware division estimate with its fused residual. This matters
// for stiff projections whose tiny rounding differences feed reconstructed velocity.
float elastic_divide(float a,float b){precise float q=a/b;if(!elastic_scalar(q))return q;precise float r=fma(-q,b,a);precise float next=q+r/b;return next;}
float elastic_sqrt(float x){precise float q=sqrt(x);if(q==0.0||!elastic_scalar(q))return q;precise float r=fma(-q,q,x);precise float next=q+r/(2.0*q);return next;}
@end
@cs elastic_gate_cs
@include_block elastic_types
layout(binding=0) buffer gate_metadata {ElasticRecord metadata[];};
layout(binding=1) buffer gate_control {ElasticRecord control[];};
layout(binding=2) buffer gate_settings {ElasticRecord settings[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;
 uvec4 m=metadata[0].data,c=control[0].data;vec4 a=uintBitsToFloat(settings[0].data),b=uintBitsToFloat(settings[1].data);
 if(m.x!=c.x)m.z|=1u;
 float dt2=a.x*a.x;
 if(!elastic_scalar(a.x)||!elastic_finite(a.yzw)||!elastic_finite(b.xyz)||a.x<=0.0||!elastic_scalar(dt2)||dt2<=0.0||b.x<0.0||b.y<=0.0||b.z<=0.0)m.z|=524288u;
 m.y=m.z==0u?c.x:0u;metadata[0].data=m;control[0].data.z=m.z;
}
@end
@program elastic_gate elastic_gate_cs
@cs elastic_predict_cs
@include_block elastic_types
layout(binding=0) buffer predict_positions {ElasticRecord positions[];};
layout(binding=1) buffer predict_velocities {ElasticRecord velocities[];};
layout(binding=2) buffer predict_output {ElasticRecord predicted[];};
layout(binding=3) buffer predict_settings {ElasticRecord settings[];};
layout(binding=4) buffer predict_metadata {ElasticAtomic metadata[];};
layout(binding=5) buffer predict_control {ElasticRecord control[];};
layout(binding=6) buffer predict_working {ElasticRecord working[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=control[0].data.x||control[0].data.z!=0u)return;
 uvec4 packed=positions[i].data;vec4 p=uintBitsToFloat(packed),s=uintBitsToFloat(settings[0].data);vec3 v=uintBitsToFloat(velocities[i].data.xyz);
 if(!elastic_finite(p.xyz)||!elastic_scalar(p.w)||p.w<0.0||!elastic_finite(v)||(p.w==0.0&&any(notEqual(v,vec3(0.0))))){atomicOr(metadata[0].flags,524288u);return;}
 precise vec3 next=p.xyz;if(p.w>0.0){next+=v*s.x;next+=s.yzw*(s.x*s.x);}
 if(!elastic_finite(next)){atomicOr(metadata[0].flags,524288u);return;}
 predicted[i].data=uvec4(floatBitsToUint(next),packed.w);
 predicted[control[0].data.x+i].data=uvec4(floatBitsToUint(p.w>0.0?v+s.yzw*s.x:vec3(0.0)),velocities[i].data.w);
 working[i].data=predicted[i].data;
}
@end
@program elastic_predict elastic_predict_cs
@cs elastic_reset_cs
@include_block elastic_types
layout(binding=0) buffer reset_prediction {ElasticRecord predicted[];};
layout(binding=1) buffer reset_working {ElasticRecord working[];};
layout(binding=2) buffer reset_multipliers {ElasticRecord multipliers[];};
layout(binding=3) buffer reset_control {ElasticRecord control[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;uvec4 c=control[0].data;if(c.z!=0u)return;
 if(i<c.x)working[i].data=predicted[i].data;if(i<c.y)multipliers[i].data=uvec4(0u);
}
@end
@program elastic_reset elastic_reset_cs
@cs elastic_project_cs
@include_block elastic_types
layout(binding=0) buffer project_positions {ElasticRecord positions[];};
layout(binding=1) buffer project_topology {ElasticRecord topology[];};
layout(binding=2) buffer project_multipliers {ElasticRecord multipliers[];};
layout(binding=3) buffer project_settings {ElasticRecord settings[];};
layout(binding=4) buffer project_metadata {ElasticAtomic metadata[];};
layout(binding=5) buffer project_control {ElasticRecord control[];};
layout(binding=6) buffer project_targets {ElasticRecord targets[];};
layout(binding=7) readonly buffer project_parameters {ElasticRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint lane=gl_GlobalInvocationID.x;uvec4 batch=parameters[0].data;
 if(lane>=batch.y||control[0].data.z!=0u||(batch.z==1u&&batch.w>=control[0].data.w))return;
 uint index=batch.x+lane;uvec4 ids=topology[2u*index].data,material=topology[2u*index+1u].data;
 if(batch.z==1u&&material.w!=batch.w)return;
 precise float dt=uintBitsToFloat(settings[0].data.x),alpha=elastic_divide(uintBitsToFloat(material.y),(dt*dt)),rest=uintBitsToFloat(material.x),lambda=uintBitsToFloat(multipliers[index].data.x);
 vec4 a=uintBitsToFloat(positions[ids.x].data);
 if(material.z==3u){
  uint base=4u*material.x;uvec4 enabled=targets[base+3u].data;
  if(enabled.x>1u||any(notEqual(enabled.yzw,uvec3(0u)))){atomicOr(metadata[0].flags,524288u);return;}
  if(enabled.x==0u)return;
  vec4 weights=uintBitsToFloat(targets[base].data),plane=uintBitsToFloat(targets[base+1u].data),friction=uintBitsToFloat(targets[base+2u].data);
  float kdt2=weights.w*(dt*dt);
  if(!elastic_finite(weights.xyz)||any(lessThan(weights.xyz,vec3(0.0)))||abs(weights.x+weights.y+weights.z-1.0)>1e-4||
     !elastic_scalar(weights.w)||weights.w<=0.0||!elastic_scalar(kdt2)||kdt2<=0.0||
     !elastic_finite(plane.xyz)||abs(dot(plane.xyz,plane.xyz)-1.0)>1e-4||!elastic_scalar(plane.w)||
     !elastic_finite(friction.xyz)||!elastic_scalar(friction.w)||friction.w<0.0){atomicOr(metadata[0].flags,524288u);return;}
  vec4 b=uintBitsToFloat(positions[ids.y].data),c=uintBitsToFloat(positions[ids.z].data);
  float surface_alpha=elastic_divide(1.0,kdt2);
  float denom=surface_alpha+a.w*weights.x*weights.x+b.w*weights.y*weights.y+c.w*weights.z*weights.z;
  vec3 point=a.xyz*weights.x+b.xyz*weights.y+c.xyz*weights.z;
  vec4 old_lambda=uintBitsToFloat(multipliers[index].data);
  float gap=plane.w-dot(point,plane.xyz);
  float next_normal=max(0.0,old_lambda.x+elastic_divide(-gap-surface_alpha*old_lambda.x,denom));
  vec3 next_tangent=vec3(0.0),tangent_delta=vec3(0.0);
  if(friction.w>0.0){
   vec3 difference=point-friction.xyz,error=difference-plane.xyz*dot(difference,plane.xyz);
   vec3 numerator=-error-old_lambda.yzw*surface_alpha;
   next_tangent=old_lambda.yzw+vec3(elastic_divide(numerator.x,denom),elastic_divide(numerator.y,denom),elastic_divide(numerator.z,denom));
   float magnitude=elastic_sqrt(dot(next_tangent,next_tangent));
   if(!elastic_scalar(magnitude)){atomicOr(metadata[0].flags,524288u);return;}
   if(magnitude>friction.w)next_tangent*=elastic_divide(friction.w,magnitude);
   tangent_delta=next_tangent-old_lambda.yzw;
  }
  vec3 correction=-plane.xyz*(next_normal-old_lambda.x)+tangent_delta;
  vec3 pa=a.xyz+correction*(a.w*weights.x),pb=b.xyz+correction*(b.w*weights.y),pc=c.xyz+correction*(c.w*weights.z);
  if(!elastic_scalar(surface_alpha)||!elastic_scalar(denom)||denom<=0.0||!elastic_scalar(gap)||!elastic_scalar(next_normal)||
     !elastic_finite(point)||!elastic_finite(next_tangent)||!elastic_finite(pa)||!elastic_finite(pb)||!elastic_finite(pc)){
   atomicOr(metadata[0].flags,524288u);return;
  }
  if(a.w>0.0)positions[ids.x].data.xyz=floatBitsToUint(pa);
  if(b.w>0.0)positions[ids.y].data.xyz=floatBitsToUint(pb);
  if(c.w>0.0)positions[ids.z].data.xyz=floatBitsToUint(pc);
  multipliers[index].data=floatBitsToUint(vec4(next_normal,next_tangent));return;
 }
 if(material.z==2u||material.z==4u){
  if(material.z==4u&&(targets[material.x].data.w&0x7fffffffu)==0u)return;
  vec4 target_value=uintBitsToFloat(targets[material.x].data);float kdt2=target_value.w*(dt*dt);
  if(!elastic_finite(target_value.xyz)||!elastic_scalar(target_value.w)||target_value.w<=0.0||!elastic_scalar(kdt2)||kdt2<=0.0){atomicOr(metadata[0].flags,524288u);return;}
  float target_alpha=elastic_divide(1.0,kdt2),denom=a.w+target_alpha;
  vec3 old_lambda=uintBitsToFloat(multipliers[index].data.xyz),numerator=-(a.xyz-target_value.xyz)-old_lambda*target_alpha;
  vec3 dl=vec3(elastic_divide(numerator.x,denom),elastic_divide(numerator.y,denom),elastic_divide(numerator.z,denom));
  vec3 next=a.xyz+dl*a.w,next_lambda=old_lambda+dl;
  if(!elastic_finite(next)||!elastic_finite(next_lambda)||!elastic_scalar(target_alpha)||!elastic_scalar(denom)){atomicOr(metadata[0].flags,524288u);return;}
  if(a.w>0.0)positions[ids.x].data.xyz=floatBitsToUint(next);multipliers[index].data.xyz=floatBitsToUint(next_lambda);return;
 }
 vec4 b=uintBitsToFloat(positions[ids.y].data);
 if(material.z==0u){
  precise vec3 delta=b.xyz-a.xyz;precise float len=elastic_sqrt(delta.x*delta.x+delta.y*delta.y+delta.z*delta.z),denom=a.w+b.w+alpha;
  if(!elastic_scalar(len)||!elastic_scalar(denom)||!elastic_scalar(alpha)){atomicOr(metadata[0].flags,524288u);return;}
  if(len<1e-7||denom<=0.0)return;
  precise float dl=elastic_divide((-(len-rest)-alpha*lambda),denom);precise vec3 pa=a.xyz-delta*elastic_divide(a.w*dl,len),pb=b.xyz+delta*elastic_divide(b.w*dl,len);
  if(!elastic_finite(pa)||!elastic_finite(pb)||!elastic_scalar(lambda+dl)){atomicOr(metadata[0].flags,524288u);return;}
  if(a.w>0.0)positions[ids.x].data.xyz=floatBitsToUint(pa);if(b.w>0.0)positions[ids.y].data.xyz=floatBitsToUint(pb);multipliers[index].data.x=floatBitsToUint(lambda+dl);
 }else{
  vec4 c=uintBitsToFloat(positions[ids.z].data),d=uintBitsToFloat(positions[ids.w].data);
  vec3 g1=cross(c.xyz-a.xyz,d.xyz-a.xyz)/6.0,g2=cross(d.xyz-a.xyz,b.xyz-a.xyz)/6.0,g3=cross(b.xyz-a.xyz,c.xyz-a.xyz)/6.0,g0=-g1-g2-g3;
  float volume=dot(b.xyz-a.xyz,cross(c.xyz-a.xyz,d.xyz-a.xyz))/6.0;
  float denom=alpha+a.w*dot(g0,g0)+b.w*dot(g1,g1)+c.w*dot(g2,g2)+d.w*dot(g3,g3);
  if(!elastic_scalar(denom)||!elastic_scalar(volume)||!elastic_scalar(alpha)){atomicOr(metadata[0].flags,524288u);return;}
  if(denom<=0.0)return;
  float dl=(-(volume-rest)-alpha*lambda)/denom;
  vec3 pa=a.xyz+g0*(a.w*dl),pb=b.xyz+g1*(b.w*dl),pc=c.xyz+g2*(c.w*dl),pd=d.xyz+g3*(d.w*dl);
  if(!elastic_finite(pa)||!elastic_finite(pb)||!elastic_finite(pc)||!elastic_finite(pd)||!elastic_scalar(lambda+dl)){atomicOr(metadata[0].flags,524288u);return;}
  if(a.w>0.0)positions[ids.x].data.xyz=floatBitsToUint(pa);if(b.w>0.0)positions[ids.y].data.xyz=floatBitsToUint(pb);if(c.w>0.0)positions[ids.z].data.xyz=floatBitsToUint(pc);if(d.w>0.0)positions[ids.w].data.xyz=floatBitsToUint(pd);multipliers[index].data.x=floatBitsToUint(lambda+dl);
 }
}
@end
@program elastic_project elastic_project_cs
@cs elastic_velocity_cs
@include_block elastic_types
layout(binding=0) buffer velocity_current {ElasticRecord current[];};
layout(binding=1) buffer velocity_old {ElasticRecord old_velocity[];};
layout(binding=2) buffer velocity_working {ElasticRecord working[];};
layout(binding=3) buffer velocity_proposed {ElasticRecord proposed[];};
layout(binding=4) buffer velocity_settings {ElasticRecord settings[];};
layout(binding=5) buffer velocity_metadata {ElasticAtomic metadata[];};
layout(binding=6) buffer velocity_control {ElasticRecord control[];};
layout(binding=7) readonly buffer velocity_prediction {ElasticRecord prediction[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=control[0].data.x||control[0].data.z!=0u)return;
 vec4 a=uintBitsToFloat(current[i].data),b=uintBitsToFloat(working[i].data),limits=uintBitsToFloat(settings[1].data);float dt=uintBitsToFloat(settings[0].data.x);
 precise vec3 delta=b.xyz-a.xyz,correction=b.xyz-uintBitsToFloat(prediction[i].data.xyz);
 precise vec3 v=a.w==0.0?vec3(0.0):(uintBitsToFloat(prediction[control[0].data.x+i].data.xyz)+vec3(elastic_divide(correction.x,dt),elastic_divide(correction.y,dt),elastic_divide(correction.z,dt)))*exp(-limits.x*dt);
 if(!elastic_finite(b.xyz)||!elastic_finite(v)||current[i].data.w!=working[i].data.w||(a.w==0.0&&any(notEqual(current[i].data.xyz,working[i].data.xyz)))){atomicOr(metadata[0].flags,524288u);return;}
 if(length(delta)>limits.z||length(v)>limits.y){atomicOr(metadata[0].flags,1048576u);return;}
 proposed[i].data=a.w==0.0?old_velocity[i].data:uvec4(floatBitsToUint(v),old_velocity[i].data.w);
}
@end
@program elastic_velocity elastic_velocity_cs
@cs elastic_commit_nodes_cs
@include_block elastic_types
layout(binding=0) buffer commit_positions {ElasticRecord positions[];};
layout(binding=1) buffer commit_velocities {ElasticRecord velocities[];};
layout(binding=2) buffer commit_working {ElasticRecord working[];};
layout(binding=3) buffer commit_proposed {ElasticRecord proposed[];};
layout(binding=4) buffer commit_control {ElasticRecord control[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<control[0].data.x&&control[0].data.z==0u){positions[i].data=working[i].data;velocities[i].data=proposed[i].data;}}
@end
@program elastic_commit_nodes elastic_commit_nodes_cs
@cs elastic_commit_history_cs
@include_block elastic_types
layout(binding=0) buffer history_trial {ElasticRecord multipliers[];};
layout(binding=1) buffer history_output {ElasticRecord history[];};
layout(binding=2) buffer history_control {ElasticRecord control[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<control[0].data.y&&control[0].data.z==0u)history[i].data=multipliers[i].data;}
@end
@program elastic_commit_history elastic_commit_history_cs

@cs elastic_dynamic_snapshot_cs
@include_block elastic_types
layout(binding=0) buffer dyn_snapshot_positions {ElasticRecord positions[];};
layout(binding=1) buffer dyn_snapshot_source {ElasticRecord source[];};
layout(binding=2) buffer dyn_snapshot_source_meta {ElasticRecord source_meta[];};
layout(binding=3) buffer dyn_snapshot_nodes {ElasticRecord nodes[];};
layout(binding=4) buffer dyn_snapshot_topology {ElasticRecord topology[];};
layout(binding=5) buffer dyn_snapshot_schedule_meta {ElasticRecord schedule_meta[];};
layout(binding=6) buffer dyn_snapshot_external {ElasticRecord external_meta[];};
layout(binding=7) readonly buffer dyn_snapshot_parameters {ElasticRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;uvec4 cfg=parameters[0].data,m=source_meta[0].data;
 uint error=m.z|external_meta[0].data.z;
 if(m.x!=cfg.x)error|=4u;if(m.y>cfg.y)error|=1u;
 if(i==0u)schedule_meta[0].data=uvec4(cfg.x,m.y,error,0u);
 if(i<cfg.x)nodes[i].data=uvec4(uintBitsToFloat(positions[i].data.w)>0.0?1u:0u,0u,0u,0u);
 if(i<cfg.y){uvec4 ids=uvec4(0xffffffffu);
  if(error==0u&&i<m.y){ids=source[i].data;
   if(any(notEqual(ids,uvec4(0xffffffffu)))&&(ids.w!=0xffffffffu||any(equal(ids.xyz,uvec3(0xffffffffu)))))
    ids=uvec4(cfg.x,0xffffffffu,0xffffffffu,0xffffffffu);
  }
  topology[i].data=ids;
 }
}
@end
@program elastic_dynamic_snapshot elastic_dynamic_snapshot_cs
@cs elastic_dynamic_pack_cs
@include_block elastic_types
layout(binding=0) buffer dyn_pack_source {ElasticRecord source[];};
layout(binding=1) buffer dyn_pack_colors {ElasticRecord colors[];};
layout(binding=2) buffer dyn_pack_topology {ElasticRecord topology[];};
layout(binding=3) buffer dyn_pack_schedule_meta {ElasticRecord schedule_meta[];};
layout(binding=4) buffer dyn_pack_source_meta {ElasticRecord source_meta[];};
layout(binding=5) buffer dyn_pack_external {ElasticAtomic external_meta[];};
layout(binding=6) buffer dyn_pack_control {ElasticRecord control[];};
layout(binding=7) readonly buffer dyn_pack_parameters {ElasticRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;uvec4 cfg=parameters[0].data;
 uint error=schedule_meta[0].data.z|source_meta[0].data.z;
 if(i==0u){atomicOr(external_meta[0].flags,error);control[0].data.w=error==0u?schedule_meta[0].data.y:0u;}
 if(i>=cfg.y)return;
 uint index=cfg.z+i,color=error==0u?colors[i].data.x:0xffffffffu;
 topology[2u*index].data=color==0xffffffffu?uvec4(0u):uvec4(source[i].data.xyz,0u);
 topology[2u*index+1u].data=uvec4(i,0u,3u,color);
}
@end
@program elastic_dynamic_pack elastic_dynamic_pack_cs

@cs elastic_predict_forces_cs
@include_block elastic_types
layout(binding=0) buffer force_predict_positions {ElasticRecord positions[];};
layout(binding=1) buffer force_predict_velocities {ElasticRecord velocities[];};
layout(binding=2) buffer force_predict_output {ElasticRecord predicted[];};
layout(binding=3) buffer force_predict_settings {ElasticRecord settings[];};
layout(binding=4) buffer force_predict_metadata {ElasticAtomic metadata[];};
layout(binding=5) buffer force_predict_control {ElasticRecord control[];};
layout(binding=6) buffer force_predict_working {ElasticRecord working[];};
layout(binding=7) buffer force_predict_forces {ElasticRecord forces[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=control[0].data.x||control[0].data.z!=0u)return;
 uvec4 packed=positions[i].data;vec4 p=uintBitsToFloat(packed),s=uintBitsToFloat(settings[0].data);vec3 v=uintBitsToFloat(velocities[i].data.xyz);
 if(!elastic_finite(p.xyz)||!elastic_scalar(p.w)||p.w<0.0||!elastic_finite(v)||(p.w==0.0&&any(notEqual(v,vec3(0.0))))){atomicOr(metadata[0].flags,524288u);return;}
 vec4 force=uintBitsToFloat(forces[i].data);
 if(!elastic_finite(force.xyz)||force.w!=0.0){atomicOr(metadata[0].flags,524288u);return;}
 if(p.w>0.0)v+=force.xyz*(s.x*p.w);
 precise vec3 next=p.xyz;if(p.w>0.0){next+=v*s.x;next+=s.yzw*(s.x*s.x);}
 if(!elastic_finite(next)){atomicOr(metadata[0].flags,524288u);return;}
 predicted[i].data=uvec4(floatBitsToUint(next),packed.w);
 predicted[control[0].data.x+i].data=uvec4(floatBitsToUint(p.w>0.0?v+s.yzw*s.x:vec3(0.0)),velocities[i].data.w);
 working[i].data=predicted[i].data;
}
@end
@program elastic_predict_forces elastic_predict_forces_cs

@cs elastic_load_stability_cs
@include_block elastic_types
layout(binding=0) buffer load_stability_positions {ElasticRecord positions[];};
layout(binding=1) buffer load_stability_bounds {ElasticRecord bounds[];};
layout(binding=2) buffer load_stability_settings {ElasticRecord settings[];};
layout(binding=3) buffer load_stability_metadata {ElasticAtomic metadata[];};
layout(binding=4) buffer load_stability_control {ElasticRecord control[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=control[0].data.x||control[0].data.z!=0u)return;
 float dt=uintBitsToFloat(settings[0].data.x),limit=uintBitsToFloat(settings[1].data.w);
 if(!elastic_scalar(limit)||limit<=0.0||limit>1.0){atomicOr(metadata[0].flags,524288u);return;}
 vec4 b=uintBitsToFloat(bounds[i].data);float inverse_mass=uintBitsToFloat(positions[i].data.w);
 if(!elastic_finite(b.xyz)||!elastic_scalar(b.w)||b.x<0.0||b.y<0.0||b.z!=0.0||b.w!=0.0){atomicOr(metadata[0].flags,4194304u);return;}
 if(!elastic_scalar(inverse_mass)||inverse_mass<0.0){atomicOr(metadata[0].flags,524288u);return;}
 // Do not form 2*K or 2*D first: finite bounds can overflow those intermediates
 // even when a small valid timestep makes the stiffness criterion admissible.
 if(inverse_mass>0.0&&(dt*sqrt(b.x)*1.4142135623730951>limit||(dt*b.y)*2.0>limit))
  atomicOr(metadata[0].flags,8388608u);
}
@end
@program elastic_load_stability elastic_load_stability_cs
