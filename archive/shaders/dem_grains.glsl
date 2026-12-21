@block dem_grain_types
struct DemGrainRecord {uvec4 data;};
struct DemGrainAtomic {uint count;uint valid;uint flags;uint reserved_word;};
@end
@block dem_grain_math
bool finite_scalar(float x){return (floatBitsToUint(x)&0x7fffffffu)<=0x7f7fffffu;}
bool finite3(vec3 v){return all(lessThanEqual(floatBitsToUint(v)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)));}
bool finite4(vec4 v){return all(lessThanEqual(floatBitsToUint(v)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu)));}
float norm3(vec3 v){float m=max(abs(v.x),max(abs(v.y),abs(v.z)));return m>0.0?m*sqrt(dot(v/m,v/m)):0.0;}
bool quaternion(vec4 v,out vec4 q){if(!finite4(v))return false;float m=max(max(abs(v.x),abs(v.y)),max(abs(v.z),abs(v.w)));if(m<uintBitsToFloat(0x00800000u))return false;q=v/m;q/=sqrt(dot(q,q));return true;}
vec4 cayley(vec4 q,vec3 d){vec4 n=vec4(q.xyz+.5*(q.w*d+cross(d,q.xyz)),q.w-.5*dot(d,q.xyz));return n/sqrt(dot(n,n));}
bool material_valid(vec4 m,float mu){return finite4(m)&&finite_scalar(mu)&&all(greaterThanEqual(m,vec4(0)))&&all(lessThanEqual(m,vec4(1e10)))&&m.x>0.0&&m.y>0.0&&mu>=0.0&&mu<=10.0;}
@end
@cs dem_grain_prepare_cs
@include_block dem_grain_types
@include_block dem_grain_math
layout(binding=0) readonly buffer dg_prepare_metadata {DemGrainRecord metadata[];};
layout(binding=1) readonly buffer dg_prepare_settings {DemGrainRecord settings[];};
layout(binding=2)  buffer dg_prepare_control {DemGrainRecord control[];};
layout(binding=3)  buffer dg_prepare_errors {DemGrainRecord errors[];};
layout(binding=4)  buffer dg_prepare_law_settings {DemGrainRecord law_settings[];};
layout(binding=7) readonly buffer dg_prepare_params {DemGrainRecord parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 m=metadata[0].data;vec4 s=uintBitsToFloat(settings[0].data),p=uintBitsToFloat(settings[1].data);uint error=m.z;if(m.x>parameters[0].data.x)error|=1u;
 if(!finite4(s)||s.x<=0.0||!finite4(p)||p.x<0.0||p.y<=0.0||p.y>.2||p.z<=0.0||p.z>.5||p.w<=0.0||p.w>.125)error|=4194304u;
 control[0].data=uvec4(min(m.x,parameters[0].data.x),0u,error,m.w);control[1].data=settings[0].data;control[2].data=settings[1].data;errors[0].data=uvec4(0u,0u,error,0u);law_settings[0].data=settings[0].data;}
@end
@program dem_grain_prepare dem_grain_prepare_cs
@cs dem_grain_validate_cs
@include_block dem_grain_types
@include_block dem_grain_math
layout(binding=0) readonly buffer dg_validate_spheres {DemGrainRecord spheres[];};
layout(binding=1) readonly buffer dg_validate_motion {DemGrainRecord motion[];};
layout(binding=2) readonly buffer dg_validate_rotation {DemGrainRecord rotation[];};
layout(binding=3) readonly buffer dg_validate_materials {DemGrainRecord materials[];};
layout(binding=4) readonly buffer dg_validate_identities {DemGrainRecord identities[];};
layout(binding=5) readonly buffer dg_validate_control {DemGrainRecord control[];};
layout(binding=6)  buffer dg_validate_errors {DemGrainAtomic errors[];};
layout(binding=7) readonly buffer dg_validate_params {DemGrainRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=control[0].data.x||control[0].data.z!=0u)return;uvec4 id=identities[i].data;if(id.y==0u)return;
 vec4 s=uintBitsToFloat(spheres[i].data),v=uintBitsToFloat(motion[2u*i].data),o=uintBitsToFloat(motion[2u*i+1u].data),q;uint error=0u;
 if(id.y!=1u||id.x==0u||!finite4(s)||any(greaterThan(abs(s.xyz),vec3(1024)))||s.w<.00001||s.w>100.0||!finite4(v)||!finite4(o)||v.w<1e-12||v.w>1e9||o.w<1e-16||o.w>1e12||!quaternion(uintBitsToFloat(rotation[i].data),q)||!material_valid(uintBitsToFloat(materials[2u*i].data),uintBitsToFloat(materials[2u*i+1u].data.x)))error=4194304u;
 if(error==0u){float expected=.4*v.w*s.w*s.w;if(!finite_scalar(expected)||abs(o.w-expected)>1e-4*max(o.w,expected))error=4194304u;vec4 step=uintBitsToFloat(control[1].data);float travel=step.x*(norm3(v.xyz)+norm3(step.yzw)*step.x);if(!finite_scalar(travel)||travel>uintBitsToFloat(control[2].data.w)*s.w)error|=8388608u;}
 if(error!=0u)atomicOr(errors[0].flags,error);}
@end
@program dem_grain_validate dem_grain_validate_cs
@cs dem_grain_clear_cs
@include_block dem_grain_types
layout(binding=0)  buffer dg_clear_accumulated {DemGrainRecord accumulated[];};
layout(binding=1)  buffer dg_clear_proposed {DemGrainRecord proposed[];};
layout(binding=7) readonly buffer dg_clear_params {DemGrainRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=parameters[0].data.x)return;for(uint k=0u;k<3u;++k)accumulated[3u*i+k].data=uvec4(0u);for(uint k=0u;k<4u;++k)proposed[4u*i+k].data=uvec4(0u);}
@end
@program dem_grain_clear dem_grain_clear_cs
@cs dem_grain_initial_gate_cs
@include_block dem_grain_types
layout(binding=0)  buffer dg_initial_gate_control {DemGrainRecord control[];};
layout(binding=1) readonly buffer dg_initial_gate_errors {DemGrainRecord errors[];};
layout(binding=2)  buffer dg_initial_gate_neighbor_meta {DemGrainRecord neighbor_meta[];};
layout(binding=3)  buffer dg_initial_gate_contact_meta {DemGrainRecord contact_meta[];};
layout(binding=7) readonly buffer dg_initial_gate_params {DemGrainRecord parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;control[0].data.z|=errors[0].data.z;uvec4 c=control[0].data;neighbor_meta[0].data=uvec4(c.x,0u,c.z,c.w);contact_meta[0].data=uvec4(parameters[0].data.y,0u,c.z,c.w);}
@end
@program dem_grain_initial_gate dem_grain_initial_gate_cs
@cs dem_grain_neighbor_gate_cs
@include_block dem_grain_types
layout(binding=0)  buffer dg_neighbor_gate_control {DemGrainRecord control[];};
layout(binding=1) readonly buffer dg_neighbor_gate_neighbor_meta {DemGrainRecord neighbor_meta[];};
layout(binding=2)  buffer dg_neighbor_gate_contact_meta {DemGrainRecord contact_meta[];};
layout(binding=7) readonly buffer dg_neighbor_gate_params {DemGrainRecord parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 m=neighbor_meta[0].data;control[0].data.y=m.y;control[0].data.z|=m.z;contact_meta[0].data=uvec4(parameters[0].data.y,m.y,control[0].data.z,control[0].data.w);}
@end
@program dem_grain_neighbor_gate dem_grain_neighbor_gate_cs
@cs dem_grain_geometry_cs
@include_block dem_grain_types
@include_block dem_grain_math
layout(binding=0) readonly buffer dg_geometry_spheres {DemGrainRecord spheres[];};
layout(binding=1) readonly buffer dg_geometry_motion {DemGrainRecord motion[];};
layout(binding=2) readonly buffer dg_geometry_pairs {DemGrainRecord pairs[];};
layout(binding=3) readonly buffer dg_geometry_control {DemGrainRecord control[];};
layout(binding=4)  buffer dg_geometry_contact_keys {DemGrainRecord contact_keys[];};
layout(binding=5)  buffer dg_geometry_kinematics {DemGrainRecord kinematics[];};
layout(binding=6)  buffer dg_geometry_arms {DemGrainRecord arms[];};
layout(binding=7)  buffer dg_geometry_errors {DemGrainAtomic errors[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(contact_keys.length())/3u)return;for(uint k=0u;k<3u;++k)contact_keys[3u*i+k].data=uvec4(0u);for(uint k=0u;k<2u;++k){kinematics[2u*i+k].data=uvec4(0u);arms[2u*i+k].data=uvec4(0u);}if(control[0].data.z!=0u||i>=control[0].data.y)return;
 uvec4 pair=pairs[i].data;vec4 a=uintBitsToFloat(spheres[pair.x].data),b=uintBitsToFloat(spheres[pair.y].data);vec3 delta=a.xyz-b.xyz;float distance=length(delta),overlap=a.w+b.w-distance;float limit=uintBitsToFloat(control[2].data.z);
 if(!finite_scalar(overlap)||overlap<=0.0||overlap>limit*a.w||overlap>limit*b.w){atomicOr(errors[0].flags,8388608u);return;}
 vec3 normal=distance>1e-8?delta/distance:vec3(1,0,0),point=a.xyz-normal*(a.w-.5*overlap),ra=point-a.xyz,rb=point-b.xyz;
 vec4 va=uintBitsToFloat(motion[2u*pair.x].data),wa=uintBitsToFloat(motion[2u*pair.x+1u].data),vb=uintBitsToFloat(motion[2u*pair.y].data),wb=uintBitsToFloat(motion[2u*pair.y+1u].data);
 vec3 relative=va.xyz+cross(wa.xyz,ra)-vb.xyz-cross(wb.xyz,rb);float twist=.5*dot(wa.xyz+wb.xyz,normal);
 contact_keys[3u*i].data=uvec4(pair.x,pair.z,0u,pair.y);contact_keys[3u*i+1u].data=uvec4(pair.w,0xffffffffu,0xffffffffu,0xffffffffu);contact_keys[3u*i+2u].data=uvec4(0u);
 kinematics[2u*i].data=floatBitsToUint(vec4(normal,overlap));kinematics[2u*i+1u].data=floatBitsToUint(vec4(relative,twist));arms[2u*i].data=floatBitsToUint(vec4(ra,1.0/va.w+dot(ra,ra)/wa.w));arms[2u*i+1u].data=floatBitsToUint(vec4(rb,1.0/vb.w+dot(rb,rb)/wb.w));}
@end
@program dem_grain_geometry dem_grain_geometry_cs
@cs dem_grain_material_cs
@include_block dem_grain_types
@include_block dem_grain_math
layout(binding=0) readonly buffer dg_material_input_materials {DemGrainRecord input_materials[];};
layout(binding=1) readonly buffer dg_material_pairs {DemGrainRecord pairs[];};
layout(binding=2) readonly buffer dg_material_control {DemGrainRecord control[];};
layout(binding=3)  buffer dg_material_mixed {DemGrainRecord mixed[];};
layout(binding=4) readonly buffer dg_material_arms {DemGrainRecord arms[];};
layout(binding=5)  buffer dg_material_stability {DemGrainRecord stability[];};
layout(binding=6)  buffer dg_material_errors {DemGrainAtomic errors[];};
layout(binding=7) readonly buffer dg_material_params {DemGrainRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=parameters[0].data.y)return;for(uint k=0u;k<2u;++k){mixed[2u*i+k].data=uvec4(0u);stability[2u*i+k].data=uvec4(0u);}if(control[0].data.z!=0u||i>=control[0].data.y)return;
 uvec4 pair=pairs[i].data;vec4 a=uintBitsToFloat(input_materials[2u*pair.x].data),b=uintBitsToFloat(input_materials[2u*pair.y].data);vec4 m=sqrt(a)*sqrt(b);float mu=sqrt(uintBitsToFloat(input_materials[2u*pair.x+1u].data.x))*sqrt(uintBitsToFloat(input_materials[2u*pair.y+1u].data.x));
 float response=uintBitsToFloat(arms[2u*i].data.w)+uintBitsToFloat(arms[2u*i+1u].data.w);vec4 bound=vec4(response*max(m.x,m.y),response*max(m.z,m.w),0,0);
 if(!material_valid(m,mu)||!finite4(bound)){atomicOr(errors[0].flags,4194304u);return;}
 mixed[2u*i].data=floatBitsToUint(m);mixed[2u*i+1u].data=floatBitsToUint(vec4(mu,0,0,0));stability[2u*i].data=floatBitsToUint(bound);stability[2u*i+1u].data=floatBitsToUint(bound);}
@end
@program dem_grain_material dem_grain_material_cs
@cs dem_grain_contact_gate_cs
@include_block dem_grain_types
layout(binding=0)  buffer dg_contact_gate_control {DemGrainRecord control[];};
layout(binding=1) readonly buffer dg_contact_gate_errors {DemGrainRecord errors[];};
layout(binding=2)  buffer dg_contact_gate_contact_meta {DemGrainRecord contact_meta[];};
layout(binding=3)  buffer dg_contact_gate_reduce_meta {DemGrainRecord reduce_meta[];};
layout(binding=7) readonly buffer dg_contact_gate_params {DemGrainRecord parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;control[0].data.z|=errors[0].data.z;uint e=control[0].data.z;contact_meta[0].data.z|=e;if(e!=0u)contact_meta[0].data.y=0u;reduce_meta[0].data=uvec4(2u*control[0].data.y,0u,e,control[0].data.w);}
@end
@program dem_grain_contact_gate dem_grain_contact_gate_cs
@cs dem_grain_contributions_cs
@include_block dem_grain_types
layout(binding=0) readonly buffer dg_contributions_pairs {DemGrainRecord pairs[];};
layout(binding=1) readonly buffer dg_contributions_forces {DemGrainRecord forces[];};
layout(binding=2) readonly buffer dg_contributions_arms {DemGrainRecord arms[];};
layout(binding=3) readonly buffer dg_contributions_diagnostics {DemGrainRecord diagnostics[];};
layout(binding=4) readonly buffer dg_contributions_contact_meta {DemGrainRecord contact_meta[];};
layout(binding=5)  buffer dg_contributions_keys {DemGrainRecord keys[];};
layout(binding=6)  buffer dg_contributions_force_values {DemGrainRecord force_values[];};
layout(binding=7)  buffer dg_contributions_torque_values {DemGrainRecord torque_values[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(forces.length()))return;for(uint k=0u;k<2u;++k){keys[2u*i+k].data=uvec4(0xffffffffu,2u*i+k,0u,0u);force_values[2u*i+k].data=uvec4(0u);torque_values[2u*i+k].data=uvec4(0u);}if(contact_meta[0].data.z!=0u||i>=contact_meta[0].data.y)return;
 uvec4 p=pairs[i].data;vec3 f=uintBitsToFloat(forces[i].data.xyz);float energy=.5*uintBitsToFloat(diagnostics[i].data.x);
 keys[2u*i].data=uvec4(p.x,2u*i,0u,0u);keys[2u*i+1u].data=uvec4(p.y,2u*i+1u,0u,0u);
 force_values[2u*i].data=floatBitsToUint(vec4(f,energy));force_values[2u*i+1u].data=floatBitsToUint(vec4(-f,energy));torque_values[2u*i].data=floatBitsToUint(vec4(cross(uintBitsToFloat(arms[2u*i].data.xyz),f),0));torque_values[2u*i+1u].data=floatBitsToUint(vec4(cross(uintBitsToFloat(arms[2u*i+1u].data.xyz),-f),0));}
@end
@program dem_grain_contributions dem_grain_contributions_cs
@cs dem_grain_reduce_gate_cs
@include_block dem_grain_types
layout(binding=0) readonly buffer dg_reduce_gate_contact_meta {DemGrainRecord contact_meta[];};
layout(binding=1)  buffer dg_reduce_gate_reduce_meta {DemGrainRecord reduce_meta[];};
layout(binding=7) readonly buffer dg_reduce_gate_params {DemGrainRecord parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;reduce_meta[0].data.z|=contact_meta[0].data.z;}
@end
@program dem_grain_reduce_gate dem_grain_reduce_gate_cs
// Keep recycled reduction inputs read/write for Sokol GL read-before-reuse ordering.
@cs dem_grain_accumulate_cs
@include_block dem_grain_types
layout(binding=0) buffer dg_accumulate_segments {DemGrainRecord segments[];};
layout(binding=1) buffer dg_accumulate_sums {DemGrainRecord sums[];};
layout(binding=2) buffer dg_accumulate_reduce_meta {DemGrainRecord reduce_meta[];};
layout(binding=3)  buffer dg_accumulate_accumulated {DemGrainRecord accumulated[];};
layout(binding=4)  buffer dg_accumulate_errors {DemGrainAtomic errors[];};
layout(binding=7) readonly buffer dg_accumulate_params {DemGrainRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=reduce_meta[0].data.y||reduce_meta[0].data.z!=0u)return;uint owner=segments[i].data.x;if(owner>=parameters[0].data.x){atomicOr(errors[0].flags,4u);return;}accumulated[3u*owner+parameters[0].data.z].data=sums[i].data;}
@end
@program dem_grain_accumulate dem_grain_accumulate_cs
@cs dem_grain_integrate_gate_cs
@include_block dem_grain_types
layout(binding=0)  buffer dg_integrate_gate_control {DemGrainRecord control[];};
layout(binding=1) readonly buffer dg_integrate_gate_errors {DemGrainRecord errors[];};
layout(binding=2) readonly buffer dg_integrate_gate_contact_meta {DemGrainRecord contact_meta[];};
layout(binding=3) readonly buffer dg_integrate_gate_reduce_meta {DemGrainRecord reduce_meta[];};
layout(binding=7) readonly buffer dg_integrate_gate_params {DemGrainRecord parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;control[0].data.z|=errors[0].data.z|contact_meta[0].data.z|reduce_meta[0].data.z;}
@end
@program dem_grain_integrate_gate dem_grain_integrate_gate_cs
@cs dem_grain_integrate_cs
@include_block dem_grain_types
@include_block dem_grain_math
layout(binding=0) readonly buffer dg_integrate_spheres {DemGrainRecord spheres[];};
layout(binding=1) readonly buffer dg_integrate_motion {DemGrainRecord motion[];};
layout(binding=2) readonly buffer dg_integrate_rotation {DemGrainRecord rotation[];};
layout(binding=3) readonly buffer dg_integrate_identities {DemGrainRecord identities[];};
layout(binding=4) readonly buffer dg_integrate_accumulated {DemGrainRecord accumulated[];};
layout(binding=5) readonly buffer dg_integrate_control {DemGrainRecord control[];};
layout(binding=6)  buffer dg_integrate_proposed {DemGrainRecord proposed[];};
layout(binding=7)  buffer dg_integrate_errors {DemGrainAtomic errors[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=control[0].data.x||control[0].data.z!=0u||identities[i].data.y==0u)return;
 vec4 s=uintBitsToFloat(spheres[i].data),v=uintBitsToFloat(motion[2u*i].data),o=uintBitsToFloat(motion[2u*i+1u].data),step=uintBitsToFloat(control[1].data),limits=uintBitsToFloat(control[2].data);float dt=step.x;vec4 stiffness=uintBitsToFloat(accumulated[3u*i+2u].data);
 if(dt*sqrt(2.0*stiffness.x)>limits.y||dt*2.0*stiffness.y>limits.y){atomicOr(errors[0].flags,8388608u);return;}
 vec3 next_v=v.xyz+uintBitsToFloat(accumulated[3u*i].data.xyz)*dt/v.w+step.yzw*dt,next_w=o.xyz+uintBitsToFloat(accumulated[3u*i+1u].data.xyz)*dt/o.w;
 float travel=norm3(next_v*dt),angular=norm3(next_w*dt);if(!finite_scalar(travel)||!finite_scalar(angular)||travel>limits.w*s.w||angular>.5){atomicOr(errors[0].flags,8388608u);return;}
 vec3 position=s.xyz+next_v*dt;vec4 q;quaternion(uintBitsToFloat(rotation[i].data),q);q=cayley(q,next_w*dt);float decay=exp(-limits.x*dt);next_v*=decay;next_w*=decay;
 if(!finite3(position)||any(greaterThan(abs(position),vec3(1024)))||!finite3(next_v)||!finite3(next_w)||!finite4(q)){atomicOr(errors[0].flags,4194304u);return;}
 proposed[4u*i].data=floatBitsToUint(vec4(position,s.w));proposed[4u*i+1u].data=floatBitsToUint(vec4(next_v,v.w));proposed[4u*i+2u].data=floatBitsToUint(vec4(next_w,o.w));proposed[4u*i+3u].data=floatBitsToUint(q);}
@end
@program dem_grain_integrate dem_grain_integrate_cs
@cs dem_grain_finish_gate_cs
@include_block dem_grain_types
layout(binding=0)  buffer dg_finish_gate_control {DemGrainRecord control[];};
layout(binding=1) readonly buffer dg_finish_gate_errors {DemGrainRecord errors[];};
layout(binding=2)  buffer dg_finish_gate_contact_meta {DemGrainRecord contact_meta[];};
layout(binding=3) readonly buffer dg_finish_gate_reduce_meta {DemGrainRecord reduce_meta[];};
layout(binding=4)  buffer dg_finish_gate_metadata {DemGrainRecord metadata[];};
layout(binding=7) readonly buffer dg_finish_gate_params {DemGrainRecord parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uint e=control[0].data.z|errors[0].data.z|contact_meta[0].data.z|reduce_meta[0].data.z|metadata[0].data.z;if(metadata[0].data.x!=control[0].data.x)e|=1u;control[0].data.z=e;contact_meta[0].data.z=e;if(e!=0u)contact_meta[0].data.y=0u;metadata[0].data.z=e;metadata[0].data.y=e==0u?control[0].data.x:0u;}
@end
@program dem_grain_finish_gate dem_grain_finish_gate_cs
@cs dem_grain_publish_cs
@include_block dem_grain_types
layout(binding=0) readonly buffer dg_publish_proposed {DemGrainRecord proposed[];};
layout(binding=1) readonly buffer dg_publish_control {DemGrainRecord control[];};
layout(binding=2)  buffer dg_publish_spheres {DemGrainRecord spheres[];};
layout(binding=3)  buffer dg_publish_motion {DemGrainRecord motion[];};
layout(binding=4)  buffer dg_publish_rotation {DemGrainRecord rotation[];};
layout(binding=7) readonly buffer dg_publish_params {DemGrainRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=control[0].data.x||control[0].data.z!=0u||proposed[4u*i].data.w==0u)return;spheres[i].data=proposed[4u*i].data;motion[2u*i].data=proposed[4u*i+1u].data;motion[2u*i+1u].data=proposed[4u*i+2u].data;rotation[i].data=proposed[4u*i+3u].data;}
@end
@program dem_grain_publish dem_grain_publish_cs
@cs dem_grain_external_cs
@include_block dem_grain_types
@include_block dem_grain_math
layout(binding=0) readonly buffer dg_external_values {DemGrainRecord external_values[];};
layout(binding=1) readonly buffer dg_external_identities {DemGrainRecord identities[];};
layout(binding=2) readonly buffer dg_external_control {DemGrainRecord control[];};
layout(binding=3) buffer dg_external_accumulated {DemGrainRecord accumulated[];};
layout(binding=4) buffer dg_external_errors {DemGrainAtomic errors[];};
layout(binding=7) readonly buffer dg_external_params {DemGrainRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=control[0].data.x||control[0].data.z!=0u||identities[i].data.y==0u)return;
 vec4 f=uintBitsToFloat(external_values[3u*i].data),t=uintBitsToFloat(external_values[3u*i+1u].data),s=uintBitsToFloat(external_values[3u*i+2u].data);
 if(!finite4(f)||!finite4(t)||!finite4(s)||f.w<0.0||t.w!=0.0||any(lessThan(s.xy,vec2(0)))||any(notEqual(s.zw,vec2(0)))){atomicOr(errors[0].flags,4194304u);return;}
 f+=uintBitsToFloat(accumulated[3u*i].data);t+=uintBitsToFloat(accumulated[3u*i+1u].data);s+=uintBitsToFloat(accumulated[3u*i+2u].data);
 if(!finite4(f)||!finite4(t)||!finite4(s)){atomicOr(errors[0].flags,4194304u);return;}
 accumulated[3u*i].data=floatBitsToUint(f);accumulated[3u*i+1u].data=floatBitsToUint(t);accumulated[3u*i+2u].data=floatBitsToUint(s);}
@end
@program dem_grain_external dem_grain_external_cs
@cs dem_grain_targets_cs
@include_block dem_grain_types
@include_block dem_grain_math
layout(binding=0) buffer dg_targets_spheres {DemGrainRecord spheres[];};
layout(binding=1) buffer dg_targets_motion {DemGrainRecord motion[];};
layout(binding=2) buffer dg_targets_rotation {DemGrainRecord rotation[];};
layout(binding=3) buffer dg_targets_identities {DemGrainRecord identities[];};
layout(binding=4) buffer dg_targets_input {DemGrainRecord targets[];};
layout(binding=5) buffer dg_targets_control {DemGrainRecord control[];};
layout(binding=6) buffer dg_targets_accumulated {DemGrainRecord accumulated[];};
layout(binding=7) buffer dg_targets_errors {DemGrainAtomic errors[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=control[0].data.x||control[0].data.z!=0u||identities[i].data.y==0u)return;
 uvec4 id=targets[3u*i+2u].data;if(id.y==0u)return;
 vec4 aim=uintBitsToFloat(targets[3u*i].data),grip=uintBitsToFloat(targets[3u*i+1u].data),sphere=uintBitsToFloat(spheres[i].data);
 if(id.x!=identities[i].data.x||id.y!=1u||any(notEqual(id.zw,uvec2(0)))||!finite4(aim)||!finite4(grip)||any(greaterThan(abs(aim.xyz),vec3(1024)))||aim.w<0.0||aim.w>1e10||grip.w<0.0||grip.w>1e10||norm3(grip.xyz)>sphere.w*1.00001){atomicOr(errors[0].flags,4194304u);return;}
 vec4 q;quaternion(uintBitsToFloat(rotation[i].data),q);vec3 cross_term=2.0*cross(q.xyz,grip.xyz),arm=grip.xyz+q.w*cross_term+cross(q.xyz,cross_term);
 vec4 v=uintBitsToFloat(motion[2u*i].data),w=uintBitsToFloat(motion[2u*i+1u].data);
 vec3 delta=aim.xyz-(sphere.xyz+arm),force=aim.w*delta-grip.w*(v.xyz+cross(w.xyz,arm));float response=1.0/v.w+dot(arm,arm)/w.w;
 vec4 f=uintBitsToFloat(accumulated[3u*i].data)+vec4(force,.5*aim.w*dot(delta,delta));
 vec4 t=uintBitsToFloat(accumulated[3u*i+1u].data)+vec4(cross(arm,force),0);
 vec4 s=uintBitsToFloat(accumulated[3u*i+2u].data)+vec4(response*aim.w,response*grip.w,0,0);
 if(!finite4(f)||!finite4(t)||!finite4(s)){atomicOr(errors[0].flags,4194304u);return;}
 accumulated[3u*i].data=floatBitsToUint(f);accumulated[3u*i+1u].data=floatBitsToUint(t);accumulated[3u*i+2u].data=floatBitsToUint(s);
}
@end
@program dem_grain_targets dem_grain_targets_cs

// Proposal-only collision validation never replaces force-stage contacts/history.
@cs dem_grain_proposal_pack_cs
@include_block dem_grain_types
layout(binding=0) buffer dg_proposal_pack_proposed {DemGrainRecord proposed[];};
layout(binding=1) buffer dg_proposal_pack_control {DemGrainRecord control[];};
layout(binding=2) buffer dg_proposal_pack_errors {DemGrainRecord errors[];};
layout(binding=3) buffer dg_proposal_pack_spheres {DemGrainRecord spheres[];};
layout(binding=4) buffer dg_proposal_pack_metadata {DemGrainRecord metadata[];};
layout(binding=7) readonly buffer dg_proposal_pack_params {DemGrainRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i==0u)metadata[0].data=uvec4(control[0].data.x,0u,control[0].data.z|errors[0].data.z,control[0].data.w);if(i<parameters[0].data.x)spheres[i].data=proposed[4u*i].data;}
@end
@program dem_grain_proposal_pack dem_grain_proposal_pack_cs
@cs dem_grain_proposal_overlap_cs
@include_block dem_grain_types
@include_block dem_grain_math
layout(binding=0) buffer dg_proposal_overlap_spheres {DemGrainRecord spheres[];};
layout(binding=1) buffer dg_proposal_overlap_pairs {DemGrainRecord pairs[];};
layout(binding=2) buffer dg_proposal_overlap_metadata {DemGrainRecord metadata[];};
layout(binding=3) buffer dg_proposal_overlap_control {DemGrainRecord control[];};
layout(binding=4) buffer dg_proposal_overlap_errors {DemGrainAtomic errors[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;uvec4 m=metadata[0].data;if(i==0u&&m.z!=0u)atomicOr(errors[0].flags,m.z);if(m.z!=0u||i>=m.y)return;uvec4 pair=pairs[i].data;vec4 a=uintBitsToFloat(spheres[pair.x].data),b=uintBitsToFloat(spheres[pair.y].data);float overlap=a.w+b.w-length(a.xyz-b.xyz),limit=uintBitsToFloat(control[2].data.z);if(!finite_scalar(overlap)||overlap>limit*min(a.w,b.w))atomicOr(errors[0].flags,8388608u);}
@end
@program dem_grain_proposal_overlap dem_grain_proposal_overlap_cs
