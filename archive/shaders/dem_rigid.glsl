// Recycled data bindings are conservatively read/write for Sokol GL WAR ordering.
// Kernels only mutate their declared outputs; setup parameters remain read-only.
@block dr_types
struct DrRecord {uvec4 data;};
struct DrAtomic {uint minimum_radius;uint reserved_a;uint flags;uint reserved_b;};
@end
@block dr_math
bool finite_scalar(float x){return (floatBitsToUint(x)&0x7fffffffu)<=0x7f7fffffu;}
bool finite3(vec3 v){return all(lessThanEqual(floatBitsToUint(v)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)));}
bool finite4(vec4 v){return all(lessThanEqual(floatBitsToUint(v)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu)));}
float norm3(vec3 v){float m=max(abs(v.x),max(abs(v.y),abs(v.z)));return m>0.0?m*sqrt(dot(v/m,v/m)):0.0;}
bool quaternion(vec4 v,out vec4 q){if(!finite4(v))return false;float m=max(max(abs(v.x),abs(v.y)),max(abs(v.z),abs(v.w)));if(m<uintBitsToFloat(0x00800000u))return false;q=m>=.5&&m<=1.0?v:v/m;q/=sqrt(dot(q,q));return true;}
vec3 rotateq(vec4 q,vec3 v){vec3 t=2.0*cross(q.xyz,v);return v+q.w*t+cross(q.xyz,t);}
vec4 cayley(vec4 q,vec3 d){vec4 n=vec4(q.xyz+.5*(q.w*d+cross(d,q.xyz)),q.w-.5*dot(d,q.xyz));return n/sqrt(dot(n,n));}
bool material_valid(vec4 m,float mu){return finite4(m)&&finite_scalar(mu)&&all(greaterThanEqual(m,vec4(0)))&&all(lessThanEqual(m,vec4(1e10)))&&m.x>0.0&&m.y>0.0&&mu>=0.0&&mu<=10.0;}
bool filter_pair(uvec4 a,uvec4 b){if(a.z==b.z&&a.z!=0u)return int(a.z)>0;return (a.x&b.y)!=0u&&(b.x&a.y)!=0u;}
@end
@cs dr_prepare_cs
@include_block dr_types
@include_block dr_math
layout(binding=0) buffer dr_prepare_grain_meta {DrRecord grain_meta[];};
layout(binding=1) buffer dr_prepare_body_meta {DrRecord body_meta[];};
layout(binding=2) buffer dr_prepare_grain_settings {DrRecord grain_settings[];};
layout(binding=3) buffer dr_prepare_body_settings {DrRecord body_settings[];};
layout(binding=4) buffer dr_prepare_control {DrRecord control[];};
layout(binding=5) buffer dr_prepare_errors {DrRecord errors[];};
layout(binding=6) buffer dr_prepare_law_settings {DrRecord law_settings[];};
layout(binding=7) readonly buffer dr_prepare_parameters {DrRecord parameters[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;

uvec4 g=grain_meta[0].data,b=body_meta[0].data,p=parameters[0].data;uint e=g.z|b.z;
vec4 step=uintBitsToFloat(grain_settings[0].data),limits=uintBitsToFloat(grain_settings[1].data),rigid=uintBitsToFloat(body_settings[0].data);
if(g.x>p.x||b.x>p.y)e|=1u;
if(!finite4(step)||step.x<=0.0||!finite4(limits)||limits.x<0.0||limits.y<=0.0||limits.y>.2||limits.z<=0.0||limits.z>.5||limits.w<=0.0||limits.w>.125||!finite4(rigid)||any(notEqual(step,rigid)))e|=4194304u;
control[0].data=uvec4(min(g.x,p.x),min(b.x,p.y),e,0u);control[1].data=grain_settings[0].data;control[2].data=grain_settings[1].data;control[3].data=uvec4(0u);control[4].data=p;
errors[0].data=uvec4(0xffffffffu,0u,e,0u);law_settings[0].data=grain_settings[0].data;

}
@end
@program dr_prepare dr_prepare_cs
@cs dr_grain_cs
@include_block dr_types
@include_block dr_math
layout(binding=0) buffer dr_grain_spheres {DrRecord spheres[];};
layout(binding=1) buffer dr_grain_identities {DrRecord identities[];};
layout(binding=2) buffer dr_grain_filters {DrRecord filters[];};
layout(binding=3) buffer dr_grain_motion {DrRecord motion[];};
layout(binding=4) buffer dr_grain_control {DrRecord control[];};
layout(binding=5) buffer dr_grain_raw {DrRecord raw[];};
layout(binding=6) buffer dr_grain_errors {DrAtomic errors[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;

uint n=control[4].data.x;if(i>=n)return;for(uint k=0u;k<5u;++k)raw[5u*i+k].data=uvec4(0u);
if(i>=control[0].data.x||control[0].data.z!=0u)return;uvec4 id=identities[i].data;if(id.y==0u)return;
vec4 s=uintBitsToFloat(spheres[i].data),v=uintBitsToFloat(motion[2u*i].data),o=uintBitsToFloat(motion[2u*i+1u].data);
if(id.y!=1u||id.x==0u||!finite4(s)||any(greaterThan(abs(s.xyz),vec3(1024)))||s.w<.00001||s.w>100.0||!finite4(v)||!finite4(o)||v.w<1e-12||v.w>1e9||o.w<1e-16||o.w>1e12){atomicOr(errors[0].flags,4194304u);return;}
float inertia=.4*v.w*s.w*s.w;if(!finite_scalar(inertia)||abs(o.w-inertia)>1e-4*inertia){atomicOr(errors[0].flags,4194304u);return;}
float dt=uintBitsToFloat(control[1].data.x),travel=dt*(norm3(v.xyz)+norm3(uintBitsToFloat(control[1].data.yzw))*dt);
if(!finite_scalar(travel)||travel>uintBitsToFloat(control[2].data.w)*s.w){atomicOr(errors[0].flags,8388608u);return;}
atomicMin(errors[0].minimum_radius,floatBitsToUint(s.w));
raw[5u*i].data=spheres[i].data;raw[5u*i+1u].data=floatBitsToUint(vec4(0,0,0,1));raw[5u*i+2u].data=uvec4(floatBitsToUint(vec3(s.w)),0u);raw[5u*i+3u].data=uvec4(0u,i,id.x,1u);raw[5u*i+4u].data=filters[i].data;

}
@end
@program dr_grain dr_grain_cs
@cs dr_minimum_cs
@include_block dr_types
layout(binding=0) buffer dr_minimum_control {DrRecord control[];};
layout(binding=1) buffer dr_minimum_errors {DrRecord errors[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;

control[0].data.z|=errors[0].data.z;control[3].data.x=errors[0].data.x==0xffffffffu?0u:errors[0].data.x;

}
@end
@program dr_minimum dr_minimum_cs
@cs dr_body_cs
@include_block dr_types
@include_block dr_math
layout(binding=0) buffer dr_body_poses {DrRecord poses[];};
layout(binding=1) buffer dr_body_velocities {DrRecord velocities[];};
layout(binding=2) buffer dr_body_shapes {DrRecord shapes[];};
layout(binding=3) buffer dr_body_identities {DrRecord identities[];};
layout(binding=4) buffer dr_body_filters {DrRecord filters[];};
layout(binding=5) buffer dr_body_control {DrRecord control[];};
layout(binding=6) buffer dr_body_raw {DrRecord raw[];};
layout(binding=7) buffer dr_body_errors {DrAtomic errors[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;

uint n=control[4].data.x,m=control[4].data.y;if(i>=m)return;uint at=n+i;for(uint k=0u;k<5u;++k)raw[5u*at+k].data=uvec4(0u);
if(i>=control[0].data.y||control[0].data.z!=0u)return;uvec4 id=identities[i].data;if(id.y==0u)return;
uint kind=shapes[i].data.w,mode=velocities[i].data.w;if(kind==2u)return;
vec3 p=uintBitsToFloat(poses[i].data.xyz),size=uintBitsToFloat(shapes[i].data.xyz),v=vec3(0),w=vec3(0);vec4 q;
if(id.y!=1u||id.x==0u||kind>1u||mode>2u||!finite3(p)||!finite3(size)||any(lessThanEqual(size,vec3(0)))||!quaternion(uintBitsToFloat(poses[m+i].data),q)||(kind==0u&&(size.x!=size.y||size.x!=size.z))){atomicOr(errors[0].flags,4194304u);return;}
if(mode!=0u){v=uintBitsToFloat(velocities[i].data.xyz);w=uintBitsToFloat(velocities[m+i].data.xyz);if(!finite3(v)||!finite3(w)){atomicOr(errors[0].flags,4194304u);return;}}
float dt=uintBitsToFloat(control[1].data.x),radius=kind==0u?.5*size.x:norm3(.5*size),minimum=uintBitsToFloat(control[3].data.x),travel=dt*(norm3(v)+norm3(w)*radius);
if(!finite_scalar(travel)){atomicOr(errors[0].flags,8388608u);return;}
if(minimum>0.0&&travel>minimum*uintBitsToFloat(control[2].data.w)){
 // Only nearby bodies need the DEM travel bound. Enclose both swept paths,
 // including the validated upper bound on grain travel, before exempting one.
 for(uint g=0u;g<control[0].data.x;++g){
  if(raw[5u*g+3u].data.w==0u||!filter_pair(filters[i].data,raw[5u*g+4u].data))continue;
  vec4 sphere=uintBitsToFloat(raw[5u*g].data);
  float reach=radius+travel+sphere.w*(1.0+uintBitsToFloat(control[2].data.w));
  if(norm3(p-sphere.xyz)<=reach){atomicOr(errors[0].flags,8388608u);return;}
 }
}
if(mode==2u){if(norm3(w*dt)>.5){atomicOr(errors[0].flags,8388608u);return;}p+=v*dt;q=cayley(q,w*dt);if(!finite3(p)||!finite4(q)){atomicOr(errors[0].flags,4194304u);return;}}
raw[5u*at].data=floatBitsToUint(vec4(p,0));raw[5u*at+1u].data=floatBitsToUint(q);raw[5u*at+2u].data=uvec4(floatBitsToUint(.5*size),kind);raw[5u*at+3u].data=uvec4(1u,i,id.x,mode);raw[5u*at+4u].data=filters[i].data;

}
@end
@program dr_body dr_body_cs
@cs dr_properties_cs
@include_block dr_types
@include_block dr_math
layout(binding=0) buffer dr_properties_grain_materials {DrRecord grain_materials[];};
layout(binding=1) buffer dr_properties_body_properties {DrRecord body_properties[];};
layout(binding=2) buffer dr_properties_body_materials {DrRecord body_materials[];};
layout(binding=3) buffer dr_properties_raw {DrRecord raw[];};
layout(binding=4) buffer dr_properties_control {DrRecord control[];};
layout(binding=5) buffer dr_properties_errors {DrAtomic errors[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;

uint n=control[4].data.x,m=control[4].data.y;if(i>=n+m||control[0].data.z!=0u||raw[5u*i+3u].data.z==0u)return;
if(i<n){if(!material_valid(uintBitsToFloat(grain_materials[2u*i].data),uintBitsToFloat(grain_materials[2u*i+1u].data.x)))atomicOr(errors[0].flags,4194304u);}
else{uint at=i-n;float mu=uintBitsToFloat(body_materials[at].data.x);if(!finite_scalar(mu)||mu<0.0){atomicOr(errors[0].flags,4194304u);return;}
 if(raw[5u*i+3u].data.w==1u){vec4 p=uintBitsToFloat(body_properties[at].data);if(!finite4(p)||any(lessThanEqual(p,vec4(0))))atomicOr(errors[0].flags,4194304u);}}

}
@end
@program dr_properties dr_properties_cs
@cs dr_keys_cs
@include_block dr_types
layout(binding=0) buffer dr_keys_raw {DrRecord raw[];};
layout(binding=1) buffer dr_keys_keys {DrRecord keys[];};
layout(binding=2) buffer dr_keys_grain_accumulated {DrRecord grain_accumulated[];};
layout(binding=3) buffer dr_keys_body_accumulated {DrRecord body_accumulated[];};
layout(binding=4) buffer dr_keys_control {DrRecord control[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;

uint n=control[4].data.x,m=control[4].data.y;if(i>=n+m)return;keys[i].data=uvec4(i,0u,0u,raw[5u*i+3u].data.z!=0u?1u:0u);
for(uint k=0u;k<3u;++k){if(i<n)grain_accumulated[3u*i+k].data=uvec4(0u);else body_accumulated[3u*(i-n)+k].data=uvec4(0u);}

}
@end
@program dr_keys dr_keys_cs
@cs dr_proxy_gate_cs
@include_block dr_types
layout(binding=0) buffer dr_proxy_gate_control {DrRecord control[];};
layout(binding=1) buffer dr_proxy_gate_errors {DrRecord errors[];};
layout(binding=2) buffer dr_proxy_gate_proxy_meta {DrRecord proxy_meta[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;

control[0].data.z|=errors[0].data.z;proxy_meta[0].data=uvec4(control[4].data.x+control[4].data.y,0u,control[0].data.z,0u);

}
@end
@program dr_proxy_gate dr_proxy_gate_cs
@cs dr_pack_cs
@include_block dr_types
layout(binding=0) buffer dr_pack_raw {DrRecord raw[];};
layout(binding=1) buffer dr_pack_keys {DrRecord keys[];};
layout(binding=2) buffer dr_pack_proxy_meta {DrRecord proxy_meta[];};
layout(binding=3) buffer dr_pack_proxies {DrRecord proxies[];};
layout(binding=4) buffer dr_pack_geometry {DrRecord geometry[];};
layout(binding=5) buffer dr_pack_samples {DrRecord samples[];};
layout(binding=6) buffer dr_pack_packed {DrRecord packed[];};
layout(binding=7) buffer dr_pack_filters {DrRecord filters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;

if(proxy_meta[0].data.z!=0u||i>=proxy_meta[0].data.y)return;uint from=keys[i].data.x,p=uint(proxies.length());
for(uint k=0u;k<5u;++k)packed[5u*i+k].data=raw[5u*from+k].data;
uvec4 shape=raw[5u*from+2u].data;proxies[i].data=uvec4(shape.w,i,0u,0u);geometry[i].data=uvec4(shape.xyz,0u);samples[i].data=raw[5u*from].data;samples[p+i].data=raw[5u*from+1u].data;
filters[i].data=raw[5u*from+3u].data.x==0u?uvec4(1u,2u,0u,0u):uvec4(2u,1u,0u,0u);

}
@end
@program dr_pack dr_pack_cs
@cs dr_collision_gate_cs
@include_block dr_types
layout(binding=0) buffer dr_collision_gate_proxy_meta {DrRecord proxy_meta[];};
layout(binding=1) buffer dr_collision_gate_control {DrRecord control[];};
layout(binding=2) buffer dr_collision_gate_collision_meta {DrRecord collision_meta[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;

control[0].data.z|=proxy_meta[0].data.z;uint count=control[0].data.z==0u?proxy_meta[0].data.y:0u;collision_meta[0].data=uvec4(count,0u,control[0].data.z,count);

}
@end
@program dr_collision_gate dr_collision_gate_cs
@cs dr_geometry_cs
@include_block dr_types
@include_block dr_math
layout(binding=0) buffer dr_geometry_pairs {DrRecord pairs[];};
layout(binding=1) buffer dr_geometry_packed {DrRecord packed[];};
layout(binding=2) buffer dr_geometry_collision_meta {DrRecord collision_meta[];};
layout(binding=3) buffer dr_geometry_control {DrRecord control[];};
layout(binding=4) buffer dr_geometry_work {DrRecord work[];};
layout(binding=5) buffer dr_geometry_keys {DrRecord keys[];};
layout(binding=6) buffer dr_geometry_errors {DrAtomic errors[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;

if(i>=control[4].data.z)return;keys[i].data=uvec4(i,0u,0u,0u);for(uint k=0u;k<4u;++k)work[4u*i+k].data=uvec4(0u);
if(collision_meta[0].data.z!=0u||i>=collision_meta[0].data.y)return;uvec2 pair=pairs[i].data.xy;uvec4 a=packed[5u*pair.x+3u].data,b=packed[5u*pair.y+3u].data;
if(a.x!=0u||b.x!=1u){atomicOr(errors[0].flags,4u);return;}if(!filter_pair(packed[5u*pair.x+4u].data,packed[5u*pair.y+4u].data))return;
vec4 sphere=uintBitsToFloat(packed[5u*pair.x].data),q=uintBitsToFloat(packed[5u*pair.y+1u].data);vec3 centre=uintBitsToFloat(packed[5u*pair.y].data.xyz),halfsize=uintBitsToFloat(packed[5u*pair.y+2u].data.xyz);
uint kind=packed[5u*pair.y+2u].data.w,feature=0xffffffffu;vec3 local=rotateq(vec4(-q.xyz,q.w),sphere.xyz-centre),point=vec3(0),normal=vec3(0);float overlap;
if(kind==0u){float distance=length(local);normal=distance>1e-8?local/distance:vec3(1,0,0);overlap=sphere.w+halfsize.x-distance;point=normal*(halfsize.x-.5*overlap);}
else{point=clamp(local,-halfsize,halfsize);vec3 delta=local-point;float distance=length(delta);
 if(distance>1e-8){normal=delta/distance;overlap=sphere.w-distance;feature=0u;for(uint k=0u;k<3u;++k)if(local[k]<-halfsize[k]||local[k]>halfsize[k])feature|=1u<<(2u*k+(local[k]>0.0?1u:0u));point-=normal*(.5*overlap);}
 else{uint axis=0u;for(uint k=1u;k<3u;++k)if(halfsize[k]-abs(local[k])<halfsize[axis]-abs(local[axis]))axis=k;normal[axis]=local[axis]>=0.0?1.0:-1.0;overlap=sphere.w+halfsize[axis]-abs(local[axis]);point=local;point[axis]=normal[axis]*halfsize[axis];feature=1u<<(2u*axis+(local[axis]>=0.0?1u:0u));}}
if(!finite_scalar(overlap)){atomicOr(errors[0].flags,4194304u);return;}if(overlap<=0.0)return;
if(overlap>uintBitsToFloat(control[2].data.z)*sphere.w){atomicOr(errors[0].flags,8388608u);return;}
normal=rotateq(q,normal);point=centre+rotateq(q,point);if(!finite3(normal)||!finite3(point)){atomicOr(errors[0].flags,4194304u);return;}
work[4u*i].data=uvec4(a.y,a.z,b.y,b.z);work[4u*i+1u].data=floatBitsToUint(vec4(normal,overlap));work[4u*i+2u].data=uvec4(floatBitsToUint(point),feature);work[4u*i+3u].data=uvec4(pair,control[4].data.x+b.y,b.w);keys[i].data.w=1u;

}
@end
@program dr_geometry dr_geometry_cs
@cs dr_contact_gate_cs
@include_block dr_types
layout(binding=0) buffer dr_contact_gate_collision_meta {DrRecord collision_meta[];};
layout(binding=1) buffer dr_contact_gate_errors {DrRecord errors[];};
layout(binding=2) buffer dr_contact_gate_compact_meta {DrRecord compact_meta[];};
layout(binding=3) buffer dr_contact_gate_control {DrRecord control[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;

compact_meta[0].data=uvec4(control[4].data.z,0u,collision_meta[0].data.z|errors[0].data.z,0u);

}
@end
@program dr_contact_gate dr_contact_gate_cs
@cs dr_contact_pack_cs
@include_block dr_types
layout(binding=0) buffer dr_contact_pack_keys {DrRecord keys[];};
layout(binding=1) buffer dr_contact_pack_work {DrRecord work[];};
layout(binding=2) buffer dr_contact_pack_compact_meta {DrRecord compact_meta[];};
layout(binding=3) buffer dr_contact_pack_contacts {DrRecord contacts[];};
layout(binding=4) buffer dr_contact_pack_history_keys {DrRecord history_keys[];};
layout(binding=5) buffer dr_contact_pack_contact_meta {DrRecord contact_meta[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;

uint capacity=uint(history_keys.length())/3u;uvec4 m=compact_meta[0].data;if(i==0u)contact_meta[0].data=uvec4(capacity,m.z==0u?m.y:0u,m.z,0u);
if(i>=capacity)return;for(uint k=0u;k<4u;++k)contacts[4u*i+k].data=uvec4(0u);for(uint k=0u;k<3u;++k)history_keys[3u*i+k].data=uvec4(0u);if(m.z!=0u||i>=m.y)return;
uint from=keys[i].data.x;for(uint k=0u;k<4u;++k)contacts[4u*i+k].data=work[4u*from+k].data;
uvec4 owners=work[4u*from].data;history_keys[3u*i].data=uvec4(owners.x,owners.y,1u,owners.z);history_keys[3u*i+1u].data=uvec4(owners.w,work[4u*from+2u].data.w,0xffffffffu,0xffffffffu);history_keys[3u*i+2u].data=uvec4(0u);

}
@end
@program dr_contact_pack dr_contact_pack_cs
@cs dr_kinematics_cs
@include_block dr_types
layout(binding=0) buffer dr_kinematics_contacts {DrRecord contacts[];};
layout(binding=1) buffer dr_kinematics_packed {DrRecord packed[];};
layout(binding=2) buffer dr_kinematics_grain_motion {DrRecord grain_motion[];};
layout(binding=3) buffer dr_kinematics_body_velocity {DrRecord body_velocity[];};
layout(binding=4) buffer dr_kinematics_body_properties {DrRecord body_properties[];};
layout(binding=5) buffer dr_kinematics_contact_meta {DrRecord contact_meta[];};
layout(binding=6) buffer dr_kinematics_kinematics {DrRecord kinematics[];};
layout(binding=7) buffer dr_kinematics_arms {DrRecord arms[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;

if(i>=uint(kinematics.length())/2u)return;for(uint k=0u;k<2u;++k){kinematics[2u*i+k].data=uvec4(0u);arms[2u*i+k].data=uvec4(0u);}if(contact_meta[0].data.z!=0u||i>=contact_meta[0].data.y)return;
uvec4 owner=contacts[4u*i].data,refs=contacts[4u*i+3u].data;vec3 point=uintBitsToFloat(contacts[4u*i+2u].data.xyz),normal=uintBitsToFloat(contacts[4u*i+1u].data.xyz);
vec3 ra=point-uintBitsToFloat(packed[5u*refs.x].data.xyz),rb=point-uintBitsToFloat(packed[5u*refs.y].data.xyz);vec4 va=uintBitsToFloat(grain_motion[2u*owner.x].data),wa=uintBitsToFloat(grain_motion[2u*owner.x+1u].data);vec3 vb=vec3(0),wb=vec3(0);float response=0.0;
if(refs.w!=0u){vb=uintBitsToFloat(body_velocity[owner.z].data.xyz);wb=uintBitsToFloat(body_velocity[uint(body_properties.length())+owner.z].data.xyz);}
if(refs.w==1u){vec4 p=uintBitsToFloat(body_properties[owner.z].data);response=1.0/p.x+dot(rb,rb)/min(p.y,min(p.z,p.w));}
kinematics[2u*i].data=contacts[4u*i+1u].data;kinematics[2u*i+1u].data=floatBitsToUint(vec4(va.xyz+cross(wa.xyz,ra)-vb-cross(wb,rb),.5*dot(wa.xyz+wb,normal)));
arms[2u*i].data=floatBitsToUint(vec4(ra,1.0/va.w+dot(ra,ra)/wa.w));arms[2u*i+1u].data=floatBitsToUint(vec4(rb,response));

}
@end
@program dr_kinematics dr_kinematics_cs
@cs dr_material_cs
@include_block dr_types
@include_block dr_math
layout(binding=0) buffer dr_material_grain_materials {DrRecord grain_materials[];};
layout(binding=1) buffer dr_material_body_materials {DrRecord body_materials[];};
layout(binding=2) buffer dr_material_contacts {DrRecord contacts[];};
layout(binding=3) buffer dr_material_contact_meta {DrRecord contact_meta[];};
layout(binding=4) buffer dr_material_arms {DrRecord arms[];};
layout(binding=5) buffer dr_material_mixed {DrRecord mixed[];};
layout(binding=6) buffer dr_material_stability {DrRecord stability[];};
layout(binding=7) buffer dr_material_errors {DrAtomic errors[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;

if(i>=uint(mixed.length())/2u)return;for(uint k=0u;k<2u;++k){mixed[2u*i+k].data=uvec4(0u);stability[2u*i+k].data=uvec4(0u);}if(contact_meta[0].data.z!=0u||i>=contact_meta[0].data.y)return;
uvec4 owner=contacts[4u*i].data;vec4 m=uintBitsToFloat(grain_materials[2u*owner.x].data);float mu=sqrt(uintBitsToFloat(grain_materials[2u*owner.x+1u].data.x))*sqrt(uintBitsToFloat(body_materials[owner.z].data.x));
float response=uintBitsToFloat(arms[2u*i].data.w)+uintBitsToFloat(arms[2u*i+1u].data.w);vec4 bound=vec4(response*max(m.x,m.y),response*max(m.z,m.w),0,0);
if(!material_valid(m,mu)||!finite4(bound)){atomicOr(errors[0].flags,4194304u);return;}
mixed[2u*i].data=floatBitsToUint(m);mixed[2u*i+1u].data=floatBitsToUint(vec4(mu,0,0,0));stability[2u*i].data=floatBitsToUint(bound);stability[2u*i+1u].data=contacts[4u*i+3u].data.w==1u?floatBitsToUint(bound):uvec4(0u);

}
@end
@program dr_material dr_material_cs
@cs dr_law_gate_cs
@include_block dr_types
layout(binding=0) buffer dr_law_gate_control {DrRecord control[];};
layout(binding=1) buffer dr_law_gate_errors {DrRecord errors[];};
layout(binding=2) buffer dr_law_gate_contact_meta {DrRecord contact_meta[];};
layout(binding=3) buffer dr_law_gate_reduce_meta {DrRecord reduce_meta[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;

uint e=control[0].data.z|errors[0].data.z|contact_meta[0].data.z;control[0].data.z=e;contact_meta[0].data.z=e;if(e!=0u)contact_meta[0].data.y=0u;reduce_meta[0].data=uvec4(2u*contact_meta[0].data.y,0u,e,0u);

}
@end
@program dr_law_gate dr_law_gate_cs
@cs dr_contributions_cs
@include_block dr_types
layout(binding=0) buffer dr_contributions_contacts {DrRecord contacts[];};
layout(binding=1) buffer dr_contributions_forces {DrRecord forces[];};
layout(binding=2) buffer dr_contributions_arms {DrRecord arms[];};
layout(binding=3) buffer dr_contributions_diagnostics {DrRecord diagnostics[];};
layout(binding=4) buffer dr_contributions_contact_meta {DrRecord contact_meta[];};
layout(binding=5) buffer dr_contributions_keys {DrRecord keys[];};
layout(binding=6) buffer dr_contributions_force_values {DrRecord force_values[];};
layout(binding=7) buffer dr_contributions_torque_values {DrRecord torque_values[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;

if(i>=uint(forces.length()))return;for(uint k=0u;k<2u;++k){keys[2u*i+k].data=uvec4(0xffffffffu,2u*i+k,0u,0u);force_values[2u*i+k].data=uvec4(0u);torque_values[2u*i+k].data=uvec4(0u);}if(contact_meta[0].data.z!=0u||i>=contact_meta[0].data.y)return;
vec3 f=uintBitsToFloat(forces[i].data.xyz);float energy=.5*uintBitsToFloat(diagnostics[i].data.x);keys[2u*i].data=uvec4(contacts[4u*i].data.x,2u*i,0u,0u);keys[2u*i+1u].data=uvec4(contacts[4u*i+3u].data.z,2u*i+1u,0u,0u);
force_values[2u*i].data=floatBitsToUint(vec4(f,energy));force_values[2u*i+1u].data=floatBitsToUint(vec4(-f,energy));torque_values[2u*i].data=floatBitsToUint(vec4(cross(uintBitsToFloat(arms[2u*i].data.xyz),f),0));torque_values[2u*i+1u].data=floatBitsToUint(vec4(cross(uintBitsToFloat(arms[2u*i+1u].data.xyz),-f),0));

}
@end
@program dr_contributions dr_contributions_cs
@cs dr_reduce_gate_cs
@include_block dr_types
layout(binding=0) buffer dr_reduce_gate_contact_meta {DrRecord contact_meta[];};
layout(binding=1) buffer dr_reduce_gate_reduce_meta {DrRecord reduce_meta[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;

reduce_meta[0].data.z|=contact_meta[0].data.z;

}
@end
@program dr_reduce_gate dr_reduce_gate_cs
@cs dr_accumulate_cs
@include_block dr_types
layout(binding=0) buffer dr_accumulate_segments {DrRecord segments[];};
layout(binding=1) buffer dr_accumulate_sums {DrRecord sums[];};
layout(binding=2) buffer dr_accumulate_reduce_meta {DrRecord reduce_meta[];};
layout(binding=3) buffer dr_accumulate_grain_accumulated {DrRecord grain_accumulated[];};
layout(binding=4) buffer dr_accumulate_body_accumulated {DrRecord body_accumulated[];};
layout(binding=5) buffer dr_accumulate_errors {DrAtomic errors[];};
layout(binding=6) buffer dr_accumulate_control {DrRecord control[];};
layout(binding=7) readonly buffer dr_accumulate_parameters {DrRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;

if(i>=reduce_meta[0].data.y||reduce_meta[0].data.z!=0u)return;uint owner=segments[i].data.x,n=control[4].data.x,m=control[4].data.y,channel=parameters[0].data.w;
if(owner>=n+m){atomicOr(errors[0].flags,4u);return;}if(owner<n)grain_accumulated[3u*owner+channel].data=sums[i].data;else body_accumulated[3u*(owner-n)+channel].data=sums[i].data;

}
@end
@program dr_accumulate dr_accumulate_cs
@cs dr_finish_cs
@include_block dr_types
layout(binding=0) buffer dr_finish_control {DrRecord control[];};
layout(binding=1) buffer dr_finish_errors {DrRecord errors[];};
layout(binding=2) buffer dr_finish_collision_meta {DrRecord collision_meta[];};
layout(binding=3) buffer dr_finish_compact_meta {DrRecord compact_meta[];};
layout(binding=4) buffer dr_finish_contact_meta {DrRecord contact_meta[];};
layout(binding=5) buffer dr_finish_reduce_meta {DrRecord reduce_meta[];};
layout(binding=6) buffer dr_finish_grain_meta {DrRecord grain_meta[];};
layout(binding=7) buffer dr_finish_body_meta {DrRecord body_meta[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;

uint e=control[0].data.z|errors[0].data.z|collision_meta[0].data.z|compact_meta[0].data.z|contact_meta[0].data.z|reduce_meta[0].data.z|grain_meta[0].data.z|body_meta[0].data.z;
if(grain_meta[0].data.x!=control[0].data.x||body_meta[0].data.x!=control[0].data.y)e|=1u;control[0].data.z=e;contact_meta[0].data.z=e;if(e!=0u)contact_meta[0].data.y=0u;
grain_meta[0].data.z=e;body_meta[0].data.z=e;grain_meta[0].data.y=e==0u?control[0].data.x:0u;body_meta[0].data.y=e==0u?control[0].data.y:0u;

}
@end
@program dr_finish dr_finish_cs

@cs dr_proposal_cs
@include_block dr_types
layout(binding=0) buffer dr_proposal_grains {DrRecord grains[];};
layout(binding=1) buffer dr_proposal_poses {DrRecord poses[];};
layout(binding=2) buffer dr_proposal_packed {DrRecord packed[];};
layout(binding=3) buffer dr_proposal_samples {DrRecord samples[];};
layout(binding=4) buffer dr_proposal_metadata {DrRecord metadata[];};
layout(binding=5) buffer dr_proposal_control {DrRecord control[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(control[0].data.z!=0u||i>=metadata[0].data.y)return;
 uvec4 owner=packed[5u*i+3u].data;uint p=uint(samples.length())/2u,m=uint(poses.length())/2u;
 if(owner.x==0u)packed[5u*i].data=grains[4u*owner.y].data;
 else{packed[5u*i].data=poses[owner.y].data;packed[5u*i+1u].data=poses[m+owner.y].data;}
 samples[i].data=packed[5u*i].data;samples[p+i].data=packed[5u*i+1u].data;
}
@end
@program dr_proposal dr_proposal_cs
