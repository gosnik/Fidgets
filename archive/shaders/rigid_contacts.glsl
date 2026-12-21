// Contact equations adapted from the retained Chris Giles reference.
// Copyright (c) 2026 Chris Giles
// Permission to use, copy, modify, distribute and sell this software and its
// documentation for any purpose is hereby granted without fee, provided that
// the above copyright notice appear in all copies. Chris Giles makes no
// representations about the suitability of this software for any purpose.
// It is provided "as is" without express or implied warranty.
@block contact_types
struct ContactSolveRecord {uvec4 data;};
@end
@block contact_math
bool bounded(float x,float limit){return (floatBitsToUint(x)&0x7fffffffu)<=floatBitsToUint(limit);}
bool bounded3(vec3 x,float limit){return bounded(x.x,limit)&&bounded(x.y,limit)&&bounded(x.z,limit);}
bool nonnegative(float x,float limit){return floatBitsToUint(x)<=floatBitsToUint(limit)||(floatBitsToUint(x)==0x80000000u);}
bool unit_quaternion(uvec4 bits,out vec4 q){q=uintBitsToFloat(bits);for(int k=0;k<4;++k)if(!bounded(q[k],uintBitsToFloat(0x7f7fffffu)))return false;float m=max(max(abs(q.x),abs(q.y)),max(abs(q.z),abs(q.w)));if(m<uintBitsToFloat(0x00800000u))return false;q/=m;q/=sqrt(dot(q,q));return true;}
vec3 rotate_vector(vec4 q,vec3 v){vec3 t=2.0*cross(q.xyz,v);return v+t*q.w+cross(q.xyz,t);}
vec3 contact_rotation_delta(vec4 a,vec4 b){if(all(equal(a,b))||all(equal(a,-b)))return vec3(0.0);return 2.0*vec3((a.x*b.w-a.w*b.x)+(a.z*b.y-a.y*b.z),(a.y*b.w-a.w*b.y)+(a.x*b.z-a.z*b.x),(a.z*b.w-a.w*b.z)+(a.y*b.x-a.x*b.y));}
bool solver_settings(vec4 s){return nonnegative(s.x,1.0)&&nonnegative(s.y,1e10)&&nonnegative(s.z,1.0)&&nonnegative(s.w,1.0);}
@end
@cs contacts_prepare_cs
@include_block contact_types
@include_block contact_math
layout(binding=0) buffer prepare_metadata{ContactSolveRecord counters[];};
layout(binding=1) buffer prepare_settings{ContactSolveRecord solver[];};
layout(binding=2) buffer prepare_state{ContactSolveRecord state[];};
layout(binding=3) buffer prepare_schedule{ContactSolveRecord schedule_info[];};
layout(binding=4) buffer prepare_schedule_metadata{ContactSolveRecord schedule_meta[];};
layout(binding=7) readonly buffer prepare_parameters{ContactSolveRecord parameters[];};
layout(local_size_x=32) in;
void main(){
 if(gl_GlobalInvocationID.x!=0u)return;uvec4 p=parameters[0].data,m=counters[0].data;
 if(p.z==0u){uint colors=p.w&0x3fffffffu,error=m.z|schedule_info[0].data.w|schedule_meta[0].data.z;if(m.x>p.x||schedule_info[0].data.x>p.y||schedule_meta[0].data.y>colors||m.x!=schedule_meta[0].data.x)error|=1u;if(!solver_settings(uintBitsToFloat(solver[0].data)))error|=8192u;
 state[0].data=uvec4(m.x,schedule_info[0].data.x,error,m.w);state[1].data=solver[0].data;state[3].data=uvec4(schedule_meta[0].data.y,colors,(p.w>>30u)&1u,p.w>>31u);
 }else{state[0].data.z|=m.z;if(m.x!=state[0].data.x)state[0].data.z|=1u;}
 state[2].data=p;
}
@end
@program contacts_prepare contacts_prepare_cs
@cs contacts_pack_cs
@include_block contact_types
@include_block contact_math
layout(binding=0) buffer pack_colors{ContactSolveRecord colors[];};
layout(binding=1) buffer pack_ranges{ContactSolveRecord ranges[];};
layout(binding=2) buffer pack_graph{ContactSolveRecord graph[];};
layout(binding=3) buffer pack_state{ContactSolveRecord state[];};
layout(binding=4) buffer pack_errors{ContactSolveRecord errors[];};
layout(binding=5) buffer pack_poses{ContactSolveRecord poses[];};
layout(binding=7) readonly buffer pack_parameters{ContactSolveRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,n=parameters[0].data.x,e=parameters[0].data.y;if(i>=n)return;uint error=state[0].data.z;uvec4 g=uvec4(0u,0u,0xffffffffu,0u);
 if(error==0u&&i<state[0].data.x){uvec4 c=colors[i].data;uint a=ranges[i].data.x,b=ranges[n+i].data.x;
 if(a>b||b>state[0].data.y*2u||c.y>1u||(c.y==0u?c.x!=0xffffffffu:c.x>=state[3].data.x))error=4u;else g=uvec4(a,b,c.x,c.y);}
 uint initial=16u+18u*e;state[initial+i].data=poses[i].data;
 // The reference rotation is frozen until the next interval. Keep a zero
 // sentinel for invalid quaternions so only contacts using that body reject.
 vec4 q0;bool valid_rotation=unit_quaternion(poses[n+i].data,q0);
 state[initial+n+i].data=valid_rotation?floatBitsToUint(q0):uvec4(0u);graph[i].data=g;errors[e+i].data=uvec4(0u,0u,0u,error);
}
@end
@program contacts_pack contacts_pack_cs
@cs contacts_reduce_cs
@include_block contact_types
layout(binding=0) buffer reduce_source{ContactSolveRecord source[];};
layout(binding=1) buffer reduce_output{ContactSolveRecord destination[];};
layout(binding=7) readonly buffer reduce_parameters{ContactSolveRecord parameters[];};
layout(local_size_x=128) in;
shared uint flags[128];
void main(){uint i=gl_GlobalInvocationID.x,lane=gl_LocalInvocationID.x;flags[lane]=i<parameters[0].data.x?source[i].data.w:0u;barrier();for(uint stride=64u;stride>0u;stride>>=1u){if(lane<stride)flags[lane]|=flags[lane+stride];barrier();}if(lane==0u)destination[gl_WorkGroupID.x].data=uvec4(0u,0u,0u,flags[0]);}
@end
@program contacts_reduce contacts_reduce_cs
@cs contacts_publish_cs
@include_block contact_types
layout(binding=0) buffer publish_root{ContactSolveRecord root[];};
layout(binding=1) buffer publish_metadata{ContactSolveRecord counters[];};
layout(binding=2) buffer publish_state{ContactSolveRecord state[];};
layout(local_size_x=128) in;
shared uint combined;
void main(){
 uint lane=gl_LocalInvocationID.x,error=0u;
 if(lane==0u)combined=0u;barrier();
 for(uint i=lane;i<uint(root.length());i+=128u)error|=root[i].data.w;
 // Most intervals are accepted. Only lanes with an error contend on the shared word.
 if(error!=0u)atomicOr(combined,error);barrier();
 if(lane==0u){counters[0].data.z|=combined|state[0].data.z;counters[0].data.y=counters[0].data.z==0u?counters[0].data.x:0u;state[0].data.z=counters[0].data.z;}
}
@end
@program contacts_publish contacts_publish_cs
@cs contacts_initialize_cs
@include_block contact_types
@include_block contact_math
layout(binding=0) buffer initialize_pose{ContactSolveRecord poses[];};
layout(binding=1) buffer initialize_cache{ContactSolveRecord cache[];};
layout(binding=2) buffer initialize_state{ContactSolveRecord state[];};
layout(binding=3) buffer initialize_errors{ContactSolveRecord errors[];};
layout(binding=7) readonly buffer initialize_parameters{ContactSolveRecord parameters[];};
layout(local_size_x=128) in;
uint initialize_contact(uint i){
 uint base=16u+18u*i,c=11u*i,n=state[2].data.x;uvec4 owners=cache[c+1u].data,keys=cache[c].data;
 if(owners.x>=state[0].data.x||owners.y>=state[0].data.x||owners.x==owners.y||owners.z==0u||owners.w==0u||keys.z==0u||keys.w==0u)return 4u;
 if(cache[c+2u].data.w>1u||cache[c+3u].data.w>1u)return 1024u;
 vec3 ra=uintBitsToFloat(cache[c+4u].data.xyz),rb=uintBitsToFloat(cache[c+5u].data.xyz);
 vec3 normal=uintBitsToFloat(cache[c+6u].data.xyz),tangent=uintBitsToFloat(cache[c+7u].data.xyz),lambda=uintBitsToFloat(cache[c+8u].data.xyz),penalty=uintBitsToFloat(cache[c+9u].data.xyz);
 vec4 material=uintBitsToFloat(cache[c+10u].data),s=uintBitsToFloat(state[1].data);
 if(!bounded3(ra,1024.0)||!bounded3(rb,1024.0)||!bounded3(normal,1.001)||!bounded3(tangent,1.001)||abs(dot(normal,normal)-1.0)>0.0001||abs(dot(tangent,tangent)-1.0)>0.0001||abs(dot(normal,tangent))>0.0001||cache[c+7u].data.w>1u||!bounded3(lambda,exp2(40.0))||!bounded3(penalty,1e10)||any(lessThan(penalty,vec3(0.0)))||!nonnegative(material.x,4.0)||!nonnegative(material.y,2.0))return 8192u;
 vec3 pa=uintBitsToFloat(poses[owners.x].data.xyz),pb=uintBitsToFloat(poses[owners.y].data.xyz);vec4 qa,qb;
 if(!bounded3(pa,exp2(20.0))||!bounded3(pb,exp2(20.0))||!unit_quaternion(poses[n+owners.x].data,qa)||!unit_quaternion(poses[n+owners.y].data,qb))return 8192u;
 for(uint k=0u;k<11u;++k)state[base+k].data=cache[c+k].data;
 vec3 delta=(rotate_vector(qa,ra)+pa)-(rotate_vector(qb,rb)+pb);
 vec3 c0=vec3(dot(normal,delta)+material.y,dot(tangent,delta),dot(cross(normal,tangent),delta));
 state[base+11u].data=uvec4(floatBitsToUint(c0),0u);
 for(uint axis=0u;axis<3u;++axis){vec3 basis_axis=axis==0u?normal:(axis==1u?tangent:cross(normal,tangent));
  state[base+12u+axis].data=uvec4(floatBitsToUint(cross(rotate_vector(qa,ra),basis_axis)),0u);
  state[base+15u+axis].data=uvec4(floatBitsToUint(cross(rotate_vector(qb,rb),-basis_axis)),0u);}
 state[base+8u].data=uvec4(floatBitsToUint(lambda*(s.x*s.z)),0u);
 state[base+9u].data=uvec4(floatBitsToUint(clamp(penalty*s.z,vec3(1.0),vec3(1e10))),0u);
 return 0u;
}
void main(){uint i=gl_GlobalInvocationID.x;if(i>=parameters[0].data.y)return;uint error=state[0].data.z;if(error==0u&&i<state[0].data.y)error=initialize_contact(i);errors[i].data=uvec4(0u,0u,0u,error);}
@end
@program contacts_initialize contacts_initialize_cs
@block contact_evaluation
// A contact's endpoint motion depends on the two body poses, independently
// of the contact point, normal, friction and penalty.
uint endpoint_motion(uint body,out vec4 q,out vec3 dn,out vec3 da){
 uint n=state[2].data.x,initial=16u+18u*state[2].data.y;
 vec3 p=uintBitsToFloat(poses[body].data.xyz);
 if(!bounded3(p,exp2(20.0))||!unit_quaternion(poses[n+body].data,q))return 8192u;
 vec4 q0=uintBitsToFloat(state[initial+n+body].data);
 if(all(equal(q0,vec4(0.0))))return 8192u;
 dn=p-uintBitsToFloat(state[initial+body].data.xyz);
 da=contact_rotation_delta(q,q0);
 return 0u;
}
#ifdef CACHE_CONTACT_MOTION
// Invocation private. A body assembles a run of incident contacts against
// the same color snapshot. The other endpoint often repeats across a manifold.
uint assembly_owner;
bool owner_valid;
vec4 owner_rotation;
vec3 owner_linear,owner_angular;
#if CONTACT_TILES
uint neighbour_key;
vec4 neighbour_rotation;
vec3 neighbour_linear,neighbour_angular;
#endif
void begin_contact_motion(uint body){
 assembly_owner=body;owner_valid=false;
#if CONTACT_TILES
 neighbour_key=0xffffffffu;
#endif
}
uint contact_motion(uint body,out vec4 rotation,out vec3 linear,out vec3 angular){
 if(body==assembly_owner){
  if(!owner_valid){
   uint error=endpoint_motion(body,owner_rotation,owner_linear,owner_angular);
   if(error!=0u)return error;
   owner_valid=true;
  }
  rotation=owner_rotation;linear=owner_linear;angular=owner_angular;
  return 0u;
 }
#if CONTACT_TILES
 if(neighbour_key!=body){
  uint error=endpoint_motion(body,neighbour_rotation,neighbour_linear,neighbour_angular);
  if(error!=0u)return error;
  neighbour_key=body;
 }
 rotation=neighbour_rotation;linear=neighbour_linear;angular=neighbour_angular;
 return 0u;
#else
 return endpoint_motion(body,rotation,linear,angular);
#endif
}
#else
#define contact_motion endpoint_motion
#endif
uint evaluate_contact(uint i,out vec3 constraint,out vec3 force,out vec3 penalty,out vec3 ra,out vec3 rb,out mat3 basis,out bool inside){
 uint base=16u+18u*i;uvec4 owners=state[base+1u].data;
 vec4 qa,qb;vec3 dnA,dnB,daA,daB;
 if(contact_motion(owners.x,qa,dnA,daA)!=0u||contact_motion(owners.y,qb,dnB,daB)!=0u)return 8192u;
 ra=rotate_vector(qa,uintBitsToFloat(state[base+4u].data.xyz));rb=rotate_vector(qb,uintBitsToFloat(state[base+5u].data.xyz));
 vec3 normal=uintBitsToFloat(state[base+6u].data.xyz),tangent=uintBitsToFloat(state[base+7u].data.xyz);
 basis=mat3(normal,tangent,cross(normal,tangent));
 constraint=uintBitsToFloat(state[base+11u].data.xyz)*(1.0-uintBitsToFloat(state[1].data.x));
 for(int k=0;k<3;++k)constraint[k]+=dot(basis[k],dnA)+dot(-basis[k],dnB)+dot(cross(ra,basis[k]),daA)+dot(cross(rb,-basis[k]),daB);
 penalty=uintBitsToFloat(state[base+9u].data.xyz);force=penalty*constraint+uintBitsToFloat(state[base+8u].data.xyz);
 if(!bounded3(force,exp2(60.0))||!bounded3(constraint,exp2(30.0)))return 8192u;
 force.x=min(force.x,0.0);float bounds=-force.x*uintBitsToFloat(state[base+10u].data.x),m=max(abs(force.y),abs(force.z));
 float magnitude=m>=uintBitsToFloat(0x00800000u)?m*sqrt(dot(force.yz/m,force.yz/m)):0.0;
 inside=magnitude<=bounds;
 if(!inside&&magnitude>0.0)force.yz*=bounds/magnitude;
 return 0u;
}
@end
@block contact_dual_update
bool contact_endpoint_awake(uint body,uint bodies){if(activity[1].data.x==0u)return true;if(activity[1].data.x!=bodies||body>=bodies)return false;uvec4 entry=activity[4u+body].data;uint root=entry.z;return root<bodies&&entry.w==1u&&activity[4u+2u*bodies+root].data.x!=0u;}
uint update_dual(uint i){
 vec3 c,f,k,ra,rb;mat3 basis;bool inside;uint error=evaluate_contact(i,c,f,k,ra,rb,basis,inside);if(error!=0u)return error;
 uint base=16u+18u*i;vec4 settings=uintBitsToFloat(state[1].data);uvec4 owners=state[base+1u].data;
 if(!contact_endpoint_awake(owners.x,state[2].data.x)&&!contact_endpoint_awake(owners.y,state[2].data.x))return 0u;
 if(f.x<0.0)k.x=min(k.x+settings.y*abs(c.x),1e10);
 if(inside)k.yz=min(k.yz+settings.y*abs(c.yz),vec2(1e10));
 if(!bounded3(f,exp2(40.0)))return 8192u;
 state[base+8u].data=uvec4(floatBitsToUint(f),0u);state[base+9u].data=uvec4(floatBitsToUint(k),0u);
 state[base+7u].data.w=inside&&f.x<0.0&&length(c.yz)<settings.w?1u:0u;
 return 0u;
}
@end
@cs contacts_assemble_cs
@include_block contact_types
@include_block contact_math
layout(binding=0) buffer assemble_pose{ContactSolveRecord poses[];};
layout(binding=1) buffer assemble_properties{ContactSolveRecord properties[];};
layout(binding=2) buffer assemble_graph{ContactSolveRecord graph[];};
layout(binding=3) buffer assemble_adjacency{ContactSolveRecord adjacency[];};
layout(binding=4) buffer assemble_state{ContactSolveRecord state[];};
layout(binding=5) buffer assemble_forces{ContactSolveRecord forces[];};
layout(binding=6) buffer assemble_selected{ContactSolveRecord selected[];};
layout(binding=7) buffer assemble_errors{ContactSolveRecord errors[];};
@include_block contact_evaluation
layout(local_size_x=128) in;
float h[36],g[6];
uint validate_arc(uint body,uvec4 arc){
 if(arc.z>=state[0].data.y||arc.x!=body||arc.w>1u)return 4u;
 uint base=16u+18u*arc.z;uvec4 owners=state[base+1u].data;
 if(arc.w==0u?(owners.x!=body||owners.y!=arc.y):(owners.y!=body||owners.x!=arc.y))return 4u;
 return 0u;
}
void accumulate_axis(vec3 linear,vec3 angular,float force_value,float stiffness){
 float j[6];for(int d=0;d<3;++d){j[d]=linear[d];j[3+d]=angular[d];}
 for(int row=0;row<6;++row){
  g[row]+=j[row]*force_value;
  for(int col=0;col<=row;++col)h[row*6+col]+=j[row]*stiffness*j[col];
 }
}
uint check_contact_terms(){
 // All 27 entries have the same rejection limit and error code. Compare
 // magnitudes as bits so NaNs and infinities retain their rejection behavior.
 uint largest=0u;
 for(int row=0;row<6;++row){
  largest=max(largest,floatBitsToUint(g[row])&0x7fffffffu);
  for(int col=0;col<=row;++col)largest=max(largest,floatBitsToUint(h[row*6+col])&0x7fffffffu);
 }
 if(largest>floatBitsToUint(exp2(60.0)))return 8192u;
 return 0u;
}
void contact_jacobian(uvec4 arc,int axis,vec3 lever,vec3 direction,out vec3 linear,out vec3 angular){
 linear=(arc.w==0u?1.0:-1.0)*direction;
 angular=cross(lever,linear);
 if(state[3].data.w!=0u)angular=uintBitsToFloat(state[28u+18u*arc.z+uint(axis)+3u*arc.w].data.xyz);
}
uint contribute(uint body,uvec4 arc){
 uint error=validate_arc(body,arc);if(error!=0u)return error;
 vec3 c,f,k,ra,rb;mat3 basis;bool inside;
 error=evaluate_contact(arc.z,c,f,k,ra,rb,basis,inside);if(error!=0u)return error;
 vec3 lever=arc.w==0u?ra:rb;
 for(int axis=0;axis<3;++axis){
  vec3 linear,angular;contact_jacobian(arc,axis,lever,basis[axis],linear,angular);
  accumulate_axis(linear,angular,f[axis],k[axis]);
 }
 return check_contact_terms();
}
uint assemble_body(uint i){
 uint n=state[2].data.x;uvec4 info=graph[i].data,p=properties[i].data;bool dynamic=(p.x&0x7fffffffu)!=0u;
 if(dynamic!=(info.w==1u))return 4u;
 if(dynamic){vec4 m=uintBitsToFloat(p);for(int k=0;k<4;++k)if(floatBitsToUint(m[k])<0x35800000u||floatBitsToUint(m[k])>0x49800000u)return 8192u;}
 if(!dynamic||info.z!=state[2].data.w)return 0u;
 for(int k=0;k<36;++k)h[k]=0.0;for(int k=0;k<6;++k)g[k]=0.0;
 for(uint k=info.x;k<info.y;++k){uint error=contribute(i,adjacency[k].data);if(error!=0u)return error;}
 float packed[28];int entry=0;for(int row=0;row<6;++row)for(int col=0;col<=row;++col)packed[entry++]=h[row*6+col];for(int k=0;k<6;++k)packed[21+k]=g[k];packed[27]=0.0;
 for(uint k=0u;k<7u;++k)forces[k*n+i].data=floatBitsToUint(vec4(packed[4u*k],packed[4u*k+1u],packed[4u*k+2u],packed[4u*k+3u]));selected[i].data=p;return 0u;
}
void main(){uint n=state[2].data.x,e=state[2].data.y,i=gl_GlobalInvocationID.x;if(i>=n)return;
 if(state[3].data.z!=0u&&state[2].data.w>0u&&state[2].data.w>=state[3].data.x){
  uint error=state[0].data.z;selected[i].data=uvec4(0u);errors[e+i].data=uvec4(0u,0u,0u,error);forces[6u*n+i].data.w=error;return;
 }
 selected[i].data=uvec4(0u);uint error=state[0].data.z;if(error==0u&&i<state[0].data.x)error=assemble_body(i);errors[e+i].data=uvec4(0u,0u,0u,error);forces[6u*n+i].data.w=error;}
@end
@program contacts_assemble contacts_assemble_cs
@cs contacts_dual_cs
@include_block contact_types
@include_block contact_math
layout(binding=0) buffer dual_poses{ContactSolveRecord poses[];};
layout(binding=1) buffer dual_state{ContactSolveRecord state[];};
layout(binding=2) buffer dual_errors{ContactSolveRecord errors[];};
layout(binding=3) readonly buffer dual_activity{ContactSolveRecord activity[];};
@include_block contact_evaluation
layout(local_size_x=128) in;
@include_block contact_dual_update
void main(){uint i=gl_GlobalInvocationID.x;if(i>=state[2].data.y)return;uint error=state[0].data.z;if(error==0u&&i<state[0].data.y)error=update_dual(i);errors[i].data=uvec4(0u,0u,0u,error);}
@end
@program contacts_dual contacts_dual_cs
@cs contacts_dual_tiles_cs
@include_block contact_types
@include_block contact_math
layout(binding=0) buffer tile_dual_poses{ContactSolveRecord poses[];};
layout(binding=1) buffer tile_dual_state{ContactSolveRecord state[];};
layout(binding=2) buffer tile_dual_errors{ContactSolveRecord errors[];};
layout(binding=3) readonly buffer tile_dual_activity{ContactSolveRecord activity[];};
layout(binding=4) readonly buffer tile_dual_packed{ContactSolveRecord packed[];};
layout(binding=5) readonly buffer tile_dual_color_errors{ContactSolveRecord color_errors[];};
layout(binding=6) readonly buffer tile_dual_metadata{ContactSolveRecord counters[];};
@include_block contact_evaluation
layout(local_size_x=128) in;
shared uint tile_gate;
@include_block contact_dual_update
void main(){uint lane=gl_LocalInvocationID.x,i=gl_GlobalInvocationID.x;
 if(lane==0u){
  uint initial_flags=packed[3].data.z|color_errors[0].data.z|counters[0].data.z|state[0].data.z;
  if(counters[0].data.x!=state[0].data.x)initial_flags|=1u;
  tile_gate=initial_flags;
 }
 barrier();
 uint groups=max(1u,packed[3].data.w);
 for(uint g=lane;g<groups;g+=128u){
  uint flag=color_errors[1u+g].data.x;
  if(flag!=0u)atomicOr(tile_gate,flag);
 }
 barrier();
 uint error=tile_gate;if(i>=state[2].data.y)return;
 if(error==0u&&i<state[0].data.y)error=update_dual(i);errors[i].data=uvec4(0u,0u,0u,error);
}
@end
@program contacts_dual_tiles contacts_dual_tiles_cs
@cs contacts_commit_cs
@include_block contact_types
layout(binding=0) buffer commit_state{ContactSolveRecord state[];};
layout(binding=1) buffer commit_metadata{ContactSolveRecord counters[];};
layout(binding=2) buffer commit_cache{ContactSolveRecord cache[];};
layout(binding=3) readonly buffer commit_activity{ContactSolveRecord activity[];};
layout(local_size_x=128) in;
bool commit_endpoint_awake(uint body,uint bodies){if(activity[1].data.x==0u)return true;if(activity[1].data.x!=bodies||body>=bodies)return false;uvec4 entry=activity[4u+body].data;uint root=entry.z;return root<bodies&&entry.w==1u&&activity[4u+2u*bodies+root].data.x!=0u;}
void main(){uint i=gl_GlobalInvocationID.x;if(i>=state[2].data.y||i>=state[0].data.y||counters[0].data.z!=0u||state[0].data.z!=0u)return;uint base=16u+18u*i;uvec4 owners=state[base+1u].data;if(!commit_endpoint_awake(owners.x,state[2].data.x)&&!commit_endpoint_awake(owners.y,state[2].data.x))return;cache[11u*i+7u].data.w=state[base+7u].data.w;cache[11u*i+8u].data=state[base+8u].data;cache[11u*i+9u].data=state[base+9u].data;}
@end
@program contacts_commit contacts_commit_cs
