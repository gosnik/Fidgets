// AVBD joint equations adapted from the retained Chris Giles reference.
// Copyright (c) 2026 Chris Giles
// Permission to use, copy, modify, distribute and sell this software and its
// documentation for any purpose is hereby granted without fee, provided that
// the above copyright notice appear in all copies. Chris Giles makes no
// representations about the suitability of this software for any purpose.
// It is provided "as is" without express or implied warranty.
@block joint_types
struct JointRecord {uvec4 data;};
@end
@block joint_math
bool bounded(float x,float limit){return (floatBitsToUint(x)&0x7fffffffu)<=floatBitsToUint(limit);}
bool bounded3(vec3 x,float limit){return bounded(x.x,limit)&&bounded(x.y,limit)&&bounded(x.z,limit);}
bool nonnegative(float x,float limit){return floatBitsToUint(x)<=floatBitsToUint(limit)||(floatBitsToUint(x)==0x80000000u);}
bool stiffness(float x){return nonnegative(x,1e10)||floatBitsToUint(x)==0x7f800000u;}
bool hard(float x){return floatBitsToUint(x)==0x7f800000u;}
bool unit_quaternion(uvec4 bits,out vec4 q){q=uintBitsToFloat(bits);for(int k=0;k<4;++k)if(!bounded(q[k],uintBitsToFloat(0x7f7fffffu)))return false;float m=max(max(abs(q.x),abs(q.y)),max(abs(q.z),abs(q.w)));if(m<uintBitsToFloat(0x00800000u))return false;q/=m;q/=sqrt(dot(q,q));return true;}
vec3 rotate_vector(vec4 q,vec3 v){vec3 t=2.0*cross(q.xyz,v);return v+t*q.w+cross(q.xyz,t);}
vec3 joint_angle(vec4 a,vec4 b){if(all(equal(a,b))||all(equal(a,-b)))return vec3(0.0);return 2.0*vec3((a.x*b.w-a.w*b.x)+(a.z*b.y-a.y*b.z),(a.y*b.w-a.w*b.y)+(a.x*b.z-a.z*b.x),(a.z*b.w-a.w*b.z)+(a.y*b.x-a.x*b.y));}
float gear_angle(vec4 q){return 2.0*atan(q.z,q.w);}
float gear_wrap(float a){return a-6.28318530718*round(a/6.28318530718);}
float norm3(vec3 v){float m=max(abs(v.x),max(abs(v.y),abs(v.z)));return m>=uintBitsToFloat(0x00800000u)?m*sqrt(dot(v/m,v/m)):0.0;}
bool solver_settings(vec4 s){return nonnegative(s.x,1.0)&&nonnegative(s.y,1e10)&&nonnegative(s.z,1e10)&&nonnegative(s.w,1.0);}
@end
@cs joints_prepare_cs
@include_block joint_types
@include_block joint_math
layout(binding=0) buffer prepare_metadata{JointRecord counters[];};
layout(binding=1) buffer prepare_settings{JointRecord solver[];};
layout(binding=2) buffer prepare_state{JointRecord state[];};
layout(binding=3) buffer prepare_schedule{JointRecord schedule_info[];};
layout(binding=4) buffer prepare_schedule_metadata{JointRecord schedule_meta[];};
layout(binding=7) readonly buffer prepare_parameters{JointRecord parameters[];};
layout(local_size_x=32) in;
void main(){
 if(gl_GlobalInvocationID.x!=0u)return;uvec4 p=parameters[0].data,m=counters[0].data;
 if(p.z==0u){uint colors=p.w&0x3fffffffu,error=m.z|schedule_info[0].data.w|schedule_meta[0].data.z;if(m.x>p.x||schedule_info[0].data.x>p.y||schedule_meta[0].data.y>colors||m.x!=schedule_meta[0].data.x)error|=1u;if(!solver_settings(uintBitsToFloat(solver[0].data)))error|=8192u;
 state[0].data=uvec4(m.x,schedule_info[0].data.x,error,m.w);state[1].data=solver[0].data;state[3].data=uvec4(schedule_meta[0].data.y,colors,(p.w>>30u)&1u,p.w>>31u);
 }else{state[0].data.z|=m.z;if(m.x!=state[0].data.x)state[0].data.z|=1u;}
 state[2].data=p;
}
@end
@program joints_prepare joints_prepare_cs
@cs joints_initialize_cs
@include_block joint_types
@include_block joint_math
layout(binding=0) buffer initialize_pose{JointRecord poses[];};
layout(binding=1) buffer initialize_edges{JointRecord edges[];};
layout(binding=2) buffer initialize_definitions{JointRecord definitions[];};
layout(binding=3) buffer initialize_history{JointRecord history[];};
layout(binding=4) buffer initialize_state{JointRecord state[];};
layout(binding=5) buffer initialize_errors{JointRecord errors[];};
layout(binding=7) readonly buffer initialize_parameters{JointRecord parameters[];};
layout(local_size_x=128) in;
uint initialize_joint(uint i){
 uvec4 edge=edges[i].data;uint n=state[2].data.x,base=16u+16u*i;
 if(edge.x>=state[0].data.x||edge.y>=state[0].data.x||edge.x==edge.y||edge.z==0u)return 4u;
 vec4 a=uintBitsToFloat(definitions[3u*i].data),b=uintBitsToFloat(definitions[3u*i+1u].data),material=uintBitsToFloat(definitions[3u*i+2u].data);
 uint kind=definitions[3u*i+2u].data.z;
 if(!bounded3(a.xyz,1024.0)||!bounded3(b.xyz,1024.0)||kind>3u)return 8192u;
 if(kind==0u){if(!stiffness(a.w)||!stiffness(b.w)||!nonnegative(material.x,1024.0)||material.x<exp2(-10.0)||(!nonnegative(material.y,exp2(30.0))&&!hard(material.y)))return 8192u;}
 else if(kind<3u){
  if(!nonnegative(a.w,1e10)||!nonnegative(b.w,exp2(20.0)))return 8192u;
  if(kind==2u&&(!nonnegative(material.x,1e10)||!nonnegative(material.y,1e10)||!nonnegative(material.w,1.0)||material.w<=0.0))return 8192u;
 }else if(!nonnegative(a.x,1024.0)||a.x<=0.0||!bounded3(a.yzw,exp2(20.0)))return 8192u;
 vec3 pa=uintBitsToFloat(poses[edge.x].data.xyz),pb=uintBitsToFloat(poses[edge.y].data.xyz);vec4 qa,qb;
 if(!bounded3(pa,exp2(20.0))||!bounded3(pb,exp2(20.0))||!unit_quaternion(poses[n+edge.x].data,qa)||!unit_quaternion(poses[n+edge.y].data,qb))return 8192u;
 vec3 cache_ra=rotate_vector(qa,a.xyz),cache_rb=rotate_vector(qb,b.xyz);
 for(uint k=10u;k<16u;++k)state[base+k].data=uvec4(0u);
 if(state[3].data.w!=0u){
  state[base+10u].data=uvec4(floatBitsToUint(cache_ra),0u);state[base+11u].data=uvec4(floatBitsToUint(cache_rb),0u);
  if(kind==1u||kind==2u){vec3 d=(cache_ra+pa)-(cache_rb+pb);float l=norm3(d);if(l>1e-6){vec3 la=d/l,lb=-la;
   state[base+12u].data=uvec4(floatBitsToUint(la),0u);state[base+13u].data=uvec4(floatBitsToUint(cross(cache_ra,la)),0u);
   state[base+14u].data=uvec4(floatBitsToUint(lb),0u);state[base+15u].data=uvec4(floatBitsToUint(cross(cache_rb,lb)),0u);}}
 }
 // Distance springs have no AVBD multiplier, penalty or fracture history.
 if(kind==1u||kind==2u){
  state[base].data=uvec4(edge.xyz,0u);
  for(uint k=0u;k<3u;++k)state[base+1u+k].data=definitions[3u*i+k].data;
  for(uint k=4u;k<10u;++k)state[base+k].data=uvec4(0u);
  if(kind==2u){
   uvec4 old=history[5u*i].data;
   vec3 offset=old.x==edge.z&&old.y==edge.x&&old.z==edge.y?uintBitsToFloat(history[5u*i+1u].data.xyz):(pb+rotate_vector(qb,b.xyz))-(pa+rotate_vector(qa,a.xyz));
   if(!bounded3(offset,exp2(20.0)))return 8192u;
   state[base+6u].data=floatBitsToUint(vec4(offset.xy,0,0));
   state[base+7u].data=floatBitsToUint(vec4(pb+rotate_vector(qb,b.xyz),0));
  }
  return 0u;
 }
 if(kind==3u){
  uvec4 old=history[5u*i].data;bool match=old.x==edge.z&&old.y==edge.x&&old.z==edge.y;
  vec4 h=match?uintBitsToFloat(history[5u*i+1u].data):vec4(0,100,0,0);
  vec4 last=match?uintBitsToFloat(history[5u*i+2u].data):vec4(a.zw,0,0);
  if(!bounded3(h.xyz,exp2(40.0))||!bounded(h.w,exp2(40.0))||!bounded3(last.xyz,exp2(20.0))||h.y<0.0)return 8192u;
  float aa=gear_angle(qa),ab=gear_angle(qb);h.z+=gear_wrap(aa-last.x);h.w+=gear_wrap(ab-last.y);
  state[base].data=uvec4(edge.xyz,0u);
  for(uint k=0u;k<3u;++k)state[base+1u+k].data=definitions[3u*i+k].data;
  state[base+4u].data=floatBitsToUint(vec4(h.z+a.x*h.w-a.y,0,0,0));state[base+5u].data=uvec4(0u);
  vec4 settings=uintBitsToFloat(state[1].data);h.x*=settings.x*settings.w;h.y=max(100.0,h.y*settings.w);
  state[base+6u].data=floatBitsToUint(h);state[base+7u].data=floatBitsToUint(vec4(aa,ab,0,0));
  state[base+8u].data=uvec4(0u);state[base+9u].data=uvec4(0u);return 0u;
 }
 uvec4 old=history[5u*i].data;bool match=old.x==edge.z&&old.y==edge.x&&old.z==edge.y;
 if(match&&old.w>1u)return 8192u;
 state[base].data=uvec4(edge.xyz,match?old.w:0u);
 for(uint k=0u;k<3u;++k)state[base+1u+k].data=definitions[3u*i+k].data;
 state[base+4u].data=uvec4(floatBitsToUint((rotate_vector(qa,a.xyz)+pa)-(rotate_vector(qb,b.xyz)+pb)),0u);
 state[base+5u].data=uvec4(floatBitsToUint(joint_angle(qa,qb)*material.x),0u);
 vec4 s=uintBitsToFloat(state[1].data);
 for(uint k=0u;k<4u;++k){vec3 v=match?uintBitsToFloat(history[5u*i+1u+k].data.xyz):vec3(0.0);
 if(!bounded3(v,k<2u?exp2(40.0):1e10)||(k>=2u&&any(lessThan(v,vec3(0.0)))))return 8192u;
 if(match&&old.w!=0u)v=vec3(0.0);else if(k<2u)v*=s.x*s.w;else v=min(clamp(v*s.w,vec3(1.0),vec3(1e10)),vec3(k==2u?a.w:b.w));
 state[base+6u+k].data=uvec4(floatBitsToUint(v),0u);}
 return 0u;
}
void main(){uint i=gl_GlobalInvocationID.x;if(i>=parameters[0].data.y)return;uint error=state[0].data.z;if(error==0u&&i<state[0].data.y)error=initialize_joint(i);errors[i].data=uvec4(0u,0u,0u,error);}
@end
@program joints_initialize joints_initialize_cs
@cs joints_pack_cs
@include_block joint_types
layout(binding=0) buffer pack_colors{JointRecord colors[];};
layout(binding=1) buffer pack_ranges{JointRecord ranges[];};
layout(binding=2) buffer pack_graph{JointRecord graph[];};
layout(binding=3) buffer pack_state{JointRecord state[];};
layout(binding=4) buffer pack_errors{JointRecord errors[];};
layout(binding=7) readonly buffer pack_parameters{JointRecord parameters[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,n=parameters[0].data.x,e=parameters[0].data.y;if(i>=n)return;uint error=state[0].data.z;uvec4 g=uvec4(0u,0u,0xffffffffu,0u);
 if(error==0u&&i<state[0].data.x){uvec4 c=colors[i].data;uint a=ranges[i].data.x,b=ranges[n+i].data.x;
 if(a>b||b>state[0].data.y*2u||c.y>1u||(c.y==0u?c.x!=0xffffffffu:c.x>=state[3].data.x))error=4u;else g=uvec4(a,b,c.x,c.y);}
 graph[i].data=g;errors[e+i].data=uvec4(0u,0u,0u,error);
}
@end
@program joints_pack joints_pack_cs
@cs joints_assemble_cs
@include_block joint_types
@include_block joint_math
layout(binding=0) buffer assemble_pose{JointRecord poses[];};
layout(binding=1) buffer assemble_properties{JointRecord properties[];};
layout(binding=2) buffer assemble_graph{JointRecord graph[];};
layout(binding=3) buffer assemble_adjacency{JointRecord adjacency[];};
layout(binding=4) buffer assemble_state{JointRecord state[];};
layout(binding=5) buffer assemble_forces{JointRecord forces[];};
layout(binding=6) buffer assemble_selected{JointRecord selected[];};
layout(binding=7) buffer assemble_errors{JointRecord errors[];};
layout(local_size_x=128) in;
float h[36],g[6];
uint contribute(uint body,uvec4 arc){
 uint n=state[2].data.x;if(arc.z>=state[0].data.y||arc.x!=body||arc.w>1u)return 4u;uint base=16u+16u*arc.z;uvec4 edge=state[base].data;
 if((arc.w==0u?(edge.x!=body||edge.y!=arc.y):(edge.y!=body||edge.x!=arc.y)))return 4u;
 if(edge.w!=0u)return 0u;
 vec3 pa=uintBitsToFloat(poses[edge.x].data.xyz),pb=uintBitsToFloat(poses[edge.y].data.xyz);vec4 qa,qb;
 if(!bounded3(pa,exp2(20.0))||!bounded3(pb,exp2(20.0))||!unit_quaternion(poses[n+edge.x].data,qa)||!unit_quaternion(poses[n+edge.y].data,qb))return 8192u;
 vec4 a=uintBitsToFloat(state[base+1u].data),b=uintBitsToFloat(state[base+2u].data);float arm=uintBitsToFloat(state[base+3u].data.x),alpha=uintBitsToFloat(state[1].data.x);
 vec3 ra=rotate_vector(qa,a.xyz),rb=rotate_vector(qb,b.xyz);if(state[3].data.w!=0u){ra=uintBitsToFloat(state[base+10u].data.xyz);rb=uintBitsToFloat(state[base+11u].data.xyz);}vec3 r=arc.w==0u?ra:rb;float sign_value=arc.w==0u?1.0:-1.0;
 uint kind=state[base+3u].data.z;
 if(kind==3u){
  vec4 v=uintBitsToFloat(state[base+6u].data),last=uintBitsToFloat(state[base+7u].data);
  float c=v.z+gear_wrap(gear_angle(qa)-last.x)+a.x*(v.w+gear_wrap(gear_angle(qb)-last.y))-a.y-alpha*uintBitsToFloat(state[base+4u].data.x);
  float j=arc.w==0u?1.0:a.x;h[35]+=v.y*j*j;g[5]+=j*(v.y*c+v.x);
  return bounded(h[35],exp2(60.0))&&bounded(g[5],exp2(60.0))?0u:8192u;
 }
 if(kind==1u||kind==2u){
  vec3 delta=(ra+pa)-(rb+pb);float distance=norm3(delta);
  if(distance>1e-6){
   vec3 linear=sign_value*delta/distance,angular=cross(r,linear);if(state[3].data.w!=0u){linear=uintBitsToFloat(state[base+12u+2u*arc.w].data.xyz);angular=uintBitsToFloat(state[base+13u+2u*arc.w].data.xyz);}float force=a.w*(distance-b.w),j[6];
   for(int k=0;k<3;++k){j[k]=linear[k];j[k+3]=angular[k];}
   for(int row=0;row<6;++row){g[row]+=j[row]*force;for(int col=0;col<=row;++col)h[row*6+col]+=a.w*j[row]*j[col];}
  }
  if(kind==2u&&arc.w==1u){
   vec4 mount=uintBitsToFloat(state[base+3u].data);float damp=mount.y/mount.w;
   vec3 point=pb+rb,shear=point-(pa+ra)-uintBitsToFloat(state[base+6u].data.xyz);shear.z=0.0;
   vec3 force=shear*mount.x+(point-uintBitsToFloat(state[base+7u].data.xyz))*damp;
   for(int axis=0;axis<3;++axis){vec3 unit_axis=vec3(0);unit_axis[axis]=1.0;vec3 angular=cross(rb,unit_axis);float j[6];
    for(int k=0;k<3;++k){j[k]=unit_axis[k];j[k+3]=angular[k];}
    float stiffness=damp+(axis<2?mount.x:0.0);
    for(int row=0;row<6;++row){g[row]+=j[row]*force[axis];for(int col=0;col<=row;++col)h[row*6+col]+=stiffness*j[row]*j[col];}
   }
  }
  for(int row=0;row<6;++row){if(!bounded(g[row],exp2(60.0)))return 8192u;for(int col=0;col<=row;++col)if(!bounded(h[row*6+col],exp2(60.0)))return 8192u;}
  return 0u;
 }
 vec3 cl=(ra+pa)-(rb+pb),ca=joint_angle(qa,qb)*arm;
 if(hard(a.w))cl-=uintBitsToFloat(state[base+4u].data.xyz)*alpha;if(hard(b.w))ca-=uintBitsToFloat(state[base+5u].data.xyz)*alpha;
 vec3 kl=uintBitsToFloat(state[base+8u].data.xyz),ka=uintBitsToFloat(state[base+9u].data.xyz);
 vec3 fl=any(greaterThan(kl,vec3(0.0)))?kl*cl+uintBitsToFloat(state[base+6u].data.xyz):vec3(0.0),fa=any(greaterThan(ka,vec3(0.0)))?ka*ca+uintBitsToFloat(state[base+7u].data.xyz):vec3(0.0);
 for(int axis=0;axis<3;++axis){vec3 unit_axis=vec3(0.0);unit_axis[axis]=1.0;vec3 angular=sign_value*cross(r,unit_axis);
 float j[6];for(int k=0;k<3;++k){j[k]=sign_value*unit_axis[k];j[3+k]=angular[k];}
 for(int row=0;row<6;++row){g[row]+=j[row]*fl[axis];for(int col=0;col<=row;++col)h[row*6+col]+=kl[axis]*j[row]*j[col];}
 h[(axis+3)*6+axis+3]+=ka[axis]*arm*arm;g[axis+3]+=sign_value*arm*fa[axis];
 vec3 column=(sign_value*r)*fl[axis];column[axis]-=dot(sign_value*r,fl);h[(axis+3)*6+axis+3]+=norm3(column);
 }
 for(int row=0;row<6;++row){if(!bounded(g[row],exp2(60.0)))return 8192u;for(int col=0;col<=row;++col)if(!bounded(h[row*6+col],exp2(60.0)))return 8192u;}
 return 0u;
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
@program joints_assemble joints_assemble_cs
@cs joints_dual_cs
@include_block joint_types
@include_block joint_math
layout(binding=0) buffer dual_poses{JointRecord poses[];};
layout(binding=1) buffer dual_state{JointRecord state[];};
layout(binding=2) buffer dual_errors{JointRecord errors[];};
layout(binding=3) readonly buffer dual_activity{JointRecord activity[];};
layout(local_size_x=128) in;
bool joint_endpoint_awake(uint body,uint bodies){if(activity[1].data.x==0u)return true;if(activity[1].data.x!=bodies||body>=bodies)return false;uvec4 entry=activity[4u+body].data;uint root=entry.z;return root<bodies&&entry.w==1u&&activity[4u+2u*bodies+root].data.x!=0u;}
uint update_dual(uint i){uint base=16u+16u*i,n=state[2].data.x;uvec4 edge=state[base].data;if(edge.w!=0u||state[base+3u].data.z==1u||state[base+3u].data.z==2u)return 0u;
 if(!joint_endpoint_awake(edge.x,n)&&!joint_endpoint_awake(edge.y,n))return 0u;
 vec4 qa,qb;vec3 pa=uintBitsToFloat(poses[edge.x].data.xyz),pb=uintBitsToFloat(poses[edge.y].data.xyz);
 if(!bounded3(pa,exp2(20.0))||!bounded3(pb,exp2(20.0))||!unit_quaternion(poses[n+edge.x].data,qa)||!unit_quaternion(poses[n+edge.y].data,qb))return 8192u;
 vec4 a=uintBitsToFloat(state[base+1u].data),b=uintBitsToFloat(state[base+2u].data),material=uintBitsToFloat(state[base+3u].data),s=uintBitsToFloat(state[1].data);
 if(state[base+3u].data.z==3u){
  vec4 v=uintBitsToFloat(state[base+6u].data),last=uintBitsToFloat(state[base+7u].data);
  float c=v.z+gear_wrap(gear_angle(qa)-last.x)+a.x*(v.w+gear_wrap(gear_angle(qb)-last.y))-a.y-s.x*uintBitsToFloat(state[base+4u].data.x);
  v.x+=v.y*c;v.y=min(1e6,v.y+abs(c)*1000.0);if(!bounded(v.x,exp2(40.0)))return 8192u;
  state[base+6u].data=floatBitsToUint(v);return 0u;
 }
 vec3 cl=(rotate_vector(qa,a.xyz)+pa)-(rotate_vector(qb,b.xyz)+pb),ca=joint_angle(qa,qb)*material.x;
 vec3 lambda_l=uintBitsToFloat(state[base+6u].data.xyz),lambda_a=uintBitsToFloat(state[base+7u].data.xyz),kl=uintBitsToFloat(state[base+8u].data.xyz),ka=uintBitsToFloat(state[base+9u].data.xyz);
 if(hard(a.w)){cl-=uintBitsToFloat(state[base+4u].data.xyz)*s.x;lambda_l+=kl*cl;}if(hard(b.w)){ca-=uintBitsToFloat(state[base+5u].data.xyz)*s.x;lambda_a+=ka*ca;}
 kl=min(kl+abs(cl)*s.y,vec3(min(a.w,1e10)));ka=min(ka+abs(ca)*s.z,vec3(min(b.w,1e10)));
 if(!bounded3(lambda_l,exp2(40.0))||!bounded3(lambda_a,exp2(40.0)))return 8192u;
 if(!hard(material.y)&&norm3(lambda_a)>material.y){state[base].data.w=1u;lambda_l=vec3(0.0);lambda_a=vec3(0.0);kl=vec3(0.0);ka=vec3(0.0);}
 state[base+6u].data=uvec4(floatBitsToUint(lambda_l),0u);state[base+7u].data=uvec4(floatBitsToUint(lambda_a),0u);state[base+8u].data=uvec4(floatBitsToUint(kl),0u);state[base+9u].data=uvec4(floatBitsToUint(ka),0u);return 0u;
}
void main(){uint i=gl_GlobalInvocationID.x;if(i>=state[2].data.y)return;uint error=state[0].data.z;if(error==0u&&i<state[0].data.y)error=update_dual(i);errors[i].data=uvec4(0u,0u,0u,error);}
@end
@program joints_dual joints_dual_cs
@cs joints_reduce_cs
@include_block joint_types
layout(binding=0) buffer reduce_source{JointRecord source[];};
layout(binding=1) buffer reduce_output{JointRecord destination[];};
layout(binding=7) readonly buffer reduce_parameters{JointRecord parameters[];};
layout(local_size_x=128) in;
shared uint flags[128];
void main(){uint i=gl_GlobalInvocationID.x,lane=gl_LocalInvocationID.x;flags[lane]=i<parameters[0].data.x?source[i].data.w:0u;barrier();for(uint stride=64u;stride>0u;stride>>=1u){if(lane<stride)flags[lane]|=flags[lane+stride];barrier();}if(lane==0u)destination[gl_WorkGroupID.x].data=uvec4(0u,0u,0u,flags[0]);}
@end
@program joints_reduce joints_reduce_cs
@cs joints_publish_cs
@include_block joint_types
layout(binding=0) buffer publish_root{JointRecord root[];};
layout(binding=1) buffer publish_metadata{JointRecord counters[];};
layout(binding=2) buffer publish_state{JointRecord state[];};
layout(local_size_x=128) in;
shared uint flags[128];
void main(){
 uint lane=gl_LocalInvocationID.x,error=0u;
 for(uint i=lane;i<uint(root.length());i+=128u)error|=root[i].data.w;
 flags[lane]=error;barrier();
 for(uint stride=64u;stride>0u;stride>>=1u){if(lane<stride)flags[lane]|=flags[lane+stride];barrier();}
 if(lane==0u){counters[0].data.z|=flags[0]|state[0].data.z;counters[0].data.y=counters[0].data.z==0u?counters[0].data.x:0u;state[0].data.z=counters[0].data.z;}
}
@end
@program joints_publish joints_publish_cs
@cs joints_commit_cs
@include_block joint_types
layout(binding=0) buffer commit_state{JointRecord state[];};
layout(binding=1) buffer commit_metadata{JointRecord counters[];};
layout(binding=2) buffer commit_history{JointRecord history[];};
layout(binding=3) readonly buffer commit_activity{JointRecord activity[];};
layout(local_size_x=128) in;
bool commit_endpoint_awake(uint body,uint bodies){if(activity[1].data.x==0u)return true;if(activity[1].data.x!=bodies||body>=bodies)return false;uvec4 entry=activity[4u+body].data;uint root=entry.z;return root<bodies&&entry.w==1u&&activity[4u+2u*bodies+root].data.x!=0u;}
void main(){uint i=gl_GlobalInvocationID.x;if(i>=state[2].data.y||i>=state[0].data.y||counters[0].data.z!=0u)return;uint base=16u+16u*i;uvec4 edge=state[base].data;if(!commit_endpoint_awake(edge.x,state[2].data.x)&&!commit_endpoint_awake(edge.y,state[2].data.x))return;history[5u*i].data=uvec4(edge.z,edge.x,edge.y,edge.w);for(uint k=0u;k<4u;++k)history[5u*i+1u+k].data=state[base+6u+k].data;}
@end
@program joints_commit joints_commit_cs
