@block world_elastic_types
struct WorldElasticRecord {uvec4 data;};
@end
@cs world_elastic_capture_cs
@include_block world_elastic_types
layout(binding=0) readonly buffer wef_capture_pose {WorldElasticRecord pose[];};
layout(binding=1) readonly buffer wef_capture_previous {WorldElasticRecord previous[];};
layout(binding=2) readonly buffer wef_capture_velocity {WorldElasticRecord velocity[];};
layout(binding=3) readonly buffer wef_capture_nodes {WorldElasticRecord nodes[];};
layout(binding=4) readonly buffer wef_capture_previous_nodes {WorldElasticRecord previous_nodes[];};
layout(binding=5) readonly buffer wef_capture_node_velocity {WorldElasticRecord node_velocity[];};
layout(binding=6) readonly buffer wef_capture_clock {WorldElasticRecord clock_state[];};
layout(binding=7) buffer wef_capture_output {WorldElasticRecord frozen[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,n=uint(pose.length())/2u,m=uint(nodes.length());
 if(i<2u*n){frozen[i].data=pose[i].data;frozen[2u*n+i].data=previous[i].data;}
 if(i<3u*n)frozen[4u*n+i].data=velocity[i].data;
 if(i<m){frozen[7u*n+i].data=nodes[i].data;frozen[7u*n+m+i].data=previous_nodes[i].data;frozen[7u*n+2u*m+i].data=node_velocity[i].data;}
 if(i==0u)frozen[7u*n+3u*m].data=clock_state[0].data;
}
@end
@program world_elastic_capture world_elastic_capture_cs
@cs world_elastic_history_cs
@include_block world_elastic_types
layout(binding=0) readonly buffer wef_history_joints {WorldElasticRecord joints[];};
layout(binding=1) readonly buffer wef_history_contacts {WorldElasticRecord contacts[];};
layout(binding=2) readonly buffer wef_history_contact_meta {WorldElasticRecord contact_meta[];};
layout(binding=3) readonly buffer wef_history_elastic {WorldElasticRecord elastic[];};
layout(binding=4) readonly buffer wef_history_attachments {WorldElasticRecord attachments[];};
layout(binding=5) buffer wef_history_output {WorldElasticRecord frozen[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,j=uint(joints.length()),c=uint(contacts.length()),e=uint(elastic.length());
 if(i<j)frozen[i].data=joints[i].data;if(i<c)frozen[j+i].data=contacts[i].data;
 if(i==0u)frozen[j+c].data=contact_meta[0].data;if(i<e)frozen[j+c+1u+i].data=elastic[i].data;
 if(i<uint(attachments.length()))frozen[j+c+1u+e+i].data=attachments[i].data;
}
@end
@program world_elastic_history world_elastic_history_cs
@cs world_elastic_fault_cs
@include_block world_elastic_types
layout(binding=0) buffer wef_fault_metadata {WorldElasticRecord metadata[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u)metadata[0].data.z|=8u;}
@end
@program world_elastic_fault world_elastic_fault_cs

@cs world_surface_history_cs
@include_block world_elastic_types
layout(binding=0) readonly buffer wsh_input {WorldElasticRecord history[];};
layout(binding=1) buffer wsh_output {WorldElasticRecord frozen[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<uint(history.length()))frozen[i].data=history[i].data;}
@end
@program world_surface_history world_surface_history_cs

// Test-only per-interval stability envelope for the authored 3x3 grain tray.
@cs world_tray_stability_cs
@include_block world_elastic_types
layout(binding=0) readonly buffer wts_pose {WorldElasticRecord poses[];};
layout(binding=1) readonly buffer wts_velocity {WorldElasticRecord velocities[];};
layout(binding=2) readonly buffer wts_nodes {WorldElasticRecord nodes[];};
layout(binding=3) readonly buffer wts_node_velocity {WorldElasticRecord node_velocity[];};
layout(binding=4) readonly buffer wts_grains {WorldElasticRecord grains[];};
layout(binding=5) readonly buffer wts_grain_motion {WorldElasticRecord grain_motion[];};
layout(binding=6) readonly buffer wts_clock {WorldElasticRecord clock_state[];};
layout(binding=7) buffer wts_metrics {WorldElasticRecord metrics[];};
layout(local_size_x=32) in;
bool finite1(float x){return (floatBitsToUint(x)&0x7fffffffu)<=0x7f7fffffu;}
uint bounded(vec3 p,vec3 v,float low){float speed=length(v);if(!finite1(length(p))||!finite1(speed))return 8u;
 return abs(p.x)>1.5||abs(p.y)>1.5||p.z<low||p.z>2.5||speed>10.0?2u:0u;}
vec3 rest(uint i){return vec3(float(i%3u)-1.0,(float(i/3u)-1.0)*.8,i==4u?1.5:1.8);}
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 m=metrics[0].data;uint sample_index=m.x+1u,e=m.y;
 if(clock_state[0].data.x!=sample_index||clock_state[0].data.y!=0u||clock_state[0].data.z!=0u)e|=1u;
 float speed=uintBitsToFloat(m.z),stretch=uintBitsToFloat(m.w);uint count=uint(poses.length())/2u;
 for(uint i=1u;i<=2u;++i){vec3 v=uintBitsToFloat(velocities[i].data.xyz),w=uintBitsToFloat(velocities[count+i].data.xyz);
  e|=bounded(uintBitsToFloat(poses[i].data.xyz),v,1.0);if(!finite1(length(w))||length(w)>10.0)e|=8u;speed=max(speed,length(v));}
 for(uint i=0u;i<9u;++i){vec3 p=uintBitsToFloat(nodes[i].data.xyz),v=uintBitsToFloat(node_velocity[i].data.xyz);e|=bounded(p,v,.8);speed=max(speed,length(v));
  for(uint j=i+1u;j<9u;++j){uint dx=max(i%3u,j%3u)-min(i%3u,j%3u),dy=max(i/3u,j/3u)-min(i/3u,j/3u);
   if(dx>1u||dy>1u)continue;float ratio=length(p-uintBitsToFloat(nodes[j].data.xyz))/length(rest(i)-rest(j));
   if(!finite1(ratio)||ratio<.25||ratio>2.5)e|=4u;stretch=max(stretch,ratio);}}
 for(uint i=0u;i<metrics[1].data.x;++i){vec3 v=uintBitsToFloat(grain_motion[2u*i].data.xyz);e|=bounded(uintBitsToFloat(grains[i].data.xyz),v,.8);speed=max(speed,length(v));}
 metrics[0].data=uvec4(sample_index,e,floatBitsToUint(speed),floatBitsToUint(stretch));}
@end
@program world_tray_stability world_tray_stability_cs

// Explicit device-only timestep command for fixture execution; no uniform upload.
@cs world_timestep_fixture_cs
@include_block world_elastic_types
layout(binding=0) readonly buffer wtf_command {WorldElasticRecord command[];};
layout(binding=1) buffer wtf_settings {WorldElasticRecord settings[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u)settings[0].data.x=command[0].data.x;}
@end
@program world_timestep_fixture world_timestep_fixture_cs

@cs world_retry_fixture_cs
@include_block world_elastic_types
layout(binding=0) buffer wrf_attempt {WorldElasticRecord attempt[];};
layout(binding=1) readonly buffer wrf_mode {WorldElasticRecord mode[];};
layout(binding=2) buffer wrf_metadata {WorldElasticRecord metadata[];};
layout(binding=3) buffer wrf_metrics {WorldElasticRecord metrics[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 a=attempt[0].data,b=attempt[1].data;uint m=mode[0].data.x;
 metadata[0].data=uvec4(0u,0u,1u,0u);if(a.y==0u)return;
 uint count=1u<<b.x;metrics[0].data.xyz+=uvec3(1u,a.z,a.w);
 if(a.x!=floatBitsToUint(.008/float(count))||a.z!=(b.y==0u?1u:0u)||a.w!=(b.y+1u==count?1u:0u)||b.y>=count||b.x>2u)metrics[0].data.w|=1u;
 uint error=0u;
 if(m==1u&&(b.x==0u||(b.x==1u&&b.y==1u))||m==2u)error=8388608u;
 if(m>=3u)error=m==3u?1u:m==4u?524288u:8388609u;
 metadata[0].data.z=error;}
@end
@program world_retry_fixture world_retry_fixture_cs

@cs world_sieve_fixture_cs
@include_block world_elastic_types
layout(binding=0) buffer wsf_grains {WorldElasticRecord grains[];};
layout(binding=1) buffer wsf_motion {WorldElasticRecord motion[];};
layout(binding=2) buffer wsf_metrics {WorldElasticRecord metrics[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 m=metrics[0].data;
 for(uint i=0u;i<2u;++i){vec3 p=uintBitsToFloat(grains[i].data.xyz),v=uintBitsToFloat(motion[2u*i].data.xyz);
  bool finite=all(lessThanEqual(floatBitsToUint(p)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)))&&all(lessThanEqual(floatBitsToUint(v)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)));
  if(!finite||p.z<0.0||p.z>1.5||abs(p.x)>1.25||abs(p.y)>1.25||length(v)>5.0)m.z|=1u;
  if(i==0u)m.x=floatBitsToUint(min(uintBitsToFloat(m.x),p.z));else{m.y=floatBitsToUint(min(uintBitsToFloat(m.y),p.z));if(p.z<=.52)m.z|=2u;}}
 m.w+=1u;metrics[0].data=m;}
@end
@program world_sieve_fixture world_sieve_fixture_cs

// Test-only bounded mixed-size pile metrics. No simulation feedback.
@cs world_pile_fixture_cs
@include_block world_elastic_types
layout(binding=0) buffer wpf_grains {WorldElasticRecord grains[];};
layout(binding=1) buffer wpf_motion {WorldElasticRecord motion[];};
layout(binding=2) buffer wpf_metrics {WorldElasticRecord metrics[];};
layout(local_size_x=32) in;
bool finite3(vec3 v){return all(lessThanEqual(floatBitsToUint(v)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)));}
void main(){if(gl_GlobalInvocationID.x!=0u)return;
 uvec4 m=metrics[0].data,n=metrics[1].data;uint contacts=0u;float high=0.0,low=1e10;
 for(uint i=0u;i<uint(grains.length());++i){vec4 g=uintBitsToFloat(grains[i].data);
  vec3 v=uintBitsToFloat(motion[2u*i].data.xyz),w=uintBitsToFloat(motion[2u*i+1u].data.xyz);
  float speed=max(length(v),g.w*length(w));high=max(high,g.z);low=min(low,g.z);
  if(!finite3(g.xyz)||!finite3(v)||!finite3(w)||abs(g.x)+g.w>.42||abs(g.y)+g.w>.42||g.z<.8*g.w||g.z>1.2||speed>5.0)m.y|=1u;
  m.z=floatBitsToUint(max(uintBitsToFloat(m.z),speed));
  if(m.x>=metrics[2].data.x)n.x=floatBitsToUint(max(uintBitsToFloat(n.x),speed));
  for(uint j=i+1u;j<uint(grains.length());++j){vec4 h=uintBitsToFloat(grains[j].data);
   float overlap=(g.w+h.w-length(g.xyz-h.xyz))/min(g.w,h.w);
   if(overlap>0.0)contacts++;if(overlap>.2)m.y|=2u;
   m.w=floatBitsToUint(max(uintBitsToFloat(m.w),overlap));}
 }
 m.x++;n.y=contacts;n.z=floatBitsToUint(high);n.w=floatBitsToUint(low);
 metrics[0].data=m;metrics[1].data=n;
}
@end
@program world_pile_fixture world_pile_fixture_cs

// Test-only final-window basket heights and retained-grain response.
@cs world_basket_fixture_cs
@include_block world_elastic_types
layout(binding=0) readonly buffer wbf_poses {WorldElasticRecord poses[];};
layout(binding=1) readonly buffer wbf_nodes {WorldElasticRecord nodes[];};
layout(binding=2) readonly buffer wbf_grains {WorldElasticRecord grains[];};
layout(binding=3) readonly buffer wbf_motion {WorldElasticRecord motion[];};
layout(binding=4) buffer wbf_metrics {WorldElasticRecord metrics[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 m=metrics[0].data,p=metrics[1].data;
 if(p.y>=p.x){m.x++;m.yzw=floatBitsToUint(uintBitsToFloat(m.yzw)+vec3(uintBitsToFloat(nodes[4].data.z),uintBitsToFloat(poses[1].data.z),uintBitsToFloat(poses[2].data.z)));}
 float up=uintBitsToFloat(metrics[2].data.x);
 for(uint i=0u;i<p.z;++i){vec3 g=uintBitsToFloat(grains[i].data.xyz);
  if(g.z<=1.0||abs(g.x)>=1.2||abs(g.y)>=1.0)p.w|=1u;
  up=max(up,uintBitsToFloat(motion[2u*i].data.z));}
 p.y++;metrics[0].data=m;metrics[1].data=p;metrics[2].data.x=floatBitsToUint(up);
}
@end
@program world_basket_fixture world_basket_fixture_cs

// Test-only independent resolved-opening and deformation measurements.
@cs world_elastic_sieve_fixture_cs
@include_block world_elastic_types
layout(binding=0) readonly buffer wes_nodes {WorldElasticRecord nodes[];};
layout(binding=1) readonly buffer wes_velocities {WorldElasticRecord velocities[];};
layout(binding=2) readonly buffer wes_grains {WorldElasticRecord grains[];};
layout(binding=3) readonly buffer wes_motion {WorldElasticRecord motion[];};
layout(binding=4) buffer wes_metrics {WorldElasticRecord metrics[];};
layout(local_size_x=32) in;
bool finite3(vec3 v){return all(lessThanEqual(floatBitsToUint(v)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)));}
vec3 position(uint i){return uintBitsToFloat(nodes[i].data.xyz);}
float coordinate(uint i){return i==0u?-.5:i==1u?-.12:i==2u?-.08:i==3u?.08:i==4u?.12:.5;}
float edgeRatio(uint a,uint b){vec2 rest=vec2(coordinate(a%6u)-coordinate(b%6u),coordinate(a/6u)-coordinate(b/6u));return length(position(a)-position(b))/length(rest);}
void main(){if(gl_GlobalInvocationID.x!=0u)return;
 uvec4 m=metrics[0].data,p=metrics[1].data;float ratio=uintBitsToFloat(metrics[2].data.x);
 float rim=(position(14u).z+position(15u).z+position(20u).z+position(21u).z)*.25;
 for(uint i=0u;i<36u;++i){vec3 n=position(i),v=uintBitsToFloat(velocities[i].data.xyz);
  if(!finite3(n)||!finite3(v)||n.z<=.3||n.z>=.6||length(v)>=5.0)m.y|=1u;
  uint x=i%6u,y=i/6u;
  if(x<5u)ratio=max(ratio,edgeRatio(i,i+1u));
  if(y<5u)ratio=max(ratio,edgeRatio(i,i+6u));
  if(x<5u&&y<5u&&!(x==2u&&y==2u)){ratio=max(ratio,edgeRatio(i,i+7u));ratio=max(ratio,edgeRatio(i+1u,i+6u));}
 }
 if(ratio>=1.15)m.y|=2u;
 uvec4 a=uvec4(14u,20u,14u,15u),b=uvec4(15u,21u,20u,21u);
 for(uint i=0u;i<4u;++i){float opening=length(position(a[i])-position(b[i]));if(opening<=.12||opening>=.20)m.y|=4u;}
 if(p.z!=0u){vec3 g=uintBitsToFloat(grains[0].data.xyz),v=uintBitsToFloat(motion[0].data.xyz);
  if(!finite3(g)||!finite3(v)||g.z<=0.0||g.z>=1.0||abs(g.x)>=.3||abs(g.y)>=.3||length(v)>=5.0)m.y|=8u;
  if(p.w!=0u&&g.z<=rim+.025)m.y|=16u;
  m.w=floatBitsToUint(max(uintBitsToFloat(m.w),v.z));
 }
 if(m.x>=p.x){m.z=floatBitsToUint(uintBitsToFloat(m.z)+rim);p.y++;}
 m.x++;metrics[0].data=m;metrics[1].data=p;metrics[2].data.x=floatBitsToUint(ratio);
}
@end
@program world_elastic_sieve_fixture world_elastic_sieve_fixture_cs
