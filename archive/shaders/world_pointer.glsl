@block pointer_types
struct PointerRecord {uvec4 data;};
vec3 pointer_rotate(vec4 q,vec3 v){vec3 t=2.0*cross(q.xyz,v);return v+q.w*t+cross(q.xyz,t);}
float pointer_sphere(vec3 origin,vec3 direction,float radius,float limit){
 float middle=-dot(origin,direction);vec3 perpendicular=origin+middle*direction;
 float remainder=radius*radius-dot(perpendicular,perpendicular);if(remainder<0.0)return 1e30;
 float delta=sqrt(remainder),near_value=middle-delta,far_value=middle+delta,t=near_value>=0.0?near_value:far_value;
 return t>=0.0&&t<=limit?t:1e30;
}
float pointer_box(vec3 origin,vec3 direction,vec3 half_size,float limit){
 float near_value=-1e30,far_value=1e30;
 for(int k=0;k<3;++k){if(direction[k]==0.0){if(origin[k]<-half_size[k]||origin[k]>half_size[k])return 1e30;continue;}
  float a=(-half_size[k]-origin[k])/direction[k],b=(half_size[k]-origin[k])/direction[k];
  near_value=max(near_value,min(a,b));far_value=min(far_value,max(a,b));}
 float t=near_value>=0.0?near_value:far_value;
 return far_value>=near_value&&t>=0.0&&t<=limit?t:1e30;
}
float pointer_triangle(vec3 origin,vec3 direction,vec3 a,vec3 b,vec3 c,float limit){
 vec3 e1=b-a,e2=c-a,p=cross(direction,e2);float determinant=dot(e1,p);
 if(abs(determinant)<=1e-8*length(e1)*length(e2))return 1e30;
 vec3 offset=origin-a,q=cross(offset,e1);float u=dot(offset,p)/determinant,v=dot(direction,q)/determinant,t=dot(e2,q)/determinant;
 return u>=0.0&&v>=0.0&&u+v<=1.0&&t>=0.0&&t<=limit?t:1e30;
}
@end
@cs pointer_upload_cs
@include_block pointer_types
layout(binding=0) buffer p_upload_commands {PointerRecord commands[];};
layout(binding=0) uniform pointer_upload_params {ivec4 packet[6];};
layout(local_size_x=32) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<6u)commands[i].data=uvec4(packet[i]);}
@end
@program pointer_upload pointer_upload_cs
@cs pointer_prepare_cs
@include_block pointer_types
layout(binding=0) buffer p_prepare_commands {PointerRecord commands[];};
layout(binding=1) buffer p_prepare_selection {PointerRecord selection[];};
layout(binding=2) buffer p_prepare_trial {PointerRecord trial[];};
layout(binding=3) buffer p_prepare_parameters {PointerRecord parameters[];};
layout(binding=4) buffer p_prepare_metadata {PointerRecord metadata[];};
layout(binding=5) buffer p_prepare_sort {PointerRecord sort_meta[];};
layout(binding=6) buffer p_prepare_settings {PointerRecord integration_settings[];};
layout(local_size_x=32) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<6u)trial[i].data=selection[i].data;
 if(i==0u){uint bits=integration_settings[0].data.x;float dt=uintBitsToFloat(bits);
 bool valid=dt>0.0&&dt<=1.0&&(bits&0x7fffffffu)<=0x7f7fffffu;
 if(!valid)metadata[0].data.z|=524288u;
 parameters[1].data.x=valid?bits:0u;
 uvec4 p=parameters[0].data,c=commands[0].data;bool query=c.x==1u&&c.y>selection[0].data.w;
 sort_meta[0].data=uvec4(query?p.x+p.y+p.w+parameters[2u+p.w].data.x:0u,0u,metadata[0].data.z,0u);}}
@end
@program pointer_prepare pointer_prepare_cs
@cs pointer_candidates_cs
@include_block pointer_types
layout(binding=0) buffer p_candidates_pose {PointerRecord poses[];};
layout(binding=1) buffer p_candidates_properties {PointerRecord properties[];};
layout(binding=2) buffer p_candidates_shapes {PointerRecord shapes[];};
layout(binding=3) buffer p_candidates_nodes {PointerRecord nodes[];};
layout(binding=4) buffer p_candidates_commands {PointerRecord commands[];};
layout(binding=5) buffer p_candidates_parameters {PointerRecord parameters[];};
layout(binding=6) buffer p_candidates_metadata {PointerRecord sort_meta[];};
layout(binding=7) buffer p_candidates_output {PointerRecord candidates[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(candidates.length()))return;candidates[i].data=uvec4(0xffffffffu);
 uvec4 p=parameters[0].data;if(sort_meta[0].data.z!=0u||i>=sort_meta[0].data.x||i==p.x-1u||i>=p.x+p.y+p.w)return;
 vec4 ray=uintBitsToFloat(commands[1].data);vec3 direction=uintBitsToFloat(commands[2].data.xyz);
 float distance=1e30;uint kind=0u,index=i;
 if(i<p.x){vec4 q=uintBitsToFloat(poses[p.x+i].data);vec3 origin=pointer_rotate(vec4(-q.xyz,q.w),ray.xyz-uintBitsToFloat(poses[i].data.xyz));
  vec3 local_direction=pointer_rotate(vec4(-q.xyz,q.w),direction);uvec4 shape=shapes[i].data;
  distance=shape.w==0u?pointer_sphere(origin,local_direction,uintBitsToFloat(shape.x)*.5,ray.w):pointer_box(origin,local_direction,uintBitsToFloat(shape.xyz)*.5,ray.w);
  kind=(properties[i].data.x&0x7fffffffu)!=0u?1u:3u;
 }else if(i<p.x+p.y){index=i-p.x;vec4 node=uintBitsToFloat(nodes[index].data);distance=pointer_sphere(ray.xyz-node.xyz,direction,uintBitsToFloat(parameters[1].data.z),ray.w);kind=node.w>0.0?2u:4u;
 }else{index=i-p.x-p.y;uvec3 face=parameters[2u+index].data.xyz;
  distance=pointer_triangle(ray.xyz,direction,uintBitsToFloat(nodes[face.x].data.xyz),uintBitsToFloat(nodes[face.y].data.xyz),uintBitsToFloat(nodes[face.z].data.xyz),ray.w);kind=5u;}
 if(distance<=ray.w)candidates[i].data=uvec4(floatBitsToUint(distance)&0x7fffffffu,kind,index,0u);
}
@end
@program pointer_candidates pointer_candidates_cs
@cs pointer_select_cs
@include_block pointer_types
layout(binding=0) buffer p_select_sorted {PointerRecord sorted[];};
layout(binding=1) buffer p_select_metadata {PointerRecord sort_meta[];};
layout(binding=2) buffer p_select_commands {PointerRecord commands[];};
layout(binding=3) buffer p_select_parameters {PointerRecord parameters[];};
layout(binding=4) buffer p_select_poses {PointerRecord poses[];};
layout(binding=5) buffer p_select_nodes {PointerRecord nodes[];};
layout(binding=6) buffer p_select_trial {PointerRecord trial[];};
layout(binding=7) buffer p_select_grains {PointerRecord grains[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u||sort_meta[0].data.z!=0u)return;
 uvec4 s=trial[0].data;vec4 settings=uintBitsToFloat(parameters[1].data);
 if(s.x==6u && (s.y>=parameters[2u+parameters[0].data.w].data.y || grains[3u*s.y+2u].data.y!=1u || grains[3u*s.y+2u].data.x!=trial[2].data.w)){s.x=0u;s.y=0xffffffffu;}
 for(uint command_index=0u;command_index<2u;++command_index){uint at=3u*command_index;
 uvec4 c=commands[at].data;
 vec3 origin=uintBitsToFloat(commands[at+1u].data.xyz),direction=uintBitsToFloat(commands[at+2u].data.xyz);
 if(c.y>s.w){
  if(c.x==1u){uvec4 hit=sorted[0].data;s=uvec4(0u,0xffffffffu,c.y,c.y);
   if(hit.x!=0xffffffffu){s.xy=hit.yz;vec3 point=origin+direction*uintBitsToFloat(hit.x),local=vec3(0.0);
    if(s.x==1u||s.x==3u){vec4 q=uintBitsToFloat(poses[parameters[0].data.x+s.y].data);local=pointer_rotate(vec4(-q.xyz,q.w),point-uintBitsToFloat(poses[s.y].data.xyz));}
    else if(s.x==6u){vec4 q=uintBitsToFloat(grains[3u*s.y+1u].data);local=pointer_rotate(vec4(-q.xyz,q.w),point-uintBitsToFloat(grains[3u*s.y].data.xyz));}
    else if(s.x==7u)local=uintBitsToFloat(grains[3u*(parameters[2u+parameters[0].data.w].data.y+s.y)].data.xyz)-point;
    else if(s.x==2u||s.x==4u)local=uintBitsToFloat(nodes[s.y].data.xyz)-point;
    trial[1].data=floatBitsToUint(vec4(local,uintBitsToFloat(hit.x)));trial[2].data=floatBitsToUint(vec4(direction,0));trial[3].data=floatBitsToUint(vec4(point,0));
    if(s.x==6u)trial[2].data.w=grains[3u*s.y+2u].data.x;
    trial[4].data=floatBitsToUint(vec4(point+((s.x==2u||s.x==7u)?local:vec3(0.0)),settings.y));trial[5].data=trial[4].data;
    if(any(greaterThan(abs(uintBitsToFloat(trial[4].data.xyz)),vec3(1024.0)))||any(greaterThan(abs(local),vec3(1024.0)))){s.x=0u;s.y=0xffffffffu;}
   }
  }else if(c.x==3u){s.x=0u;s.y=0xffffffffu;}else if(c.x==2u&&(s.x==1u||s.x==2u||s.x==6u||s.x==7u)){
   vec3 normal=uintBitsToFloat(trial[2].data.xyz);float denominator=dot(direction,normal);
   if(abs(denominator)>=1e-6){float t=dot(uintBitsToFloat(trial[3].data.xyz)-origin,normal)/denominator;
    vec3 point=origin+direction*t+((s.x==2u||s.x==7u)?uintBitsToFloat(trial[1].data.xyz):vec3(0.0));
    if(t>=0.0&&all(lessThanEqual(abs(point),vec3(1024.0))))trial[5].data=floatBitsToUint(vec4(point,settings.y));}
  }
  s.w=c.y;
 }
 }
 if(s.x==1u||s.x==2u||s.x==6u||s.x==7u){vec3 bounded_point=uintBitsToFloat(trial[4].data.xyz),delta=uintBitsToFloat(trial[5].data.xyz)-bounded_point;float distance=length(delta);
  if(distance>0.0)bounded_point+=delta*min(1.0,settings.w*settings.x/distance);trial[4].data=floatBitsToUint(vec4(bounded_point,settings.y));}
 trial[0].data=s;
}
@end
@program pointer_select pointer_select_cs
@cs pointer_joint_cs
@include_block pointer_types
layout(binding=0) buffer p_joint_trial {PointerRecord trial[];};
layout(binding=1) buffer p_joint_parameters {PointerRecord parameters[];};
layout(binding=2) buffer p_joint_shapes {PointerRecord shapes[];};
layout(binding=3) buffer p_joint_edges {PointerRecord edges[];};
layout(binding=4) buffer p_joint_definitions {PointerRecord definitions[];};
layout(binding=5) buffer p_joint_metadata {PointerRecord metadata[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 s=trial[0].data,p=parameters[0].data;metadata[0].data.y=p.z+(s.x==1u?1u:0u);
 if(s.x!=1u)return;edges[p.z].data=uvec4(p.x-1u,s.y,s.z,0u);
 definitions[3u*p.z].data=trial[4].data;definitions[3u*p.z+1u].data=uvec4(trial[1].data.xyz,0u);
 vec3 size=uintBitsToFloat(shapes[s.y].data.xyz);definitions[3u*p.z+2u].data=uvec4(floatBitsToUint(dot(size,size)),0x7f800000u,0u,0u);}
@end
@program pointer_joint pointer_joint_cs
@cs pointer_targets_cs
@include_block pointer_types
layout(binding=0) buffer p_targets_trial {PointerRecord trial[];};
layout(binding=1) buffer p_targets_output {PointerRecord targets[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(targets.length()))return;uvec4 s=trial[0].data;targets[i].data=s.x==2u&&s.y==i?trial[4].data:uvec4(0u);}
@end
@program pointer_targets pointer_targets_cs
@cs pointer_commit_cs
@include_block pointer_types
layout(binding=0) buffer p_commit_trial {PointerRecord trial[];};
layout(binding=1) buffer p_commit_metadata {PointerRecord metadata[];};
layout(binding=2) buffer p_commit_selection {PointerRecord selection[];};
layout(local_size_x=32) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<6u&&metadata[0].data.z==0u)selection[i].data=trial[i].data;}
@end
@program pointer_commit pointer_commit_cs
@cs pointer_grain_candidates_cs
@include_block pointer_types
layout(binding=0) buffer pgc_spheres {PointerRecord spheres[];};
layout(binding=1) buffer pgc_rotations {PointerRecord rotations[];};
layout(binding=2) buffer pgc_identities {PointerRecord identities[];};
layout(binding=3) buffer pgc_commands {PointerRecord commands[];};
layout(binding=4) readonly buffer pgc_parameters {PointerRecord parameters[];};
layout(binding=5) buffer pgc_metadata {PointerRecord sort_meta[];};
layout(binding=6) buffer pgc_candidates {PointerRecord candidates[];};
layout(binding=7) buffer pgc_records {PointerRecord grains[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(spheres.length()))return;
 grains[3u*i].data=spheres[i].data;grains[3u*i+1u].data=rotations[i].data;grains[3u*i+2u].data=identities[i].data;
 uvec4 p=parameters[0].data;uint at=p.x+p.y+p.w+i;candidates[at].data=uvec4(0xffffffffu);
 if(sort_meta[0].data.z!=0u||at>=sort_meta[0].data.x||identities[i].data.y!=1u)return;
 vec4 ray=uintBitsToFloat(commands[1].data),sphere=uintBitsToFloat(spheres[i].data);vec3 direction=uintBitsToFloat(commands[2].data.xyz);
 float distance=pointer_sphere(ray.xyz-sphere.xyz,direction,sphere.w,ray.w);
 if(distance<=ray.w)candidates[at].data=uvec4(floatBitsToUint(distance)&0x7fffffffu,6u,i,identities[i].data.x);
}
@end
@program pointer_grain_candidates pointer_grain_candidates_cs
@cs pointer_grain_targets_cs
@include_block pointer_types
layout(binding=0) buffer pgt_trial {PointerRecord trial[];};
layout(binding=1) buffer pgt_motion {PointerRecord motion[];};
layout(binding=2) buffer pgt_targets {PointerRecord targets[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(targets.length())/3u)return;
 targets[3u*i].data=uvec4(0);targets[3u*i+1u].data=uvec4(0);targets[3u*i+2u].data=uvec4(0);
 uvec4 s=trial[0].data;if(s.x!=6u||s.y!=i)return;
 vec4 aim=uintBitsToFloat(trial[4].data);vec3 local=uintBitsToFloat(trial[1].data.xyz);
 float response=1.0/uintBitsToFloat(motion[2u*i].data.w)+dot(local,local)/uintBitsToFloat(motion[2u*i+1u].data.w);
 float damping=2.0*sqrt(aim.w/response);
 targets[3u*i].data=trial[4].data;targets[3u*i+1u].data=floatBitsToUint(vec4(local,damping));targets[3u*i+2u].data=uvec4(trial[2].data.w,1u,0u,0u);
}
@end
@program pointer_grain_targets pointer_grain_targets_cs

@cs pointer_material_candidates_cs
@include_block pointer_types
layout(binding=0) readonly buffer pmc_points{PointerRecord points[];};
layout(binding=1) readonly buffer pmc_commands{PointerRecord commands[];};
layout(binding=2) readonly buffer pmc_parameters{PointerRecord parameters[];};
layout(binding=3) readonly buffer pmc_metadata{PointerRecord metadata[];};
layout(binding=4) buffer pmc_candidates{PointerRecord candidates[];};
layout(binding=5) buffer pmc_records{PointerRecord records[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(points.length())/9u)return;uvec4 p=parameters[0].data;uint g=parameters[2u+p.w].data.y,j=g+i,at=p.x+p.y+p.w+j;
vec3 position=uintBitsToFloat(points[9u*i].data.xyz);float radius=.625*pow(uintBitsToFloat(points[9u*i+1u].data.w)*uintBitsToFloat(points[9u*i+8u].data.x),1.0/3.0);
records[3u*j].data=floatBitsToUint(vec4(position,radius));records[3u*j+1u].data=floatBitsToUint(vec4(0,0,0,1));records[3u*j+2u].data=uvec4(1u,1u,0u,0u);
candidates[at].data=uvec4(0xffffffffu);if(metadata[0].data.z!=0u||at>=metadata[0].data.x)return;
vec4 ray=uintBitsToFloat(commands[1].data);float distance=pointer_sphere(ray.xyz-position,uintBitsToFloat(commands[2].data.xyz),radius,ray.w);
if(distance<=ray.w)candidates[at].data=uvec4(floatBitsToUint(distance)&0x7fffffffu,7u,i,1u);}
@end
@program pointer_material_candidates pointer_material_candidates_cs
