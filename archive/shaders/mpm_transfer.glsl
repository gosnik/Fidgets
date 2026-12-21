@block mpm_types
struct MpmRecord {uvec4 data;};
struct MpmMetadata {uint count;uint valid;uint error;uint opaque;};
bool mpm_finite(vec4 v){return all(lessThanEqual(floatBitsToUint(v)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu)));}
@end
@cs mpm_gate_cs
@include_block mpm_types
layout(binding=0) buffer gate_points{MpmRecord points[];};
layout(binding=1) buffer gate_grid{MpmRecord grid[];};
layout(binding=2) buffer gate_settings{MpmRecord settings[];};
layout(binding=3) buffer gate_input{MpmRecord input_meta[];};
layout(binding=4) buffer gate_output{MpmRecord metadata[];};
layout(binding=5) buffer gate_nodes{MpmRecord nodes[];};
layout(local_size_x=32) in;
void main(){
 if(gl_GlobalInvocationID.x!=0u)return;
 uvec4 m=input_meta[0].data,d=grid[1].data;vec4 g=uintBitsToFloat(grid[0].data),s=uintBitsToFloat(settings[0].data);
 uint error=m.z,count=uint(points.length())/9u;
 if(m.x>count||d.w!=m.x)error|=1u;
 if(!mpm_finite(g)||g.w<=0.0||!mpm_finite(s)||s.x<=0.0)error|=16777216u;
 if(any(lessThan(d.xyz,uvec3(3u)))||any(greaterThan(d.xyz,uvec3(128u))))error|=16777216u;
 else if(d.x*d.y*d.z>uint(nodes.length()))error|=1u;
 metadata[0].data=uvec4(error==0u?27u*m.x:0u,0u,error,m.w);
}
@end
@program mpm_gate mpm_gate_cs
@cs mpm_scatter_cs
@include_block mpm_types
layout(binding=0) buffer scatter_points{MpmRecord points[];};
layout(binding=1) buffer scatter_grid{MpmRecord grid[];};
layout(binding=2) buffer scatter_settings{MpmRecord settings[];};
layout(binding=3) buffer scatter_metadata{MpmMetadata metadata[];};
layout(binding=4) buffer scatter_keys{MpmRecord keys[];};
layout(binding=5) buffer scatter_values{MpmRecord values[];};
layout(local_size_x=128) in;
void main(){
 uint i=gl_GlobalInvocationID.x;if(i>=uint(points.length())/9u)return;
 for(uint k=0u;k<27u;++k){keys[27u*i+k].data=uvec4(0xffffffffu,27u*i+k,0u,0u);values[27u*i+k].data=uvec4(0u);}
 if(i>=metadata[0].count/27u)return;
 vec4 p=uintBitsToFloat(points[9u*i].data),v=uintBitsToFloat(points[9u*i+1u].data),material=uintBitsToFloat(points[9u*i+8u].data);
 vec4 g=uintBitsToFloat(grid[0].data);uvec3 dims=grid[1].data.xyz;float dt=uintBitsToFloat(settings[0].data.x);
 mat3 affine,strain;uint error=0u;
 for(uint row=0u;row<3u;++row){vec4 a=uintBitsToFloat(points[9u*i+2u+row].data),b=uintBitsToFloat(points[9u*i+5u+row].data);if(!mpm_finite(a)||!mpm_finite(b)||points[9u*i+2u+row].data.w!=0u||points[9u*i+5u+row].data.w!=0u)error|=16777216u;affine[row]=a.xyz;strain[row]=b.xyz;}
 affine=transpose(affine);strain=transpose(strain);
 if(!mpm_finite(p)||!mpm_finite(v)||!mpm_finite(material)||p.w<=0.0||v.w<=0.0||material.x<0.2||material.x>5.0||any(lessThan(material.yzw,vec3(0.0))))error|=16777216u;
 float density=p.w/v.w,stiffness=material.z+2.0*material.y;
 if(!mpm_finite(vec4(density,stiffness,0.0,0.0))||density<=0.0)error|=16777216u;
 if(stiffness>0.0&&dt>0.25*g.w*sqrt(density/stiffness))error|=33554432u;
 if(!mpm_finite(vec4(determinant(strain),0.0,0.0,0.0))||strain[0][0]<=0.0||strain[0][0]*strain[1][1]-strain[1][0]*strain[0][1]<=0.0||determinant(strain)<=0.0)error|=16777216u;
 for(int a=0;a<3;++a)for(int b=0;b<a;++b)if(abs(strain[a][b]-strain[b][a])>1e-5*(1.0+abs(strain[a][b])))error|=16777216u;
 vec3 q=(p.xyz-g.xyz)/g.w,base=floor(q-vec3(0.5));
 if(!mpm_finite(vec4(base,0.0))||any(lessThan(base,vec3(0.0)))||any(greaterThanEqual(base+2.0,vec3(dims))))error|=16777216u;
 if(error!=0u){atomicOr(metadata[0].error,error);return;}
 mat3 stress=(strain-mat3(1.0))*material.y+mat3(material.z*log(material.x));
 mat3 momentum_affine=affine*p.w-stress*(dt*4.0/(g.w*g.w)*v.w);
 vec3 f=q-base,w0=0.5*(1.5-f)*(1.5-f),w1=0.75-(f-1.0)*(f-1.0),w2=0.5*(f-0.5)*(f-0.5);mat3 weights=mat3(w0,w1,w2);
 for(uint k=0u;k<27u;++k){uvec3 offset=uvec3(k%3u,(k/3u)%3u,k/9u),node=uvec3(base)+offset;uint index=node.x+dims.x*(node.y+dims.y*node.z);float weight=weights[offset.x].x*weights[offset.y].y*weights[offset.z].z;
 vec3 delta=g.xyz+vec3(node)*g.w-p.xyz;vec4 contribution=vec4((v.xyz*p.w+momentum_affine*delta)*weight,weight*p.w);
 if(!mpm_finite(contribution)||(weight>0.0&&contribution.w<=0.0))atomicOr(metadata[0].error,16777216u);
 keys[27u*i+k].data=uvec4(index,27u*i+k,0u,0u);values[27u*i+k].data=floatBitsToUint(contribution);
 }
}
@end
@program mpm_scatter mpm_scatter_cs
@cs mpm_clear_cs
@include_block mpm_types
layout(binding=0) buffer clear_nodes{MpmRecord nodes[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<uint(nodes.length()))nodes[i].data=uvec4(0u);}
@end
@program mpm_clear mpm_clear_cs
@cs mpm_gather_cs
@include_block mpm_types
layout(binding=0) buffer gather_segments{MpmRecord segments[];};
layout(binding=1) buffer gather_sums{MpmRecord sums[];};
layout(binding=2) buffer gather_metadata{MpmMetadata metadata[];};
layout(binding=3) buffer gather_nodes{MpmRecord nodes[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=metadata[0].valid||atomicAdd(metadata[0].error,0u)!=0u)return;uint node=segments[i].data.x;vec4 sum=uintBitsToFloat(sums[i].data);if(node>=uint(nodes.length())){atomicOr(metadata[0].error,4u);return;}if(!mpm_finite(sum)||sum.w<0.0){atomicOr(metadata[0].error,16777216u);return;}nodes[node].data=sums[i].data;}
@end
@program mpm_gather mpm_gather_cs
@cs mpm_grid_update_cs
@include_block mpm_types
layout(binding=0) buffer update_grid{MpmRecord nodes[];};
layout(binding=1) buffer update_settings{MpmRecord settings[];};
layout(binding=2) buffer update_impulses{MpmRecord impulses[];};
layout(binding=3) buffer update_metadata{MpmMetadata metadata[];};
layout(binding=4) buffer update_velocity{MpmRecord velocities[];};
layout(local_size_x=128) in;
void main(){
 uint i=gl_GlobalInvocationID.x;if(i>=uint(nodes.length()))return;
 velocities[i].data=uvec4(0u);
 // This is proposal storage; upstream errors stay sticky and forbid consumption.
 uint error=0u;uvec4 result=uvec4(0u);
 if(error==0u){
  vec4 node=uintBitsToFloat(nodes[i].data),step=uintBitsToFloat(settings[0].data),impulse=uintBitsToFloat(impulses[i].data);
  if(!all(lessThanEqual(floatBitsToUint(node)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu)))||node.w<0.0||!all(lessThanEqual(floatBitsToUint(step)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu)))||step.x<=0.0||!all(lessThanEqual(floatBitsToUint(impulse)&uvec4(0x7fffffffu),uvec4(0x7f7fffffu)))||impulses[i].data.w!=0u)error=16777216u;
  else if(node.w==0.0){if(any(notEqual(impulse.xyz,vec3(0.0))))error=16777216u;}
  else {
   vec3 velocity=node.xyz/node.w+step.yzw*step.x+impulse.xyz/node.w;
   if(!all(lessThanEqual(floatBitsToUint(vec4(velocity,0.0))&uvec4(0x7fffffffu),uvec4(0x7f7fffffu))))error=16777216u;
   else result=uvec4(floatBitsToUint(velocity),floatBitsToUint(node.w));
  }
 }
 velocities[i].data=result;
 atomicOr(metadata[0].error,error);
}
@end
@program mpm_grid_update mpm_grid_update_cs
@cs mpm_reconstruct_cs
@include_block mpm_types
layout(binding=0) buffer reconstruct_points{MpmRecord points[];};
layout(binding=1) buffer reconstruct_grid{MpmRecord grid[];};
layout(binding=2) buffer reconstruct_settings{MpmRecord settings[];};
layout(binding=3) buffer reconstruct_velocity{MpmRecord velocities[];};
layout(binding=4) buffer reconstruct_finish{MpmRecord finish_settings[];};
layout(binding=5) buffer reconstruct_metadata{MpmRecord metadata[];};
layout(binding=6) buffer reconstruct_proposal{MpmRecord proposal[];};
layout(binding=7) buffer reconstruct_errors{MpmRecord errors[];};
layout(local_size_x=128) in;
void main(){
 uint i=gl_GlobalInvocationID.x;if(i>=uint(points.length())/9u)return;
 errors[i].data=uvec4(0u);for(uint k=0u;k<9u;++k)proposal[9u*i+k].data=points[9u*i+k].data;
 if(metadata[0].data.z!=0u||i>=metadata[0].data.x/27u)return;
 vec4 p=uintBitsToFloat(points[9u*i].data),old_v=uintBitsToFloat(points[9u*i+1u].data),material=uintBitsToFloat(points[9u*i+8u].data),g=uintBitsToFloat(grid[0].data),finish=uintBitsToFloat(finish_settings[0].data);
 float dt=uintBitsToFloat(settings[0].data.x);uvec3 dims=grid[1].data.xyz;
 if(!mpm_finite(finish)||finish.x<0.0){errors[i].data.z=16777216u;return;}
 vec3 q=(p.xyz-g.xyz)/g.w,base=floor(q-vec3(0.5));
 if(!mpm_finite(vec4(base,0.0))||any(lessThan(base,vec3(0.0)))||any(greaterThanEqual(base+2.0,vec3(dims)))){errors[i].data.z=16777216u;return;}
 vec3 f=q-base,w0=0.5*(1.5-f)*(1.5-f),w1=0.75-(f-1.0)*(f-1.0),w2=0.5*(f-0.5)*(f-0.5);mat3 weights=mat3(w0,w1,w2);
 vec3 velocity=vec3(0.0);mat3 affine=mat3(0.0);float factor=4.0/(g.w*g.w);
 for(uint k=0u;k<27u;++k){uvec3 offset=uvec3(k%3u,(k/3u)%3u,k/9u),node=uvec3(base)+offset;uint index=node.x+dims.x*(node.y+dims.y*node.z);
  if(index>=uint(velocities.length())){errors[i].data.z=4u;return;}
  vec4 sampled=uintBitsToFloat(velocities[index].data);if(!mpm_finite(sampled)){errors[i].data.z=16777216u;return;}
  float weight=weights[offset.x].x*weights[offset.y].y*weights[offset.z].z;vec3 delta=g.xyz+vec3(node)*g.w-p.xyz;
  velocity+=sampled.xyz*weight;affine+=outerProduct(sampled.xyz,delta)*(weight*factor);
 }
 mat3 increment=mat3(1.0)+affine*dt;float jacobian=determinant(increment),volume=material.x*jacobian;
 mat3 strain=transpose(mat3(uintBitsToFloat(points[9u*i+5u].data.xyz),uintBitsToFloat(points[9u*i+6u].data.xyz),uintBitsToFloat(points[9u*i+7u].data.xyz)));
 strain=increment*strain*transpose(increment);
 // expm1 is unavailable in the portable shader languages; use a short series near zero.
 float x=dt*material.w,relax=x<0.001?x*(1.0-x*(0.5-x/6.0)):1.0-exp(-x);
 strain=strain*(1.0-relax)+mat3(relax*pow(volume,2.0/3.0));
 vec3 displacement=velocity*dt,position=p.xyz+displacement;float decay=exp(-finish.x*dt);
 velocity*=decay;affine*=decay;
 uint error=0u;
 if(!mpm_finite(vec4(jacobian,volume,0.0,0.0))||jacobian<=0.0||volume<0.2||volume>5.0)error=16777216u;
 if(!mpm_finite(vec4(position,0.0))||!mpm_finite(vec4(velocity,0.0)))error=16777216u;
 if(length(displacement)>0.25*g.w)error=33554432u;
 vec3 next_base=floor((position-g.xyz)/g.w-vec3(0.5));
 if(any(lessThan(next_base,vec3(0.0)))||any(greaterThanEqual(next_base+2.0,vec3(dims))))error=16777216u;
 for(int a=0;a<3;++a){if(!mpm_finite(vec4(affine[a],0.0))||!mpm_finite(vec4(strain[a],0.0)))error=16777216u;for(int b=0;b<a;++b)if(abs(strain[a][b]-strain[b][a])>1e-5*(1.0+abs(strain[a][b])))error=16777216u;}
 float determinant_strain=determinant(strain);
 if(!mpm_finite(vec4(determinant_strain,0.0,0.0,0.0))||strain[0][0]<=0.0||strain[0][0]*strain[1][1]-strain[1][0]*strain[0][1]<=0.0||determinant_strain<=0.0)error=16777216u;
 errors[i].data.z=error;if(error!=0u)return;
 proposal[9u*i].data=uvec4(floatBitsToUint(position),points[9u*i].data.w);
 proposal[9u*i+1u].data=uvec4(floatBitsToUint(velocity),points[9u*i+1u].data.w);
 affine=transpose(affine);strain=transpose(strain);
 for(uint row=0u;row<3u;++row){proposal[9u*i+2u+row].data=uvec4(floatBitsToUint(affine[row]),0u);proposal[9u*i+5u+row].data=uvec4(floatBitsToUint(strain[row]),0u);}
 proposal[9u*i+8u].data=uvec4(floatBitsToUint(volume),points[9u*i+8u].data.yzw);
}
@end
@program mpm_reconstruct mpm_reconstruct_cs
@cs mpm_reconstruct_gate_cs
@include_block mpm_types
layout(binding=0) buffer reconstruct_gate_errors{MpmRecord errors[];};
layout(binding=1) buffer reconstruct_gate_metadata{MpmMetadata metadata[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(errors.length()))return;uint flag=errors[i].data.z;if(flag!=0u)atomicOr(metadata[0].error,flag);}
@end
@program mpm_reconstruct_gate mpm_reconstruct_gate_cs
@cs mpm_commit_cs
@include_block mpm_types
layout(binding=0) buffer commit_points{MpmRecord points[];};
layout(binding=1) buffer commit_proposal{MpmRecord proposal[];};
layout(binding=2) buffer commit_metadata{MpmRecord metadata[];};
layout(binding=3) buffer commit_world_gate{MpmRecord world_gate[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(points.length()))return;if(metadata[0].data.z!=0u||world_gate[0].data.z!=0u)return;if(i/9u>=metadata[0].data.x/27u)return;points[i].data=proposal[i].data;}
@end
@program mpm_commit mpm_commit_cs
@cs mpm_merge_error_cs
@include_block mpm_types
layout(binding=0) buffer merge_mpm_metadata{MpmRecord metadata[];};
layout(binding=1) buffer merge_mpm_world{MpmMetadata world_gate[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u)atomicOr(world_gate[0].error,metadata[0].data.z);}
@end
@program mpm_merge_error mpm_merge_error_cs
