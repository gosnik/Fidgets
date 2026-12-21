@block mwc_types
struct R {uvec4 data;};
@end
@cs mwc_concat_cs
@include_block mwc_types
layout(binding=0) readonly buffer mwc_a {R a[];};
layout(binding=1) readonly buffer mwc_b {R b[];};
layout(binding=2) buffer mwc_out {R output_data[];};
layout(binding=3) readonly buffer mwc_params {R params[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,p=params[0].data.x,na=uint(a.length())/p,nb=uint(b.length())/p,n=na+nb;if(i>=p*n)return;uint plane=i/n,j=i%n;output_data[i].data=j<na?a[plane*na+j].data:b[plane*nb+j-na].data;}
@end
@program mwc_concat mwc_concat_cs
@cs mwc_prepare_cs
@include_block mwc_types
layout(binding=0) readonly buffer mwcp_rigid {R rigid[];};
layout(binding=1) readonly buffer mwcp_grain {R grain[];};
layout(binding=2) readonly buffer mwcp_bridge {R bridge[];};
layout(binding=3) readonly buffer mwcp_settings {R settings[];};
layout(binding=4) readonly buffer mwcp_gsettings {R gsettings[];};
layout(binding=5) buffer mwcp_metadata {R metadata[];};
layout(binding=6) buffer mwcp_trial {R trial[];};
layout(binding=7) buffer mwcp_gtrial {R gtrial[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uint n=rigid[0].data.x+bridge[0].data.x;metadata[0].data=uvec4(n,n,rigid[0].data.z|grain[0].data.z|bridge[0].data.z,0u);
trial[0].data=settings[0].data;trial[1].data=settings[1].data;
gtrial[0].data=gsettings[0].data;gtrial[1].data=gsettings[1].data;}
@end
@program mwc_prepare mwc_prepare_cs
@cs mwc_scatter_cs
@include_block mwc_types
layout(binding=0) readonly buffer mwcs_solved {R solved[];};
layout(binding=1) readonly buffer mwcs_motion {R motion[];};
layout(binding=2) buffer mwcs_body {R body[];};
layout(binding=3) buffer mwcs_grain {R grain[];};
layout(binding=4) readonly buffer mwcs_settings {R settings[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,b=uint(body.length())/3u,g=uint(grain.length())/2u,n=b+g;
if(i<3u*b){uint plane=i/b,j=i%b;body[i].data=solved[plane*n+j].data;if(plane==0u&&body[i].data.w==1u){vec4 step=uintBitsToFloat(settings[0].data);body[i].data.xyz=floatBitsToUint(uintBitsToFloat(body[i].data.xyz)-step.x*step.yzw);}}
if(i<2u*g){uint j=i/2u,plane=i%2u;grain[i].data=uvec4(solved[plane*n+b+j].data.xyz,motion[i].data.w);if(plane==0u){vec4 step=uintBitsToFloat(settings[0].data);grain[i].data.xyz=floatBitsToUint(uintBitsToFloat(grain[i].data.xyz)-step.x*step.yzw);}}}
@end
@program mwc_scatter mwc_scatter_cs
@cs mwc_publish_cs
@include_block mwc_types
layout(binding=0) readonly buffer mwcf_trial {R trial[];};
layout(binding=1) buffer mwcf_motion {R motion[];};
layout(binding=2) readonly buffer mwcf_gate {R gate[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<uint(motion.length())&&gate[0].data.z==0u)motion[i].data=trial[i].data;}
@end
@program mwc_publish mwc_publish_cs
@cs mwc_pointer_cs
@include_block mwc_types
layout(binding=0) readonly buffer mwci_points {R points[];};
layout(binding=1) readonly buffer mwci_grid {R grid[];};
layout(binding=2) readonly buffer mwci_settings {R settings[];};
layout(binding=3) readonly buffer mwci_pointer {R pointer_state[];};
layout(binding=4) buffer mwci_impulses {R impulses[];};
layout(binding=5) readonly buffer mwci_patch {R patch_state[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(impulses.length()))return;impulses[i].data=uvec4(0u);
uvec4 selected=pointer_state[0].data;if(selected.x!=7u||selected.y>=uint(points.length())/9u)return;
vec4 geometry=uintBitsToFloat(grid[0].data);uvec3 size=grid[1].data.xyz;
ivec3 node=ivec3(i%size.x,(i/size.x)%size.y,i/(size.x*size.y));
vec3 target=uintBitsToFloat(pointer_state[4].data.xyz);
vec3 impulse=vec3(0);float dt=uintBitsToFloat(settings[0].data.x);
for(uint j=0u;j<uint(points.length())/9u;++j){vec4 p=uintBitsToFloat(points[9u*j].data);if(patch_state[j+1u].data.w==0u)continue;
vec3 desired=target+uintBitsToFloat(patch_state[j+1u].data.xyz);
vec3 v=uintBitsToFloat(points[9u*j+1u].data.xyz),acceleration=(desired-p.xyz)*64.0-v*16.0;float magnitude=length(acceleration);if(magnitude>10.0)acceleration*=10.0/magnitude;
// Match mpm_scatter's stencil and arithmetic exactly. World-space distances
// can round a zero-weight node into support and apply impulse to zero mass.
vec3 q=(p.xyz-geometry.xyz)/geometry.w,base=floor(q-vec3(0.5));
ivec3 offset=node-ivec3(base);if(any(lessThan(offset,ivec3(0)))||any(greaterThan(offset,ivec3(2))))continue;
vec3 f=q-base,w0=0.5*(1.5-f)*(1.5-f),w1=0.75-(f-1.0)*(f-1.0),w2=0.5*(f-0.5)*(f-0.5);mat3 weights=mat3(w0,w1,w2);
float weight=weights[offset.x].x*weights[offset.y].y*weights[offset.z].z;
impulse+=acceleration*((weight*p.w)*dt);}
impulses[i].data=floatBitsToUint(vec4(impulse,0));}
@end
@program mwc_pointer mwc_pointer_cs

@cs mwc_patch_cs
@include_block mwc_types
layout(binding=0) readonly buffer mwcp_points {R points[];};
layout(binding=1) readonly buffer mwcp_grid {R grid[];};
layout(binding=2) buffer mwcp_pointer {R pointer_state[];};
layout(binding=3) buffer mwcp_patch {R patch_state[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 s=pointer_state[0].data;
 if(s.x!=7u||s.y>=uint(points.length())/9u)return;
 uint count=uint(points.length())/9u;
 if(s.z!=patch_state[0].data.x){
 vec3 center=uintBitsToFloat(points[9u*s.y].data.xyz);float radius=4.0*uintBitsToFloat(grid[0].data.w);
 vec3 offset_min=vec3(0),offset_max=vec3(0);
 for(uint i=0u;i<count;++i){vec3 offset=uintBitsToFloat(points[9u*i].data.xyz)-center;bool included=length(offset)<=radius;
  patch_state[i+1u].data=uvec4(floatBitsToUint(offset),included?1u:0u);
  if(included){offset_min=min(offset_min,offset);offset_max=max(offset_max,offset);}}
 patch_state[count+1u].data=floatBitsToUint(vec4(offset_min,0));
 patch_state[count+2u].data=floatBitsToUint(vec4(offset_max,0));
 patch_state[0].data=uvec4(s.z,0,0,0);
 }
 vec4 geometry=uintBitsToFloat(grid[0].data);uvec3 size=grid[1].data.xyz;
 vec3 target=uintBitsToFloat(pointer_state[4].data.xyz);
// Leave room for elastic/inertial overshoot without an inverted clamp on tiny grids.
vec3 middle=(vec3(size)-vec3(1.0))*.5;
vec3 lower=geometry.xyz+min(vec3(2.5),middle)*geometry.w;
vec3 upper=geometry.xyz+max(vec3(size)-vec3(3.5),middle)*geometry.w;
// Limit one translation for the retained patch. Independent point clamps
// flatten the material against the boundary when the cursor leaves the grid.
vec3 offset_min=uintBitsToFloat(patch_state[count+1u].data.xyz);
vec3 offset_max=uintBitsToFloat(patch_state[count+2u].data.xyz);
vec3 target_min=lower-offset_min,target_max=upper-offset_max;
vec3 target_middle=(target_min+target_max)*0.5;
target=clamp(target,min(target_min,target_middle),max(target_max,target_middle));
// Commit the bounded slew target too: otherwise it can drift far outside
// while the material stops, delaying response when the cursor comes back.
pointer_state[4].data.xyz=floatBitsToUint(target);
}
@end
@program mwc_patch mwc_patch_cs
