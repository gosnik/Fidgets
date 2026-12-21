@block surface_narrow_types
struct SurfaceNarrowRecord {uvec4 data;};
@end
@block surface_narrow_geometry
@include_block surface_narrow_types
layout(binding=0) readonly buffer sn_proxies {SurfaceNarrowRecord proxies[];};
layout(binding=1) readonly buffer sn_geometry {SurfaceNarrowRecord geometry[];};
layout(binding=2) readonly buffer sn_state {SurfaceNarrowRecord state[];};
layout(binding=3) readonly buffer sn_pairs {SurfaceNarrowRecord pairs[];};
layout(binding=4) readonly buffer sn_meta {SurfaceNarrowRecord counters[];};
layout(binding=7) readonly buffer sn_settings {SurfaceNarrowRecord settings[];};
vec3 contact_local[4],contact_surface[4],contact_weights[4],contact_normals[4];
float contact_gap[4];uint contact_feature[4];
uint contact_count,contact_error,rigid_proxy,triangle_proxy;float sphere_radius;
vec3 tri[3],center,half_size;vec4 orientation;
vec3 candidate_box[47],candidate_tri[47],candidate_weights[47];
vec3 accepted_local[47],accepted_weights[47],accepted_normal[47];
uint accepted_feature[47];bool selected[47];
float sat_gap;vec3 sat_normal;
bool finite_scalar(float v){return (floatBitsToUint(v)&0x7fffffffu)<=0x7f7fffffu;}
bool finite3(vec3 v){return all(lessThanEqual(floatBitsToUint(v)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)));}
bool bounded3(vec3 v){return finite3(v)&&all(lessThanEqual(abs(v),vec3(1048576.0)));}
float maxabs(vec3 v){return max(abs(v.x),max(abs(v.y),abs(v.z)));}
float safe_length(vec3 v){float scale=maxabs(v);return scale>0.0?scale*sqrt(dot(v/scale,v/scale)):0.0;}
vec3 rotate(vec4 q,vec3 v){vec3 t=2.0*cross(q.xyz,v);return v+q.w*t+cross(q.xyz,t);}
vec3 unrotate(vec4 q,vec3 v){return rotate(vec4(-q.xyz,q.w),v);}
// Cross-product barycentrics avoid subtracting nearly equal Gram products.
void closest_triangle(vec3 p,out vec3 point,out vec3 weights){
 point=tri[0];weights=vec3(1.0,0.0,0.0);float best=dot(p-point,p-point);
 for(int i=0;i<3;++i){int j=(i+1)%3;vec3 edge=tri[j]-tri[i],delta=p-tri[i];float len2=dot(edge,edge);
  float t=len2>0.0?clamp(dot(delta,edge)/len2,0.0,1.0):0.0;vec3 q=tri[i]+edge*t;
  float distance=dot(delta-edge*t,delta-edge*t);
  if(distance<best){best=distance;point=q;weights=vec3(0.0);weights[i]=1.0-t;weights[j]=t;}
 }
 vec3 e=tri[1]-tri[0],f=tri[2]-tri[0],delta=p-tri[0],normal=cross(e,f);
 float determinant=dot(normal,normal);
 if(determinant>1e-14*dot(e,e)*dot(f,f)){
  float u=dot(cross(delta,f),normal)/determinant,v=dot(cross(e,delta),normal)/determinant;
  if(u>=0.0&&v>=0.0&&u+v<=1.0){point=tri[0]+e*u+f*v;weights=vec3(1.0-u-v,u,v);}
 }
}
void sat_axis(vec3 axis){
 float len=safe_length(axis);if(len<=1e-30)return;vec3 n=axis/len;
 float radius=dot(abs(n),half_size),lo=dot(n,tri[0]),hi=lo;
 for(int i=1;i<3;++i){float p=dot(n,tri[i]);lo=min(lo,p);hi=max(hi,p);}
 float positive=-radius-hi,negative=lo-radius,separation=max(positive,negative);
 if(separation>sat_gap){sat_gap=separation;sat_normal=n*(positive>=negative?1.0:-1.0);}
}
void edge_candidate(uint index,vec3 p,vec3 q,int edge){
 vec3 a=tri[edge],b=tri[(edge+1)%3],d=q-p,e=b-a,r=p-a;
 float dd=dot(d,d),ee=dot(e,e),de=dot(d,e),dr=dot(d,r),er=dot(e,r),s=0.0,t=0.0;
 float det=dot(cross(d,e),cross(d,e));
 if(dd>0.0)s=det>1e-14*dd*ee?clamp((de*er-ee*dr)/det,0.0,1.0):0.0;
 if(ee>0.0){t=(de*s+er)/ee;
  if(t<0.0){t=0.0;s=dd>0.0?clamp(-dr/dd,0.0,1.0):0.0;}
  else if(t>1.0){t=1.0;s=dd>0.0?clamp((de-dr)/dd,0.0,1.0):0.0;}
 }else s=dd>0.0?clamp(-dr/dd,0.0,1.0):0.0;
 candidate_box[index]=p+d*s;candidate_tri[index]=a+e*t;candidate_weights[index]=vec3(0.0);
 candidate_weights[index][edge]=1.0-t;candidate_weights[index][(edge+1)%3]=t;
}
bool feature_before(uint a,uint b){
 if(accepted_feature[a]!=accepted_feature[b])return accepted_feature[a]<accepted_feature[b];
 for(int k=0;k<3;++k)if(accepted_local[a][k]!=accepted_local[b][k])return accepted_local[a][k]<accepted_local[b][k];
 return a<b;
}
void box_triangle(float margin){
 // Work in the box's local frame; output witnesses return to world space.
 float scale=maxabs(half_size);
 for(int i=0;i<3;++i){tri[i]=unrotate(orientation,tri[i]);scale=max(scale,maxabs(tri[i]));}
 float epsilon=2e-6*max(scale,1e-6);
 sat_gap=-3.402823e38;sat_normal=vec3(0.0);
 sat_axis(cross(tri[1]-tri[0],tri[2]-tri[0]));
 for(int k=0;k<3;++k){vec3 axis=vec3(0.0);axis[k]=1.0;sat_axis(axis);
  for(int edge=0;edge<3;++edge)sat_axis(cross(axis,tri[(edge+1)%3]-tri[edge]));}
 if(sat_gap>margin)return;
 bool overlap=sat_gap<=0.0;vec3 shift=overlap?sat_normal*(-sat_gap):vec3(0.0),vertices[8];
 for(int i=0;i<8;++i){vertices[i]=vec3((i&1)!=0?half_size.x:-half_size.x,(i&2)!=0?half_size.y:-half_size.y,(i&4)!=0?half_size.z:-half_size.z)+shift;
  candidate_box[i]=vertices[i];closest_triangle(vertices[i],candidate_tri[i],candidate_weights[i]);}
 for(int i=0;i<3;++i){candidate_box[8+i]=clamp(tri[i]-shift,-half_size,half_size)+shift;candidate_tri[8+i]=tri[i];candidate_weights[8+i]=vec3(0.0);candidate_weights[8+i][i]=1.0;}
 uint count=11u;
 for(int i=0;i<8;++i)for(int axis=0;axis<3;++axis)if((i&(1<<axis))==0)
  for(int edge=0;edge<3;++edge)edge_candidate(count++,vertices[i],vertices[i|(1<<axis)],edge);
 float closest=3.402823e38;
 for(uint i=0u;i<count;++i)closest=min(closest,safe_length(candidate_box[i]-candidate_tri[i]));
 if(overlap&&closest>epsilon*8.0){contact_error|=2048u;return;}
 if(!overlap&&closest>margin)return;
 uint accepted=0u;
 for(uint i=0u;i<count;++i){vec3 delta=candidate_box[i]-candidate_tri[i];float distance=safe_length(delta);
  if(distance>closest+epsilon*8.0)continue;vec3 local=candidate_box[i]-shift;uint feature=0u;
  for(int k=0;k<3;++k){if(abs(local[k]+half_size[k])<=epsilon*16.0)feature|=1u<<(2*k);if(abs(local[k]-half_size[k])<=epsilon*16.0)feature|=2u<<(2*k);}
  if(feature==0u)continue;bool duplicate=false;
  for(uint j=0u;j<accepted;++j){vec3 d=accepted_local[j]-local;if(dot(d,d)<=epsilon*epsilon*256.0)duplicate=true;}
  if(duplicate)continue;
  accepted_local[accepted]=local;accepted_weights[accepted]=candidate_weights[i];accepted_feature[accepted]=feature;
  accepted_normal[accepted]=overlap||distance<=epsilon?sat_normal:delta/distance;selected[accepted]=false;++accepted;
 }
 if(accepted==0u){contact_error|=2048u;return;}
 // Match the CPU's feature order and farthest-point coverage for manifolds >4.
 uint first=0u;for(uint i=1u;i<accepted;++i)if(feature_before(i,first))first=i;
 for(uint slot=0u;slot<min(4u,accepted);++slot){uint pick=first;
  if(slot>0u){bool found=false;float coverage=-1.0;
   for(uint i=0u;i<accepted;++i){if(selected[i])continue;float nearest=3.402823e38;
    for(uint j=0u;j<accepted;++j)if(selected[j]){vec3 d=accepted_local[i]-accepted_local[j];nearest=min(nearest,dot(d,d));}
    // FP32 roundoff must not turn geometrically tied coverage into a different
    // feature choice at different scales or on a backend with fused arithmetic.
    float tie=1e-5*max(nearest,coverage);
    if(!found||(accepted<=4u?feature_before(i,pick):(nearest>coverage+tie||(abs(nearest-coverage)<=tie&&feature_before(i,pick))))){found=true;pick=i;coverage=nearest;}
   }
  }
  selected[pick]=true;vec3 weights=accepted_weights[pick],local=accepted_local[pick];
  contact_local[slot]=local;contact_weights[slot]=weights;contact_feature[slot]=accepted_feature[pick];
  contact_normals[slot]=rotate(orientation,accepted_normal[pick]);
  vec3 surface_local=tri[0]*weights.x+tri[1]*weights.y+tri[2]*weights.z;
  contact_surface[slot]=center+rotate(orientation,surface_local);
  contact_gap[slot]=overlap?sat_gap:dot(local-surface_local,accepted_normal[pick]);
  ++contact_count;
 }
}
void collide_pair(uint pair_index){
 contact_count=0u;contact_error=0u;sphere_radius=0.0;
 uvec4 pair=pairs[pair_index].data;
 if(pair.x>=pair.y||pair.y>=counters[0].data.x||pair.z!=0u||pair.w!=0u){contact_error=4u;return;}
 uvec4 a=proxies[pair.x].data,b=proxies[pair.y].data;
 if((a.x&~259u)!=0u||(b.x&~259u)!=0u){contact_error=256u;return;}
 uint ka=a.x&255u,kb=b.x&255u;
 if(!((ka<=1u&&kb==2u)||(kb<=1u&&ka==2u))){contact_error=1024u;return;}
 rigid_proxy=ka==2u?pair.y:pair.x;triangle_proxy=ka==2u?pair.x:pair.y;
 uvec4 rigid=proxies[rigid_proxy].data,face=proxies[triangle_proxy].data;
 if(rigid.y>=counters[0].data.w||any(greaterThanEqual(face.yzw,uvec3(counters[0].data.w)))){contact_error=4u;return;}
 if(face.y==face.z||face.y==face.w||face.z==face.w){contact_error=256u;return;}
 center=uintBitsToFloat(state[rigid.y].data.xyz);orientation=uintBitsToFloat(state[settings[0].data.y+rigid.y].data);
 vec4 g=uintBitsToFloat(geometry[rigid_proxy].data),tg=uintBitsToFloat(geometry[triangle_proxy].data);
 bool box=(rigid.x&255u)==1u;
 if(!bounded3(center)||!finite3(orientation.xyz)||!finite_scalar(orientation.w)||abs(dot(orientation,orientation)-1.0)>1e-4||
    !bounded3(g.xyz)||g.x<=0.0||(box&&(g.y<=0.0||g.z<=0.0))||!finite_scalar(g.w)||g.w<0.0||g.w>1048576.0||!finite_scalar(tg.w)||tg.w<0.0||tg.w>1048576.0){contact_error=32u;return;}
 half_size=g.xyz;float margin=g.w+tg.w;
 for(int i=0;i<3;++i){vec3 vertex=uintBitsToFloat(state[face[i+1]].data.xyz);if(!bounded3(vertex)){contact_error=32u;return;}tri[i]=vertex-center;}
 if(box)box_triangle(margin);
 else{
  sphere_radius=g.x;vec3 point,weights;closest_triangle(vec3(0.0),point,weights);float distance=safe_length(point);
  if(distance>sphere_radius+margin)return;
  vec3 normal=distance>1e-7?-point/distance:cross(tri[1]-tri[0],tri[2]-tri[0]);float len=safe_length(normal);
  if(len<1e-7){contact_error=2048u;return;}normal/=len;
  contact_count=1u;contact_local[0]=unrotate(orientation,-normal*sphere_radius);contact_surface[0]=center+point;
  contact_weights[0]=weights;contact_normals[0]=normal;contact_gap[0]=distance-sphere_radius;contact_feature[0]=0u;
 }
 for(uint i=0u;i<contact_count;++i)if(!finite3(contact_local[i])||!finite3(contact_surface[i])||!finite3(contact_weights[i])||!finite3(contact_normals[i])||!finite_scalar(contact_gap[i]))contact_error|=2048u;
}
@end

@cs surface_narrow_prepare_cs
@include_block surface_narrow_types
layout(binding=0) buffer surface_narrow_prepare_meta {SurfaceNarrowRecord counters[];};
layout(binding=1) buffer surface_narrow_prepare_control {SurfaceNarrowRecord control[];};
layout(binding=2) buffer surface_narrow_prepare_diagnostics {SurfaceNarrowRecord diagnostics[];};
layout(binding=7) readonly buffer surface_narrow_prepare_settings {SurfaceNarrowRecord settings[];};
layout(local_size_x=32) in;
void main() {
    if(gl_GlobalInvocationID.x!=0u) return;
    if(counters[0].data.x>settings[0].data.x || counters[0].data.w>settings[0].data.y || counters[0].data.y>settings[0].data.z) counters[0].data.z|=1u;
    control[0].data=uvec4(counters[0].data.y,0u,counters[0].data.z,0u);
    diagnostics[0].data=uvec4(0u,settings[0].data.w,0u,counters[0].data.y);
}
@end
@program surface_narrow_prepare surface_narrow_prepare_cs
@cs surface_narrow_count_cs
@include_block surface_narrow_geometry
layout(binding=5) buffer surface_narrow_count_output {SurfaceNarrowRecord counts[];};
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x;if(i>=settings[0].data.z) return;
    uvec4 result=uvec4(0u);
    if(i<counters[0].data.y && counters[0].data.z==0u) {collide_pair(i);result.z=contact_error==0u?contact_count:0u;result.w=contact_error;}
    counts[i].data=result;
}
@end
@program surface_narrow_count surface_narrow_count_cs
@cs surface_narrow_reduce_cs
@include_block surface_narrow_types
layout(binding=0) buffer surface_narrow_reduce_input {SurfaceNarrowRecord source[];};
layout(binding=1) buffer surface_narrow_reduce_output {SurfaceNarrowRecord destination[];};
layout(binding=7) readonly buffer surface_narrow_reduce_settings {SurfaceNarrowRecord settings[];};
layout(local_size_x=128) in;
shared uint flags[128];
void main() {
    uint i=gl_GlobalInvocationID.x,lane=gl_LocalInvocationID.x;
    flags[lane]=i<settings[0].data.x?source[i].data.w:0u;barrier();
    for(uint stride=64u;stride>0u;stride>>=1u) {if(lane<stride) flags[lane]|=flags[lane+stride];barrier();}
    if(lane==0u) destination[gl_WorkGroupID.x].data=uvec4(0u,0u,0u,flags[0]);
}
@end
@program surface_narrow_reduce surface_narrow_reduce_cs
@cs surface_narrow_fold_cs
@include_block surface_narrow_types
layout(binding=0) buffer surface_narrow_fold_error {SurfaceNarrowRecord root[];};
layout(binding=1) buffer surface_narrow_fold_control {SurfaceNarrowRecord control[];};
layout(local_size_x=32) in;
void main() {if(gl_GlobalInvocationID.x==0u) control[0].data.z|=root[0].data.w;}
@end
@program surface_narrow_fold surface_narrow_fold_cs
@cs surface_narrow_finish_cs
@include_block surface_narrow_types
layout(binding=0) buffer surface_narrow_finish_meta {SurfaceNarrowRecord counters[];};
layout(binding=1) buffer surface_narrow_finish_control {SurfaceNarrowRecord control[];};
layout(binding=2) buffer surface_narrow_finish_diagnostics {SurfaceNarrowRecord diagnostics[];};
layout(binding=7) readonly buffer surface_narrow_finish_settings {SurfaceNarrowRecord settings[];};
layout(local_size_x=32) in;
void main() {
    if(gl_GlobalInvocationID.x!=0u) return;
    uint error=counters[0].data.z|control[0].data.z;
    diagnostics[0].data.x=error==0u?control[0].data.y:0u;
    if(error==0u && control[0].data.y>settings[0].data.w) error|=512u;
    counters[0].data.z=error;diagnostics[0].data.z=error;
    if(error!=0u) control[0].data.y=0u;
}
@end
@program surface_narrow_finish surface_narrow_finish_cs
@cs surface_narrow_offsets_cs
@include_block surface_narrow_types
layout(binding=0) buffer surface_narrow_offsets_input {SurfaceNarrowRecord offsets[];};
layout(binding=1) buffer surface_narrow_offsets_counts {SurfaceNarrowRecord counts[];};
layout(binding=7) readonly buffer surface_narrow_offsets_settings {SurfaceNarrowRecord settings[];};
layout(local_size_x=128) in;
void main() {uint i=gl_GlobalInvocationID.x;if(i<settings[0].data.z) counts[i].data.x=offsets[i].data.x;}
@end
@program surface_narrow_offsets surface_narrow_offsets_cs
@cs surface_narrow_scatter_cs
@include_block surface_narrow_geometry
layout(binding=5) buffer surface_narrow_scatter_offsets {SurfaceNarrowRecord offsets[];};
layout(binding=6) buffer surface_narrow_scatter_contacts {SurfaceNarrowRecord contacts[];};
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x;
    if(i>=settings[0].data.z || i>=counters[0].data.y || counters[0].data.z!=0u) return;
    collide_pair(i);uvec2 pair=pairs[i].data.xy;uint address=offsets[i].data.x;
    // A count/scatter disagreement must never write outside the reserved range.
    // Re-reduce these flags before publishing the contact count.
    if(contact_error!=0u || contact_count!=offsets[i].data.z) {offsets[i].data.w|=contact_error|4096u;return;}
    for(uint j=0u;j<contact_count;++j) {
        uint dest=6u*(address+j),mask=0u;
        for(uint k=0u;k<3u;++k)if(contact_weights[j][k]>1e-6)mask|=1u<<k;
        contacts[dest].data=uvec4(rigid_proxy,triangle_proxy,contact_feature[j],mask);
        contacts[dest+1u].data=uvec4(proxies[rigid_proxy].data.y,proxies[triangle_proxy].data.yzw);
        contacts[dest+2u].data=floatBitsToUint(vec4(contact_weights[j],contact_gap[j]));
        contacts[dest+3u].data=floatBitsToUint(vec4(contact_normals[j],sphere_radius));
        contacts[dest+4u].data=uvec4(floatBitsToUint(contact_local[j]),1u);
        contacts[dest+5u].data=uvec4(floatBitsToUint(contact_surface[j]),0u);
    }
}
@end
@program surface_narrow_scatter surface_narrow_scatter_cs
@cs surface_narrow_publish_cs
@include_block surface_narrow_types
layout(binding=0) buffer surface_narrow_publish_meta {SurfaceNarrowRecord counters[];};
layout(binding=1) buffer surface_narrow_publish_control {SurfaceNarrowRecord control[];};
layout(binding=2) buffer surface_narrow_publish_error {SurfaceNarrowRecord root[];};
layout(binding=3) buffer surface_narrow_publish_diagnostics {SurfaceNarrowRecord diagnostics[];};
layout(local_size_x=32) in;
void main() {
    if(gl_GlobalInvocationID.x!=0u) return;
    counters[0].data.z|=root[0].data.w;
    diagnostics[0].data.z=counters[0].data.z;
    if((root[0].data.w&4096u)!=0u) diagnostics[0].data.x=0u;
    counters[0].data.y=counters[0].data.z==0u?control[0].data.y:0u;
}
@end
@program surface_narrow_publish surface_narrow_publish_cs
