@block surface_motion_types
struct SurfaceMotionRecord {uvec4 data;};
struct SurfaceMotionAtomic {uint count;uint valid;uint flags;uint reserved_word;};
bool finite3(vec3 v){return all(lessThanEqual(floatBitsToUint(v)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)));}
bool finite1(float v){return (floatBitsToUint(v)&0x7fffffffu)<=0x7f7fffffu;}
@end
@cs surface_motion_prepare_cs
@include_block surface_motion_types
layout(binding=0) buffer smp_metadata {SurfaceMotionRecord metadata[];};
layout(binding=1) buffer smp_control {SurfaceMotionRecord control[];};
layout(binding=2) buffer smp_errors {SurfaceMotionRecord errors[];};
layout(binding=3) buffer smp_contacts {SurfaceMotionRecord contacts[];};
layout(binding=4) buffer smp_current {SurfaceMotionRecord current[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 m=metadata[0].data;uint e=m.z;
 if(m.y>uint(contacts.length())/6u||m.w>uint(current.length())/2u)e|=1u;
 control[0].data=uvec4(m.y,m.w,e,0);errors[0].data=uvec4(0,0,e,0);}
@end
@program surface_motion_prepare surface_motion_prepare_cs
@cs surface_motion_evaluate_cs
@include_block surface_motion_types
layout(binding=0) buffer sme_contacts {SurfaceMotionRecord contacts[];};
layout(binding=1) buffer sme_current {SurfaceMotionRecord current[];};
layout(binding=2) buffer sme_motion {SurfaceMotionRecord motion[];};
layout(binding=3) buffer sme_control {SurfaceMotionRecord control[];};
layout(binding=4) buffer sme_errors {SurfaceMotionAtomic errors[];};
layout(binding=5) buffer sme_output {SurfaceMotionRecord result[];};
layout(local_size_x=128) in;
vec3 spin(vec3 p[3],vec3 v[3]) {
 vec3 edges[3],dv[3];float scale=0.0;
 for(int a=0;a<3;a++){int b=(a+1)%3;edges[a]=p[b]-p[a];dv[a]=v[b]-v[a];scale=max(scale,max(abs(edges[a].x),max(abs(edges[a].y),abs(edges[a].z))));}
 if(scale==0.0)return vec3(0);
 for(int a=0;a<3;a++){edges[a]/=scale;dv[a]/=scale;}
 int longest=0;for(int a=1;a<3;a++)if(dot(edges[a],edges[a])>dot(edges[longest],edges[longest]))longest=a;
 vec3 area=cross(edges[0],edges[1]);float area2=dot(area,area);if(area2==0.0)return vec3(0);
 vec3 u=normalize(edges[longest]),n=area/sqrt(area2),tangent=normalize(cross(n,u));
 float a=0.0,b=0.0,c=0.0,r1=0.0,r2=0.0,r3=0.0;
 for(int k=0;k<3;k++){float x=dot(edges[k],u),y=dot(edges[k],tangent),z=dot(dv[k],n);
  a+=y*y;b+=x*x;c+=x*y;r1+=y*z;r2-=x*z;r3+=x*dot(dv[k],tangent)-y*dot(dv[k],u);}
 // The planar covariance determinant equals three times the squared edge
 // cross product. Computing it geometrically avoids cancellation on thin faces.
 float det=3.0*area2;if(det<(a+b)*(a+b)*1e-12)return vec3(0);
 return u*((b*r1+c*r2)/det)+tangent*((c*r1+a*r2)/det)+n*(r3/(a+b));
}
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(result.length())/2u)return;result[2u*i].data=uvec4(0);result[2u*i+1u].data=uvec4(0);
 uvec4 c=control[0].data;if(i>=c.x||c.z!=0u)return;uvec3 ids=contacts[6u*i+1u].data.yzw;
 vec3 weights=uintBitsToFloat(contacts[6u*i+2u].data.xyz);
 if(any(greaterThanEqual(ids,uvec3(c.y)))||contacts[6u*i+4u].data.w!=1u||!finite3(weights)||any(lessThan(weights,vec3(0)))||abs(dot(weights,vec3(1))-1.0)>1e-4){atomicOr(errors[0].flags,4194304u);return;}
 vec3 p[3],v[3],velocity=vec3(0);float response=0.0;
 for(int k=0;k<3;k++){p[k]=uintBitsToFloat(current[ids[k]].data.xyz);vec4 m=uintBitsToFloat(motion[ids[k]].data);v[k]=m.xyz;
  if(!finite3(p[k])||!finite3(v[k])||!finite1(m.w)||m.w<0.0){atomicOr(errors[0].flags,4194304u);return;}
  velocity+=weights[k]*v[k];response+=weights[k]*weights[k]*m.w;}
 vec3 omega=spin(p,v);if(!finite3(omega)||!finite3(velocity)||!finite1(response)){atomicOr(errors[0].flags,4194304u);return;}
 result[2u*i].data=floatBitsToUint(vec4(velocity,response));result[2u*i+1u].data=floatBitsToUint(vec4(omega,0));}
@end
@program surface_motion_evaluate surface_motion_evaluate_cs
@cs surface_motion_finish_cs
@include_block surface_motion_types
layout(binding=0) buffer smf_metadata {SurfaceMotionRecord metadata[];};
layout(binding=1) buffer smf_control {SurfaceMotionRecord control[];};
layout(binding=2) buffer smf_errors {SurfaceMotionRecord errors[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uint e=metadata[0].data.z|errors[0].data.z|control[0].data.z;metadata[0].data.z=e;if(e!=0u)metadata[0].data.y=0u;}
@end
@program surface_motion_finish surface_motion_finish_cs
