@block integration_types
struct IntegrationRecord {uvec4 data;};
@end
@block integration_math
bool finite_float(float x) {return (floatBitsToUint(x)&0x7f800000u)!=0x7f800000u;}
bool bounded_float(float x,float limit) {return (floatBitsToUint(x)&0x7fffffffu)<=floatBitsToUint(limit);}
bool positive_float(float x,float lower,float upper) {uint b=floatBitsToUint(x);return b>=floatBitsToUint(lower) && b<=floatBitsToUint(upper);}
bool bounded3(vec3 v,float limit) {return bounded_float(v.x,limit)&&bounded_float(v.y,limit)&&bounded_float(v.z,limit);}
float norm3(vec3 v) {float m=max(abs(v.x),max(abs(v.y),abs(v.z)));return m>=uintBitsToFloat(0x00800000u)?m*sqrt(dot(v/m,v/m)):0.0;}
bool quaternion(uvec4 bits,out vec4 q) {
    q=uintBitsToFloat(bits);for(int k=0;k<4;++k) if(!finite_float(q[k])) return false;
    float m=max(max(abs(q.x),abs(q.y)),max(abs(q.z),abs(q.w)));
    if(m<uintBitsToFloat(0x00800000u)) return false;q/=m;q/=sqrt(dot(q,q));return true;
}
mat3 rotation(vec4 q) {
    return mat3(vec3(1.0-2.0*(q.y*q.y+q.z*q.z),2.0*(q.x*q.y+q.z*q.w),2.0*(q.x*q.z-q.y*q.w)),
        vec3(2.0*(q.x*q.y-q.z*q.w),1.0-2.0*(q.x*q.x+q.z*q.z),2.0*(q.y*q.z+q.x*q.w)),
        vec3(2.0*(q.x*q.z+q.y*q.w),2.0*(q.y*q.z-q.x*q.w),1.0-2.0*(q.x*q.x+q.y*q.y)));
}
vec4 cayley(vec4 q,vec3 da) {vec4 n=vec4(q.xyz+0.5*(q.w*da+cross(da,q.xyz)),q.w-0.5*dot(da,q.xyz));return n/sqrt(dot(n,n));}
vec3 rotation_error(vec4 a,vec4 b) {
    if(all(equal(a,b))||all(equal(a,-b))) return vec3(0.0);
    return (dot(a,b)<0.0?-2.0:2.0)*vec3((a.x*b.w-a.w*b.x)+(a.z*b.y-a.y*b.z),
        (a.y*b.w-a.w*b.y)+(a.x*b.z-a.z*b.x),(a.z*b.w-a.w*b.z)+(a.y*b.x-a.x*b.y));
}
vec3 apply_inertia(vec3 principal,vec4 q,vec3 v,bool inverse) {
    mat3 r=rotation(q);vec3 local=transpose(r)*v;return r*(inverse?local/principal:local*principal);
}
bool settings_valid(vec4 step,vec4 limits) {
    return positive_float(step.x,exp2(-20.0),1.0)&&bounded3(step.yzw,exp2(20.0))&&
        positive_float(limits.x,exp2(-20.0),0.5)&&positive_float(limits.y,exp2(-30.0),0.001)&&
        positive_float(limits.z,exp2(-20.0),exp2(20.0))&&positive_float(limits.w,exp2(-20.0),exp2(20.0));
}
bool dynamic_properties(vec4 p) {for(int k=0;k<4;++k) if(!positive_float(p[k],exp2(-20.0),exp2(20.0))) return false;return true;}
@end
@cs integration_predict_cs
@include_block integration_types
@include_block integration_math
layout(binding=0) buffer integration_current {IntegrationRecord current_pose[];};
layout(binding=1) buffer integration_velocity {IntegrationRecord velocity[];};
layout(binding=2) buffer integration_properties {IntegrationRecord properties[];};
layout(binding=3) buffer integration_settings {IntegrationRecord settings[];};
layout(binding=4) buffer integration_meta {IntegrationRecord counters[];};
layout(binding=5) buffer integration_working {IntegrationRecord working_pose[];};
layout(binding=6) buffer integration_target {IntegrationRecord target_pose[];};
layout(binding=7) buffer integration_diagnostics {IntegrationRecord diagnostics[];};
layout(local_size_x=128) in;
float jacobian[12];
// Dimensionless Euler midpoint solve in body coordinates. The Jacobian is
// nonsymmetric, so use partial pivoting instead of the primal SPD factorisation.
bool predict(vec3 inertia,vec4 q,vec3 omega,float dt,vec4 limits,out vec3 da,out float residual,out float travel) {
    mat3 r=rotation(q);vec3 initial=(transpose(r)*omega)*dt,end=initial,mid=initial;
    travel=norm3(initial);residual=0.0;da=vec3(0.0);
    if(travel>limits.x) return false;
    bool converged=false;
    for(int iteration=0;iteration<9;++iteration) {
        mid=(initial+end)*0.5;residual=0.0;
        for(int i=0;i<3;++i) {
            int j=(i+1)%3,k=(i+2)%3;float f=(inertia[k]-inertia[j])/inertia[i];
            float error=end[i]-initial[i]+f*mid[j]*mid[k];
            residual=max(residual,abs(error));
            jacobian[i*4+i]=1.0;jacobian[i*4+j]=f*mid[k]*0.5;jacobian[i*4+k]=f*mid[j]*0.5;jacobian[i*4+3]=-error;
        }
        if(residual<=limits.y) {converged=true;break;}
        if(iteration==8) break;
        for(int col=0;col<3;++col) {
            int pivot=col;for(int row=col+1;row<3;++row) if(abs(jacobian[row*4+col])>abs(jacobian[pivot*4+col])) pivot=row;
            float diagonal=jacobian[pivot*4+col];
            if(!bounded_float(diagonal,exp2(60.0))||abs(diagonal)<exp2(-30.0)) return false;
            for(int k=col;k<4;++k) {float t=jacobian[col*4+k];jacobian[col*4+k]=jacobian[pivot*4+k];jacobian[pivot*4+k]=t;}
            for(int row=col+1;row<3;++row) {
                float f=jacobian[row*4+col]/jacobian[col*4+col];
                for(int k=col;k<4;++k) {jacobian[row*4+k]-=f*jacobian[col*4+k];if(!bounded_float(jacobian[row*4+k],exp2(60.0))) return false;}
            }
        }
        vec3 correction=vec3(0.0);
        for(int row=2;row>=0;--row) {
            float v=jacobian[row*4+3];for(int k=row+1;k<3;++k) v-=jacobian[row*4+k]*correction[k];
            correction[row]=v/jacobian[row*4+row];end[row]+=correction[row];
        }
        if(!bounded3(end,2.0)) return false;
    }
    travel=norm3(mid);da=r*mid;
    return converged && bounded3(da,1.0) && travel<=limits.x;
}
uint body_predict(uint i,uint capacity,vec4 step,vec4 limits) {
    uint mode=velocity[i].data.w;vec4 props=uintBitsToFloat(properties[i].data);
    if(mode>2u || (mode==1u?!dynamic_properties(props):(properties[i].data.x&0x7fffffffu)!=0u)) return 8192u;
    if(mode==0u) return 0u;
    vec3 p=uintBitsToFloat(current_pose[i].data.xyz),v=uintBitsToFloat(velocity[i].data.xyz),w=uintBitsToFloat(velocity[capacity+i].data.xyz);
    vec4 q;if(!bounded3(p,exp2(30.0))||!bounded3(v,limits.z)||!bounded3(w,limits.w)||!quaternion(current_pose[capacity+i].data,q)) return 8192u;
    if(norm3(v)>limits.z || norm3(w)>limits.w) return 8192u;
    vec3 da=w*step.x;float residual=0.0,travel=norm3(da);
    if(mode==1u) {
        if(!predict(props.yzw,q,w,step.x,limits,da,residual,travel)) {diagnostics[i].data.xy=floatBitsToUint(vec2(residual,travel));return 131072u;}
    } else if(travel>limits.x) return 131072u;
    diagnostics[i].data.xy=floatBitsToUint(vec2(residual,travel));
    vec3 inertial=p+v*step.x,warm=inertial;
    if(mode==1u) {
        vec3 previous=uintBitsToFloat(velocity[2u*capacity+i].data.xyz);
        if(!bounded3(previous,limits.z)) return 8192u;
        vec3 gravity=step.yzw;float gscale=max(abs(gravity.x),max(abs(gravity.y),abs(gravity.z))),weight=0.0;
        if(gscale>=exp2(-20.0)) {vec3 unit_g=gravity/gscale;weight=clamp(dot((v-previous)/step.x,unit_g)/(gscale*dot(unit_g,unit_g)),0.0,1.0);}
        inertial+=gravity*(step.x*step.x);warm+=gravity*(weight*step.x*step.x);
    }
    if(!bounded3(inertial,exp2(30.0))||!bounded3(warm,exp2(30.0))) return 8192u;
    uvec4 next=current_pose[capacity+i].data;if(any(notEqual(da,vec3(0.0)))) next=floatBitsToUint(cayley(q,da));
    target_pose[i].data=uvec4(floatBitsToUint(inertial),current_pose[i].data.w);
    working_pose[i].data=uvec4(floatBitsToUint(warm),current_pose[i].data.w);
    target_pose[capacity+i].data=next;working_pose[capacity+i].data=next;return 0u;
}
void main() {
    uint capacity=uint(current_pose.length())/2u,i=gl_GlobalInvocationID.x;if(i>=capacity) return;
    working_pose[i].data=current_pose[i].data;working_pose[capacity+i].data=current_pose[capacity+i].data;
    target_pose[i].data=current_pose[i].data;target_pose[capacity+i].data=current_pose[capacity+i].data;diagnostics[i].data=uvec4(0u);
    vec4 step=uintBitsToFloat(settings[0].data),limits=uintBitsToFloat(settings[1].data);uint error=counters[0].data.z;
    if(counters[0].data.x>capacity) error|=1u;if(!settings_valid(step,limits)) error|=8192u;
    if(error==0u && i<counters[0].data.x) error=body_predict(i,capacity,step,limits);diagnostics[i].data.w=error;
}
@end
@program integration_predict integration_predict_cs
@cs integration_finish_cs
@include_block integration_types
@include_block integration_math
layout(binding=0) buffer finish_initial {IntegrationRecord initial_pose[];};
layout(binding=1) buffer finish_working {IntegrationRecord working_pose[];};
layout(binding=2) buffer finish_target {IntegrationRecord target_pose[];};
layout(binding=3) buffer finish_velocity {IntegrationRecord velocity[];};
layout(binding=4) buffer finish_properties {IntegrationRecord properties[];};
layout(binding=5) buffer finish_settings {IntegrationRecord settings[];};
layout(binding=6) buffer finish_output {IntegrationRecord proposed_velocity[];};
layout(binding=7) buffer finish_diagnostics {IntegrationRecord diagnostics[];};
layout(local_size_x=128) in;
uint body_finish(uint i,uint capacity) {
    uint mode=velocity[i].data.w;if(mode!=1u) return mode<=2u?0u:8192u;
    vec4 step=uintBitsToFloat(settings[0].data),limits=uintBitsToFloat(settings[1].data),props=uintBitsToFloat(properties[i].data);
    if(!settings_valid(step,limits)||!dynamic_properties(props)) return 8192u;
    vec3 initial=uintBitsToFloat(initial_pose[i].data.xyz),solved=uintBitsToFloat(working_pose[i].data.xyz),omega=uintBitsToFloat(velocity[capacity+i].data.xyz);
    vec4 q0,q,qi;
    if(!bounded3(initial,exp2(30.0))||!bounded3(solved,exp2(30.0))||!bounded3(omega,limits.w)||
        !quaternion(initial_pose[capacity+i].data,q0)||!quaternion(working_pose[capacity+i].data,q)||!quaternion(target_pose[capacity+i].data,qi)) return 8192u;
    vec3 target=uintBitsToFloat(target_pose[i].data.xyz),prior=uintBitsToFloat(velocity[i].data.xyz);
    if(!bounded3(target,exp2(30.0))||!bounded3(prior,limits.z)) return 8192u;
    vec3 v=prior+step.yzw*step.x+(solved-target)/step.x;
    vec3 momentum=apply_inertia(props.yzw,q0,omega,false)+apply_inertia(props.yzw,qi,rotation_error(q,qi)/step.x,false);
    vec3 w=apply_inertia(props.yzw,q,momentum,true);
    if(!bounded3(v,limits.z)||!bounded3(w,limits.w)||norm3(v)>limits.z||norm3(w)>limits.w) return 32768u;
    proposed_velocity[i].data=uvec4(floatBitsToUint(v),velocity[i].data.w);
    proposed_velocity[capacity+i].data=uvec4(floatBitsToUint(w),velocity[capacity+i].data.w);
    proposed_velocity[2u*capacity+i].data=uvec4(velocity[i].data.xyz,velocity[2u*capacity+i].data.w);
    diagnostics[i].data.z=floatBitsToUint(norm3(w));return 0u;
}
void main() {
    uint capacity=uint(initial_pose.length())/2u,i=gl_GlobalInvocationID.x;if(i>=capacity) return;
    for(uint k=0u;k<3u;++k) proposed_velocity[k*capacity+i].data=velocity[k*capacity+i].data;
    uvec4 state=diagnostics[capacity].data;uint error=state.z;
    if(error==0u && i<state.x) error=body_finish(i,capacity);diagnostics[i].data.w=error;
}
@end
@program integration_finish integration_finish_cs
@cs integration_reduce_cs
@include_block integration_types
layout(binding=0) buffer integration_reduce_source {IntegrationRecord source[];};
layout(binding=1) buffer integration_reduce_destination {IntegrationRecord destination[];};
layout(binding=7) readonly buffer integration_reduce_settings {IntegrationRecord settings[];};
layout(local_size_x=128) in;
shared uint flags[128];
void main() {
    uint i=gl_GlobalInvocationID.x,lane=gl_LocalInvocationID.x;flags[lane]=i<settings[0].data.x?source[i].data.w:0u;barrier();
    for(uint stride=64u;stride>0u;stride>>=1u) {if(lane<stride) flags[lane]|=flags[lane+stride];barrier();}
    if(lane==0u) destination[gl_WorkGroupID.x].data=uvec4(0u,0u,0u,flags[0]);
}
@end
@program integration_reduce integration_reduce_cs
@cs integration_gate_cs
@include_block integration_types
layout(binding=0) buffer integration_gate_root {IntegrationRecord root[];};
layout(binding=1) buffer integration_gate_meta {IntegrationRecord counters[];};
layout(binding=2) buffer integration_gate_diagnostics {IntegrationRecord diagnostics[];};
layout(local_size_x=32) in;
void main() {if(gl_GlobalInvocationID.x!=0u) return;counters[0].data.z|=root[0].data.w;counters[0].data.y=counters[0].data.z==0u?counters[0].data.x:0u;diagnostics[diagnostics.length()-1].data=counters[0].data;}
@end
@program integration_gate integration_gate_cs
@cs integration_commit_cs
@include_block integration_types
layout(binding=0) buffer integration_commit_pose {IntegrationRecord current_pose[];};
layout(binding=1) buffer integration_commit_working {IntegrationRecord working_pose[];};
layout(binding=2) buffer integration_commit_velocity {IntegrationRecord velocity[];};
layout(binding=3) buffer integration_commit_proposed {IntegrationRecord proposed_velocity[];};
layout(binding=4) buffer integration_commit_meta {IntegrationRecord counters[];};
layout(local_size_x=128) in;
void main() {
    uint capacity=uint(current_pose.length())/2u,i=gl_GlobalInvocationID.x;if(i>=capacity || i>=counters[0].data.x || counters[0].data.z!=0u) return;
    current_pose[i].data=working_pose[i].data;current_pose[capacity+i].data=working_pose[capacity+i].data;
    for(uint k=0u;k<3u;++k) velocity[k*capacity+i].data=proposed_velocity[k*capacity+i].data;
}
@end
@program integration_commit integration_commit_cs
