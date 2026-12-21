@block primal_types
struct PrimalRecord {uvec4 data;};
@end
@block primal_evaluation
@include_block primal_types
layout(binding=0) buffer primal_current {PrimalRecord current_pose[];};
layout(binding=1) buffer primal_target {PrimalRecord target_pose[];};
layout(binding=2) buffer primal_properties {PrimalRecord properties[];};
layout(binding=3) buffer primal_forces {PrimalRecord forces[];};
layout(binding=4) buffer primal_step {PrimalRecord step_data[];};
layout(binding=5) buffer primal_metadata {PrimalRecord counters[];};
layout(binding=6) buffer primal_proposed {PrimalRecord proposed[];};
layout(binding=7) buffer primal_diagnostics {PrimalRecord diagnostics[];};
layout(local_size_x=128) in;
// Invocation-private arrays keep the six translational/angular coordinates in
// one block. No workgroup-local assumption or floating atomic accumulation.
float matrix_data[36],factor[36],gradient[6],scaled_rhs[6],scale_data[6],solution[6];
bool bounded(uint bits,uint limit) {return (bits&0x7fffffffu)<=limit;}
bool positive_range(uint bits,uint lower,uint upper) {return bits>=lower && bits<=upper;}
float safe_length(vec3 v) {float m=max(abs(v.x),max(abs(v.y),abs(v.z)));return m>=uintBitsToFloat(0x00800000u)?m*sqrt(dot(v/m,v/m)):0.0;}
bool unit_quaternion(uvec4 bits,out vec4 q) {
    for(int k=0;k<4;++k) if((bits[k]&0x7f800000u)==0x7f800000u) return false;
    q=uintBitsToFloat(bits);float m=max(max(abs(q.x),abs(q.y)),max(abs(q.z),abs(q.w)));
    if(m<uintBitsToFloat(0x00800000u)) return false;
    q/=m;q/=sqrt(dot(q,q));return true;
}
mat3 rotation(vec4 q) {
    return mat3(vec3(1.0-2.0*(q.y*q.y+q.z*q.z),2.0*(q.x*q.y+q.z*q.w),2.0*(q.x*q.z-q.y*q.w)),
        vec3(2.0*(q.x*q.y-q.z*q.w),1.0-2.0*(q.x*q.x+q.z*q.z),2.0*(q.y*q.z+q.x*q.w)),
        vec3(2.0*(q.x*q.z+q.y*q.w),2.0*(q.y*q.z-q.x*q.w),1.0-2.0*(q.x*q.x+q.y*q.y)));
}
vec3 angular_error(vec4 a,vec4 b) {
    // Preserve exact rest for identical or sign-equivalent orientations, even
    // when a backend contracts one side of a paired product into an FMA.
    if(all(equal(a,b)) || all(equal(a,-b))) return vec3(0.0);
    float s=dot(a,b)<0.0?-2.0:2.0;
    return s*vec3((a.x*b.w-a.w*b.x)+(a.z*b.y-a.y*b.z),
                  (a.y*b.w-a.w*b.y)+(a.x*b.z-a.z*b.x),
                  (a.z*b.w-a.w*b.z)+(a.y*b.x-a.x*b.y));
}
uint update_body(uint i,uint capacity,vec4 step_values) {
#ifdef STAGED_CONTACT_ARCS
    // Retain one rounded reciprocal root per diagonal. The tiled solver uses
    // these in both triangular passes and when undoing diagonal scaling.
    float inverse_pivot[6], inverse_scale[6];
#endif
    uvec4 props=properties[i].data;
    if((props.x&0x7fffffffu)==0u) return 0u; // Fixed/kinematic: preserve exact state.
#ifndef FUSED_VALIDATED_INPUTS
    for(int k=0;k<4;++k) if(!positive_range(props[k],0x35800000u,0x49800000u)) return 8192u; // 2^-20..2^20
#endif
    uvec4 cp=current_pose[i].data,tp=target_pose[i].data;
    for(int k=0;k<3;++k) if(!bounded(cp[k],0x4e800000u) || !bounded(tp[k],0x4e800000u)) return 8192u; // 2^30
    vec4 q,qi;
    if(!unit_quaternion(current_pose[capacity+i].data,q) || !unit_quaternion(target_pose[capacity+i].data,qi)) return 8192u;
#ifndef FUSED_VALIDATED_INPUTS
    for(int k=0;k<27;++k) if(!bounded(forces[uint(k/4)*capacity+i].data[k%4],0x5d800000u)) return 8192u; // 2^60
#endif
    for(int k=0;k<36;++k) {matrix_data[k]=0.0;factor[k]=0.0;}
    int element=0;
    for(int r=0;r<6;++r) for(int c=0;c<=r;++c) {
        float v=uintBitsToFloat(forces[uint(element/4)*capacity+i].data[element%4]);++element;
        matrix_data[r*6+c]=v;matrix_data[c*6+r]=v;
    }
    for(int k=0;k<6;++k) {int e=21+k;gradient[k]=uintBitsToFloat(forces[uint(e/4)*capacity+i].data[e%4]);}
    vec4 mass=uintBitsToFloat(props);float inv_dt=1.0/step_values.x,inv_dt2=inv_dt*inv_dt;
    mat3 r=rotation(qi),inertia=r*mat3(mass.y,0.0,0.0,0.0,mass.z,0.0,0.0,0.0,mass.w)*transpose(r)*inv_dt2;
    vec3 glinear=mass.x*inv_dt2*(uintBitsToFloat(cp.xyz)-uintBitsToFloat(tp.xyz));
    vec3 gangular=inertia*angular_error(q,qi);
    for(int row=0;row<3;++row) {
        matrix_data[row*6+row]+=mass.x*inv_dt2;gradient[row]+=glinear[row];gradient[row+3]+=gangular[row];
        for(int col=0;col<3;++col) matrix_data[(row+3)*6+col+3]+=inertia[col][row];
    }
    // Diagonal equilibration bounds the factorisation, with no hidden diagonal
    // damping. Reject unusable pivots instead of changing the physical block.
    for(int k=0;k<6;++k) {
        float diagonal=matrix_data[k*6+k];
        if(diagonal<=0.0) return 16384u;
        if(diagonal<uintBitsToFloat(0x26800000u) || diagonal>uintBitsToFloat(0x5f800000u)) return 8192u; // 2^-50..2^64
        scale_data[k]=sqrt(diagonal);
#ifdef STAGED_CONTACT_ARCS
        inverse_scale[k]=inversesqrt(diagonal);
        scaled_rhs[k]=-gradient[k]*inverse_scale[k];
#else
        scaled_rhs[k]=-gradient[k]/scale_data[k];
#endif
        if(abs(scaled_rhs[k])>uintBitsToFloat(0x53800000u)) return 8192u; // 2^40
    }
    // Translation and mixed entries are exact symmetric copies. Their two
    // scale products are identical, so one division supplies both entries.
    // The rotated inertia block is computed independently on each side.
    for(int row=0;row<6;++row) for(int col=0;col<6;++col) {
        if(col>=row || col>=3) {
            float v=matrix_data[row*6+col]/(scale_data[row]*scale_data[col]);
            if(abs(v)>1.00001) return 16384u;
            matrix_data[row*6+col]=v;
            if(row<3 && col>row) matrix_data[col*6+row]=v;
        }
    }
    for(int row=0;row<6;++row) for(int col=0;col<=row;++col) {
        float v=matrix_data[row*6+col];
        for(int k=0;k<col;++k) v-=factor[row*6+k]*factor[col*6+k];
        if(row==col) {
            if(v<0.00000095367431640625) return 16384u; // relative pivot >= 2^-20
            factor[row*6+col]=sqrt(v);
#ifdef STAGED_CONTACT_ARCS
            inverse_pivot[row]=inversesqrt(v);
#endif
        } else {
#ifdef STAGED_CONTACT_ARCS
            v*=inverse_pivot[col];
#else
            v/=factor[col*6+col];
#endif
            if(abs(v)>1.00001) return 16384u; // Necessary for a unit-diagonal SPD block.
            factor[row*6+col]=v;
        }
    }
    for(int row=0;row<6;++row) {
        float v=scaled_rhs[row];for(int k=0;k<row;++k) v-=factor[row*6+k]*solution[k];
#ifdef STAGED_CONTACT_ARCS
        solution[row]=v*inverse_pivot[row];
#else
        solution[row]=v/factor[row*6+row];
#endif
        if(abs(solution[row])>uintBitsToFloat(0x53800000u)) return 8192u;
    }
    for(int row=5;row>=0;--row) {
        float v=solution[row];for(int k=row+1;k<6;++k) v-=factor[k*6+row]*solution[k];
#ifdef STAGED_CONTACT_ARCS
        solution[row]=v*inverse_pivot[row];
#else
        solution[row]=v/factor[row*6+row];
#endif
        if(abs(solution[row])>uintBitsToFloat(0x53800000u)) return 8192u;
    }
    float residual=0.0,rhs_scale=1.0;
    for(int row=0;row<6;++row) {
        float v=-scaled_rhs[row];for(int col=0;col<6;++col) v+=matrix_data[row*6+col]*solution[col];
        residual=max(residual,abs(v));rhs_scale=max(rhs_scale,abs(scaled_rhs[row]));
    }
    residual/=rhs_scale;
#ifdef STAGED_CONTACT_ARCS
    vec3 dx=vec3(solution[0]*inverse_scale[0],solution[1]*inverse_scale[1],solution[2]*inverse_scale[2]);
    vec3 da=vec3(solution[3]*inverse_scale[3],solution[4]*inverse_scale[4],solution[5]*inverse_scale[5]);
#else
    vec3 dx=vec3(solution[0]/scale_data[0],solution[1]/scale_data[1],solution[2]/scale_data[2]);
    vec3 da=vec3(solution[3]/scale_data[3],solution[4]/scale_data[4],solution[5]/scale_data[5]);
#endif
    float linear=safe_length(dx),angular=safe_length(da);
    diagnostics[i].data.xyz=floatBitsToUint(vec3(residual,linear,angular));
    if(residual>step_values.w) return 65536u;
    if(linear>step_values.y || angular>step_values.z) return 32768u;
    proposed[i].data=uvec4(floatBitsToUint(uintBitsToFloat(cp.xyz)+dx),cp.w);
    if(any(notEqual(da,vec3(0.0)))) {
        vec4 next=vec4(q.xyz+0.5*(q.w*da+cross(da,q.xyz)),q.w-0.5*dot(da,q.xyz));
        next/=sqrt(dot(next,next));proposed[capacity+i].data=floatBitsToUint(next);
    }
    return 0u;
}
void propose_body(uint i,uint capacity) {
    if(i>=capacity) return;
    proposed[i].data=current_pose[i].data;proposed[capacity+i].data=current_pose[capacity+i].data;
    diagnostics[i].data=uvec4(0u);
    uint error=counters[0].data.z;uvec4 bits=step_data[0].data;
    if(counters[0].data.x>capacity) error|=1u;
    if(!positive_range(bits.x,0x35800000u,0x3f800000u) || !positive_range(bits.y,0x30800000u,0x49800000u) ||
       !positive_range(bits.z,0x30800000u,0x3f800000u) || !positive_range(bits.w,0x2b800000u,0x3c23d70au)) error|=8192u;
    if(error==0u && i<counters[0].data.x) error=update_body(i,capacity,uintBitsToFloat(bits));
    diagnostics[i].data.w=error;
}
@end
@cs rigid_propose_cs
@include_block primal_evaluation
void main(){
    if (step_data.length() > 1 && step_data[1].data.x == 0u) return;
    propose_body(gl_GlobalInvocationID.x,uint(current_pose.length())/2u);
}
@end
@program rigid_propose rigid_propose_cs
@cs rigid_reduce_cs
@include_block primal_types
layout(binding=0) buffer rigid_reduce_input {PrimalRecord source[];};
layout(binding=1) buffer rigid_reduce_output {PrimalRecord destination[];};
layout(binding=7) readonly buffer rigid_reduce_settings {PrimalRecord settings[];};
layout(local_size_x=128) in;
shared uint flags[128];
void main() {
    uint i=gl_GlobalInvocationID.x,lane=gl_LocalInvocationID.x;
    flags[lane]=i<settings[0].data.x?source[i].data.w:0u;barrier();
    for(uint stride=64u;stride>0u;stride>>=1u) {if(lane<stride) flags[lane]|=flags[lane+stride];barrier();}
    if(lane==0u) destination[gl_WorkGroupID.x].data=uvec4(0u,0u,0u,flags[0]);
}
@end
@program rigid_reduce rigid_reduce_cs
@cs rigid_publish_cs
@include_block primal_types
layout(binding=0) buffer rigid_publish_error {PrimalRecord root[];};
layout(binding=1) buffer rigid_publish_meta {PrimalRecord counters[];};
layout(local_size_x=128) in;
shared uint flags[128];
void main(){
 uint lane=gl_LocalInvocationID.x,error=0u;
 for(uint i=lane;i<uint(root.length());i+=128u)error|=root[i].data.w;
 flags[lane]=error;barrier();
 for(uint stride=64u;stride>0u;stride>>=1u){if(lane<stride)flags[lane]|=flags[lane+stride];barrier();}
 if(lane==0u){counters[0].data.z|=flags[0];counters[0].data.y=counters[0].data.z==0u?counters[0].data.x:0u;}
}
@end
@program rigid_publish rigid_publish_cs
@cs rigid_commit_cs
@include_block primal_types
layout(binding=0) buffer rigid_commit_input {PrimalRecord proposed[];};
layout(binding=1) buffer rigid_commit_output {PrimalRecord current_pose[];};
layout(binding=2) buffer rigid_commit_meta {PrimalRecord counters[];};
layout(binding=3) readonly buffer rigid_commit_step {PrimalRecord step_data[];};
layout(local_size_x=128) in;
void main() {
    uint capacity=uint(current_pose.length())/2u,i=gl_GlobalInvocationID.x;
    if (step_data.length() > 1 && step_data[1].data.x == 0u) return;
    if(i>=capacity || i>=counters[0].data.x || counters[0].data.z!=0u) return;
    current_pose[i].data=proposed[i].data;current_pose[capacity+i].data=proposed[capacity+i].data;
}
@end
@program rigid_commit rigid_commit_cs

// A complete small batch shares one workgroup. Each lane owns its proposals;
// the shared OR gate prevents every pose write if any lane reports a failure.
@cs rigid_small_cs
@include_block primal_evaluation
shared uint small_errors[128];
void main(){
 uint lane=gl_LocalInvocationID.x,capacity=uint(current_pose.length())/2u,active_count=counters[0].data.x,error=0u;
 for(uint i=lane;i<capacity;i+=128u){propose_body(i,capacity);error|=diagnostics[i].data.w;}
 small_errors[lane]=error;barrier();
 for(uint stride=64u;stride>0u;stride>>=1u){if(lane<stride)small_errors[lane]|=small_errors[lane+stride];barrier();}
 error=small_errors[0];
 if(lane==0u){counters[0].data.z|=error;counters[0].data.y=error==0u?active_count:0u;}
 if(error==0u)for(uint i=lane;i<min(active_count,capacity);i+=128u){current_pose[i].data=proposed[i].data;current_pose[capacity+i].data=proposed[capacity+i].data;}
}
@end
@program rigid_small rigid_small_cs
