// Box SAT/clipping adapted from third_party/avbd/collide.cpp.
// Copyright (c) 2026 Chris Giles
// Permission to use, copy, modify, distribute and sell this software
// and its documentation for any purpose is hereby granted without fee,
// provided that the above copyright notice appear in all copies.
// Chris Giles makes no representations about the suitability
// of this software for any purpose.
// It is provided "as is" without express or implied warranty.

@block narrow_types
struct NarrowRecord {uvec4 data;};
@end
@block narrow_geometry
@include_block narrow_types
layout(binding=0) buffer narrow_proxies {NarrowRecord proxies[];};
layout(binding=1) buffer narrow_geometry_input {NarrowRecord geometry[];};
layout(binding=2) buffer narrow_state {NarrowRecord state[];};
layout(binding=3) buffer narrow_pairs {NarrowRecord pairs[];};
layout(binding=4) buffer narrow_meta {NarrowRecord counters[];};
layout(binding=7) readonly buffer narrow_settings {NarrowRecord settings[];};
struct Body {vec3 center;vec3 half_size;mat3 axes;float radius;uint kind;};
// Invocation-private manifold scratch avoids aggregate function arguments in the pinned WGSL translator.
vec3 contact_a[8],contact_b[8];uint contact_feature[8];vec3 contact_normal;uint contact_count,contact_error;
struct Axis {vec3 normal;float separation;int axis_kind;int a;int b;bool valid;};
float maxabs(vec3 v) {return max(abs(v.x),max(abs(v.y),abs(v.z)));}
float safe_length(vec3 v) {float m=maxabs(v);return m>=uintBitsToFloat(0x00800000u)?m*sqrt(dot(v/m,v/m)):0.0;}
bool bounded(uint v) {return (v&0x7fffffffu)<=0x5d800000u;}
bool positive(uint v) {return bounded(v) && (v&0x80000000u)==0u && v!=0u;}
bool load_body(uint index,out Body body,inout uint error) {
    uvec4 p=proxies[index].data,g=geometry[index].data;
    body.kind=p.x&255u;
    if((p.x&~259u)!=0u) {error|=256u;return false;}
    if(body.kind>1u) error|=1024u;
    if(p.y>=counters[0].data.w) error|=4u;
    if(error!=0u) return false;
    uvec3 bits=state[p.y].data.xyz;
    for(int k=0;k<3;++k) if(!bounded(bits[k])) error|=32u;
    if(!positive(g.x) || (body.kind==1u && (!positive(g.y) || !positive(g.z)))) error|=32u;
    if(!bounded(g.w) || ((g.w&0x80000000u)!=0u && (g.w&0x7fffffffu)!=0u)) error|=32u;
    if(error!=0u) return false;
    body.center=uintBitsToFloat(bits);body.half_size=vec3(0.0);body.radius=uintBitsToFloat(g.x);body.axes=mat3(1.0);
    if(body.kind==1u) {
        uvec4 qb=state[settings[0].data.y+p.y].data;
        for(int k=0;k<4;++k) if((qb[k]&0x7f800000u)==0x7f800000u) error|=32u;
        if(error!=0u) return false;
        vec4 q=uintBitsToFloat(qb);
        float scale=max(max(abs(q.x),abs(q.y)),max(abs(q.z),abs(q.w)));
        if(scale<uintBitsToFloat(0x00800000u)) {error|=32u;return false;}
        q/=scale;q/=sqrt(dot(q,q));
        body.axes=mat3(vec3(1.0-2.0*(q.y*q.y+q.z*q.z),2.0*(q.x*q.y+q.z*q.w),2.0*(q.x*q.z-q.y*q.w)),
            vec3(2.0*(q.x*q.y-q.z*q.w),1.0-2.0*(q.x*q.x+q.z*q.z),2.0*(q.y*q.z+q.x*q.w)),
            vec3(2.0*(q.x*q.z+q.y*q.w),2.0*(q.y*q.z-q.x*q.w),1.0-2.0*(q.x*q.x+q.y*q.y)));
        body.half_size=uintBitsToFloat(g.xyz);
    }
    return true;
}
void add_contact(vec3 a,vec3 b,uint feature) {
    vec3 midpoint=a*0.5+b*0.5;
    for(uint i=0u;i<contact_count;++i) {vec3 d=midpoint-(contact_a[i]*0.5+contact_b[i]*0.5);if(dot(d,d)<1e-6) return;}
    if(contact_count==8u) {contact_error|=2048u;return;}
    uint i=contact_count++;contact_a[i]=a;contact_b[i]=b;contact_feature[i]=feature;
}
vec3 support_point(Body b,vec3 direction) {
    vec3 point=b.center;
    for(int k=0;k<3;++k) point+=b.axes[k]*b.half_size[k]*(dot(direction,b.axes[k])>=0.0?1.0:-1.0);
    return point;
}
bool test_axis(Body a,Body b,vec3 delta,vec3 axis,int axis_kind,int ai,int bi,inout Axis best) {
    float len2=dot(axis,axis);if(len2<1e-6) return true;
    vec3 n=axis/sqrt(len2);if(dot(n,delta)<0.0) n=-n;
    float ra=dot(a.half_size,abs(transpose(a.axes)*n)),rb=dot(b.half_size,abs(transpose(b.axes)*n));
    float separation=abs(dot(delta,n))-(ra+rb);
    if(separation>0.0) return false;
    if(!best.valid || separation>best.separation) {best.valid=true;best.normal=n;best.separation=separation;best.axis_kind=axis_kind;best.a=ai;best.b=bi;}
    return true;
}
void support_edge(Body b,int axis,vec3 direction,out vec3 a,out vec3 c) {
    int u=(axis+1)%3,v=(axis+2)%3;
    vec3 center=b.center+b.axes[u]*b.half_size[u]*(dot(direction,b.axes[u])>=0.0?1.0:-1.0)
        +b.axes[v]*b.half_size[v]*(dot(direction,b.axes[v])>=0.0?1.0:-1.0);
    a=center-b.axes[axis]*b.half_size[axis];c=center+b.axes[axis]*b.half_size[axis];
}
void closest_segments(vec3 p0,vec3 p1,vec3 q0,vec3 q1,out vec3 cp,out vec3 cq) {
    vec3 d1=p1-p0,d2=q1-q0,r=p0-q0;
    float scale=max(maxabs(d1),max(maxabs(d2),maxabs(r)));
    if(scale<uintBitsToFloat(0x00800000u)) {cp=p0;cq=q0;return;}
    // Scale before quartic products to keep the full admitted coordinate range finite.
    vec3 u=d1/scale,v=d2/scale,w=r/scale;
    float a=dot(u,u),e=dot(v,v),f=dot(v,w),s=0.0,t=0.0;
    if(a<=1e-12 && e<=1e-12) {cp=p0;cq=q0;return;}
    if(a<=1e-12) t=clamp(f/e,0.0,1.0);
    else {
        float c=dot(u,w);
        if(e<=1e-12) s=clamp(-c/a,0.0,1.0);
        else {
            float b=dot(u,v),denom=a*e-b*b;
            if(abs(denom)>1e-12*a*e) s=clamp((b*f-c*e)/denom,0.0,1.0);
            t=(b*s+f)/e;
            if(t<0.0) {t=0.0;s=clamp(-c/a,0.0,1.0);}
            else if(t>1.0) {t=1.0;s=clamp((b-c)/a,0.0,1.0);}
        }
    }
    cp=p0+d1*s;cq=q0+d2*t;
}
void face_axes(Body b,int axis,out vec3 u,out vec3 v,out float eu,out float ev) {
    int ui=axis==0?1:0,vi=axis==2?1:2;
    u=b.axes[ui];v=b.axes[vi];eu=b.half_size[ui];ev=b.half_size[vi];
}
int clip_plane(vec3 input_vertices[16],int count,vec3 normal,float offset,out vec3 output_vertices[16],inout uint error) {
    if(count==0) return 0;
    int n=0;vec3 a=input_vertices[count-1];float da=dot(normal,a)-offset;
    for(int i=0;i<count;++i) {
        vec3 b=input_vertices[i];float db=dot(normal,b)-offset;
        bool inside_a=da<=1e-5,inside_b=db<=1e-5;
        if(inside_a!=inside_b) {
            float denom=da-db,t=abs(denom)>1e-6?clamp(da/denom,0.0,1.0):0.0;
            if(n==16) {error|=2048u;return 0;} output_vertices[n++]=a+(b-a)*t;
        }
        if(inside_b) {if(n==16) {error|=2048u;return 0;} output_vertices[n++]=b;}
        a=b;da=db;
    }
    return n;
}
void face_contacts(Body a,Body b,Axis axis) {
    bool ref_a=axis.axis_kind==0;
    Body reference=ref_a?a:b,incident=ref_a?b:a;
    int ri=ref_a?axis.a:axis.b;
    vec3 outward=ref_a?axis.normal:-axis.normal;
    vec3 normal=reference.axes[ri]*(dot(outward,reference.axes[ri])>=0.0?1.0:-1.0);
    vec3 center=reference.center+normal*reference.half_size[ri],u,v;float eu,ev;
    face_axes(reference,ri,u,v,eu,ev);
    int ii=0;float best=-1.0;
    for(int k=0;k<3;++k) {float d=abs(dot(incident.axes[k],normal));if(d>best) {best=d;ii=k;}}
    vec3 inormal=incident.axes[ii]*(dot(incident.axes[ii],normal)>0.0?-1.0:1.0);
    vec3 icenter=incident.center+inormal*incident.half_size[ii],iu,iv;float ieu,iev;
    face_axes(incident,ii,iu,iv,ieu,iev);
    vec3 v0[16],v1[16];
    v0[0]=icenter+iu*ieu+iv*iev;v0[1]=icenter-iu*ieu+iv*iev;
    v0[2]=icenter-iu*ieu-iv*iev;v0[3]=icenter+iu*ieu-iv*iev;
    int count=clip_plane(v0,4,u,dot(u,center)+eu,v1,contact_error);
    count=clip_plane(v1,count,-u,dot(-u,center)+eu,v0,contact_error);
    count=clip_plane(v0,count,v,dot(v,center)+ev,v1,contact_error);
    count=clip_plane(v1,count,-v,dot(-v,center)+ev,v0,contact_error);
    if(count==0) return;
    uint feature=(uint(axis.axis_kind)<<24u)|(uint(ri)<<16u)|(uint(ii)<<8u);
    for(int i=0;i<count;++i) {
        vec3 pi=v0[i];float distance=dot(pi-center,normal);
        if(distance>1e-5) continue;
        vec3 pr=pi-normal*distance;
        add_contact(ref_a?pr:pi,ref_a?pi:pr,feature|uint(i));
    }
    if(contact_count==0u) add_contact(support_point(a,axis.normal),support_point(b,-axis.normal),feature);
}
void collide_pair(uint pair_index) {
    contact_count=0u;contact_error=0u;contact_normal=vec3(0.0);
    uvec4 pair=pairs[pair_index].data;
    if(pair.x>=pair.y || pair.y>=counters[0].data.x || pair.z!=0u || pair.w!=0u) {contact_error=4u;return;}
    Body a,b;
    if(!load_body(pair.x,a,contact_error)) return;
    if(!load_body(pair.y,b,contact_error)) return;
    vec3 origin=a.center;b.center-=origin;a.center=vec3(0.0);
    if(a.kind==0u || b.kind==0u) {
        bool swapped=a.kind!=0u;
        Body sphere=swapped?b:a,other=swapped?a:b;
        vec3 n,pa,pb;
        float margin=uintBitsToFloat(geometry[pair.x].data.w)+uintBitsToFloat(geometry[pair.y].data.w);
        if(other.kind==0u) {
            vec3 delta=sphere.center-other.center;float distance=safe_length(delta);
            if(distance>sphere.radius+other.radius+margin) return;
            n=distance>1e-6?delta/distance:vec3(0.0,0.0,1.0);
            pb=other.center+n*other.radius;
        } else {
            vec3 local=transpose(other.axes)*(sphere.center-other.center);
            vec3 closest=clamp(local,-other.half_size,other.half_size),delta=local-closest;
            float distance=safe_length(delta);
            if(distance>sphere.radius+margin) return;
            if(distance<1e-6) {
                int axis=0;for(int k=1;k<3;++k) if(other.half_size[k]-abs(local[k])<other.half_size[axis]-abs(local[axis])) axis=k;
                delta=vec3(0.0);delta[axis]=local[axis]<0.0?-1.0:1.0;closest[axis]=delta[axis]*other.half_size[axis];
            } else delta/=distance;
            n=other.axes*delta;pb=other.center+other.axes*closest;
        }
        pa=sphere.center-n*sphere.radius;contact_normal=swapped?n:-n;
        add_contact(swapped?pb:pa,swapped?pa:pb,0x535048u);
    } else {
        Axis face,edge;face.valid=false;edge.valid=false;
        face.separation=-uintBitsToFloat(0x7f7fffffu);edge.separation=face.separation;
        vec3 delta=b.center-a.center;
        for(int i=0;i<3;++i) if(!test_axis(a,b,delta,a.axes[i],0,i,-1,face)) return;
        for(int i=0;i<3;++i) if(!test_axis(a,b,delta,b.axes[i],1,-1,i,face)) return;
        for(int i=0;i<3;++i) for(int j=0;j<3;++j) if(!test_axis(a,b,delta,cross(a.axes[i],b.axes[j]),2,i,j,edge)) return;
        if(!face.valid) return;
        Axis selected=face;
        if(edge.valid && .95*edge.separation>face.separation+.01) selected=edge;
        contact_normal=selected.normal;
        if(selected.axis_kind==2) {
            vec3 a0,a1,b0,b1,pa,pb;
            support_edge(a,selected.a,selected.normal,a0,a1);support_edge(b,selected.b,-selected.normal,b0,b1);
            closest_segments(a0,a1,b0,b1,pa,pb);
            add_contact(pa,pb,(2u<<24u)|(uint(selected.a)<<8u)|uint(selected.b));
        } else face_contacts(a,b,selected);
    }
    for(uint i=0u;i<contact_count;++i) {contact_a[i]+=origin;contact_b[i]+=origin;}
    return;
}
@end

@cs narrow_prepare_cs
@include_block narrow_types
layout(binding=0) buffer narrow_prepare_meta {NarrowRecord counters[];};
layout(binding=1) buffer narrow_prepare_control {NarrowRecord control[];};
layout(binding=2) buffer narrow_prepare_diagnostics {NarrowRecord diagnostics[];};
layout(binding=7) readonly buffer narrow_prepare_settings {NarrowRecord settings[];};
layout(local_size_x=32) in;
void main() {
    if(gl_GlobalInvocationID.x!=0u) return;
    if(counters[0].data.x>settings[0].data.x || counters[0].data.w>settings[0].data.y || counters[0].data.y>settings[0].data.z) counters[0].data.z|=1u;
    control[0].data=uvec4(counters[0].data.y,0u,counters[0].data.z,0u);
    diagnostics[0].data=uvec4(0u,settings[0].data.w,0u,counters[0].data.y);
}
@end
@program narrow_prepare narrow_prepare_cs
@cs narrow_count_cs
@include_block narrow_geometry
layout(binding=5) buffer narrow_count_output {NarrowRecord counts[];};
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x;if(i>=settings[0].data.z) return;
    uvec4 result=uvec4(0u);
    if(i<counters[0].data.y && counters[0].data.z==0u) {collide_pair(i);result.z=contact_error==0u?contact_count:0u;result.w=contact_error;}
    counts[i].data=result;
}
@end
@program narrow_count narrow_count_cs
@cs narrow_reduce_cs
@include_block narrow_types
layout(binding=0) buffer narrow_reduce_input {NarrowRecord source[];};
layout(binding=1) buffer narrow_reduce_output {NarrowRecord destination[];};
layout(binding=7) readonly buffer narrow_reduce_settings {NarrowRecord settings[];};
layout(local_size_x=128) in;
shared uint flags[128];
void main() {
    uint i=gl_GlobalInvocationID.x,lane=gl_LocalInvocationID.x;
    flags[lane]=i<settings[0].data.x?source[i].data.w:0u;barrier();
    for(uint stride=64u;stride>0u;stride>>=1u) {if(lane<stride) flags[lane]|=flags[lane+stride];barrier();}
    if(lane==0u) destination[gl_WorkGroupID.x].data=uvec4(0u,0u,0u,flags[0]);
}
@end
@program narrow_reduce narrow_reduce_cs
@cs narrow_fold_cs
@include_block narrow_types
layout(binding=0) buffer narrow_fold_error {NarrowRecord root[];};
layout(binding=1) buffer narrow_fold_control {NarrowRecord control[];};
layout(local_size_x=32) in;
void main() {if(gl_GlobalInvocationID.x==0u) control[0].data.z|=root[0].data.w;}
@end
@program narrow_fold narrow_fold_cs
@cs narrow_finish_cs
@include_block narrow_types
layout(binding=0) buffer narrow_finish_meta {NarrowRecord counters[];};
layout(binding=1) buffer narrow_finish_control {NarrowRecord control[];};
layout(binding=2) buffer narrow_finish_diagnostics {NarrowRecord diagnostics[];};
layout(binding=7) readonly buffer narrow_finish_settings {NarrowRecord settings[];};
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
@program narrow_finish narrow_finish_cs
@cs narrow_offsets_cs
@include_block narrow_types
layout(binding=0) buffer narrow_offsets_input {NarrowRecord offsets[];};
layout(binding=1) buffer narrow_offsets_counts {NarrowRecord counts[];};
layout(binding=7) readonly buffer narrow_offsets_settings {NarrowRecord settings[];};
layout(local_size_x=128) in;
void main() {uint i=gl_GlobalInvocationID.x;if(i<settings[0].data.z) counts[i].data.x=offsets[i].data.x;}
@end
@program narrow_offsets narrow_offsets_cs
@cs narrow_scatter_cs
@include_block narrow_geometry
layout(binding=5) buffer narrow_scatter_offsets {NarrowRecord offsets[];};
layout(binding=6) buffer narrow_scatter_contacts {NarrowRecord contacts[];};
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x;
    if(i>=settings[0].data.z || i>=counters[0].data.y || counters[0].data.z!=0u) return;
    collide_pair(i);uvec2 pair=pairs[i].data.xy;uint address=offsets[i].data.x;
    // A count/scatter disagreement must never write outside the reserved range.
    // Re-reduce these flags before publishing the contact count.
    if(contact_error!=0u || contact_count!=offsets[i].data.z) {offsets[i].data.w|=contact_error|4096u;return;}
    for(uint j=0u;j<contact_count;++j) {
        uint dest=4u*(address+j);
        contacts[dest].data=uvec4(pair,contact_feature[j],0u);
        contacts[dest+1u].data=uvec4(floatBitsToUint(contact_a[j]),0u);
        contacts[dest+2u].data=uvec4(floatBitsToUint(contact_b[j]),0u);
        contacts[dest+3u].data=floatBitsToUint(vec4(contact_normal,dot(contact_b[j]-contact_a[j],contact_normal)));
    }
}
@end
@program narrow_scatter narrow_scatter_cs
@cs narrow_publish_cs
@include_block narrow_types
layout(binding=0) buffer narrow_publish_meta {NarrowRecord counters[];};
layout(binding=1) buffer narrow_publish_control {NarrowRecord control[];};
layout(binding=2) buffer narrow_publish_error {NarrowRecord root[];};
layout(binding=3) buffer narrow_publish_diagnostics {NarrowRecord diagnostics[];};
layout(local_size_x=32) in;
void main() {
    if(gl_GlobalInvocationID.x!=0u) return;
    counters[0].data.z|=root[0].data.w;
    diagnostics[0].data.z=counters[0].data.z;
    if((root[0].data.w&4096u)!=0u) diagnostics[0].data.x=0u;
    counters[0].data.y=counters[0].data.z==0u?control[0].data.y:0u;
}
@end
@program narrow_publish narrow_publish_cs
