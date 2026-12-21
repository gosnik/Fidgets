@block incidence_types
struct IncidenceRecord {uvec4 data;};
@end
@cs incidence_prepare_cs
@include_block incidence_types
layout(binding=0) buffer inc_prepare_external {IncidenceRecord external_meta[];};
layout(binding=1) buffer inc_prepare_control {IncidenceRecord control[];};
layout(binding=2) buffer inc_prepare_sort {IncidenceRecord sort_meta[];};
layout(binding=7) readonly buffer inc_prepare_settings {IncidenceRecord settings[];};
layout(local_size_x=32) in;
void main() {
    if(gl_GlobalInvocationID.x!=0u) return;uvec4 m=external_meta[0].data;
    if(m.x>settings[0].data.x || m.y>settings[0].data.y) m.z|=1u;
    control[0].data=m;sort_meta[0].data=uvec4(m.z==0u?m.y*4u:0u,0u,m.z,0u);
}
@end
@program incidence_prepare incidence_prepare_cs
@cs incidence_initialize_cs
@include_block incidence_types
layout(binding=0) buffer inc_initialize_vertices {IncidenceRecord vertices[];};
layout(binding=1) buffer inc_initialize_edges {IncidenceRecord edges[];};
layout(binding=2) buffer inc_initialize_control {IncidenceRecord control[];};
struct IncidenceAtomic {uint input_count; uint output_count; uint flags; uint reserved_word;};
layout(binding=3) buffer inc_initialize_sort {IncidenceAtomic sort_meta[];};
layout(binding=4) buffer inc_initialize_arcs {IncidenceRecord arcs[];};
layout(binding=5) buffer inc_initialize_ranges {IncidenceRecord ranges[];};
layout(binding=6) buffer inc_initialize_colors {IncidenceRecord colors[];};
layout(binding=7) readonly buffer inc_initialize_settings {IncidenceRecord settings[];};
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x,n=settings[0].data.x,e=settings[0].data.y;uvec4 m=control[0].data;
    if(i<n) {
        ranges[i].data=uvec4(0u);ranges[n+i].data=uvec4(0u);
        if(m.z==0u && i<m.x && vertices[i].data.x>1u) atomicOr(sort_meta[0].flags,4u);
    }
    if(i<e) {
        colors[i].data=uvec4(0xffffffffu,0u,0u,0u);
        for(uint k=0u;k<4u;++k)arcs[4u*i+k].data=uvec4(0xffffffffu);
        if(m.z==0u && i<m.y) {
            uvec4 ids=edges[i].data;bool writable=false,invalid=false;
            for(uint k=0u;k<4u;++k){
                uint node=ids[k];if(node==0xffffffffu)continue;
                if(node>=m.x){invalid=true;continue;}
                for(uint j=0u;j<k;++j)if(ids[j]==node)invalid=true;
                if(vertices[node].data.x==1u){writable=true;arcs[4u*i+k].data=uvec4(node,i,k,0u);}
            }
            if(invalid)atomicOr(sort_meta[0].flags,4u);
            colors[i].data.y=writable?1u:0u;
        }
    }
}
@end
@program incidence_initialize incidence_initialize_cs
@cs incidence_ranges_cs
@include_block incidence_types
layout(binding=0) buffer inc_ranges_arcs {IncidenceRecord arcs[];};
layout(binding=1) buffer inc_ranges_meta {IncidenceRecord sort_meta[];};
layout(binding=2) buffer inc_ranges_output {IncidenceRecord ranges[];};
layout(binding=7) readonly buffer inc_ranges_settings {IncidenceRecord settings[];};
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x;if(sort_meta[0].data.z!=0u || i>=sort_meta[0].data.x) return;
    uint vertex=arcs[i].data.x;if(vertex==0xffffffffu)return;
    // Start and end occupy distinct complete records, avoiding shared vector-word stores.
    if(i==0u || arcs[i-1u].data.x!=vertex) ranges[vertex].data=uvec4(i,0u,0u,0u);
    if(i+1u==sort_meta[0].data.x || arcs[i+1u].data.x!=vertex) ranges[settings[0].data.x+vertex].data=uvec4(i+1u,0u,0u,0u);
}
@end
@program incidence_ranges incidence_ranges_cs
@cs incidence_color_cs
@include_block incidence_types
layout(binding=0) buffer inc_color_previous {IncidenceRecord previous[];};
layout(binding=1) buffer inc_color_next {IncidenceRecord next_colors[];};
layout(binding=2) buffer inc_color_ranges {IncidenceRecord ranges[];};
layout(binding=3) buffer inc_color_arcs {IncidenceRecord arcs[];};
layout(binding=4) buffer inc_color_meta {IncidenceRecord sort_meta[];};
layout(binding=5) readonly buffer inc_color_topology {IncidenceRecord topology[];};
layout(binding=7) readonly buffer inc_color_settings {IncidenceRecord settings[];};
layout(local_size_x=128) in;
uint priority(uint x) {x^=x>>16u;x*=0x7feb352du;x^=x>>15u;x*=0x846ca68bu;return x^(x>>16u);}
void main() {
    uint i=gl_GlobalInvocationID.x,n=settings[0].data.x;if(i>=settings[0].data.y) return;
    uvec4 value=previous[i].data;next_colors[i].data=value;
    if(sort_meta[0].data.z!=0u || value.y==0u || value.x!=0xffffffffu || value.w!=0u) return;
    uvec4 ids=topology[i].data;uint visits=0u;
    for(uint slot=0u;slot<4u;++slot)if(ids[slot]!=0xffffffffu)
        visits+=ranges[n+ids[slot]].data.x-ranges[ids[slot]].data.x;
    // Test the full incidence cost before any neighbor traversal. A dense node
    // must fail within budget, not monopolize an unbounded shader loop.
    if(visits>settings[1].data.x){value.w=262144u;next_colors[i].data=value;return;}
    uint rank=priority(i),used[8];for(uint k=0u;k<8u;++k)used[k]=0u;
    bool blocked=false;
    for(uint slot=0u;slot<4u;++slot){
        uint node=ids[slot];if(node==0xffffffffu)continue;
        uint start=ranges[node].data.x,end=ranges[n+node].data.x;
        for(uint k=start;k<end;++k){
            uint neighbor=arcs[k].data.y;if(neighbor==i)continue;
            uvec4 other=previous[neighbor].data;
            if(other.x==0xffffffffu){uint p=priority(neighbor);if(p>rank || (p==rank && neighbor>i))blocked=true;}
            else used[other.x/32u]|=1u<<(other.x%32u);
        }
    }
    if(blocked)return;
    uint color=0u;for(;color<settings[0].data.z;++color)if((used[color/32u]&(1u<<(color%32u)))==0u)break;
    if(color==settings[0].data.z)value.w=262144u;
    else {value.x=color;value.z=settings[0].data.w;}
    next_colors[i].data=value;
}
@end
@program incidence_color incidence_color_cs
@cs incidence_finalize_cs
@include_block incidence_types
layout(binding=0) buffer inc_finalize_colors {IncidenceRecord colors[];};
layout(binding=1) buffer inc_finalize_meta {IncidenceRecord sort_meta[];};
layout(binding=2) buffer inc_finalize_summary {IncidenceRecord summary[];};
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x;if(i>=uint(colors.length())) return;uvec4 v=colors[i].data;uint error=sort_meta[0].data.z;
    if(error==0u) {error=v.w;if(v.y!=0u && v.x==0xffffffffu) error|=262144u;}
    summary[i].data=uvec4(v.x==0xffffffffu?0u:v.x+1u,v.y,v.z,error);
}
@end
@program incidence_finalize incidence_finalize_cs
@cs incidence_reduce_cs
@include_block incidence_types
layout(binding=0) buffer inc_reduce_source {IncidenceRecord source[];};
layout(binding=1) buffer inc_reduce_destination {IncidenceRecord destination[];};
layout(binding=7) readonly buffer inc_reduce_settings {IncidenceRecord settings[];};
layout(local_size_x=128) in;
shared uvec4 values[128];
void main() {
    uint i=gl_GlobalInvocationID.x,lane=gl_LocalInvocationID.x;values[lane]=i<settings[0].data.x?source[i].data:uvec4(0u);barrier();
    for(uint stride=64u;stride>0u;stride>>=1u) {
        if(lane<stride) {uvec4 a=values[lane],b=values[lane+stride];values[lane]=uvec4(max(a.x,b.x),a.y+b.y,max(a.z,b.z),a.w|b.w);}barrier();
    }
    if(lane==0u) destination[gl_WorkGroupID.x].data=values[0];
}
@end
@program incidence_reduce incidence_reduce_cs
@cs incidence_publish_cs
@include_block incidence_types
layout(binding=0) buffer inc_publish_root {IncidenceRecord root[];};
layout(binding=1) buffer inc_publish_meta {IncidenceRecord external_meta[];};
layout(binding=2) buffer inc_publish_control {IncidenceRecord control[];};
layout(binding=3) buffer inc_publish_diagnostics {IncidenceRecord diagnostics[];};
layout(local_size_x=32) in;
void main() {
    if(gl_GlobalInvocationID.x!=0u) return;uvec4 r=root[0].data;
    external_meta[0].data.z|=r.w;external_meta[0].data.y=external_meta[0].data.z==0u?r.x:0u;
    diagnostics[0].data=uvec4(control[0].data.y,r.y,r.z,external_meta[0].data.z);
}
@end
@program incidence_publish incidence_publish_cs
