@block schedule_types
struct ScheduleRecord {uvec4 data;};
struct ScheduleProbe {uint words[4];};
@end
@cs schedule_prepare_cs
@include_block schedule_types
layout(binding=0) buffer prepare_external {ScheduleRecord external_meta[];};
layout(binding=1) buffer prepare_control {ScheduleRecord control[];};
layout(binding=2) buffer prepare_sort {ScheduleRecord sort_meta[];};
layout(binding=3) readonly buffer prepare_cache_probe {ScheduleProbe cache_probe[];};
layout(binding=7) readonly buffer prepare_settings {ScheduleRecord settings[];};
layout(local_size_x=32) in;
void main() {
    if(gl_GlobalInvocationID.x!=0u) return;uvec4 m=external_meta[0].data;
    if(m.x>settings[0].data.x || m.y>settings[0].data.y) m.z|=1u;
    bool hit=cache_probe[0].words[2]==0u;
    control[0].data=uvec4(m.xyz,hit?1u:0u);sort_meta[0].data=uvec4(m.z==0u&&!hit?m.y*2u:0u,0u,m.z,hit?1u:0u);
}
@end
@program schedule_prepare schedule_prepare_cs
@cs schedule_initialize_cs
@include_block schedule_types
layout(binding=0) buffer initialize_vertices {ScheduleRecord vertices[];};
layout(binding=1) buffer initialize_edges {ScheduleRecord edges[];};
layout(binding=2) buffer initialize_control {ScheduleRecord control[];};
struct ScheduleAtomic {uint input_count; uint output_count; uint flags; uint reserved_word;};
layout(binding=3) buffer initialize_sort {ScheduleAtomic sort_meta[];};
layout(binding=4) buffer initialize_arcs {ScheduleRecord arcs[];};
layout(binding=5) buffer initialize_ranges {ScheduleRecord ranges[];};
layout(binding=6) buffer initialize_colors {ScheduleRecord colors[];};
layout(binding=7) readonly buffer initialize_settings {ScheduleRecord settings[];};
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x,n=settings[0].data.x,e=settings[0].data.y;uvec4 m=control[0].data;if(m.w!=0u)return;
    if(i<n) {
        uint writable=0u;
        if(m.z==0u && i<m.x) {writable=vertices[i].data.x;if(writable>1u) {atomicOr(sort_meta[0].flags,4u);writable=0u;}}
        colors[i].data=uvec4(0xffffffffu,writable,0u,0u);ranges[i].data=uvec4(0u);ranges[n+i].data=uvec4(0u);
    }
    if(i<e) {
        arcs[2u*i].data=uvec4(0xffffffffu);arcs[2u*i+1u].data=uvec4(0xffffffffu);
        if(m.z==0u && i<m.y) {
            uvec2 edge=edges[i].data.xy;
            if(edge.x>=m.x || edge.y>=m.x || edge.x==edge.y) atomicOr(sort_meta[0].flags,4u);
            else {arcs[2u*i].data=uvec4(edge.x,edge.y,i,0u);arcs[2u*i+1u].data=uvec4(edge.y,edge.x,i,1u);}
        }
    }
}
@end
@program schedule_initialize schedule_initialize_cs
@cs schedule_ranges_cs
@include_block schedule_types
layout(binding=0) buffer ranges_arcs {ScheduleRecord arcs[];};
layout(binding=1) buffer ranges_meta {ScheduleRecord sort_meta[];};
layout(binding=2) buffer ranges_output {ScheduleRecord ranges[];};
layout(binding=7) readonly buffer ranges_settings {ScheduleRecord settings[];};
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x;if(sort_meta[0].data.z!=0u || i>=sort_meta[0].data.x) return;
    uint vertex=arcs[i].data.x;
    // Start and end occupy distinct complete records, avoiding shared vector-word stores.
    if(i==0u || arcs[i-1u].data.x!=vertex) ranges[vertex].data=uvec4(i,0u,0u,0u);
    if(i+1u==sort_meta[0].data.x || arcs[i+1u].data.x!=vertex) ranges[settings[0].data.x+vertex].data=uvec4(i+1u,0u,0u,0u);
}
@end
@program schedule_ranges schedule_ranges_cs
@cs schedule_color_cs
@include_block schedule_types
layout(binding=0) buffer color_previous {ScheduleRecord previous[];};
layout(binding=1) buffer color_next {ScheduleRecord next_colors[];};
layout(binding=2) buffer color_ranges {ScheduleRecord ranges[];};
layout(binding=3) buffer color_arcs {ScheduleRecord arcs[];};
layout(binding=4) buffer color_meta {ScheduleRecord sort_meta[];};
layout(binding=7) readonly buffer color_settings {ScheduleRecord settings[];};
layout(local_size_x=128) in;
uint priority(uint x) {x^=x>>16u;x*=0x7feb352du;x^=x>>15u;x*=0x846ca68bu;return x^(x>>16u);}
void main() {
    uint i=gl_GlobalInvocationID.x,n=settings[0].data.x;if(i>=n || sort_meta[0].data.w!=0u) return;
    uvec4 value=previous[i].data;next_colors[i].data=value;
    if(sort_meta[0].data.z!=0u || sort_meta[0].data.w!=0u || value.y==0u || value.x!=0xffffffffu || value.w!=0u) return;
    uint rank=priority(i),start=ranges[i].data.x,end=ranges[n+i].data.x;uvec2 used=uvec2(0u);bool blocked=false;
    for(uint k=start;k<end;++k) {
        uint neighbor=arcs[k].data.y;uvec4 other=previous[neighbor].data;if(other.y==0u) continue;
        if(other.x==0xffffffffu) {uint p=priority(neighbor);if(p>rank || (p==rank && neighbor>i)) blocked=true;}
        else used[other.x/32u]|=1u<<(other.x%32u);
    }
    if(blocked) return;
    uint color=0u;for(;color<settings[0].data.z;++color) if((used[color/32u]&(1u<<(color%32u)))==0u) break;
    if(color==settings[0].data.z) value.w=262144u;
    else {value.x=color;value.z=settings[0].data.w;}
    next_colors[i].data=value;
}
@end
@program schedule_color schedule_color_cs
@cs schedule_finalize_cs
@include_block schedule_types
layout(binding=0) buffer finalize_colors {ScheduleRecord colors[];};
layout(binding=1) buffer finalize_meta {ScheduleRecord sort_meta[];};
layout(binding=2) buffer finalize_summary {ScheduleRecord summary[];};
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x;if(i>=uint(colors.length())) return;uvec4 v=colors[i].data;uint error=sort_meta[0].data.z;
    if(error==0u) {error=v.w;if(v.y!=0u && v.x==0xffffffffu) error|=262144u;}
    summary[i].data=uvec4(v.x==0xffffffffu?0u:v.x+1u,v.y,v.z,error);
}
@end
@program schedule_finalize schedule_finalize_cs
@cs schedule_reduce_cs
@include_block schedule_types
layout(binding=0) buffer reduce_source {ScheduleRecord source[];};
layout(binding=1) buffer reduce_destination {ScheduleRecord destination[];};
layout(binding=7) readonly buffer reduce_settings {ScheduleRecord settings[];};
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
@program schedule_reduce schedule_reduce_cs
@cs schedule_publish_cs
@include_block schedule_types
layout(binding=0) buffer publish_root {ScheduleRecord root[];};
layout(binding=1) buffer publish_meta {ScheduleRecord external_meta[];};
layout(binding=2) buffer publish_control {ScheduleRecord control[];};
layout(binding=3) buffer publish_diagnostics {ScheduleRecord diagnostics[];};
layout(local_size_x=32) in;
void main() {
    if(gl_GlobalInvocationID.x!=0u) return;uvec4 r=root[0].data;
    external_meta[0].data.z|=r.w;external_meta[0].data.y=external_meta[0].data.z==0u?r.x:0u;
    diagnostics[0].data=uvec4(control[0].data.y,r.y,r.z,external_meta[0].data.z);
}
@end
@program schedule_publish schedule_publish_cs
@cs schedule_adjacency_publish_cs
@include_block schedule_types
layout(binding=0) buffer adjacency_sort {ScheduleRecord sorted_meta[];};
layout(binding=1) buffer adjacency_external {ScheduleRecord external_meta[];};
layout(binding=2) buffer adjacency_control {ScheduleRecord control[];};
layout(binding=3) buffer adjacency_diagnostics {ScheduleRecord diagnostics[];};
layout(local_size_x=32) in;
void main() {
    if(gl_GlobalInvocationID.x!=0u) return;
    external_meta[0].data.z|=sorted_meta[0].data.z;
    external_meta[0].data.y=0u;
    diagnostics[0].data=uvec4(control[0].data.y,0u,0u,external_meta[0].data.z);
}
@end
@program schedule_adjacency_publish schedule_adjacency_publish_cs

@block schedule_choose_local
uint priority(uint x) {x^=x>>16u;x*=0x7feb352du;x^=x>>15u;x*=0x846ca68bu;return x^(x>>16u);}
uvec4 choose_color(uint i,uint n,uint round,uint error) {
    uvec4 value=tile_colors[i];
    if(i>=n||error!=0u||value.y==0u||value.x!=0xffffffffu||value.w!=0u)return value;
    uint rank=priority(i),start=ranges[i].data.x,end=ranges[n+i].data.x;uvec2 used=uvec2(0u);bool blocked=false;
    for(uint k=start;k<end;++k) {
        uint neighbor=arcs[k].data.y;uvec4 other=tile_colors[neighbor];if(other.y==0u) continue;
        if(other.x==0xffffffffu) {uint p=priority(neighbor);if(p>rank || (p==rank && neighbor>i)) blocked=true;}
        else used[other.x/32u]|=1u<<(other.x%32u);
    }
    if(blocked) return value;
    uint color=0u;for(;color<settings[0].data.z;++color) if((used[color/32u]&(1u<<(color%32u)))==0u) break;
    if(color==settings[0].data.z) value.w=262144u;
    else {value.x=color;value.z=round;}
    return value;
}
@end

// Small graphs retain the same round snapshots in workgroup memory.
@cs schedule_local_color_cs
@include_block schedule_types
layout(binding=0) buffer local_color_previous {ScheduleRecord previous[];};
layout(binding=1) buffer local_color_next {ScheduleRecord next_colors[];};
layout(binding=2) buffer local_color_ranges {ScheduleRecord ranges[];};
layout(binding=3) buffer local_color_arcs {ScheduleRecord arcs[];};
layout(binding=4) buffer local_color_meta {ScheduleRecord sort_meta[];};
layout(binding=7) readonly buffer local_color_settings {ScheduleRecord settings[];};
layout(local_size_x=256) in;
shared uvec4 tile_colors[512];
@include_block schedule_choose_local
void main() {
    uint i=gl_LocalInvocationID.x,n=settings[0].data.x,error=sort_meta[0].data.z|(sort_meta[0].data.w!=0u?1u:0u);
    // A lane owns up to two vertices. Compute both proposals before publishing
    // either one, so all neighbours observe the previous round's colors.
    uint second=i+256u;
    bool cached=sort_meta[0].data.w!=0u;
    if(i<n)tile_colors[i]=cached?next_colors[i].data:previous[i].data;
    if(second<n)tile_colors[second]=cached?next_colors[second].data:previous[second].data;
    barrier();
    for(uint round=1u;round<=settings[0].data.w;++round) {
        uvec4 first_color=uvec4(0u),second_color=uvec4(0u);
        if(i<n)first_color=choose_color(i,n,round,error);
        if(second<n)second_color=choose_color(second,n,round,error);
        barrier();
        if(i<n)tile_colors[i]=first_color;
        if(second<n)tile_colors[second]=second_color;
        barrier();
    }
    if(i<n)next_colors[i].data=tile_colors[i];
    if(second<n)next_colors[second].data=tile_colors[second];
}
@end
@program schedule_local_color schedule_local_color_cs

// Topology caching is exact: the retained records include every endpoint,
// generation/slot lane and every writable-mask/property lane. Metadata.w is
// an authoritative caller generation, so a topology edit invalidates before
// record comparison can ever reuse a previous graph.
@cs schedule_cache_reset_cs
@include_block schedule_types
layout(binding=0) readonly buffer cache_reset_meta {ScheduleRecord metadata[];};
layout(binding=1) readonly buffer cache_reset_state {ScheduleRecord cache_state[];};
layout(binding=2) buffer cache_reset_probe {ScheduleProbe probe[];};
layout(binding=7) readonly buffer cache_reset_settings {ScheduleRecord settings[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 m=metadata[0].data,s=cache_state[0].data;probe[0].words[0]=0u;probe[0].words[1]=0u;probe[0].words[2]=(s.w==settings[0].data.x&&s.x==m.x&&s.y==m.y&&s.z==m.w&&m.z==0u)?0u:1u;probe[0].words[3]=0u;}
@end
@program schedule_cache_reset schedule_cache_reset_cs
@cs schedule_cache_check_cs
@include_block schedule_types
layout(binding=0) readonly buffer cache_input_vertices {ScheduleRecord vertices[];};
layout(binding=1) readonly buffer cache_input_edges {ScheduleRecord edges[];};
layout(binding=2) readonly buffer cache_input_meta {ScheduleRecord metadata[];};
layout(binding=3) readonly buffer cache_saved_vertices {ScheduleRecord saved_vertices[];};
layout(binding=4) readonly buffer cache_saved_edges {ScheduleRecord saved_edges[];};
layout(binding=5) buffer cache_probe {ScheduleProbe probe[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(metadata[0].data.z!=0u||atomicAdd(probe[0].words[2],0u)!=0u)return;if((i<uint(vertices.length())&&!all(equal(vertices[i].data,saved_vertices[i].data)))||(i<uint(edges.length())&&!all(equal(edges[i].data,saved_edges[i].data))))atomicOr(probe[0].words[2],1u);}
@end
@program schedule_cache_check schedule_cache_check_cs
@cs schedule_cache_snapshot_cs
@include_block schedule_types
layout(binding=0) readonly buffer snapshot_vertices {ScheduleRecord vertices[];};
layout(binding=1) readonly buffer snapshot_edges {ScheduleRecord edges[];};
layout(binding=2) readonly buffer snapshot_metadata {ScheduleRecord metadata[];};
layout(binding=3) readonly buffer snapshot_control {ScheduleRecord control[];};
layout(binding=4) buffer snapshot_saved_vertices {ScheduleRecord saved_vertices[];};
layout(binding=5) buffer snapshot_saved_edges {ScheduleRecord saved_edges[];};
layout(binding=6) buffer snapshot_state {ScheduleRecord cache_state[];};
layout(binding=7) readonly buffer snapshot_settings {ScheduleRecord settings[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(metadata[0].data.z!=0u){if(i==0u)cache_state[0].data.w=0u;return;}if(control[0].data.w!=0u)return;if(i<uint(vertices.length()))saved_vertices[i].data=vertices[i].data;if(i<uint(edges.length()))saved_edges[i].data=edges[i].data;if(i==0u){uvec4 m=metadata[0].data,c=control[0].data;cache_state[0].data=uvec4(c.x,c.y,m.w,settings[0].data.x);}}
@end
@program schedule_cache_snapshot schedule_cache_snapshot_cs
@cs schedule_cache_adjacency_cs
@include_block schedule_types
layout(binding=0) readonly buffer cache_adjacency_source {ScheduleRecord source[];};
layout(binding=1) readonly buffer cache_adjacency_control {ScheduleRecord control[];};
layout(binding=2) buffer cache_adjacency_destination {ScheduleRecord destination[];};
layout(binding=3) readonly buffer cache_adjacency_metadata {ScheduleRecord metadata[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(metadata[0].data.z==0u&&control[0].data.w==0u&&i<uint(source.length()))destination[i].data=source[i].data;}
@end
@program schedule_cache_adjacency schedule_cache_adjacency_cs

// Bounded schedule cache. plan[0] keys the last valid build, plan[1] describes
// this build, and each following row holds the new CSR interval, dirty bits
// and writable mask. Dirty rows can move without changing their arc order.
@cs schedule_island_plan_cs
@include_block schedule_types
#if SOKOL_GLSL
layout(binding=0) readonly buffer island_input_vertices {ScheduleRecord vertices[];};
layout(binding=1) readonly buffer island_input_edges {ScheduleRecord edges[];};
layout(binding=2) readonly buffer island_input_meta {ScheduleRecord metadata[];};
layout(binding=3) buffer island_saved_vertices {ScheduleRecord saved_vertices[];};
layout(binding=4) buffer island_saved_edges {ScheduleRecord saved_edges[];};
layout(binding=5) buffer island_plan {ScheduleRecord plan[];};
layout(binding=6) buffer island_probe {ScheduleProbe probe[];};
layout(binding=7) readonly buffer island_mode {ScheduleRecord settings[];};
layout(local_size_x=128) in;
shared uint changed, flags, recolored;
shared uint row_flags[512], degree[512], parent[512], dirty_root[512], mask[512];
uint root_of(uint v) {
    uint p=atomicAdd(parent[v],0u);
    while(p!=v){v=p;p=atomicAdd(parent[v],0u);}
    return v;
}
void connect(uint a,uint b) {
    // Link only toward a smaller root. A displaced parent is joined to the same root.
    for(;;){
        a=root_of(a); b=root_of(b);
        if(a==b)return;
        uint hi=max(a,b),lo=min(a,b);
        uint previous=atomicMin(parent[hi],lo);
        if(previous==hi)return;
        a=previous;b=lo;
    }
}
void mark_edge(uvec2 edge,uint n) {
    if(edge.x<n)atomicOr(row_flags[edge.x],3u);
    if(edge.y<n)atomicOr(row_flags[edge.y],3u);
}
void main(){
    uint lane=gl_LocalInvocationID.x,n=uint(vertices.length()),e=uint(edges.length());
    uvec4 m=metadata[0].data,old=plan[0].data;
    uint mode=settings[0].data.x;
    uint input_error=m.z|(m.x>n||m.y>e?1u:0u);
    bool cold=old.w!=mode||old.z!=m.w||input_error!=0u;
    if(lane==0u){
        changed=cold||old.x!=m.x||old.y!=m.y||m.z!=0u?1u:0u;
        flags=input_error;recolored=0u;
    }
    barrier();
    // Compare the complete records, including opaque generations and padding.
    // No snapshots are consumed after an invalid build.
    for(uint i=lane;i<n;i+=128u){
        uvec4 v=vertices[i].data;
        uint w=i<m.x&&input_error==0u?v.x:0u;
        bool different=cold||any(notEqual(v,saved_vertices[i].data))||(i<m.x)!=(i<old.x);
        if(different){
            atomicOr(changed,1u);
            bool mask_changed=cold||w!=(i<old.x?saved_vertices[i].data.x:0u);
            row_flags[i]=(cold?1u:0u)|2u|(mask_changed?4u:0u);
            saved_vertices[i].data=v;
        }else row_flags[i]=0u;
        degree[i]=0u;parent[i]=i;dirty_root[i]=0u;mask[i]=w==1u?1u:0u;
        if(w>1u)atomicOr(flags,4u);
    }
    barrier();
    for(uint i=lane;i<e;i+=128u){
        uvec4 edge=edges[i].data,prev=saved_edges[i].data;
        if(cold||any(notEqual(edge,prev))||(i<m.y)!=(i<old.y)){
            atomicOr(changed,1u);
            if(!cold&&i<old.y)mark_edge(prev.xy,n);
            if(i<m.y)mark_edge(edge.xy,n);
            saved_edges[i].data=edge;
        }
    }
    barrier();
    if(changed==0u){
        if(lane==0u){probe[0].words[2]=0u;probe[0].words[3]=0u;}
        return;
    }
    // Fixed supports contribute adjacency but do not join writable islands.
    for(uint i=lane;i<m.y&&input_error==0u;i+=128u){
        uvec2 edge=edges[i].data.xy;
        if(edge.x>=min(m.x,n)||edge.y>=min(m.x,n)||edge.x==edge.y){atomicOr(flags,4u);continue;}
        atomicAdd(degree[edge.x],1u);atomicAdd(degree[edge.y],1u);
        if(!cold&&mode==1u){
            if(mask[edge.x]!=0u&&mask[edge.y]!=0u)connect(edge.x,edge.y);
            if((atomicAdd(row_flags[edge.x],0u)&4u)!=0u)atomicOr(row_flags[edge.y],2u);
            if((atomicAdd(row_flags[edge.y],0u)&4u)!=0u)atomicOr(row_flags[edge.x],2u);
        }
    }
    barrier();
    for(uint i=lane;i<n;i+=128u)
        if((row_flags[i]&2u)!=0u)atomicOr(dirty_root[root_of(i)],1u);
    barrier();
    // Inclusive prefix scan preserves canonical global vertex order.
    for(uint shift=1u;shift<n;shift*=2u){
        uint delta[4];
        for(uint j=0u;j<4u;++j){uint i=lane+128u*j;delta[j]=i<n&&i>=shift?degree[i-shift]:0u;}
        barrier();
        for(uint j=0u;j<4u;++j){uint i=lane+128u*j;if(i<n)degree[i]+=delta[j];}
        barrier();
    }
    for(uint i=lane;i<n;i+=128u){
        uint end=degree[i],start=i==0u?0u:degree[i-1u];
        bool rebuild=flags!=0u||dirty_root[root_of(i)]!=0u;
        if(rebuild&&mask[i]!=0u&&mode==1u)atomicAdd(recolored,1u);
        plan[2u+i].data=uvec4(start==end?0u:start,start==end?0u:end,(row_flags[i]&1u)|(rebuild?2u:0u),mask[i]);
    }
    barrier();
    if(lane==0u){
        plan[0].data=uvec4(m.xy,m.w,flags==0u?mode:0u);
        plan[1].data=uvec4(m.xy,flags,mode);
        probe[0].words[2]=1u;probe[0].words[3]=recolored;
    }
}
#else
layout(local_size_x=32) in;
void main(){}
#endif
@end
@program schedule_island_plan schedule_island_plan_cs

@cs schedule_island_gather_cs
@include_block schedule_types
#if SOKOL_GLSL
layout(binding=0) readonly buffer gather_plan {ScheduleRecord plan[];};
layout(binding=1) readonly buffer gather_probe {ScheduleProbe probe[];};
layout(binding=2) readonly buffer gather_edges {ScheduleRecord edges[];};
layout(binding=3) readonly buffer gather_ranges {ScheduleRecord ranges[];};
layout(binding=4) readonly buffer gather_saved {ScheduleRecord saved[];};
layout(binding=5) buffer gather_scratch {ScheduleRecord scratch[];};
layout(local_size_x=128) in;
void main(){
    uint i=gl_GlobalInvocationID.x;
    if(probe[0].words[2]==0u||i+2u>=uint(plan.length())||plan[1].data.z!=0u)return;
    uvec4 row=plan[2u+i].data;
    if(row.x==row.y)return;
    if((row.z&1u)!=0u){
        uint dst=row.x;
        for(uint e=0u;e<plan[1].data.y;++e){
            uvec2 ends=edges[e].data.xy;
            if(ends.x==i)scratch[dst++].data=uvec4(i,ends.y,e,0u);
            if(ends.y==i)scratch[dst++].data=uvec4(i,ends.x,e,1u);
        }
    }else if(row.x!=ranges[i].data.x){
        for(uint dst=row.x;dst<row.y;++dst)scratch[dst].data=saved[ranges[i].data.x+dst-row.x].data;
    }
}
#else
layout(local_size_x=32) in;
void main(){}
#endif
@end
@program schedule_island_gather schedule_island_gather_cs

@cs schedule_island_rows_cs
@include_block schedule_types
#if SOKOL_GLSL
layout(binding=0) readonly buffer rows_plan {ScheduleRecord plan[];};
layout(binding=1) readonly buffer rows_probe {ScheduleProbe probe[];};
layout(binding=2) readonly buffer rows_scratch {ScheduleRecord scratch[];};
layout(binding=3) buffer rows_ranges {ScheduleRecord ranges[];};
layout(binding=4) buffer rows_saved {ScheduleRecord saved[];};
layout(local_size_x=128) in;
void main(){
    uint i=gl_GlobalInvocationID.x,n=uint(ranges.length())/2u;
    if(i>=n||probe[0].words[2]==0u)return;
    uvec4 row=plan[2u+i].data;
    if(plan[1].data.z==0u){
        if((row.z&1u)!=0u||row.x!=ranges[i].data.x)
            for(uint dst=row.x;dst<row.y;++dst)saved[dst].data=scratch[dst].data;
    }else row.xy=uvec2(0u);
    ranges[i].data=uvec4(row.x,0u,0u,0u);ranges[n+i].data=uvec4(row.y,0u,0u,0u);
}
#else
layout(local_size_x=32) in;
void main(){}
#endif
@end
@program schedule_island_rows schedule_island_rows_cs

@cs schedule_island_finish_cs
@include_block schedule_types
#if SOKOL_GLSL
layout(binding=0) buffer finish_plan {ScheduleRecord plan[];};
layout(binding=1) readonly buffer finish_probe {ScheduleProbe probe[];};
layout(binding=2) readonly buffer finish_ranges {ScheduleRecord ranges[];};
layout(binding=3) readonly buffer finish_arcs {ScheduleRecord arcs[];};
layout(binding=4) buffer finish_colors {ScheduleRecord colors[];};
layout(binding=5) buffer finish_metadata {ScheduleRecord metadata[];};
layout(binding=6) buffer finish_diagnostics {ScheduleRecord diagnostics[];};
layout(binding=7) readonly buffer finish_settings {ScheduleRecord settings[];};
layout(local_size_x=128) in;
shared uvec4 tile_colors[512];
shared uvec4 totals[128];
shared uint pending;
@include_block schedule_choose_local
void main(){
    uint lane=gl_LocalInvocationID.x,n=settings[0].data.x;
    if(probe[0].words[2]==0u){
        if(lane==0u)metadata[0].data.y=plan[1].data.w;
        return;
    }
    uvec4 info=plan[1].data;bool color=info.w==1u;
    bool dirty[4];
    for(uint j=0u;j<4u;++j){
        uint i=lane+128u*j;dirty[j]=false;
        if(i<n){
            uvec4 row=plan[2u+i].data;
            dirty[j]=(row.z&2u)!=0u;
            tile_colors[i]=dirty[j]?uvec4(0xffffffffu,row.w,0u,0u):colors[i].data;
        }
    }
    barrier();
    if(color&&info.z==0u&&probe[0].words[3]!=0u){
        for(uint round=1u;round<=settings[0].data.w;++round){
            if(lane==0u)pending=0u;
            uvec4 proposal[4];
            for(uint j=0u;j<4u;++j)
                if(dirty[j])proposal[j]=choose_color(lane+128u*j,n,round,0u);
            barrier();
            for(uint j=0u;j<4u;++j){
                if(dirty[j]){
                    uvec4 v=proposal[j];tile_colors[lane+128u*j]=v;
                    if(v.x==0xffffffffu&&v.y!=0u&&v.w==0u)atomicOr(pending,1u);
                }
            }
            barrier();
            // Read the uniform decision before any lane resets it next round.
            uint again=pending;
            barrier();
            if(again==0u)break;
        }
    }
    uvec4 acc=uvec4(0u);
    for(uint j=0u;j<4u;++j){
        uint i=lane+128u*j;
        if(i<n){
            uvec4 v=tile_colors[i];
            if(dirty[j])colors[i].data=v;
            if(color){
                acc.x=max(acc.x,v.x==0xffffffffu?0u:v.x+1u);
                acc.y+=v.y;acc.z=max(acc.z,v.z);
                if(info.z==0u)acc.w|=v.w|(v.y!=0u&&v.x==0xffffffffu?262144u:0u);
            }
        }
    }
    totals[lane]=acc;barrier();
    for(uint stride=64u;stride!=0u;stride/=2u){
        if(lane<stride){uvec4 a=totals[lane],b=totals[lane+stride];totals[lane]=uvec4(max(a.x,b.x),a.y+b.y,max(a.z,b.z),a.w|b.w);}
        barrier();
    }
    if(lane==0u){
        uvec4 sum=totals[0];uint error=info.z|sum.w;
        uint count=error==0u?sum.x:0u;
        metadata[0].data.y=count;metadata[0].data.z=error;
        diagnostics[0].data=uvec4(info.y,sum.y,sum.z,error);
        plan[1].data.w=count;
        if(error!=0u)plan[0].data.w=0u;
    }
}
#else
layout(local_size_x=32) in;
void main(){}
#endif
@end
@program schedule_island_finish schedule_island_finish_cs
