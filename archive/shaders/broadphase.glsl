@block broadphase_types
struct BoundsRecord {uvec4 data;};
struct BroadMaskWord {uint data;};
struct QueryDiagnostics {uint required_pairs;uint pair_capacity;uint errors;uint visit_limit;};
uint float_order(uint bits) {
    if((bits&0x7fffffffu)==0u) bits=0u;
    return (bits&0x80000000u)!=0u ? ~bits : bits|0x80000000u;
}
bool valid_bounds(uvec3 low,uvec3 high) {
    for(int k=0;k<3;++k) {
        if((low[k]&0x7f800000u)==0x7f800000u || (high[k]&0x7f800000u)==0x7f800000u) return false;
        if(float_order(low[k])>float_order(high[k])) return false;
    }
    return true;
}
// Expand subnormal boundaries outward so FTZ cannot shrink a proxy or lose pairs.
uvec3 outward(uvec3 bits,bool lower) {
    for(int k=0;k<3;++k) {
        uint magnitude=bits[k]&0x7fffffffu;
        if(magnitude==0u) bits[k]=0u;
        else if(magnitude<0x00800000u) {
            bool negative=(bits[k]&0x80000000u)!=0u;
            bits[k]=lower ? (negative ? 0x80800000u : 0u) : (negative ? 0u : 0x00800000u);
        }
    }
    return bits;
}
uint spread(uint v) {
    v=(v|(v<<16u))&0x030000ffu;
    v=(v|(v<<8u))&0x0300f00fu;
    v=(v|(v<<4u))&0x030c30c3u;
    return (v|(v<<2u))&0x09249249u;
}
@end

@cs broad_prepare_cs
@include_block broadphase_types
layout(binding=0) buffer broad_prepare_meta {BoundsRecord counters[];};
layout(binding=1) buffer broad_prepare_diagnostics {QueryDiagnostics diagnostics[];};
layout(binding=2) buffer broad_prepare_cache {BoundsRecord cache[];};
layout(binding=3) buffer broad_prepare_refit {BoundsRecord refit[];};
layout(binding=7) readonly buffer broad_prepare_params {BoundsRecord settings[];};
layout(local_size_x=32) in;
void main() {
    if(gl_GlobalInvocationID.x!=0u) return;
    // cache = {active count, caller identity, valid, frame}. metadata.w is
    // reserved by the public API and therefore supplies a caller-controlled
    // indexed-proxy identity/version without a host-side counter read.
    cache[0].data.w+=1u;
    bool periodic=settings[0].data.y!=0u && cache[0].data.w%settings[0].data.y==0u;
    bool hit=settings[0].data.x!=0u && !periodic && cache[0].data.z!=0u &&
             cache[0].data.x==counters[0].data.x && cache[0].data.y==counters[0].data.w &&
             counters[0].data.z==0u;
    refit[0].data=uvec4(counters[0].data.x,hit?1u:0u,periodic?1u:0u,0u);
    counters[0].data.y=0u;
    // Existing primitive sort shaders use metadata.x as their active-work
    // guard. A hit therefore performs no active radix-sort work.
    if(hit) counters[0].data.x=0u;
    diagnostics[0].required_pairs=0u;diagnostics[0].pair_capacity=settings[0].data.z;
    diagnostics[0].errors=0u;diagnostics[0].visit_limit=settings[0].data.w;
}
@end
@program broad_prepare broad_prepare_cs

// Cached order records retain the static bit in z. A changed classification
// invalidates a hit before any zero-work sort/refit work is selected.
@cs broad_validate_static_cs
@include_block broadphase_types
layout(binding=0) readonly buffer broad_static_cached {BoundsRecord cached[];};
layout(binding=1) readonly buffer broad_static_flags {BoundsRecord flags[];};
layout(binding=2) buffer broad_static_refit {QueryDiagnostics refit_words[];};
layout(local_size_x=128) in;
void main() {
 uint i=gl_GlobalInvocationID.x;
 if(refit_words[0].pair_capacity!=0u&&i<refit_words[0].required_pairs){
  uint index=cached[i].data.y;
  if(cached[i].data.z!=(flags[index].data.x!=0u?1u:0u))atomicOr(refit_words[0].errors,0x80000000u);
 }
}
@end
@program broad_validate_static broad_validate_static_cs

@cs broad_finish_static_cs
@include_block broadphase_types
layout(binding=0) buffer broad_finish_static_meta {BoundsRecord counters[];};
layout(binding=1) buffer broad_finish_static_refit {BoundsRecord refit[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u){
 if((refit[0].data.z&0x80000000u)!=0u){refit[0].data.y=0u;refit[0].data.z&=0x7fffffffu;}
 if(refit[0].data.y==0u)counters[0].data.x=refit[0].data.x;
}}
@end
@program broad_finish_static broad_finish_static_cs

// Select the current full-sort result or the saved original-index stream. The
// selected stream is always used to rebuild leaves from the current bounds.
@cs broad_select_order_cs
@include_block broadphase_types
layout(binding=0) readonly buffer broad_select_sorted {BoundsRecord sorted[];};
layout(binding=1) readonly buffer broad_select_cached {BoundsRecord cached[];};
layout(binding=2) buffer broad_select_order {BoundsRecord order[];};
layout(binding=3) buffer broad_select_meta {BoundsRecord counters[];};
layout(binding=4) readonly buffer broad_select_refit {BoundsRecord refit[];};
layout(binding=7) readonly buffer broad_select_params {BoundsRecord settings[];};
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x;
    if(i<refit[0].data.x)
        order[i].data=refit[0].data.y!=0u?cached[i].data:sorted[i].data;
    if(i==0u) counters[0].data.x=refit[0].data.x;
}
@end
@program broad_select_order broad_select_order_cs

// A failed full build must not poison the topology cache. Cache only after
// sorted-tree validation has completed, and retain the original input mapping.
@cs broad_cache_order_cs
@include_block broadphase_types
layout(binding=0) readonly buffer broad_cache_order {BoundsRecord order[];};
layout(binding=1) readonly buffer broad_cache_meta {BoundsRecord counters[];};
layout(binding=2) buffer broad_cache_state {BoundsRecord cache[];};
layout(binding=3) readonly buffer broad_cache_refit {BoundsRecord refit[];};
layout(binding=4) buffer broad_cache_output {BoundsRecord cached[];};
layout(binding=7) readonly buffer broad_cache_params {BoundsRecord settings[];};
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x;
    bool rebuild=refit[0].data.y==0u && counters[0].data.z==0u;
    if(rebuild && i<refit[0].data.x) cached[i].data=order[i].data;
    if(i==0u && rebuild) cache[0].data= uvec4(refit[0].data.x,counters[0].data.w,1u,cache[0].data.w);
}
@end
@program broad_cache_order broad_cache_order_cs

@cs broad_leaves_cs
@include_block broadphase_types
layout(binding=0) buffer broad_leaves_input_min {BoundsRecord input_minimum[];};
layout(binding=1) buffer broad_leaves_input_max {BoundsRecord input_maximum[];};
layout(binding=2) buffer broad_leaves_keys {BoundsRecord keys[];};
layout(binding=3) buffer broad_leaves_meta {BoundsRecord counters[];};
layout(binding=4) buffer broad_leaves_min {BoundsRecord minimums[];};
layout(binding=5) buffer broad_leaves_max {BoundsRecord maximums[];};
layout(binding=6) buffer broad_leaves_refit {QueryDiagnostics refit_words[];};
layout(binding=7) readonly buffer broad_leaves_params {BoundsRecord settings[];};
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x;
    if(i>=settings[0].data.x) return;
    // Preserve prior leaves during the zero-count preliminary key pass; the
    // sorted refit below will validate and update them from current bounds.
    if(settings[0].data.y==0u && refit_words[0].pair_capacity!=0u) return;
    uvec4 low=uvec4(0u),high=uvec4(0u);
    if(i<counters[0].data.x && counters[0].data.z==0u) {
        uint index=settings[0].data.y==0u ? i : keys[i].data.y;
        uvec3 a=input_minimum[index].data.xyz,b=input_maximum[index].data.xyz;
        if(valid_bounds(a,b)) {low=uvec4(outward(a,true),i+1u);high=uvec4(outward(b,false),0u);}
        else high.w=32u;
    }
    uint leaf=settings[0].data.z+i;
    bool unchanged=i<counters[0].data.x && refit_words[0].pair_capacity!=0u && all(equal(minimums[leaf].data,low)) && all(equal(maximums[leaf].data,high));
    if(unchanged) atomicAdd(refit_words[0].visit_limit,1u);
    else {minimums[leaf].data=low;maximums[leaf].data=high;}
}
@end
@program broad_leaves broad_leaves_cs

@cs broad_tree_cs
@include_block broadphase_types
layout(binding=0) buffer broad_tree_min {BoundsRecord minimums[];};
layout(binding=1) buffer broad_tree_max {BoundsRecord maximums[];};
layout(binding=7) readonly buffer broad_tree_params {BoundsRecord settings[];};
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x;
    if(i>=settings[0].data.y) return;
    uint node=settings[0].data.x+i,left=2u*node+1u,right=left+1u;
    uvec4 a=minimums[left].data,b=minimums[right].data,c=maximums[left].data,d=maximums[right].data;
    uvec3 low=uvec3(0u),high=uvec3(0u);
    if(a.w!=0u && b.w!=0u) {
        low=floatBitsToUint(min(uintBitsToFloat(a.xyz),uintBitsToFloat(b.xyz)));
        high=floatBitsToUint(max(uintBitsToFloat(c.xyz),uintBitsToFloat(d.xyz)));
    } else if(a.w!=0u) {low=a.xyz;high=c.xyz;}
    else if(b.w!=0u) {low=b.xyz;high=d.xyz;}
    minimums[node].data=uvec4(low,max(a.w,b.w));
    maximums[node].data=uvec4(high,c.w|d.w);
}
@end
@program broad_tree broad_tree_cs

@cs broad_check_cs
@include_block broadphase_types
layout(binding=0) buffer broad_check_max {BoundsRecord maximums[];};
layout(binding=1) buffer broad_check_meta {BoundsRecord counters[];};
layout(local_size_x=32) in;
void main() {
    if(gl_GlobalInvocationID.x==0u) {counters[0].data.z|=maximums[0].data.w;counters[0].data.y=0u;}
}
@end
@program broad_check broad_check_cs

@cs broad_keys_cs
@include_block broadphase_types
layout(binding=0) buffer broad_keys_min {BoundsRecord minimums[];};
layout(binding=1) buffer broad_keys_max {BoundsRecord maximums[];};
layout(binding=2) buffer broad_keys_output {BoundsRecord keys[];};
layout(binding=3) buffer broad_keys_meta {BoundsRecord counters[];};
layout(binding=4) readonly buffer broad_keys_static {BoundsRecord flags[];};
layout(binding=7) readonly buffer broad_keys_params {BoundsRecord settings[];};
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x;
    if(i>=settings[0].data.x) return;
    uvec4 key=uvec4(0u);
    if(i<counters[0].data.x && counters[0].data.z==0u) {
        uint node=settings[0].data.z+i;
        vec3 origin=uintBitsToFloat(minimums[0].data.xyz)*0.25;
        vec3 extent=uintBitsToFloat(maximums[0].data.xyz)*0.25-origin;
        vec3 center=uintBitsToFloat(minimums[node].data.xyz)*0.125+uintBitsToFloat(maximums[node].data.xyz)*0.125;
        uvec3 cell=uvec3(0u);
        for(int k=0;k<3;++k) {
            float coordinate=0.5;
            if(extent[k]>=uintBitsToFloat(0x00800000u)) coordinate=clamp(center[k]-origin[k],0.0,extent[k])/extent[k];
            cell[k]=uint(clamp(coordinate,0.0,1.0)*1023.0);
        }
        uint static_leaf=flags[i].data.x!=0u?1u:0u;
        // Static leaves precede dynamic leaves, preserving Morton order in
        // each partition. The retained z bit validates this mapping on refit.
        key=uvec4((static_leaf==0u?0x40000000u:0u)|(spread(cell.x)|(spread(cell.y)<<1u)|(spread(cell.z)<<2u)),i,static_leaf,0u);
    }
    keys[i].data=key;
}
@end
@program broad_keys broad_keys_cs

@block broad_query
@include_block broadphase_types
layout(binding=0) buffer broad_query_min {BoundsRecord minimums[];};
layout(binding=1) buffer broad_query_max {BoundsRecord maximums[];};
layout(binding=2) buffer broad_query_keys {BoundsRecord keys[];};
layout(binding=3) buffer broad_query_filters {BoundsRecord filters[];};
layout(binding=4) buffer broad_query_meta {BoundsRecord counters[];};
layout(binding=7) readonly buffer broad_query_params {BoundsRecord settings[];};
uint escape_node(uint node,uint end) {
    while(node!=0u && (node&1u)==0u) node=(node-1u)/2u;
    return node==0u ? end : node+1u;
}
bool overlap(vec3 low,vec3 high,uint node) {
    return all(lessThanEqual(low,uintBitsToFloat(maximums[node].data.xyz))) &&
           all(lessThanEqual(uintBitsToFloat(minimums[node].data.xyz),high));
}
bool allowed(uint a,uint b) {
    uvec4 x=filters[a].data,y=filters[b].data;
    if(x.z!=0u && x.z==y.z) return (x.z&0x80000000u)==0u;
    return (x.x&y.y)!=0u && (y.x&x.y)!=0u;
}
@end

@cs broad_count_cs
@include_block broad_query
layout(binding=5) buffer broad_count_output {BoundsRecord counts[];};
layout(binding=6) buffer broad_count_diagnostics {QueryDiagnostics diagnostics[];};
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x;
    if(i>=settings[0].data.x) return;
    uint count=0u,visits=0u;
    if(i<counters[0].data.x && counters[0].data.z==0u) {
        uint base=settings[0].data.z,end=2u*base+1u,node=0u,index=keys[i].data.y;
        vec3 low=uintBitsToFloat(minimums[base+i].data.xyz),high=uintBitsToFloat(maximums[base+i].data.xyz);
        while(node<end) {
            if(visits==settings[0].data.w) {atomicOr(diagnostics[0].errors,128u);count=0u;break;}
            ++visits;
            if(minimums[node].data.w>i+1u && overlap(low,high,node)) {
                if(node<base) {node=2u*node+1u;continue;}
                if(allowed(index,keys[node-base].data.y)) ++count;
            }
            node=escape_node(node,end);
        }
    }
    counts[i].data=uvec4(0u,0u,count,visits);
}
@end
@program broad_count broad_count_cs

@cs broad_finish_cs
@include_block broadphase_types
layout(binding=0) buffer broad_finish_meta {BoundsRecord counters[];};
layout(binding=1) buffer broad_finish_diagnostics {QueryDiagnostics diagnostics[];};
layout(local_size_x=32) in;
void main() {
    if(gl_GlobalInvocationID.x!=0u) return;
    uint errors=counters[0].data.z|diagnostics[0].errors;
    diagnostics[0].required_pairs=errors==0u ? counters[0].data.y : 0u;
    if(errors==0u && counters[0].data.y>diagnostics[0].pair_capacity) errors|=64u;
    diagnostics[0].errors=errors;counters[0].data.z=errors;
    if(errors!=0u) counters[0].data.y=0u;
}
@end
@program broad_finish broad_finish_cs

@cs broad_scatter_cs
@include_block broad_query
layout(binding=5) buffer broad_scatter_offsets {BoundsRecord offsets[];};
layout(binding=6) buffer broad_scatter_pairs {BoundsRecord pairs[];};
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x;
    if(i>=settings[0].data.x || i>=counters[0].data.x || counters[0].data.z!=0u) return;
    uint base=settings[0].data.z,end=2u*base+1u,node=0u,index=keys[i].data.y;
    uint address=offsets[i].data.x,visits=0u;
    uint pair_end=i+1u<counters[0].data.x?offsets[i+1u].data.x:counters[0].data.y;
    if(address==pair_end)return;
    vec3 low=uintBitsToFloat(minimums[base+i].data.xyz),high=uintBitsToFloat(maximums[base+i].data.xyz);
    // Same immutable tree/filter traversal as count, which has already passed
    // the visit budget and pool-capacity gates. No partial output is published.
    while(node<end && visits<settings[0].data.w && address<pair_end) {
        ++visits;
        if(minimums[node].data.w>i+1u && overlap(low,high,node)) {
            if(node<base) {node=2u*node+1u;continue;}
            uint other=keys[node-base].data.y;
            if(allowed(index,other)) pairs[address++].data=uvec4(min(index,other),max(index,other),0u,0u);
        }
        node=escape_node(node,end);
    }
}
@end
@program broad_scatter broad_scatter_cs

// A complete <=256-leaf tree fits in WebGPU's minimum 16 KiB workgroup memory.
// Preserve the same binary reduction and leaf ordering as the multi-pass path.
@cs broad_small_tree_cs
@include_block broadphase_types
layout(binding=0) buffer bst_input_min {BoundsRecord input_minimum[];};
layout(binding=1) buffer bst_input_max {BoundsRecord input_maximum[];};
layout(binding=2) buffer bst_keys {BoundsRecord keys[];};
layout(binding=3) buffer bst_meta {BoundsRecord counters[];};
layout(binding=4) buffer bst_min {BoundsRecord minimums[];};
layout(binding=5) buffer bst_max {BoundsRecord maximums[];};
layout(binding=6) buffer bst_refit {QueryDiagnostics refit_words[];};
layout(binding=7) readonly buffer bst_params {BoundsRecord settings[];};
shared uvec4 lows[512];
shared uvec4 highs[512];
layout(local_size_x=128) in;
void main(){
 uint lane=gl_LocalInvocationID.x,n=settings[0].data.x;
 for(uint i=lane;i<n;i+=128u){
  uvec4 low=uvec4(0u),high=uvec4(0u);
  if(i<counters[0].data.x&&counters[0].data.z==0u){
   uint index=settings[0].data.y==0u?i:keys[i].data.y;
   uvec3 a=input_minimum[index].data.xyz,b=input_maximum[index].data.xyz;
   if(valid_bounds(a,b)){low=uvec4(outward(a,true),i+1u);high=uvec4(outward(b,false),0u);}
   else high.w=32u;
  }
  lows[n-1u+i]=low;highs[n-1u+i]=high;
 }
 barrier();
 for(uint count=n/2u;count>0u;count/=2u){
  if(lane<count){
   uint node=count-1u+lane,left=2u*node+1u,right=left+1u;
   uvec4 a=lows[left],b=lows[right],c=highs[left],d=highs[right];
   uvec3 low=uvec3(0u),high=uvec3(0u);
   if(a.w!=0u&&b.w!=0u){low=floatBitsToUint(min(uintBitsToFloat(a.xyz),uintBitsToFloat(b.xyz)));high=floatBitsToUint(max(uintBitsToFloat(c.xyz),uintBitsToFloat(d.xyz)));}
   else if(a.w!=0u){low=a.xyz;high=c.xyz;}
   else if(b.w!=0u){low=b.xyz;high=d.xyz;}
   lows[node]=uvec4(low,max(a.w,b.w));highs[node]=uvec4(high,c.w|d.w);
  }
  barrier();
 }
 for(uint i=lane;i<2u*n-1u;i+=128u){
  if(settings[0].data.y==0u&&refit_words[0].pair_capacity!=0u&&i>=n-1u)continue;
  bool leaf=i>=n-1u,leaf_is_active=leaf&&i-(n-1u)<counters[0].data.x,unchanged=leaf_is_active&&refit_words[0].pair_capacity!=0u&&all(equal(minimums[i].data,lows[i]))&&all(equal(maximums[i].data,highs[i]));
  if(unchanged)atomicAdd(refit_words[0].visit_limit,1u);else{minimums[i].data=lows[i];maximums[i].data=highs[i];}
 }
 if(lane==0u){counters[0].data.z|=highs[0].w;counters[0].data.y=0u;}
}
@end
@program broad_small_tree broad_small_tree_cs

// <=256 proxies: retain Morton order and all public gates in one workgroup.
@cs broad_small_build_cs
@include_block broadphase_types
layout(binding=0) buffer bsb_input_min {BoundsRecord input_minimum[];};
layout(binding=1) buffer bsb_input_max {BoundsRecord input_maximum[];};
layout(binding=2) buffer bsb_filters {BoundsRecord filters[];};
layout(binding=3) buffer bsb_meta {BoundsRecord counters[];};
layout(binding=4) buffer bsb_pairs {BoundsRecord pairs[];};
layout(binding=5) buffer bsb_diagnostics {QueryDiagnostics diagnostics[];};
layout(binding=7) readonly buffer bsb_params {BoundsRecord settings[];};
shared uvec4 lows[256];
shared uvec4 highs[256];
shared uvec4 masks[256];
shared uint keys[256];
shared uint order[256];
shared uint offsets[256];
shared vec3 root_low;
shared vec3 root_high;
shared uint errors;
shared uint pair_count;
layout(local_size_x=128) in;
bool small_pair(uint a,uint b){
 uvec4 x=masks[a],y=masks[b];
 bool permitted=x.z!=0u&&x.z==y.z?(x.z&0x80000000u)==0u:(x.x&y.y)!=0u&&(y.x&x.y)!=0u;
 return permitted&&all(lessThanEqual(uintBitsToFloat(lows[a].xyz),uintBitsToFloat(highs[b].xyz)))&&all(lessThanEqual(uintBitsToFloat(lows[b].xyz),uintBitsToFloat(highs[a].xyz)));
}
void main(){
 uint lane=gl_LocalInvocationID.x,capacity=settings[0].data.x,count=counters[0].data.x;
 uint initial_error=counters[0].data.z|(count>capacity?1u:0u);
 for(uint i=lane;i<256u;i+=128u){
  keys[i]=0u;offsets[i]=0u;lows[i]=uvec4(0u);highs[i]=uvec4(0u);masks[i]=uvec4(0u);
  if(i<count&&initial_error==0u){
   uvec3 low=input_minimum[i].data.xyz,high=input_maximum[i].data.xyz;
   if(valid_bounds(low,high)){lows[i]=uvec4(outward(low,true),0u);highs[i]=uvec4(outward(high,false),0u);masks[i]=filters[i].data;}
   else keys[i]=32u;
  }
 }
 barrier();
 for(uint stride=128u;stride>0u;stride/=2u){if(lane<stride)keys[lane]|=keys[lane+stride];barrier();}
 if(lane==0u){
  errors=initial_error|keys[0];root_low=vec3(0.0);root_high=vec3(0.0);
  if(errors==0u&&count>0u){
   root_low=uintBitsToFloat(lows[0].xyz);root_high=uintBitsToFloat(highs[0].xyz);
   for(uint i=1u;i<count;++i){root_low=min(root_low,uintBitsToFloat(lows[i].xyz));root_high=max(root_high,uintBitsToFloat(highs[i].xyz));}
  }
 }
 barrier();
 for(uint i=lane;i<256u;i+=128u){
  keys[i]=0xffffffffu;order[i]=0xffffffffu;
  if(errors==0u&&i<count){
   vec3 origin=root_low*0.25,extent=root_high*0.25-origin;
   vec3 center=uintBitsToFloat(lows[i].xyz)*0.125+uintBitsToFloat(highs[i].xyz)*0.125;
   uvec3 cell=uvec3(0u);
   for(int k=0;k<3;++k){float coordinate=0.5;if(extent[k]>=uintBitsToFloat(0x00800000u))coordinate=clamp(center[k]-origin[k],0.0,extent[k])/extent[k];cell[k]=uint(clamp(coordinate,0.0,1.0)*1023.0);}
   keys[i]=spread(cell.x)|(spread(cell.y)<<1u)|(spread(cell.z)<<2u);order[i]=i;
  }
 }
 barrier();
 for(uint width=2u;width<=256u;width*=2u)for(uint stride=width/2u;stride>0u;stride/=2u){
  for(uint i=lane;i<256u;i+=128u){uint j=i^stride;if(j>i){
   uint a=keys[i],b=keys[j],ia=order[i],ib=order[j];bool greater=a>b||(a==b&&ia>ib),less=a<b||(a==b&&ia<ib);
   if((i&width)==0u?greater:less){keys[i]=b;keys[j]=a;order[i]=ib;order[j]=ia;}
  }}
  barrier();
 }
 for(uint i=lane;i<256u;i+=128u){
  uint total=0u;
  if(errors==0u&&i<count)for(uint j=i+1u;j<count;++j)if(small_pair(order[i],order[j]))++total;
  offsets[i]=total;
 }
 barrier();
 for(uint stride=1u;stride<256u;stride*=2u){uint j=(lane+1u)*2u*stride-1u;if(j<256u)offsets[j]+=offsets[j-stride];barrier();}
 if(lane==0u){
  pair_count=offsets[255];offsets[255]=0u;
  diagnostics[0].required_pairs=errors==0u?pair_count:0u;
  if(errors==0u&&pair_count>settings[0].data.y)errors|=64u;
  diagnostics[0].pair_capacity=settings[0].data.y;diagnostics[0].errors=errors;diagnostics[0].visit_limit=settings[0].data.w;
  counters[0].data.z=errors;counters[0].data.y=errors==0u?pair_count:0u;
 }
 barrier();
 for(uint stride=128u;stride>0u;stride/=2u){uint j=(lane+1u)*2u*stride-1u;if(j<256u){uint left=offsets[j-stride];offsets[j-stride]=offsets[j];offsets[j]+=left;}barrier();}
 if(errors!=0u)return;
 for(uint i=lane;i<count;i+=128u){
  uint address=offsets[i],end=i+1u<count?offsets[i+1u]:pair_count;
  for(uint j=i+1u;j<count&&address<end;++j)if(small_pair(order[i],order[j])){uint a=order[i],b=order[j];pairs[address++].data=uvec4(min(a,b),max(a,b),0u,0u);}
 }
}
@end
@program broad_small_build broad_small_build_cs

// 257--512 no-refit path.  Keep the shared footprint at the portable 16 KiB
// limit: only the bound reduction is local; the stable radix sort and the
// ordered all-pairs passes use existing storage worklists.
@cs broad_medium_keys_cs
@include_block broadphase_types
layout(binding=0) readonly buffer bmk_input_min {BoundsRecord input_minimum[];};
layout(binding=1) readonly buffer bmk_input_max {BoundsRecord input_maximum[];};
layout(binding=2) readonly buffer bmk_static {BoundsRecord static_flags[];};
layout(binding=3) buffer bmk_meta {BoundsRecord counters[];};
layout(binding=4) buffer bmk_keys {BoundsRecord keys[];};
layout(binding=5) buffer bmk_bounds_min {BoundsRecord bounds_minimum[];};
layout(binding=6) buffer bmk_bounds_max {BoundsRecord bounds_maximum[];};
layout(binding=7) readonly buffer bmk_params {BoundsRecord settings[];};
shared uvec4 medium_lows[512];
shared uvec4 medium_highs[512];
layout(local_size_x=256) in;
void main() {
 uint lane=gl_LocalInvocationID.x,capacity=settings[0].data.x,count=counters[0].data.x;
 for(uint i=lane;i<512u;i+=256u) {
  uvec4 low=uvec4(0u),high=uvec4(0u);
  if(i<count&&i<capacity&&counters[0].data.z==0u) {
   uvec3 a=input_minimum[i].data.xyz,b=input_maximum[i].data.xyz;
   if(valid_bounds(a,b)){low=uvec4(outward(a,true),1u);high=uvec4(outward(b,false),0u);}
   else high.w=32u;
  }
  medium_lows[i]=low;medium_highs[i]=high;
 }
 barrier();
 for(uint width=256u;width>0u;width/=2u) {
  if(lane<width) {
   uvec4 a=medium_lows[lane],b=medium_lows[lane+width],c=medium_highs[lane],d=medium_highs[lane+width];
   uvec3 low=uvec3(0u),high=uvec3(0u);
   if(a.w!=0u&&b.w!=0u){low=floatBitsToUint(min(uintBitsToFloat(a.xyz),uintBitsToFloat(b.xyz)));high=floatBitsToUint(max(uintBitsToFloat(c.xyz),uintBitsToFloat(d.xyz)));}
   else if(a.w!=0u){low=a.xyz;high=c.xyz;}
   else if(b.w!=0u){low=b.xyz;high=d.xyz;}
   medium_lows[lane]=uvec4(low,max(a.w,b.w));medium_highs[lane]=uvec4(high,c.w|d.w);
  }
  barrier();
 }
 if(lane==0u) {
  medium_highs[0].w|=counters[0].data.z|(count>capacity?1u:0u);
  counters[0].data.y=0u;counters[0].data.z=medium_highs[0].w;
 }
 barrier();
 for(uint i=lane;i<capacity;i+=256u) {
  uvec4 key=uvec4(0u);
  if(i<count&&medium_highs[0].w==0u) {
   uvec3 low=outward(input_minimum[i].data.xyz,true),high=outward(input_maximum[i].data.xyz,false);
   bounds_minimum[i].data=uvec4(low,0u);bounds_maximum[i].data=uvec4(high,0u);
   vec3 origin=uintBitsToFloat(medium_lows[0].xyz)*0.25;
   vec3 extent=uintBitsToFloat(medium_highs[0].xyz)*0.25-origin;
   vec3 center=uintBitsToFloat(low)*0.125+uintBitsToFloat(high)*0.125;
   uvec3 cell=uvec3(0u);
   for(int k=0;k<3;++k){float coordinate=0.5;if(extent[k]>=uintBitsToFloat(0x00800000u))coordinate=clamp(center[k]-origin[k],0.0,extent[k])/extent[k];cell[k]=uint(clamp(coordinate,0.0,1.0)*1023.0);}
   uint static_leaf=static_flags[i].data.x!=0u?1u:0u;
   key=uvec4((static_leaf==0u?0x40000000u:0u)|(spread(cell.x)|(spread(cell.y)<<1u)|(spread(cell.z)<<2u)),i,static_leaf,0u);
  } else {bounds_minimum[i].data=uvec4(0u);bounds_maximum[i].data=uvec4(0u);}
  keys[i].data=key;
 }
}
@end
@program broad_medium_keys broad_medium_keys_cs

@block broad_medium_pairs
@include_block broadphase_types
layout(binding=0) readonly buffer bmp_bounds_min {BoundsRecord bounds_minimum[];};
layout(binding=1) readonly buffer bmp_bounds_max {BoundsRecord bounds_maximum[];};
layout(binding=2) readonly buffer bmp_order {BoundsRecord order[];};
layout(binding=3) readonly buffer bmp_filters {BoundsRecord filters[];};
layout(binding=4) readonly buffer bmp_meta {BoundsRecord counters[];};
layout(binding=7) readonly buffer bmp_params {BoundsRecord settings[];};
bool medium_allowed(uint a,uint b) {
 uvec4 x=filters[a].data,y=filters[b].data;
 return x.z!=0u&&x.z==y.z?(x.z&0x80000000u)==0u:(x.x&y.y)!=0u&&(y.x&x.y)!=0u;
}
bool medium_pair(uint a,uint b) {
 return medium_allowed(a,b)&&all(lessThanEqual(uintBitsToFloat(bounds_minimum[a].data.xyz),uintBitsToFloat(bounds_maximum[b].data.xyz)))&&all(lessThanEqual(uintBitsToFloat(bounds_minimum[b].data.xyz),uintBitsToFloat(bounds_maximum[a].data.xyz)));
}
@end

@cs broad_medium_count_cs
@include_block broad_medium_pairs
layout(binding=5) buffer bmc_masks {BroadMaskWord masks[];};
layout(binding=6) buffer bmc_counts {BoundsRecord counts[];};
shared uint medium_counts[256];
layout(local_size_x=256) in;
void main() {
 // Eight lanes own one row in Morton order. Each lane records two words
 // of 32 successive partners so the scatter pass can replay the row.
 uint lane=gl_LocalInvocationID.x, row=gl_WorkGroupID.x*32u+lane/8u;
 uint sub=lane%8u, proxy_count=counters[0].data.x, total=0u;
 for(uint chunk=0u;chunk<2u;++chunk) {
  uint word=sub*2u+chunk,bits=0u;
  if(row<proxy_count&&counters[0].data.z==0u) {
   uint index=order[row].data.y;
   for(uint bit=0u;bit<32u;++bit){
    uint partner=row+1u+word*32u+bit;
    if(partner<proxy_count && medium_pair(index,order[partner].data.y))bits|=1u<<bit;
   }
  }
  if(row<settings[0].data.x)masks[row*16u+word].data=bits;
  total+=bitCount(bits);
 }
 medium_counts[lane]=total;barrier();
 if(sub==0u && row<settings[0].data.x){
  uint count=0u;
  for(uint k=0u;k<8u;++k)count+=medium_counts[lane+k];
  counts[row].data=uvec4(0u,0u,count,0u);
 }
}
@end
@program broad_medium_count broad_medium_count_cs

@cs broad_medium_scatter_cs
@include_block broadphase_types
layout(binding=0) readonly buffer bms_order {BoundsRecord order[];};
layout(binding=1) readonly buffer bms_meta {BoundsRecord counters[];};
layout(binding=2) readonly buffer bms_masks {BroadMaskWord masks[];};
layout(binding=3) readonly buffer bms_offsets {BoundsRecord offsets[];};
layout(binding=4) buffer bms_pairs {BoundsRecord pairs[];};
layout(local_size_x=32) in;
void main() {
 uint row=gl_GlobalInvocationID.x,proxy_count=counters[0].data.x;
 if(row>=proxy_count||counters[0].data.z!=0u)return;
 uint index=order[row].data.y,address=offsets[row].data.x,end=row+1u<proxy_count?offsets[row+1u].data.x:counters[0].data.y;
 // Walking the words and their set bits in ascending order reproduces
 // the left-to-right leaf order of the original tree traversal.
 for(uint word=0u;word<16u && address<end;++word){
  uint bits=masks[row*16u+word].data;
  while(bits!=0u){
   uint partner=row+1u+word*32u+uint(findLSB(bits));
   uint other=order[partner].data.y;
   pairs[address++].data=uvec4(min(index,other),max(index,other),0u,0u);
   bits&=bits-1u;
  }
 }
}
@end
@program broad_medium_scatter broad_medium_scatter_cs
