@block primitive_record
struct PrimitiveRecord {uvec4 data;};
@end
// Reused data bindings are conservatively read/write: the pinned Sokol GL
// hazard tracker tracks prior writes, so this also orders read-to-write reuse.
// Setup-only parameter records remain read-only and are never overwritten.
// Actual access by each pass is documented in docs/gpu-compute-primitives.md.
// Portable integer work-list primitives. Dispatch boundaries order global work;
// barriers below order only the 128 lanes of one scan tile.
@cs primitive_prepare_cs
@include_block primitive_record
layout(binding=0) buffer prepare_meta {PrimitiveRecord counters[];};
layout(binding=4) readonly buffer prepare_params {PrimitiveRecord prepare_settings[];};
layout(local_size_x=32) in;
void main() {
    uvec4 limits=prepare_settings[0].data;
    if(gl_GlobalInvocationID.x!=0u) return;
    if(limits.y!=0u) counters[0].data.x=counters[0].data.z==0u ? counters[0].data.y : 0u;
    counters[0].data.y=0u;
    if(counters[0].data.x>uint(limits.x)) counters[0].data.z|=1u;
}
@end
@program primitive_prepare primitive_prepare_cs

// Stable small-pool sort. Shared keys/permutations consume 8 KiB; payloads stay
// in storage and are gathered once after the network. Integer original indices
// break equal-key ties, including full-width UINT_MAX keys versus padding.
@block primitive_local_sort
@include_block primitive_record
layout(binding=0) buffer small_source {PrimitiveRecord source[];};
layout(binding=1) buffer small_output {PrimitiveRecord destination[];};
layout(binding=2) buffer small_metadata {PrimitiveRecord counters[];};
layout(binding=4) readonly buffer small_parameters {PrimitiveRecord parameters[];};
layout(local_size_x=128) in;
shared uint keys[LOCAL_SORT_CAPACITY];
shared uint permutation[LOCAL_SORT_CAPACITY];
void main(){
 uint lane=gl_LocalInvocationID.x,base=gl_WorkGroupID.x*uint(LOCAL_SORT_CAPACITY);
 uint error=counters[0].data.z;
#if LOCAL_SORT_FUSED
 error|=counters[0].data.x>parameters[0].data.x?1u:0u;
#endif
 uint total=error==0u?counters[0].data.x:0u,count=min(uint(LOCAL_SORT_CAPACITY),total-min(base,total));
 uint mask=0xffffffffu>>(31u-parameters[0].data.z),span=1u;
 while(span<count)span*=2u;
 for(uint i=lane;i<uint(LOCAL_SORT_CAPACITY);i+=128u){keys[i]=i<count?(source[base+i].data.x&mask):0xffffffffu;permutation[i]=i<count?i:0xffffffffu;}
 barrier();
 // Keep barrier control uniform even though the active count comes from storage.
 for(uint width=2u;width<=uint(LOCAL_SORT_CAPACITY);width*=2u){
  for(uint stride=width/2u;stride>0u;stride/=2u){
   if(width<=span)for(uint i=lane;i<uint(LOCAL_SORT_CAPACITY);i+=128u){uint j=i^stride;
    if(i<span&&j>i){uint a=keys[i],b=keys[j],ia=permutation[i],ib=permutation[j];
     bool greater=a>b||(a==b&&ia>ib),less=a<b||(a==b&&ia<ib);
     if((i&width)==0u?greater:less){keys[i]=b;keys[j]=a;permutation[i]=ib;permutation[j]=ia;}
    }
   }
   barrier();
  }
 }
 for(uint i=lane;i<uint(LOCAL_SORT_CAPACITY)&&base+i<parameters[0].data.x;i+=128u)destination[base+i].data=i<count?source[base+permutation[i]].data:uvec4(0u);
#if LOCAL_SORT_FUSED
 if(lane==0u){counters[0].data.z=error;counters[0].data.y=total;}
#endif
}
@end
@cs primitive_sort_32_cs
#define LOCAL_SORT_CAPACITY 32
#define LOCAL_SORT_FUSED 1
@include_block primitive_local_sort
@end
@program primitive_sort_32 primitive_sort_32_cs
@cs primitive_sort_128_cs
#define LOCAL_SORT_CAPACITY 128
#define LOCAL_SORT_FUSED 1
@include_block primitive_local_sort
@end
@program primitive_sort_128 primitive_sort_128_cs
@cs primitive_sort_256_cs
#define LOCAL_SORT_CAPACITY 256
#define LOCAL_SORT_FUSED 1
@include_block primitive_local_sort
@end
@program primitive_sort_256 primitive_sort_256_cs
@cs primitive_sort_512_cs
#define LOCAL_SORT_CAPACITY 512
#define LOCAL_SORT_FUSED 1
@include_block primitive_local_sort
@end
@program primitive_sort_512 primitive_sort_512_cs
@cs primitive_small_sort_cs
#define LOCAL_SORT_CAPACITY 1024
#define LOCAL_SORT_FUSED 1
@include_block primitive_local_sort
@end
@program primitive_small_sort primitive_small_sort_cs
@cs primitive_sort_2048_fused_cs
#define LOCAL_SORT_CAPACITY 2048
#define LOCAL_SORT_FUSED 1
@include_block primitive_local_sort
@end
@program primitive_sort_2048_fused primitive_sort_2048_fused_cs
@cs primitive_medium_sort_cs
#define LOCAL_SORT_CAPACITY 2048
#define LOCAL_SORT_FUSED 0
@include_block primitive_local_sort
@end
@program primitive_medium_sort primitive_medium_sort_cs

@cs primitive_mark_cs
@include_block primitive_record
layout(binding=0) buffer mark_input {PrimitiveRecord records[];};
layout(binding=1) buffer mark_meta {PrimitiveRecord counters[];};
layout(binding=2) buffer mark_values {PrimitiveRecord values[];};
layout(binding=4) readonly buffer mark_params {PrimitiveRecord mark_settings[];};
layout(local_size_x=128) in;
void main() {
    uvec4 options=mark_settings[0].data;
    uint i=gl_GlobalInvocationID.x;
    if(i>=options.x) return;
    uint value=0u;
    if(i<counters[0].data.x && counters[0].data.z==0u) {
        uvec4 r=records[i].data;
        if(options.y==0u) value=r.z;
        else if(options.y==1u) value=1u-((r.x>>options.z)&1u);
        else value=r.w==0u ? 0u : 1u;
    }
    values[i].data=uvec4(value,0u,0u,0u);
}
@end
@program primitive_mark primitive_mark_cs

@cs primitive_scan_cs
@include_block primitive_record
layout(binding=0) buffer scan_input {PrimitiveRecord values[];};
layout(binding=1) buffer scan_prefix {PrimitiveRecord prefix[];};
layout(binding=2) buffer scan_totals {PrimitiveRecord totals[];};
layout(binding=4) readonly buffer scan_params {PrimitiveRecord scan_settings[];};
layout(local_size_x=128) in;
shared uvec2 tile[128];
uvec2 plus_checked(uvec2 a,uvec2 b) {
    uint s=a.x+b.x;
    return uvec2(s,a.y|b.y|uint(s<a.x));
}
void main() {
    uvec4 dimensions=scan_settings[0].data;
    uint lane=gl_LocalInvocationID.x;
    uint i=gl_GlobalInvocationID.x;
    tile[lane]=i<uint(dimensions.x) ? values[i].data.xy : uvec2(0u);
    barrier();
    for(uint stride=1u;stride<128u;stride*=2u) {
        uint j=(lane+1u)*stride*2u-1u;
        if(j<128u) tile[j]=plus_checked(tile[j-stride],tile[j]);
        barrier();
    }
    if(lane==0u) {
        totals[gl_WorkGroupID.x].data=uvec4(tile[127],0u,0u);
        tile[127]=uvec2(0u);
    }
    barrier();
    for(uint stride=64u;stride>0u;stride/=2u) {
        uint j=(lane+1u)*stride*2u-1u;
        if(j<128u) {
            uvec2 left=tile[j-stride];
            tile[j-stride]=tile[j];
            tile[j]=plus_checked(tile[j],left);
        }
        barrier();
    }
    if(i<uint(dimensions.x)) prefix[i].data=uvec4(tile[lane],0u,0u);
}
@end
@program primitive_scan primitive_scan_cs

@cs primitive_offset_cs
@include_block primitive_record
layout(binding=0) buffer offset_prefix {PrimitiveRecord prefix[];};
layout(binding=1) buffer offset_parent {PrimitiveRecord parent[];};
layout(binding=4) readonly buffer offset_params {PrimitiveRecord offset_settings[];};
layout(local_size_x=128) in;
void main() {
    uvec4 dimensions=offset_settings[0].data;
    uint i=gl_GlobalInvocationID.x;
    if(i>=uint(dimensions.x)) return;
    uvec2 a=prefix[i].data.xy, b=parent[i/128u].data.xy;
    uint sum=a.x+b.x;
    prefix[i].data=uvec4(sum,a.y|b.y|uint(sum<a.x),0u,0u);
}
@end
@program primitive_offset primitive_offset_cs

@cs primitive_total_cs
@include_block primitive_record
layout(binding=0) buffer total_input {PrimitiveRecord total[];};
layout(binding=1) buffer total_meta {PrimitiveRecord counters[];};
layout(local_size_x=32) in;
void main() {
    if(gl_GlobalInvocationID.x!=0u) return;
    if(total[0].data.y!=0u) counters[0].data.z|=2u;
    counters[0].data.y=counters[0].data.z==0u ? total[0].data.x : 0u;
}
@end
@program primitive_total primitive_total_cs

@cs primitive_scatter_cs
@include_block primitive_record
layout(binding=0) buffer scatter_input {PrimitiveRecord records[];};
layout(binding=1) buffer scatter_prefix {PrimitiveRecord prefix[];};
layout(binding=2) buffer scatter_output {PrimitiveRecord output_records[];};
layout(binding=3) buffer scatter_meta {PrimitiveRecord counters[];};
layout(binding=4) readonly buffer scatter_params {PrimitiveRecord scatter_settings[];};
layout(local_size_x=128) in;
void main() {
    uvec4 options=scatter_settings[0].data;
    uint i=gl_GlobalInvocationID.x;
    if(i>=options.x || i>=counters[0].data.x || counters[0].data.z!=0u) return;
    uvec4 r=records[i].data;
    uint address=prefix[i].data.x;
    if(options.y==1u) {
        if(((r.x>>options.z)&1u)!=0u) address=counters[0].data.y+i-address;
    } else if(r.w==0u) return;
    output_records[address].data=r;
}
@end
@program primitive_scatter primitive_scatter_cs

@cs primitive_sorted_cs
@include_block primitive_record
layout(binding=0) buffer sorted_meta {PrimitiveRecord counters[];};
layout(local_size_x=32) in;
void main() {
    if(gl_GlobalInvocationID.x!=0u) return;counters[0].data.y=counters[0].data.z==0u ? counters[0].data.x : 0u;}
@end
@program primitive_sorted primitive_sorted_cs

// Mark, exclusive scan and checked total for small work lists in one workgroup.
// 2048 uvec2 values use the portable 16 KiB shared-memory budget.
@block primitive_local_scan_body
@include_block primitive_record
layout(binding=0) buffer local_scan_input {PrimitiveRecord records[];};
layout(binding=1) buffer local_scan_meta {PrimitiveRecord counters[];};
layout(binding=2) buffer local_scan_prefix {PrimitiveRecord prefix[];};
layout(binding=4) readonly buffer local_scan_params {PrimitiveRecord settings[];};
layout(local_size_x=128) in;
shared uvec2 tile[LOCAL_SCAN_CAPACITY];
uvec2 plus_checked(uvec2 a,uvec2 b){uint s=a.x+b.x;return uvec2(s,a.y|b.y|uint(s<a.x));}
void main(){
 uint lane=gl_LocalInvocationID.x;uvec4 options=settings[0].data;
 uint error=counters[0].data.z|(counters[0].data.x>options.x?1u:0u);
 for(uint i=lane;i<uint(LOCAL_SCAN_CAPACITY);i+=128u){
  uint value=0u;
  if(i<options.x&&i<counters[0].data.x&&error==0u){
   uvec4 r=records[i].data;
   value=options.y==0u?r.z:options.y==1u?1u-((r.x>>options.z)&1u):uint(r.w!=0u);
  }
  tile[i]=uvec2(value,0u);
 }
 barrier();
 for(uint stride=1u;stride<uint(LOCAL_SCAN_CAPACITY);stride*=2u){
  for(uint k=lane;k<uint(LOCAL_SCAN_CAPACITY)/(2u*stride);k+=128u){uint j=(k+1u)*2u*stride-1u;tile[j]=plus_checked(tile[j-stride],tile[j]);}
  barrier();
 }
 if(lane==0u){
  counters[0].data.z=error|(tile[LOCAL_SCAN_CAPACITY-1].y!=0u?2u:0u);
  counters[0].data.y=counters[0].data.z==0u?tile[LOCAL_SCAN_CAPACITY-1].x:0u;
  tile[LOCAL_SCAN_CAPACITY-1]=uvec2(0u);
 }
 barrier();
 for(uint stride=uint(LOCAL_SCAN_CAPACITY)/2u;stride>0u;stride/=2u){
  for(uint k=lane;k<uint(LOCAL_SCAN_CAPACITY)/(2u*stride);k+=128u){uint j=(k+1u)*2u*stride-1u;uvec2 left=tile[j-stride];tile[j-stride]=tile[j];tile[j]=plus_checked(tile[j],left);}
  barrier();
 }
 for(uint i=lane;i<options.x;i+=128u)prefix[i].data=uvec4(tile[i],0u,0u);
}
@end
@cs primitive_scan_32_cs
#define LOCAL_SCAN_CAPACITY 32
@include_block primitive_local_scan_body
@end
@program primitive_scan_32 primitive_scan_32_cs
@cs primitive_scan_128_cs
#define LOCAL_SCAN_CAPACITY 128
@include_block primitive_local_scan_body
@end
@program primitive_scan_128 primitive_scan_128_cs
@cs primitive_scan_256_cs
#define LOCAL_SCAN_CAPACITY 256
@include_block primitive_local_scan_body
@end
@program primitive_scan_256 primitive_scan_256_cs
@cs primitive_scan_512_cs
#define LOCAL_SCAN_CAPACITY 512
@include_block primitive_local_scan_body
@end
@program primitive_scan_512 primitive_scan_512_cs
@cs primitive_scan_1024_cs
#define LOCAL_SCAN_CAPACITY 1024
@include_block primitive_local_scan_body
@end
@program primitive_scan_1024 primitive_scan_1024_cs
@cs primitive_scan_2048_cs
#define LOCAL_SCAN_CAPACITY 2048
@include_block primitive_local_scan_body
@end
@program primitive_scan_2048 primitive_scan_2048_cs


// Merge two adjacent stable runs. Left-run ties precede right-run ties; within
// each run the original order is retained. Every active record has one output.
@block primitive_merge_runs
@include_block primitive_record
layout(binding=0) buffer merge_source {PrimitiveRecord source[];};
layout(binding=1) buffer merge_output {PrimitiveRecord destination[];};
layout(binding=2) buffer merge_metadata {PrimitiveRecord counters[];};
layout(binding=4) readonly buffer merge_parameters {PrimitiveRecord parameters[];};
layout(local_size_x=128) in;
void main(){
 uint i=gl_GlobalInvocationID.x,capacity=parameters[0].data.x;
 if(i>=capacity)return;
 uint count=counters[0].data.z==0u?counters[0].data.x:0u;
 if(i>=count){destination[i].data=uvec4(0u);return;}
 uint width=uint(MERGE_RUN_WIDTH),block_begin=(i/(2u*width))*(2u*width);
 bool left=i<block_begin+width;
 uint own_begin=left?block_begin:block_begin+width;
 uint other_begin=min(left?block_begin+width:block_begin,count);
 uint other_end=min(other_begin+width,left?count:min(block_begin+width,count));
 uint mask=0xffffffffu>>(31u-parameters[0].data.z),key=source[i].data.x&mask;
 uint lo=other_begin,hi=other_end;
 while(lo<hi){uint middle=lo+(hi-lo)/2u,value=source[middle].data.x&mask;
  if(value<key||(!left&&value==key))lo=middle+1u;else hi=middle;
 }
 uint address=block_begin+(i-own_begin)+(lo-other_begin);
 destination[address].data=source[i].data;
}
@end
@cs primitive_merge_2048_cs
#define MERGE_RUN_WIDTH 2048
@include_block primitive_merge_runs
@end
@program primitive_merge_2048 primitive_merge_2048_cs
@cs primitive_merge_4096_cs
#define MERGE_RUN_WIDTH 4096
@include_block primitive_merge_runs
@end
@program primitive_merge_4096 primitive_merge_4096_cs
