@block segment_types
struct SegmentRecord {uvec4 data;};
bool finite_bits(uvec4 bits) {
    return all(notEqual(bits&uvec4(0x7f800000u),uvec4(0x7f800000u)));
}
bool finite_sum(vec4 v) {return finite_bits(floatBitsToUint(v));}
uvec4 canonical_bits(uvec4 bits) {
    for(int k=0;k<4;++k) if((bits[k]&0x7f800000u)==0u) bits[k]=0u;
    return bits;
}
// control: has-head, error bits, last head's global input index, head count.
// Order matters: this combines a left prefix with a right interval.
void combine_segment(vec4 a,uvec4 ac,vec4 b,uvec4 bc,out vec4 value,out uvec4 control) {
    uint errors=ac.y|bc.y;
    value=b;
    if(bc.x==0u) {
        // Check the exact finite-range gap with integer representations. WGSL
        // permits different rounding modes, so a rounded half-sum is insufficient.
        uvec4 ab=floatBitsToUint(a),bb=floatBitsToUint(b);
        bool overflow=false;
        for(int k=0;k<4;++k) {
            uint x=ab[k]&0x7fffffffu,y=bb[k]&0x7fffffffu;
            uint larger=max(x,y),smaller=min(x,y);
            if(((ab[k]^bb[k])&0x80000000u)==0u && larger>=0x7f000000u) {
                // Only exponent-254 operands can exceed FLT_MAX in a pair sum.
                // FLT_MAX-larger = integer gap * 2^104, exactly representable.
                uint gap=0x7fffffu-(larger&0x7fffffu);
                uint limit=floatBitsToUint(float(gap)*uintBitsToFloat(0x73800000u));
                if(smaller>limit) overflow=true;
            }
        }
        if(overflow) {errors|=16u;value=vec4(0.0);}
        else value=a+b;
    }
    if(!finite_sum(value)) {errors|=16u;value=vec4(0.0);}
    // Match a defined portable policy even where a backend preserves denormals.
    value=uintBitsToFloat(canonical_bits(floatBitsToUint(value)));
    control=uvec4(ac.x|bc.x,errors,bc.x!=0u ? bc.z : ac.z,ac.w+bc.w);
}
@end

// Recycled data bindings are conservatively read/write for Sokol GL WAR ordering.
// Only immutable setup parameters remain read-only. Each program is a global pass.
@cs segment_prepare_cs
@include_block segment_types
layout(binding=0) buffer seg_prepare_meta {SegmentRecord counters[];};
layout(binding=7) readonly buffer seg_prepare_params {SegmentRecord settings[];};
layout(local_size_x=32) in;
void main() {
    if(gl_GlobalInvocationID.x!=0u) return;
    counters[0].data.y=0u;
    if(counters[0].data.x>settings[0].data.x) counters[0].data.z|=1u;
}
@end
@program segment_prepare segment_prepare_cs

@block segment_tile
shared vec4 tile_sums[128];
shared uvec4 tile_controls[128];
void scan_tile(uint lane,uint i,uint n) {
    barrier();
    for(uint stride=1u;stride<128u;stride*=2u) {
        vec4 b=tile_sums[lane],a=vec4(0.0);
        uvec4 bc=tile_controls[lane],ac=uvec4(0u);
        if(lane>=stride) {a=tile_sums[lane-stride];ac=tile_controls[lane-stride];}
        barrier(); // all neighbour reads finish before any lane overwrites shared data
        vec4 value;uvec4 control;
        combine_segment(a,ac,b,bc,value,control);
        tile_sums[lane]=value;tile_controls[lane]=control;
        barrier();
    }
    if(i<n) {
        prefix_sums[i].data=floatBitsToUint(tile_sums[lane]);
        prefix_controls[i].data=tile_controls[lane];
    }
    if(lane==127u) {
        total_sums[gl_WorkGroupID.x].data=floatBitsToUint(tile_sums[lane]);
        total_controls[gl_WorkGroupID.x].data=tile_controls[lane];
    }
}
@end

@cs segment_scan_cs
@include_block segment_types
layout(binding=0) buffer seg_scan_sums {SegmentRecord sums[];};
layout(binding=1) buffer seg_scan_control {SegmentRecord controls[];};
layout(binding=2) buffer seg_scan_prefix_sums {SegmentRecord prefix_sums[];};
layout(binding=3) buffer seg_scan_prefix_control {SegmentRecord prefix_controls[];};
layout(binding=4) buffer seg_scan_total_sums {SegmentRecord total_sums[];};
layout(binding=5) buffer seg_scan_total_control {SegmentRecord total_controls[];};
layout(binding=7) readonly buffer seg_scan_params {SegmentRecord settings[];};
layout(local_size_x=128) in;
@include_block segment_tile
void main() {
    uint lane=gl_LocalInvocationID.x,i=gl_GlobalInvocationID.x,n=settings[0].data.x;
    tile_sums[lane]=i<n ? uintBitsToFloat(sums[i].data) : vec4(0.0);
    tile_controls[lane]=i<n ? controls[i].data : uvec4(0u);
    scan_tile(lane,i,n);
}
@end
@program segment_scan segment_scan_cs

@cs segment_offset_cs
@include_block segment_types
layout(binding=0) buffer seg_offset_sums {SegmentRecord sums[];};
layout(binding=1) buffer seg_offset_control {SegmentRecord controls[];};
layout(binding=2) buffer seg_offset_parent_sums {SegmentRecord parent_sums[];};
layout(binding=3) buffer seg_offset_parent_control {SegmentRecord parent_controls[];};
layout(binding=7) readonly buffer seg_offset_params {SegmentRecord settings[];};
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x;
    if(i>=settings[0].data.x || i<128u) return;
    uint parent=i/128u-1u;
    vec4 value;uvec4 control;
    combine_segment(uintBitsToFloat(parent_sums[parent].data),parent_controls[parent].data,
                    uintBitsToFloat(sums[i].data),controls[i].data,value,control);
    sums[i].data=floatBitsToUint(value);controls[i].data=control;
}
@end
@program segment_offset segment_offset_cs

// Include errors from every prefix, including offset additions whose overflow
// may cancel before the final segment value. Never validate only the last total.
@cs segment_errors_cs
@include_block segment_types
layout(binding=0) buffer seg_errors_control {SegmentRecord controls[];};
layout(binding=1) buffer seg_errors_child {SegmentRecord child_errors[];};
layout(binding=2) buffer seg_errors_output {SegmentRecord output_errors[];};
layout(binding=7) readonly buffer seg_errors_params {SegmentRecord settings[];};
layout(local_size_x=128) in;
shared uint tile_errors[128];
void main() {
    uint lane=gl_LocalInvocationID.x,i=gl_GlobalInvocationID.x;
    uint errors=0u;
    if(i<settings[0].data.x) {
        errors=controls[i].data.y;
        if(settings[0].data.y!=0u) errors|=child_errors[i].data.y;
    }
    tile_errors[lane]=errors;barrier();
    for(uint stride=64u;stride>0u;stride/=2u) {
        if(lane<stride) tile_errors[lane]|=tile_errors[lane+stride];
        barrier();
    }
    if(lane==0u) output_errors[gl_WorkGroupID.x].data=uvec4(0u,tile_errors[0],0u,0u);
}
@end
@program segment_errors segment_errors_cs

@cs segment_total_cs
@include_block segment_types
layout(binding=0) buffer seg_total_control {SegmentRecord total_controls[];};
layout(binding=1) buffer seg_total_errors {SegmentRecord errors[];};
layout(binding=2) buffer seg_total_meta {SegmentRecord counters[];};
layout(local_size_x=32) in;
void main() {
    if(gl_GlobalInvocationID.x!=0u) return;
    counters[0].data.z|=total_controls[0].data.y|errors[0].data.y;
    counters[0].data.y=counters[0].data.z==0u ? total_controls[0].data.w : 0u;
}
@end
@program segment_total segment_total_cs

@cs segment_scatter_cs
@include_block segment_types
layout(binding=0) buffer seg_scatter_keys {SegmentRecord keys[];};
layout(binding=1) buffer seg_scatter_sums {SegmentRecord sums[];};
layout(binding=2) buffer seg_scatter_control {SegmentRecord controls[];};
layout(binding=3) buffer seg_scatter_segments {SegmentRecord output_segments[];};
layout(binding=4) buffer seg_scatter_values {SegmentRecord output_values[];};
layout(binding=5) buffer seg_scatter_meta {SegmentRecord counters[];};
layout(binding=7) readonly buffer seg_scatter_params {SegmentRecord settings[];};
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x,n=counters[0].data.x;
    if(i>=settings[0].data.x || i>=n || counters[0].data.z!=0u) return;
    if(i+1u<n && keys[i].data.x==keys[i+1u].data.x) return;
    uvec4 control=controls[i].data;
    uint address=control.w-1u;
    output_segments[address].data=uvec4(keys[i].data.x,control.z,i-control.z+1u,0u);
    output_values[address].data=sums[i].data;
}
@end
@program segment_scatter segment_scatter_cs

// Gather directly into the first scan tile; retain the same scan arithmetic.
@cs segment_gather_scan_cs
@include_block segment_types
layout(binding=0) buffer seg_gather_scan_keys {SegmentRecord keys[];};
layout(binding=1) buffer seg_gather_scan_values {SegmentRecord values[];};
layout(binding=6) buffer seg_gather_scan_meta {SegmentRecord counters[];};
layout(binding=2) buffer seg_gather_scan_prefix_sums {SegmentRecord prefix_sums[];};
layout(binding=3) buffer seg_gather_scan_prefix_control {SegmentRecord prefix_controls[];};
layout(binding=4) buffer seg_gather_scan_total_sums {SegmentRecord total_sums[];};
layout(binding=5) buffer seg_gather_scan_total_control {SegmentRecord total_controls[];};
layout(binding=7) readonly buffer seg_gather_scan_params {SegmentRecord settings[];};
layout(local_size_x=128) in;
@include_block segment_tile
void main() {
    uint lane=gl_LocalInvocationID.x,i=gl_GlobalInvocationID.x,n=settings[0].data.x;
    vec4 value=vec4(0.0);
    uvec4 control=uvec4(0u);
    if(i<n && i<counters[0].data.x && counters[0].data.z==0u) {
        uint head=1u;
        if(i>0u && keys[i-1u].data.x==keys[i].data.x) head=0u;
        control=uvec4(head,0u,head!=0u ? i : 0u,head);
        uint index=keys[i].data.y;
        if(index>=n) control.y|=4u;
        else {
            uvec4 bits=values[index].data;
            if(!finite_bits(bits)) control.y|=8u;
            else value=uintBitsToFloat(canonical_bits(bits));
        }
    }
    tile_sums[lane]=value;tile_controls[lane]=control;
    scan_tile(lane,i,n);
}
@end
@program segment_gather_scan segment_gather_scan_cs

// A single workgroup completes at most 128 leaf tiles. The parent scan keeps
// the original padded 128-lane tree, including errors from cancelled prefixes.
@cs segment_finish_cs
@include_block segment_types
layout(binding=0) buffer sf_keys {SegmentRecord keys[];};
layout(binding=1) buffer sf_prefix_sums {SegmentRecord sums[];};
layout(binding=2) buffer sf_prefix_controls {SegmentRecord controls[];};
layout(binding=3) buffer sf_total_sums {SegmentRecord totals[];};
layout(binding=4) buffer sf_total_controls {SegmentRecord total_controls[];};
layout(binding=5) buffer sf_output_segments {SegmentRecord output_segments[];};
layout(binding=6) buffer sf_output_values {SegmentRecord output_values[];};
layout(binding=7) buffer sf_metadata {SegmentRecord counters[];};
layout(local_size_x=128) in;
shared vec4 parent_sums[128];
shared uvec4 parent_controls[128];
shared uint flags[128];
void main() {
    uvec4 metadata=counters[0].data;
    uint lane=gl_LocalInvocationID.x,n=uint(sums.length()),tiles=(n+127u)/128u;
    parent_sums[lane]=lane<tiles?uintBitsToFloat(totals[lane].data):vec4(0.0);
    parent_controls[lane]=lane<tiles?total_controls[lane].data:uvec4(0u);
    barrier();
    // One leaf tile already is the root; do not introduce another FP32 tree.
    if(tiles>1u) {
        for(uint stride=1u;stride<128u;stride*=2u) {
            vec4 b=parent_sums[lane],a=vec4(0.0);
            uvec4 bc=parent_controls[lane],ac=uvec4(0u);
            if(lane>=stride){a=parent_sums[lane-stride];ac=parent_controls[lane-stride];}
            barrier();
            vec4 value;uvec4 control;
            combine_segment(a,ac,b,bc,value,control);
            parent_sums[lane]=value;parent_controls[lane]=control;
            barrier();
        }
    }
    uint error=parent_controls[lane].y;
    for(uint i=lane;i<n;i+=128u) {
        vec4 value=uintBitsToFloat(sums[i].data);uvec4 control=controls[i].data;
        if(i>=128u) {
            uint parent=i/128u-1u;
            vec4 next_value;uvec4 next_control;
            combine_segment(parent_sums[parent],parent_controls[parent],value,control,next_value,next_control);
            value=next_value;control=next_control;
        }
        sums[i].data=floatBitsToUint(value);controls[i].data=control;
        error|=control.y;
    }
    flags[lane]=error;barrier();
    for(uint stride=64u;stride>0u;stride/=2u) {
        if(lane<stride)flags[lane]|=flags[lane+stride];barrier();
    }
    uint failure=metadata.z|flags[0];
    if(lane==0u) {
        counters[0].data.z=failure;
        counters[0].data.y=failure==0u?parent_controls[tiles>1u?127u:0u].w:0u;
    }
    // Each lane consumes only prefixes it wrote, after the whole-batch gate.
    for(uint i=lane;i<n;i+=128u) {
        if(failure!=0u||i>=metadata.x)continue;
        if(i+1u<metadata.x&&keys[i].data.x==keys[i+1u].data.x)continue;
        uvec4 control=controls[i].data;
        uint address=control.w-1u;
        output_segments[address].data=uvec4(keys[i].data.x,control.z,i-control.z+1u,0u);
        output_values[address].data=sums[i].data;
    }
}
@end
@program segment_finish segment_finish_cs
