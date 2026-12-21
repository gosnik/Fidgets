@block reduce_types
struct ReduceRecord {uvec4 data;};
struct ReduceAtomic {uint count;uint valid;uint error;uint opaque;};
@end
@cs mci_prepare_cs
@include_block reduce_types
layout(binding=0) buffer mci_source{ReduceRecord source[];};
layout(binding=1) buffer mci_metadata{ReduceRecord metadata[];};
layout(binding=2) buffer mci_linear{ReduceRecord linear[];};
layout(binding=3) buffer mci_angular{ReduceRecord angular[];};
layout(binding=4) buffer mci_control{ReduceRecord control[];};
layout(binding=5) buffer mci_order_metadata{ReduceRecord cached_order[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<uint(linear.length())){linear[i].data=uvec4(0u);angular[i].data=uvec4(0u);}if(i==0u){uvec4 m=source[0].data;uint error=m.z;if(m.y>control[0].data.z)error|=1u;uvec4 order=cached_order[0].data;if(error==0u&&order.w!=0u){error|=order.z;if(2u*m.y!=order.x)error|=1u;}metadata[0].data=uvec4(error==0u?2u*m.y:0u,0u,error,m.w);}}
@end
@program mci_prepare mci_prepare_cs
@cs mci_gather_cs
@include_block reduce_types
layout(binding=0) buffer mci_pairs{ReduceRecord pairs[];};
layout(binding=1) buffer mci_impulses{ReduceRecord impulses[];};
layout(binding=2) buffer mci_gather_metadata{ReduceAtomic metadata[];};
layout(binding=3) buffer mci_keys{ReduceRecord keys[];};
layout(binding=4) buffer mci_values_linear{ReduceRecord linear[];};
layout(binding=5) buffer mci_values_angular{ReduceRecord angular[];};
layout(binding=6) buffer mci_gather_control{ReduceRecord control[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(keys.length())/2u)return;for(uint k=0u;k<2u;++k){keys[2u*i+k].data=uvec4(0u);linear[2u*i+k].data=uvec4(0u);angular[2u*i+k].data=uvec4(0u);}if(2u*i>=metadata[0].count)return;
 if(i>=uint(pairs.length())){atomicOr(metadata[0].error,1u);return;}uvec4 pair=pairs[i].data,c=control[0].data;
 if(pair.x>=c.x||pair.y>=c.y||pair.w!=1u){atomicOr(metadata[0].error,16777216u);return;}
 keys[2u*i].data=uvec4(pair.x,2u*i,0u,1u);keys[2u*i+1u].data=uvec4(c.x+pair.y,2u*i+1u,0u,1u);
 linear[2u*i].data=impulses[3u*i].data;linear[2u*i+1u].data=impulses[3u*i+1u].data;angular[2u*i+1u].data=impulses[3u*i+2u].data;
}
@end
@program mci_gather mci_gather_cs
@cs mci_scatter_cs
@include_block reduce_types
layout(binding=0) buffer mci_segments{ReduceRecord segments[];};
layout(binding=1) buffer mci_sums{ReduceRecord sums[];};
layout(binding=2) buffer mci_scatter_metadata{ReduceRecord metadata[];};
layout(binding=3) buffer mci_output{ReduceRecord output_data[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(metadata[0].data.z!=0u||i>=metadata[0].data.y)return;uint owner=segments[i].data.x;if(owner<uint(output_data.length()))output_data[owner].data=sums[i].data;}
@end
@program mci_scatter mci_scatter_cs
@cs mci_finish_cs
@include_block reduce_types
layout(binding=0) buffer mci_finish_metadata{ReduceRecord metadata[];};
layout(binding=1) buffer mci_finish_source{ReduceRecord source[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;source[0].data.z|=metadata[0].data.z;if(source[0].data.z!=0u)source[0].data.y=0u;}
@end
@program mci_finish mci_finish_cs

// Ownership depends only on the frozen boundary pairs, not iteration impulses.
@cs mci_order_cs
@include_block reduce_types
layout(binding=0) buffer mci_order_pairs{ReduceRecord pairs[];};
layout(binding=1) buffer mci_order_meta{ReduceAtomic metadata[];};
layout(binding=2) buffer mci_order_keys{ReduceRecord keys[];};
layout(binding=3) buffer mci_order_control{ReduceRecord control[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(keys.length())/2u)return;
 keys[2u*i].data=uvec4(0u);keys[2u*i+1u].data=uvec4(0u);
 if(2u*i>=metadata[0].count)return;
 if(i>=uint(pairs.length())){atomicOr(metadata[0].error,1u);return;}
 uvec4 pair=pairs[i].data,c=control[0].data;
 if(pair.x>=c.x||pair.y>=c.y||pair.w!=1u){atomicOr(metadata[0].error,16777216u);return;}
 keys[2u*i].data=uvec4(pair.x,2u*i,0u,1u);
 keys[2u*i+1u].data=uvec4(c.x+pair.y,2u*i+1u,0u,1u);
}
@end
@program mci_order mci_order_cs
@cs mci_order_save_cs
@include_block reduce_types
layout(binding=0) buffer mci_order_save_source{ReduceRecord source[];};
layout(binding=1) buffer mci_order_save_output{ReduceRecord destination[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u)destination[0].data=uvec4(source[0].data.xyz,1u);}
@end
@program mci_order_save mci_order_save_cs
