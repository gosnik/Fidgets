@block relax_types
struct RelaxRecord {uvec4 data;};
struct RelaxAtomic {uint count;uint valid;uint error;uint opaque;};
@end
@cs mcr_clear_cs
@include_block relax_types
layout(binding=0) buffer mcr_grid_degree{RelaxRecord grid_degree[];};
layout(binding=1) buffer mcr_body_degree{RelaxRecord body_degree[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<uint(grid_degree.length()))grid_degree[i].data=uvec4(0u);if(i<uint(body_degree.length()))body_degree[i].data=uvec4(0u);}
@end
@program mcr_clear mcr_clear_cs
@cs mcr_count_cs
@include_block relax_types
layout(binding=0) buffer mcr_pairs{RelaxRecord pairs[];};
layout(binding=1) buffer mcr_metadata{RelaxAtomic metadata[];};
layout(binding=2) buffer mcr_count_grid{RelaxAtomic grid_degree[];};
layout(binding=3) buffer mcr_count_body{RelaxAtomic body_degree[];};
layout(binding=4) buffer mcr_capacity{RelaxRecord output_data[];};
layout(binding=5) buffer mcr_velocities{RelaxRecord velocities[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,capacity=uint(output_data.length())/3u;if(i>=capacity)return;uint count=metadata[0].valid;
 if(count>capacity||count>uint(pairs.length())){atomicOr(metadata[0].error,1u);return;}
 if(i>=count)return;uvec4 pair=pairs[i].data;
 if(pair.x>=uint(grid_degree.length())||pair.y>=uint(body_degree.length())||pair.w!=1u){atomicOr(metadata[0].error,16777216u);return;}
 atomicAdd(grid_degree[pair.x].count,1u);
 if(velocities[pair.y].data.w!=0u)atomicAdd(body_degree[pair.y].count,1u);
}
@end
@program mcr_count mcr_count_cs
@cs mcr_scale_cs
@include_block relax_types
layout(binding=0) buffer mcr_scale_pairs{RelaxRecord pairs[];};
layout(binding=1) buffer mcr_scale_metadata{RelaxRecord metadata[];};
layout(binding=2) buffer mcr_scale_grid{RelaxRecord grid_degree[];};
layout(binding=3) buffer mcr_scale_body{RelaxRecord body_degree[];};
layout(binding=4) buffer mcr_input{RelaxRecord input_data[];};
layout(binding=5) buffer mcr_output{RelaxRecord output_data[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(output_data.length())/3u)return;
 for(uint k=0u;k<3u;++k)output_data[3u*i+k].data=uvec4(0u);
 if(metadata[0].data.z!=0u||i>=metadata[0].data.y)return;
 uvec4 pair=pairs[i].data;float weight=1.0/float(max(grid_degree[pair.x].data.x,body_degree[pair.y].data.x));
 for(uint k=0u;k<3u;++k)output_data[3u*i+k].data=floatBitsToUint(uintBitsToFloat(input_data[3u*i+k].data)*weight);
}
@end
@program mcr_scale mcr_scale_cs
