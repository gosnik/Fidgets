@block pack_types
struct PackRecord {uvec4 data;};
struct PackMeta {uint count;uint valid;uint error;uint opaque;};
@end
@cs mcp_prepare_cs
@include_block pack_types
layout(binding=0) buffer mcp_source{PackRecord source[];};
layout(binding=1) buffer mcp_meta{PackRecord metadata[];};
layout(binding=2) buffer mcp_output{PackRecord output_data[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uint count=source[0].data.y,error=source[0].data.z;if(count>uint(output_data.length())/8u)error|=1u;metadata[0].data=uvec4(error==0u?count:0u,0u,error,source[0].data.w);}
@end
@program mcp_prepare mcp_prepare_cs
@cs mcp_grid_cs
@include_block pack_types
layout(binding=0) buffer mcp_pairs{PackRecord pairs[];};
layout(binding=1) buffer mcp_normals{PackRecord normals[];};
layout(binding=2) buffer mcp_nodes{PackRecord nodes[];};
layout(binding=3) buffer mcp_geometry{PackRecord geometry[];};
layout(binding=4) buffer mcp_grid_meta{PackMeta metadata[];};
layout(binding=5) buffer mcp_grid_output{PackRecord output_data[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(output_data.length())/8u)return;for(uint k=0u;k<8u;++k)output_data[8u*i+k].data=uvec4(0u);if(i>=metadata[0].count)return;
 if(i>=uint(pairs.length())){atomicOr(metadata[0].error,1u);return;}uvec4 pair=pairs[i].data;uvec3 dims=geometry[1].data.xyz;
 if(pair.x>=uint(nodes.length())||pair.z>=uint(normals.length())||pair.w!=1u||any(lessThan(dims,uvec3(3u)))||any(greaterThan(dims,uvec3(128u)))){atomicOr(metadata[0].error,16777216u);return;}
 if(dims.x*dims.y*dims.z!=uint(nodes.length())){atomicOr(metadata[0].error,1u);return;}
 vec4 grid=uintBitsToFloat(geometry[0].data);vec3 point=grid.xyz+grid.w*vec3(pair.x%dims.x,(pair.x/dims.x)%dims.y,pair.x/(dims.x*dims.y));
 output_data[8u*i].data=nodes[pair.x].data;output_data[8u*i+4u].data=floatBitsToUint(vec4(point,0.0));output_data[8u*i+5u].data=uvec4(normals[pair.z].data.xyz,0u);
}
@end
@program mcp_grid mcp_grid_cs
@cs mcp_body_cs
@include_block pack_types
layout(binding=0) buffer mcp_body_pairs{PackRecord pairs[];};
layout(binding=1) buffer mcp_poses{PackRecord poses[];};
layout(binding=2) buffer mcp_velocities{PackRecord velocities[];};
layout(binding=3) buffer mcp_properties{PackRecord properties[];};
layout(binding=4) buffer mcp_materials{PackRecord materials[];};
layout(binding=5) buffer mcp_body_meta{PackMeta metadata[];};
layout(binding=6) buffer mcp_body_output{PackRecord output_data[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=uint(output_data.length())/8u||i>=metadata[0].count)return;if(i>=uint(pairs.length())){atomicOr(metadata[0].error,1u);return;}
 uint b=pairs[i].data.y,capacity=uint(properties.length());if(b>=capacity){atomicOr(metadata[0].error,1u);return;}uint mode=velocities[b].data.w;if(mode>2u){atomicOr(metadata[0].error,16777216u);return;}
 output_data[8u*i+1u].data=uvec4(mode==0u?uvec3(0u):velocities[b].data.xyz,mode==1u?properties[b].data.x:0u);
 output_data[8u*i+2u].data=uvec4(mode==0u?uvec3(0u):velocities[capacity+b].data.xyz,materials[b].data.x);
 output_data[8u*i+3u].data=uvec4(poses[b].data.xyz,0u);
 output_data[8u*i+6u].data=uvec4(mode==1u?properties[b].data.yzw:uvec3(0u),0u);
 output_data[8u*i+7u].data=poses[capacity+b].data;
}
@end
@program mcp_body mcp_body_cs
