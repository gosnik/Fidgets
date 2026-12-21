@block gsc_types
struct GscRecord {uvec4 data;};
@end
@cs gsc_filter_cs
@include_block gsc_types
layout(binding=0) buffer gscf_pairs {GscRecord pairs[];};
layout(binding=1) buffer gscf_proxies {GscRecord proxies[];};
layout(binding=2) buffer gscf_metadata {GscRecord metadata[];};
layout(binding=3) buffer gscf_entries {GscRecord entries[];};
layout(binding=4) buffer gscf_compact {GscRecord compact_meta[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;uvec4 m=metadata[0].data;if(i==0u)compact_meta[0].data=uvec4(m.y,0u,m.z,0u);
 if(i>=uint(entries.length()))return;entries[i].data=uvec4(0u);if(m.z!=0u||i>=m.y)return;
 // Pair indices are produced by the owned, capacity-checked broadphase.
 uvec2 pair=pairs[i].data.xy;uint a=proxies[pair.x].data.x,b=proxies[pair.y].data.x;
 if((a==0u&&b==2u)||(a==2u&&b==0u))entries[i].data=uvec4(pair,0u,1u);}
@end
@program gsc_filter gsc_filter_cs
@cs gsc_count_cs
@include_block gsc_types
layout(binding=0) buffer gscc_metadata {GscRecord metadata[];};
layout(binding=1) buffer gscc_compact {GscRecord compact_meta[];};
layout(binding=2) buffer gscc_selected {GscRecord selected[];};
layout(binding=3) buffer gscc_pairs {GscRecord pairs[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;uvec4 c=compact_meta[0].data;uint error=metadata[0].data.z|c.z;
 if(i==0u){metadata[0].data.z=error;metadata[0].data.y=error==0u?c.y:0u;}
 if(i<uint(pairs.length()))pairs[i].data=error==0u&&i<c.y?uvec4(selected[i].data.xy,0u,0u):uvec4(0u);}
@end
@program gsc_count gsc_count_cs
@cs gsc_snapshot_cs
@include_block gsc_types
layout(binding=0) buffer gscs_current {GscRecord current[];};
layout(binding=1) buffer gscs_previous {GscRecord previous[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i<uint(current.length()))previous[i].data=current[i].data;}
@end
@program gsc_snapshot gsc_snapshot_cs

@cs gsc_overlap_cs
@include_block gsc_types
struct GscAtomic {uint proxies; uint contacts; uint flags; uint samples;};
layout(binding=0) buffer gsco_contacts {GscRecord contacts[];};
layout(binding=1) buffer gsco_settings {GscRecord settings[];};
layout(binding=2) buffer gsco_metadata {GscAtomic metadata[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;
 if(i>=metadata[0].contacts||atomicAdd(metadata[0].flags,0u)!=0u)return;
 float gap=uintBitsToFloat(contacts[6u*i+2u].data.w);
 float radius=uintBitsToFloat(contacts[6u*i+3u].data.w);
 if(-gap>uintBitsToFloat(settings[0].data.y)*radius)atomicOr(metadata[0].flags,8388608u);
}
@end
@program gsc_overlap gsc_overlap_cs

@cs gsc_proposal_cs
@include_block gsc_types
layout(binding=0) buffer gscp_grains {GscRecord grains[];};
layout(binding=1) buffer gscp_nodes {GscRecord nodes[];};
layout(binding=2) buffer gscp_initial {GscRecord initial[];};
layout(binding=3) buffer gscp_shared {GscRecord shared_meta[];};
layout(binding=4) buffer gscp_current {GscRecord current[];};
layout(binding=5) buffer gscp_metadata {GscRecord metadata[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,s=uint(current.length())/2u,g=uint(grains.length())/4u;
 if(i==0u){uvec4 m=shared_meta[0].data;metadata[0].data=uvec4(m.x,0u,m.z,m.w);}
 if(i>=s)return;
 current[i].data=initial[i].data;current[s+i].data=initial[s+i].data;
 if(shared_meta[0].data.z!=0u)return;
 if(i<g){current[i].data.xyz=grains[4u*i].data.xyz;current[s+i].data=grains[4u*i+3u].data;}
 else current[i].data.xyz=nodes[i-g].data.xyz;
}
@end
@program gsc_proposal gsc_proposal_cs
@cs gsc_proposal_gate_cs
@include_block gsc_types
layout(binding=0) buffer gscpg_proposal {GscRecord proposal[];};
layout(binding=1) buffer gscpg_shared {GscRecord shared_meta[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x==0u)shared_meta[0].data.z|=proposal[0].data.z;}
@end
@program gsc_proposal_gate gsc_proposal_gate_cs

// Settings are recycled device state: read/write declarations preserve GL WAR ordering.
@cs gsc_timestep_cs
@include_block gsc_types
layout(binding=0) buffer gsct_grain {GscRecord grain_settings[];};
layout(binding=1) buffer gsct_elastic {GscRecord elastic_settings[];};
layout(binding=2) buffer gsct_settings {GscRecord settings[];};
layout(binding=3) buffer gsct_metadata {GscRecord metadata[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;
 uint bits=grain_settings[0].data.x;float dt=uintBitsToFloat(bits),dt2=dt*dt;
 bool valid=bits==elastic_settings[0].data.x&&dt>0.0&&dt2>0.0&&
   (bits&0x7fffffffu)<=0x7f7fffffu&&(floatBitsToUint(dt2)&0x7fffffffu)<=0x7f7fffffu;
 if(!valid)metadata[0].data.z|=524288u;
 settings[0].data.x=valid?bits:0u;
}
@end
@program gsc_timestep gsc_timestep_cs
