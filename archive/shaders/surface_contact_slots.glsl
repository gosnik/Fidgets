@block surface_owner_types
struct SurfaceOwnerRecord {uvec4 data;};
struct SurfaceOwnerAtomic {uint count;uint valid;uint flags;uint reserved_word;};
bool owner_finite(float x){return (floatBitsToUint(x)&0x7fffffffu)<=0x7f7fffffu;}
bool owner_finite3(vec3 x){return all(lessThanEqual(floatBitsToUint(x)&uvec3(0x7fffffffu),uvec3(0x7f7fffffu)));}
@end
@cs surface_owner_prepare_cs
@include_block surface_owner_types
layout(binding=0) readonly buffer sop_input {SurfaceOwnerRecord input_meta[];};
layout(binding=1) readonly buffer sop_parameters {SurfaceOwnerRecord parameters[];};
layout(binding=2) buffer sop_control {SurfaceOwnerRecord control[];};
layout(binding=3) buffer sop_output {SurfaceOwnerRecord output_meta[];};
layout(local_size_x=32) in;
void main(){if(gl_GlobalInvocationID.x!=0u)return;uvec4 m=input_meta[0].data,p=parameters[0].data;
 if(m.x>p.z||m.w>p.w||m.y>parameters[1].data.x)m.z|=1u;
 control[0].data=m;output_meta[0].data=uvec4(p.x,m.y,m.z,p.y);
}
@end
@program surface_owner_prepare surface_owner_prepare_cs
@cs surface_owner_map_cs
@include_block surface_owner_types
layout(binding=0) readonly buffer som_contacts {SurfaceOwnerRecord contacts[];};
layout(binding=1) readonly buffer som_control {SurfaceOwnerRecord control[];};
layout(binding=2) readonly buffer som_owners {SurfaceOwnerRecord owners[];};
layout(binding=3) readonly buffer som_materials {SurfaceOwnerRecord materials[];};
layout(binding=4) readonly buffer som_parameters {SurfaceOwnerRecord parameters[];};
layout(binding=5) buffer som_definitions {SurfaceOwnerRecord definitions[];};
layout(binding=6) buffer som_patches {SurfaceOwnerRecord patches[];};
layout(binding=7) buffer som_metadata {SurfaceOwnerAtomic metadata[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x;if(i>=parameters[1].data.x)return;
 definitions[i].data=uvec4(0xffffffffu);for(uint k=0u;k<3u;++k)patches[3u*i+k].data=uvec4(0u);
 uvec4 m=control[0].data,p=parameters[0].data;if(m.z!=0u||i>=m.y)return;
 uvec4 proxy=contacts[6u*i].data,ids=contacts[6u*i+1u].data;
 if(proxy.x>=m.x||proxy.y>=m.x||proxy.x==proxy.y||any(greaterThanEqual(ids,uvec4(m.w)))){atomicOr(metadata[0].flags,4u);return;}
 uvec4 r=owners[ids.x].data,a=owners[ids.y].data,b=owners[ids.z].data,c=owners[ids.w].data;
 if(r.x!=1u||a.x!=2u||b.x!=2u||c.x!=2u){atomicOr(metadata[0].flags,1024u);return;}
 if(r.y>=p.x||a.y>=p.y||b.y>=p.y||c.y>=p.y||a.y==b.y||a.y==c.y||b.y==c.y){atomicOr(metadata[0].flags,4u);return;}
 vec4 weights=uintBitsToFloat(contacts[6u*i+2u].data),plane=uintBitsToFloat(contacts[6u*i+3u].data);
 vec3 local=uintBitsToFloat(contacts[6u*i+4u].data.xyz),point=uintBitsToFloat(contacts[6u*i+5u].data.xyz);
 if(contacts[6u*i+4u].data.w!=1u){atomicOr(metadata[0].flags,4096u);return;}
 float mr=uintBitsToFloat(materials[proxy.x].data.x),mt=uintBitsToFloat(materials[proxy.y].data.x);
 if(!owner_finite3(weights.xyz)||!owner_finite(weights.w)||any(lessThan(weights.xyz,vec3(0.0)))||abs(weights.x+weights.y+weights.z-1.0)>1e-4||
    !owner_finite3(plane.xyz)||abs(dot(plane.xyz,plane.xyz)-1.0)>1e-4||!owner_finite(plane.w)||plane.w<0.0||
    !owner_finite3(local)||!owner_finite3(point)||!owner_finite(mr)||mr<0.0||!owner_finite(mt)||mt<0.0){atomicOr(metadata[0].flags,524288u);return;}
 float friction=sqrt(mr)*sqrt(mt);if(!owner_finite(friction)){atomicOr(metadata[0].flags,524288u);return;}
 definitions[i].data=uvec4(r.y,a.y,b.y,c.y);
 patches[3u*i].data=floatBitsToUint(vec4(weights.xyz,friction));
 patches[3u*i+1u].data=contacts[6u*i+3u].data;patches[3u*i+2u].data=contacts[6u*i+4u].data;
}
@end
@program surface_owner_map surface_owner_map_cs
