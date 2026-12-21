@cs cache_fixture_update_cs
struct CacheFixtureRecord {uvec4 data;};
layout(binding=0) buffer cache_fixture_contacts {CacheFixtureRecord contacts[];};
layout(binding=1) buffer cache_fixture_owners {CacheFixtureRecord owners[];};
layout(binding=2) buffer cache_fixture_materials {CacheFixtureRecord materials[];};
layout(binding=3) buffer cache_fixture_settings {CacheFixtureRecord settings[];};
layout(binding=4) buffer cache_fixture_physics {CacheFixtureRecord physics[];};
layout(binding=5) buffer cache_fixture_collision {CacheFixtureRecord collision[];};
layout(binding=6) buffer cache_fixture_working {CacheFixtureRecord working[];};
layout(binding=7) readonly buffer cache_fixture_parameters {CacheFixtureRecord parameters[];};
layout(local_size_x=128) in;
void main(){
 uint i=gl_GlobalInvocationID.x;uvec4 p=parameters[0].data;
 if(p.w==2u){if(i==0u){physics[0].data.z|=32768u;physics[0].data.y=0u;}return;}
 if(p.w==0u){if(i>=collision[0].data.y)return;float v=float(i+1u);uint base=11u*i;
  working[base+8u].data=uvec4(floatBitsToUint(vec3(-v,.125*v,.25*v)),0u);
  if(parameters[1].data.x==24u)working[base+8u].data.x=0x7fc00000u;
  working[base+9u].data=uvec4(floatBitsToUint(vec3(10.0,20.0,30.0)+vec3(float(i))),0u);
  working[base+7u].data.w=parameters[1].data.x==10u?0u:1u;
  working[base+4u].data.y=floatBitsToUint(uintBitsToFloat(working[base+4u].data.y)+.005);
  working[base+5u].data.y=floatBitsToUint(uintBitsToFloat(working[base+5u].data.y)+.005);return;
 }
 if(i==0u){physics[0].data=parameters[1].data;collision[0].data=parameters[2].data;settings[0].data=parameters[3].data;}
 if(i<4u*p.z)contacts[i].data=parameters[4u+i].data;
 if(i<p.y){owners[i].data=parameters[4u+4u*p.z+i].data;materials[i].data=parameters[4u+4u*p.z+p.y+i].data;}
}
@end
@program cache_fixture_update cache_fixture_update_cs
