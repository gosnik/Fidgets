@cs incidence_fixture_update_cs
struct IncidenceFixtureRecord {uvec4 data;};
layout(binding=0) buffer ifix_topology {IncidenceFixtureRecord topology[];};
layout(binding=1) buffer ifix_vertices {IncidenceFixtureRecord vertices[];};
layout(binding=2) buffer ifix_meta {IncidenceFixtureRecord metadata[];};
layout(binding=3) readonly buffer ifix_diagnostics {IncidenceFixtureRecord diagnostics[];};
layout(binding=4) buffer ifix_stats {IncidenceFixtureRecord stats[];};
layout(binding=7) readonly buffer ifix_command {IncidenceFixtureRecord commands[];};
layout(local_size_x=128) in;
void main(){uint i=gl_GlobalInvocationID.x,mode=commands[0].data.x;
 if(i==0u){
  stats[0].data=uvec4(metadata[0].data.y,metadata[0].data.z,0u,0u);
  metadata[0].data.y=mode==29u?129u:mode==30u?0u:diagnostics[0].data.x;
  if(mode==31u||mode==33u)vertices[0].data.x=1u;
  if(mode==32u)topology[0].data.x=metadata[0].data.x;
  // An explicit fixture reset boundary, distinct from a sticky failed rebuild.
  if(mode==33u)metadata[0].data.z=0u;
 }
 if((mode==28u||mode==29u)&&i<129u)topology[i].data=uvec4(i,i+1u,i+2u,0xffffffffu);
}
@end
@program incidence_fixture_update incidence_fixture_update_cs
