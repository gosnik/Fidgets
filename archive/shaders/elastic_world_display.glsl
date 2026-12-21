@vs elastic_world_display_vs
struct ElasticDisplayRecord {uvec4 data;};
layout(binding=0) readonly buffer elastic_display_nodes {ElasticDisplayRecord nodes[];};
layout(binding=1) readonly buffer elastic_display_previous {ElasticDisplayRecord previous[];};
layout(binding=2) readonly buffer elastic_display_topology {ElasticDisplayRecord topology[];};
layout(binding=0) uniform elastic_display_params {mat4 view_projection;vec4 eye;vec4 draw_settings;vec4 visual_settings;};
in vec3 position;
in vec3 normal;
in vec2 texcoord;
out vec3 world_normal;
out vec3 view_direction;
out vec4 color;
out vec2 uv;
out vec4 surface;
vec3 node_position(uint i){return mix(uintBitsToFloat(previous[i].data.xyz),uintBitsToFloat(nodes[i].data.xyz),draw_settings.y);}
void main(){
 uvec4 element=topology[uint(draw_settings.z)+uint(gl_InstanceIndex)].data;
 vec3 a=node_position(element.x),world=a+position*visual_settings.x;
 world_normal=normal;uv=texcoord*2.0;
 if(draw_settings.x==1.0){
  vec3 b=node_position(element.y),delta=b-a;float len=length(delta);
  if(len<1e-7){gl_Position=vec4(2,2,2,1);view_direction=vec3(0,0,1);color=vec4(0);surface=vec4(0);return;}
  vec3 z=delta/len,ref=abs(z.z)>.99?vec3(0,1,0):vec3(0,0,1),x=normalize(cross(ref,z)),y=cross(z,x);
  mat3 basis=mat3(x,y,z);vec3 scale=vec3(visual_settings.y,visual_settings.y,len);
  world=(a+b)*.5+basis*(position*scale);world_normal=normalize(basis*(normal/scale));
 }else if(draw_settings.x==2.0){
  vec3 b=node_position(element.y),c=node_position(element.z),n=cross(b-a,c-a);
  uint corner=uint(gl_VertexIndex)%3u;world=corner==0u?a:corner==1u?b:c;
  world_normal=dot(n,n)>1e-20?normalize(n):vec3(0,0,1);uv=corner==0u?vec2(0):corner==1u?vec2(2,0):vec2(0,2);
 }
 gl_Position=view_projection*vec4(world,1);view_direction=eye.xyz-world;
 const vec3 palette[6]=vec3[6](vec3(1,.34,.36),vec3(.16,.83,.73),vec3(.66,.45,1),vec3(1,.75,.22),vec3(.28,.64,1),vec3(1,.46,.73));
 color=vec4(palette[element.w%6u],1);surface=vec4(.3,1,0,0);
}
@end
@fs elastic_world_display_fs
layout(binding=3) uniform texture2D elastic_material_texture;
layout(binding=0) uniform sampler elastic_material_sampler;
in vec3 world_normal;
in vec3 view_direction;
in vec4 color;
in vec2 uv;
in vec4 surface;
out vec4 frag_color;
void main(){vec3 n=normalize(world_normal),light=normalize(vec3(-.4,-.5,1)),view=normalize(view_direction);
 vec3 tex=texture(sampler2D(elastic_material_texture,elastic_material_sampler),uv).rgb;float pattern=surface.y<.5?tex.r:tex.g;
 float diffuse=max(dot(n,light),0.0),specular=pow(max(dot(n,normalize(light+view)),0.0),mix(120.0,18.0,surface.x));
 float rim=pow(1.0-max(dot(n,view),0.0),3.0);vec3 fill=vec3(.16,.21,.26)*max(0.0,dot(n,normalize(vec3(1,1,.5))));
 frag_color=vec4(color.rgb*pattern*(.38+.62*diffuse+fill)+vec3(.42)*specular*(1.0-surface.x)+color.rgb*.12*rim,color.a);
}
@end
@program elastic_world_display elastic_world_display_vs elastic_world_display_fs
