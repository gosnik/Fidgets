@vs rigid_world_display_vs
struct DisplayRecord {uvec4 data;};
layout(binding=0) readonly buffer display_poses {DisplayRecord poses[];};
layout(binding=1) readonly buffer display_previous {DisplayRecord previous[];};
layout(binding=2) readonly buffer display_shapes {DisplayRecord shapes[];};
layout(binding=4) readonly buffer display_visuals {DisplayRecord visuals[];};
layout(binding=5) readonly buffer display_edges {DisplayRecord edges[];};
layout(binding=6) readonly buffer display_definitions {DisplayRecord definitions[];};
layout(binding=0) uniform world_display_params {mat4 view_projection;vec4 eye;vec4 draw_settings;vec4 link_settings;};
in vec3 position;
in vec3 normal;
in vec2 texcoord;
out vec3 world_normal;
out vec3 view_direction;
out vec4 color;
out vec2 uv;
out vec4 surface;
vec3 rotate_vector(vec4 q,vec3 v){vec3 t=2.0*cross(q.xyz,v);return v+q.w*t+cross(q.xyz,t);}
void main(){uint i=uint(gl_InstanceIndex),n=uint(shapes.length());uvec4 shape=shapes[min(i,n-1u)].data;
 world_normal=vec3(0,0,1);view_direction=vec3(0,0,1);color=vec4(0);uv=vec2(0);surface=vec4(0);
 if(draw_settings.x==2.0||draw_settings.x==4.0){
  uint ia=uint(draw_settings.z),ib=uint(draw_settings.w);
  vec3 ra=vec3(0),rb=vec3(0);
  if(draw_settings.x==4.0){
   uint kind=definitions[3u*i+2u].data.z;
   if(kind!=1u&&kind!=2u){gl_Position=vec4(2,2,2,1);return;}
   ia=edges[i].data.x;ib=edges[i].data.y;
   ra=rotate_vector(uintBitsToFloat(poses[n+ia].data),uintBitsToFloat(definitions[3u*i].data.xyz));
   rb=rotate_vector(uintBitsToFloat(poses[n+ib].data),uintBitsToFloat(definitions[3u*i+1u].data.xyz));
  }
  vec3 a=mix(uintBitsToFloat(previous[ia].data.xyz),uintBitsToFloat(poses[ia].data.xyz),draw_settings.y);
  vec3 b=mix(uintBitsToFloat(previous[ib].data.xyz),uintBitsToFloat(poses[ib].data.xyz),draw_settings.y);
  a+=ra;b+=rb;vec3 delta=b-a;float span=length(delta);
  if(span<1e-6){gl_Position=vec4(2,2,2,1);return;}
  vec3 z=delta/span,x=normalize(cross(abs(z.z)<.9?vec3(0,0,1):vec3(0,1,0),z)),y=cross(z,x);
  mat3 basis=mat3(x,y,z);vec3 size=vec3(link_settings.x,link_settings.x,span);
  vec3 world=(a+b)*.5+basis*(position*size);
  gl_Position=view_projection*vec4(world,1);world_normal=normalize(basis*(normal/size));
  view_direction=eye.xyz-world;color=vec4(1,.75,.22,1);uv=texcoord*2.0;surface=vec4(.2,1,0,0);return;
 }
 if(draw_settings.x>=10.0?(i>=uint(visuals.length())||visuals[i].data.x!=uint(draw_settings.x-10.0)||visuals[i].data.w==0u):(shape.w!=uint(draw_settings.x))){gl_Position=vec4(2,2,2,1);return;}
 vec3 size=uintBitsToFloat(shape.xyz),p=mix(uintBitsToFloat(previous[i].data.xyz),uintBitsToFloat(poses[i].data.xyz),draw_settings.y);
 vec4 a=uintBitsToFloat(previous[n+i].data),b=uintBitsToFloat(poses[n+i].data);if(dot(a,b)<0.0)a=-a;
 vec4 q=normalize(mix(a,b,draw_settings.y));if(draw_settings.x==14.0)size=vec3(4,4,3);vec3 world=p+rotate_vector(q,position*size);
 gl_Position=view_projection*vec4(world,1);world_normal=normalize(rotate_vector(q,normal/size));view_direction=eye.xyz-world;
 const vec3 palette[6]=vec3[6](vec3(1,.34,.36),vec3(.16,.83,.73),vec3(.66,.45,1),vec3(1,.75,.22),vec3(.28,.64,1),vec3(1,.46,.73));
 bool floor_shape=size.x>3.0&&size.y>2.0;color=vec4(floor_shape?vec3(.79,.73,.62):palette[i%6u],1);
 if(draw_settings.x>=10.0)color=vec4(palette[visuals[i].data.y%6u],uintBitsToFloat(visuals[i].data.z));
 uv=texcoord*(floor_shape?3.0:2.0);surface=vec4(shape.w==0u?.12:.3,floor_shape?0.0:1.0,0,0);
}
@end
@fs rigid_world_display_fs
layout(binding=3) uniform texture2D world_material_texture;
layout(binding=0) uniform sampler world_material_sampler;
in vec3 world_normal;
in vec3 view_direction;
in vec4 color;
in vec2 uv;
in vec4 surface;
out vec4 frag_color;
void main(){vec3 n=normalize(world_normal),light=normalize(vec3(-.4,-.5,1)),view=normalize(view_direction);
 vec3 tex=texture(sampler2D(world_material_texture,world_material_sampler),uv).rgb;float pattern=surface.y<.5?tex.r:tex.g;
 float diffuse=max(dot(n,light),0.0),specular=pow(max(dot(n,normalize(light+view)),0.0),mix(120.0,18.0,surface.x));
 float rim=pow(1.0-max(dot(n,view),0.0),3.0);vec3 fill=vec3(.16,.21,.26)*max(0.0,dot(n,normalize(vec3(1,1,.5))));
 frag_color=vec4(color.rgb*pattern*(.38+.62*diffuse+fill)+vec3(.42)*specular*(1.0-surface.x)+color.rgb*.12*rim,color.a);
}
@end
@program rigid_world_display rigid_world_display_vs rigid_world_display_fs
