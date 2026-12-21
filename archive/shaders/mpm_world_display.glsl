@vs mpm_world_display_vs
struct MpmDisplayRecord {uvec4 data;};
layout(binding=0) readonly buffer mpm_display_points {MpmDisplayRecord points[];};
layout(binding=1) readonly buffer mpm_display_previous {MpmDisplayRecord previous[];};
layout(binding=2) readonly buffer mpm_display_metadata {MpmDisplayRecord metadata[];};
layout(binding=0) uniform mpm_display_params {mat4 view_projection;vec4 eye;vec4 draw_settings;};
in vec3 position;
in vec3 normal;
in vec2 texcoord;
out vec3 world_normal;
out vec3 view_direction;
out vec4 color;
out vec2 uv;
out vec4 surface;
void main(){uint i=uint(gl_InstanceIndex);
 world_normal=vec3(0,0,1);view_direction=vec3(0,0,1);color=vec4(0);uv=vec2(0);surface=vec4(0);
 // Draw accepted particles even when the latest attempt was rejected.
 if(i>=metadata[0].data.x){gl_Position=vec4(2,2,2,1);return;}
 vec4 particle=uintBitsToFloat(points[9u*i].data);
 float volume=uintBitsToFloat(points[9u*i+1u].data.w)*uintBitsToFloat(points[9u*i+8u].data.x);
 float diameter=2.0*pow(max(volume,1e-12)*0.2387324146,1.0/3.0);
 vec3 p=mix(uintBitsToFloat(previous[9u*i].data.xyz),particle.xyz,draw_settings.x),world=p+position*diameter;
 gl_Position=view_projection*vec4(world,1);world_normal=normal;view_direction=eye.xyz-world;
 const vec3 palette[6]=vec3[6](vec3(1,.34,.36),vec3(.16,.83,.73),vec3(.66,.45,1),vec3(1,.75,.22),vec3(.28,.64,1),vec3(1,.46,.73));
 color=vec4(palette[i%6u],1);uv=texcoord*2.0;surface=vec4(.12,1,0,0);
}
@end
@fs mpm_world_display_fs
layout(binding=3) uniform texture2D mpm_material_texture;
layout(binding=0) uniform sampler mpm_material_sampler;
in vec3 world_normal;
in vec3 view_direction;
in vec4 color;
in vec2 uv;
in vec4 surface;
out vec4 frag_color;
void main(){vec3 n=normalize(world_normal),light=normalize(vec3(-.4,-.5,1)),view=normalize(view_direction);
 vec3 tex=texture(sampler2D(mpm_material_texture,mpm_material_sampler),uv).rgb;float pattern=surface.y<.5?tex.r:tex.g;
 float diffuse=max(dot(n,light),0.0),specular=pow(max(dot(n,normalize(light+view)),0.0),mix(120.0,18.0,surface.x));
 float rim=pow(1.0-max(dot(n,view),0.0),3.0);vec3 fill=vec3(.16,.21,.26)*max(0.0,dot(n,normalize(vec3(1,1,.5))));
 frag_color=vec4(color.rgb*pattern*(.38+.62*diffuse+fill)+vec3(.42)*specular*(1.0-surface.x)+color.rgb*.12*rim,color.a);
}
@end
@program mpm_world_display mpm_world_display_vs mpm_world_display_fs
