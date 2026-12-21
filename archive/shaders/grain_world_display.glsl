@vs grain_world_display_vs
struct GrainDisplayRecord {uvec4 data;};
layout(binding=0) readonly buffer grain_display_spheres {GrainDisplayRecord spheres[];};
layout(binding=1) readonly buffer grain_display_previous {GrainDisplayRecord previous[];};
layout(binding=2) readonly buffer grain_display_rotations {GrainDisplayRecord rotations[];};
layout(binding=3) readonly buffer grain_display_identities {GrainDisplayRecord identities[];};
layout(binding=4) readonly buffer grain_display_metadata {GrainDisplayRecord metadata[];};
layout(binding=0) uniform grain_display_params {mat4 view_projection;vec4 eye;vec4 draw_settings;};
in vec3 position;
in vec3 normal;
in vec2 texcoord;
out vec3 world_normal;
out vec3 view_direction;
out vec4 color;
out vec2 uv;
out vec4 surface;
vec3 rotate_vector(vec4 q,vec3 v){vec3 t=2.0*cross(q.xyz,v);return v+q.w*t+cross(q.xyz,t);}
void main(){uint i=uint(gl_InstanceIndex);
 world_normal=vec3(0,0,1);view_direction=vec3(0,0,1);color=vec4(0);uv=vec2(0);surface=vec4(0);
 // A rejected interval retains visible accepted state. Its valid-prefix word
 // becomes zero, so rendering uses slot prefix and per-slot identity instead.
 if(i>=metadata[0].data.x||identities[i].data.y!=1u){gl_Position=vec4(2,2,2,1);return;}
 vec4 sphere=uintBitsToFloat(spheres[i].data),q=normalize(uintBitsToFloat(rotations[i].data));
 vec3 p=mix(uintBitsToFloat(previous[i].data.xyz),sphere.xyz,draw_settings.x),world=p+rotate_vector(q,position*(2.0*sphere.w));
 gl_Position=view_projection*vec4(world,1);world_normal=normalize(rotate_vector(q,normal));view_direction=eye.xyz-world;
 const vec3 palette[6]=vec3[6](vec3(1,.34,.36),vec3(.16,.83,.73),vec3(.66,.45,1),vec3(1,.75,.22),vec3(.28,.64,1),vec3(1,.46,.73));
 color=vec4(palette[i%6u],1);uv=texcoord*2.0;surface=vec4(.12,1,0,0);
}
@end
@fs grain_world_display_fs
layout(binding=5) uniform texture2D grain_material_texture;
layout(binding=0) uniform sampler grain_material_sampler;
in vec3 world_normal;
in vec3 view_direction;
in vec4 color;
in vec2 uv;
in vec4 surface;
out vec4 frag_color;
void main(){vec3 n=normalize(world_normal),light=normalize(vec3(-.4,-.5,1)),view=normalize(view_direction);
 vec3 tex=texture(sampler2D(grain_material_texture,grain_material_sampler),uv).rgb;float pattern=surface.y<.5?tex.r:tex.g;
 float diffuse=max(dot(n,light),0.0),specular=pow(max(dot(n,normalize(light+view)),0.0),mix(120.0,18.0,surface.x));
 float rim=pow(1.0-max(dot(n,view),0.0),3.0);vec3 fill=vec3(.16,.21,.26)*max(0.0,dot(n,normalize(vec3(1,1,.5))));
 frag_color=vec4(color.rgb*pattern*(.38+.62*diffuse+fill)+vec3(.42)*specular*(1.0-surface.x)+color.rgb*.12*rim,color.a);
}
@end
@program grain_world_display grain_world_display_vs grain_world_display_fs
