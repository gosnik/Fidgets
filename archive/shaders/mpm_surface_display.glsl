@vs mpm_surface_display_vs
struct MpmSurfaceVertex {uvec4 data;};
layout(binding=0) readonly buffer mpm_surface_vertices {MpmSurfaceVertex vertices[];};
layout(binding=1) readonly buffer mpm_surface_metadata {MpmSurfaceVertex metadata[];};
layout(binding=0) uniform mpm_surface_params {mat4 view_projection;vec4 eye;};
out vec3 world_normal;
out vec3 view_direction;
out vec4 color;
out vec2 uv;
out vec4 surface;
void main(){uint vertex=uint(gl_VertexIndex);
 world_normal=vec3(0,0,1);view_direction=vec3(0,0,1);color=vec4(0);uv=vec2(0);surface=vec4(0);
 if(metadata[0].data.z!=0u||vertex/3u>=metadata[0].data.y){gl_Position=vec4(2,2,2,1);return;}
 vec3 world=uintBitsToFloat(vertices[2u*vertex].data.xyz);
 world_normal=uintBitsToFloat(vertices[2u*vertex+1u].data.xyz);
 gl_Position=view_projection*vec4(world,1);view_direction=eye.xyz-world;
 color=vec4(mix(vec3(.12,.86,.74),vec3(.66,.34,1),smoothstep(.3,.9,world.z)),eye.w);
 uv=world.xy*3.0+world.z;surface=vec4(.08,1,0,0);
}
@end
@fs mpm_surface_display_fs
layout(binding=2) uniform texture2D mpm_surface_material_texture;
layout(binding=0) uniform sampler mpm_surface_material_sampler;
in vec3 world_normal;
in vec3 view_direction;
in vec4 color;
in vec2 uv;
in vec4 surface;
out vec4 frag_color;
void main(){vec3 n=normalize(world_normal),light=normalize(vec3(-.4,-.5,1)),view=normalize(view_direction);
 vec3 tex=texture(sampler2D(mpm_surface_material_texture,mpm_surface_material_sampler),uv).rgb;float pattern=surface.y<.5?tex.r:tex.g;
 float diffuse=max(dot(n,light),0.0),specular=pow(max(dot(n,normalize(light+view)),0.0),mix(120.0,18.0,surface.x));
 float rim=pow(1.0-max(dot(n,view),0.0),3.0);vec3 fill=vec3(.16,.21,.26)*max(0.0,dot(n,normalize(vec3(1,1,.5))));
 frag_color=vec4(color.rgb*pattern*(.38+.62*diffuse+fill)+vec3(.42)*specular*(1.0-surface.x)+color.rgb*.12*rim,color.a);
}
@end
@program mpm_surface_display mpm_surface_display_vs mpm_surface_display_fs

@fs mpm_surface_oit_fs
layout(binding=2) uniform texture2D mpm_surface_material_texture;
layout(binding=0) uniform sampler mpm_surface_material_sampler;
in vec3 world_normal;
in vec3 view_direction;
in vec4 color;
in vec2 uv;
in vec4 surface;
layout(location=0) out vec4 accumulation;
layout(location=1) out vec4 weight_sum;
void main(){vec3 n=normalize(world_normal),light=normalize(vec3(-.4,-.5,1)),view=normalize(view_direction);
 vec3 tex=texture(sampler2D(mpm_surface_material_texture,mpm_surface_material_sampler),uv).rgb;float pattern=surface.y<.5?tex.r:tex.g;
 float diffuse=max(dot(n,light),0.0),specular=pow(max(dot(n,normalize(light+view)),0.0),mix(120.0,18.0,surface.x));
 float rim=pow(1.0-max(dot(n,view),0.0),3.0);vec3 fill=vec3(.16,.21,.26)*max(0.0,dot(n,normalize(vec3(1,1,.5))));
 vec3 lit=clamp(color.rgb*pattern*(.38+.62*diffuse+fill)+vec3(.42)*specular*(1.0-surface.x)+color.rgb*.12*rim,0.0,1.0);
 float alpha=clamp(color.a,0.0,1.0),weight=.25;
 // Shared RGB-add / alpha-product blending works without independent MRT blend state.
 accumulation=vec4(lit*alpha*weight,alpha);
 weight_sum=vec4(alpha*weight,0,0,alpha);
}
@end
@program mpm_surface_oit mpm_surface_display_vs mpm_surface_oit_fs
