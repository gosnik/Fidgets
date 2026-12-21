@vs scene_vs
layout(binding=0) uniform scene_params { mat4 view_projection; vec4 eye; };
in vec3 position;
in vec3 normal;
in vec2 texcoord;
in vec4 model0;
in vec4 model1;
in vec4 model2;
in vec4 model3;
in vec4 tint;
in vec4 material;
out vec3 world_normal;
out vec3 view_direction;
out vec4 color;
out vec2 uv;
out vec4 surface;
void main() {
    mat4 model=mat4(model0,model1,model2,model3);
    vec4 world=model*vec4(position,1);
    gl_Position=view_projection*world;
    mat3 cofactors=mat3(cross(model1.xyz,model2.xyz),cross(model2.xyz,model0.xyz),cross(model0.xyz,model1.xyz));
    world_normal=normalize(cofactors*normal);
    view_direction=eye.xyz-world.xyz;
    color=tint;uv=texcoord*material.z;surface=material;
}
@end
@fs scene_fs
layout(binding=0) uniform texture2D material_texture;
layout(binding=0) uniform sampler material_sampler;
in vec3 world_normal;
in vec3 view_direction;
in vec4 color;
in vec2 uv;
in vec4 surface;
out vec4 frag_color;
void main() {
    vec3 n=normalize(world_normal);
    if(!gl_FrontFacing) n=-n;
    vec3 light=normalize(vec3(-0.4,-0.5,1.0));
    vec3 view=normalize(view_direction);
    vec3 tex=texture(sampler2D(material_texture,material_sampler),uv).rgb;
    float pattern=surface.y<.5 ? tex.r : (surface.y<1.5 ? tex.g : tex.b);
    float diffuse=max(dot(n,light),0.0);
    float specular=pow(max(dot(n,normalize(light+view)),0.0),mix(120.0,18.0,surface.x));
    float rim=pow(1.0-max(dot(n,view),0.0),3.0);
    vec3 fill=vec3(.16,.21,.26)*max(0.0,dot(n,normalize(vec3(1,1,.5))));
    vec3 lit=color.rgb*pattern*(.38+.62*diffuse+fill)+vec3(.42)*specular*(1-surface.x)+color.rgb*.12*rim;
    frag_color=vec4(lit,color.a);
}
@end
@program scene scene_vs scene_fs
