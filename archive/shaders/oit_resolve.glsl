@vs oit_resolve_vs
void main(){vec2 uv=vec2((gl_VertexIndex<<1)&2,gl_VertexIndex&2);gl_Position=vec4(uv*2.0-1.0,0,1);}
@end
@fs oit_resolve_fs
layout(binding=0) uniform texture2D oit_accumulation;
layout(binding=1) uniform texture2D oit_weight;
layout(binding=0) uniform sampler oit_sampler;
out vec4 frag_color;
void main(){ivec2 pixel=ivec2(gl_FragCoord.xy);
 vec4 accum=texelFetch(sampler2D(oit_accumulation,oit_sampler),pixel,0);
 float weight=texelFetch(sampler2D(oit_weight,oit_sampler),pixel,0).r;
 vec3 average=weight>0.0?clamp(accum.rgb/max(weight,1e-6),0.0,1.0):vec3(0);
 frag_color=vec4(average,1.0-clamp(accum.a,0.0,1.0));
}
@end
@program oit_resolve oit_resolve_vs oit_resolve_fs
