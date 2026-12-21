@block elastic_types
struct ElasticNode {vec4 position;vec4 previous;vec4 velocity;};
struct ElasticEdge {vec4 data;};
struct ElasticTet {vec4 ids;vec4 data;};
@end
@cs elastic_cs
@include_block elastic_types
layout(binding=0) buffer elastic_nodes {ElasticNode nodes[];};
layout(binding=1) readonly buffer elastic_edges {ElasticEdge edges[];};
layout(binding=2) readonly buffer elastic_tets {ElasticTet tets[];};
layout(binding=0) uniform elastic_step_params {vec4 counts;vec4 ray_origin;vec4 ray_direction;vec4 interaction;};
layout(local_size_x=128) in;
shared vec4 positions[128];
shared float edge_lambdas[1024];
shared float tet_lambdas[512];
shared int picked;
shared float depth;
void main() {
    uint id=gl_LocalInvocationID.x;
    uint node_count=uint(nodes.length());
    const float dt=1.0/120.0;
    if(id==0) {
        picked=int(nodes[0].velocity.w);depth=nodes[0].previous.w;
        if(interaction.y>.5) {
            picked=-1;depth=1000.0;
            for(int i=0;i<int(node_count);++i) {
                vec3 d=nodes[i].position.xyz-ray_origin.xyz;
                float t=dot(d,ray_direction.xyz);
                if(nodes[i].position.w>0.0 && t>0.0 && t<depth && length(d-ray_direction.xyz*t)<.25) {picked=i;depth=t;}
            }
        }
        if(interaction.x<.5) picked=-1;
    }
    if(id<node_count) {
        positions[id]=nodes[id].position;
        if(positions[id].w>0.0) positions[id].xyz+=(nodes[id].velocity.xyz+vec3(interaction.z,0,-4.0*dt))*dt;
    }
    for(uint e=id;e<uint(counts.x);e+=128u) edge_lambdas[e]=0.0;
    for(uint t=id;t<uint(counts.y);t+=128u) tet_lambdas[t]=0.0;
    barrier();
    for(int iteration=0;iteration<12;++iteration) {
        for(int color=0;color<int(counts.z);++color) {
            for(uint e_id=id;e_id<uint(counts.x);e_id+=128u) if(int(edges[e_id].data.z)==color) {
                vec4 e=edges[e_id].data;int a=int(e.x),b=int(e.y);
                vec3 delta=positions[b].xyz-positions[a].xyz;float len=length(delta);
                if(len>.0000001) {
                    float alpha=.0003/(dt*dt);
                    float dl=(-(len-e.w)-alpha*edge_lambdas[e_id])/(positions[a].w+positions[b].w+alpha);edge_lambdas[e_id]+=dl;
                    positions[a].xyz-=delta*(positions[a].w*dl/len);
                    positions[b].xyz+=delta*(positions[b].w*dl/len);
                }
            }
            barrier();
        }
        for(int color=0;color<int(counts.w);++color) {
            for(uint t_id=id;t_id<uint(counts.y);t_id+=128u) if(int(tets[t_id].data.y)==color) {
                ivec4 ids=ivec4(tets[t_id].ids);
                vec3 a=positions[ids.x].xyz,b=positions[ids.y].xyz,c=positions[ids.z].xyz,d=positions[ids.w].xyz;
                vec3 g[4];g[1]=cross(c-a,d-a)/6.0;g[2]=cross(d-a,b-a)/6.0;g[3]=cross(b-a,c-a)/6.0;g[0]=-g[1]-g[2]-g[3];
                float alpha=.0000001/(dt*dt),denom=alpha;
                for(int i=0;i<4;++i) denom+=positions[ids[i]].w*dot(g[i],g[i]);
                float volume=dot(b-a,cross(c-a,d-a))/6.0;
                float dl=(-(volume-tets[t_id].data.x)-alpha*tet_lambdas[t_id])/denom;tet_lambdas[t_id]+=dl;
                for(int i=0;i<4;++i) positions[ids[i]].xyz+=g[i]*(positions[ids[i]].w*dl);
            }
            barrier();
        }
        if(int(id)==picked) {
            vec3 grab=clamp(ray_origin.xyz+ray_direction.xyz*depth,vec3(-3,-2,.15),vec3(3,2,4));
            positions[id].xyz+=(grab-positions[id].xyz)*.18;
        }
        if(id<node_count && positions[id].w>0.0) positions[id].z=max(.18,positions[id].z);
        barrier();
    }
    if(id<node_count) {
        nodes[id].velocity.xyz=(positions[id].xyz-nodes[id].position.xyz)*(exp(-dt*.8)/dt);
        nodes[id].position=positions[id];
    }
    if(id==0) {nodes[0].velocity.w=float(picked);nodes[0].previous.w=depth;}
}
@end
@program elastic_step elastic_cs

@vs elastic_vs
@include_block elastic_types
layout(binding=0) readonly buffer elastic_render_nodes {ElasticNode render_nodes[];};
layout(binding=1) readonly buffer elastic_render_edges {ElasticEdge render_edges[];};
layout(binding=0) uniform elastic_render_params {mat4 view_projection;vec4 eye;vec4 options;};
in vec3 position;
in vec3 normal;
out vec3 world_normal;
out vec3 view_direction;
out vec3 color;
void main() {
    int id=gl_InstanceIndex;
    vec3 world,n;
    if(options.x>.5) {world=render_nodes[id].position.xyz+position*.2;n=normal;}
    else {
        ivec2 pair=ivec2(render_edges[id].data.xy);vec3 a=render_nodes[pair.x].position.xyz,b=render_nodes[pair.y].position.xyz;
        vec3 d=b-a,z=normalize(d),x=normalize(cross(abs(z.z)<.9 ? vec3(0,0,1) : vec3(1,0,0),z)),y=cross(z,x);
        world=(a+b)*.5+(x*position.x+y*position.y)*.065+z*position.z*length(d);
        n=normalize(x*normal.x+y*normal.y+z*normal.z);
    }
    gl_Position=view_projection*vec4(world,1);world_normal=n;view_direction=eye.xyz-world;
    float phase=float(id%6)/6.0;color=.62+.36*cos(6.2831853*(phase+vec3(0,.33,.67)));
}
@end
@fs elastic_fs
in vec3 world_normal;
in vec3 view_direction;
in vec3 color;
out vec4 frag_color;
void main() {
    vec3 n=normalize(world_normal),light=normalize(vec3(-.4,-.5,1));
    float spec=pow(max(dot(n,normalize(light+normalize(view_direction))),0.0),60.0);
    frag_color=vec4(color*(.38+.62*max(dot(n,light),0.0))+vec3(.25)*spec,1);
}
@end
@program elastic_render elastic_vs elastic_fs
