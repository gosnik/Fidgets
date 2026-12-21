// Browser-test observations only; no synthetic hit regions or picking overrides.
#if defined(__EMSCRIPTEN__)
void playground_diagnostics() {
    if(selected_toy!=24)return;
    const int request=EM_ASM_INT({
        if(!new URLSearchParams(location.search).has('test'))return -2;
        const request=window.playgroundPickRequest;
        delete window.playgroundPickRequest;
        return Number.isInteger(request)?request:-1;
    });
    if(request==-2)return;
    if(gpu_world.ready()) {
        const auto eye=camera.eye(),forward=engine::normalized(camera.target-eye),
            right=engine::normalized(engine::cross(forward,{0,0,1})),up=engine::cross(right,forward);
        const float aspect=viewport_size.x/viewport_size.y;
        const float projection[]={eye.x,eye.y,eye.z,forward.x,forward.y,forward.z,right.x,right.y,right.z,up.x,up.y,up.z,aspect,camera.tan_half_fov(aspect),viewport_origin.x,viewport_origin.y,viewport_size.x,viewport_size.y};
        EM_ASM({const v=Array.from(HEAPF32.subarray($0>>>2,($0>>>2)+18));window.fidgetsPlayground=({backend:'gpu',camera:{eye:v.slice(0,3),forward:v.slice(3,6),right:v.slice(6,9),up:v.slice(9,12),aspect:v[12],tangent:v[13],viewport:v.slice(14,18)},trigger:$1});},projection,toy->trigger_constraint());
        return;
    }
    EM_ASM({window.fidgetsPlayground=({steps:$0,rate:$1,held:!!$2,fault:UTF8ToString($3)});},
        double(toy->world().step_count()),toy->simulation_rate(),toy->grabbing(),toy->physics_fault().c_str());
    if(request<0||request>12)return;
    EM_ASM({window.playgroundRaySample=null;});
    std::vector<fidgets::avbd::float3> candidates;
    const auto &world=toy->world();
    if(request<11){
        const fidgets::avbd::float3 centre{(request%4-1.5f)*8.5f,(request/4-1)*6.5f,0};
        for(auto id:world.bodies()){
            const auto &body=world.reference_body(id);
            if(body.mass>0&&std::abs(body.positionLin.x-centre.x)<3.8f&&std::abs(body.positionLin.y-centre.y)<2.9f)
                candidates.push_back(body.positionLin);
        }
    }else if(request==11){for(auto id:world.grains())candidates.push_back(world.state(id).position);}
    else for(auto id:world.mpm_domains())for(const auto &p:world.mpm(id).points())candidates.push_back(p.position);
    const auto eye=camera.eye(),forward=engine::normalized(camera.target-eye),
        right=engine::normalized(engine::cross(forward,{0,0,1})),up=engine::cross(right,forward);
    const float aspect=viewport_size.x/viewport_size.y,tangent=camera.tan_half_fov(aspect);
    for(const auto p:candidates){
        const engine::Vec3 delta{p.x-eye.x,p.y-eye.y,p.z-eye.z};
        const float depth=engine::dot(delta,forward);if(depth<=0)continue;
        const float nx=engine::dot(delta,right)/(depth*tangent*aspect),ny=engine::dot(delta,up)/(depth*tangent);
        if(std::abs(nx)>=.98f||std::abs(ny)>=.98f)continue;
        const auto ray=camera.ray(nx,ny,aspect);
        const auto hit=fidgets::physics::pick_world(world,{physics_vector(ray.origin),physics_vector(ray.direction)});
        const auto expected=request<11?fidgets::physics::PointerHit::rigid:request==11?fidgets::physics::PointerHit::grain:fidgets::physics::PointerHit::material;
        if(hit.kind!=expected)continue;
        const float x=viewport_origin.x+viewport_size.x*(.5f+.5f*nx),y=viewport_origin.y+viewport_size.y*(.5f-.5f*ny);
        EM_ASM({window.playgroundRaySample=({station:$0,x:$1,y:$2,kind:$3});},request,x,y,unsigned(hit.kind));
        return;
    }
}
#else
void playground_diagnostics() {}
#endif
