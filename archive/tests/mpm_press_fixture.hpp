#include "shaders/mpm_press_audit.glsl.h"
float press_control_volume = 0;
double mechanism_unloaded_impulse = 0;
Storage press_saved_history;
void run_mpm_press() {
  mpm_scene_world.shutdown();
  contact_solve.shutdown();
  // Earlier surface fixtures are finished; release their pipelines before a
  // world with retry checkpoints uses the diagnostic executable's fixed pools.
  surface_mesh.shutdown();
  surface_field.shutdown();
  const bool mechanism=test_case>=106, loaded=test_case==107;
  const bool cycle = test_case == 103 || mechanism, driven = test_case >= 102;
  const unsigned steps=cycle?3250:1000;
  const auto scene = mechanism ? fidgets::scenes::material_mechanism_press(loaded) : cycle ? fidgets::scenes::material_press_cycle() : fidgets::scenes::material_press(driven);
  const auto initial = pack_mpm(scene.mpm[0].grid, scene.mpm[0].points);
  RigidWorldCapacity caps;
  caps.pairs = caps.contacts = 16;
  caps.colors = caps.coloring_rounds = 1;
  caps.mpm_contacts = 256;
  require(mpm_scene_world.setup(scene, caps), "press world setup");
  Storage source;
  auto &history=press_saved_history;
  const std::vector<Record> zeros(1+9*steps);
  require(source.setup(243, "physics-state-press-initial", initial.points.data()) &&
          history.setup(1+9*steps, "physics-state-press-history", zeros.data()), "press audit storage");
  const auto shader = sg_make_shader(press_audit_shader_desc(sg_query_backend()));
  sg_pipeline_desc desc{};desc.compute=true;desc.shader=shader;
  const auto pipeline=sg_make_pipeline(&desc);
  require(sg_query_pipeline_state(pipeline)==SG_RESOURCESTATE_VALID,"press audit pipeline");
#if defined(__EMSCRIPTEN__)
  EM_ASM({window.__mpmAudit.begin();});
#endif
  for (unsigned step=0;step<steps;++step) {
    mpm_scene_world.step();
    sg_pass pass{};pass.compute=true;sg_begin_pass(&pass);
    sg_apply_pipeline(pipeline);sg_bindings bindings{};
    const sg_view views[]{mpm_scene_world.mpm_particles().view(),source.view(),
      mpm_scene_world.clock().view(),mpm_scene_world.metadata().view(),
      mpm_scene_world.mpm_solver().contacts().boundary_reactions().view(),
      mpm_scene_world.poses().view(),history.view(),mpm_scene_world.joint_history().view()};
    for(unsigned i=0;i<8;++i)bindings.views[i]=views[i];
    sg_apply_bindings(&bindings);sg_dispatch(1,1,1);sg_end_pass();sg_commit();
  }
#if defined(__EMSCRIPTEN__)
  EM_ASM({window.__mpmAudit.end();window.mpmFixtureResult=({testCase:$0});},test_case);
#else
  const auto samples=read(history);
  require(samples[0].x==steps,"every press interval sampled");
  double work=0,reaction=0,expected_work=0,joint_impulse=0;float compressed=0,volume=0,min_j=1,max_speed=0,max_force=0;
  for(unsigned step=0;step<steps;++step) {
    const auto *sample=&samples[1+9*step];float f[36];std::memcpy(f,sample,sizeof(f));
    require(sample[0].x==step+1 && sample[0].y==0 && sample[0].z==0 && sample[0].w==27,"accepted press clock and finite state");
    for(unsigned k=4;k<36;++k)require(std::isfinite(f[k]),"finite press diagnostic");
    require(f[4]>(cycle?.9f:1.f) && f[5]>(cycle?.9f:1.f) && f[6]>1.3f && f[8]<(cycle?2.f:1.9f) && f[9]<(cycle?2.f:1.9f) && f[10]<(cycle?2.1f:1.9f) &&
            f[7]>=.2f && f[11]<=5 && f[12]<3 && f[10]<f[26]-.05f,"press stability envelope");
    const unsigned elapsed=step+1;
    const float expected_z=!driven?2:!cycle||elapsed<=1000?2-.00012f*elapsed:elapsed<=1250?1.88f:elapsed<=2250?1.88f+.00012f*(elapsed-1250):2;
    const float velocity=!driven?0:!cycle||step<1000?-.12f:step<1250?0:step<2250?.12f:0;
    require(std::abs((mechanism?f[30]-.6f:f[26])-expected_z)<.0001f,"prescribed press trajectory");
    if(mechanism){
      require(f[35]<.025f,"bounded actuator joint separation");
      if(step<1250)joint_impulse-=f[34]*.001;
      if(step==3249)require(std::abs(f[26]-2)<.002f,"mechanical platen settles home");
    }
    expected_work-=velocity*f[18];
    require(f[19]>=0,"press dissipation bound");
    work+=f[23];reaction+=f[18];volume=f[13];if(step==999)compressed=volume;
    min_j=std::min(min_j,f[7]);max_speed=std::max(max_speed,f[12]);max_force=std::max(max_force,std::abs(f[18])/.001f);
  }
  require(mechanism ? std::abs(work)<1e-6 : std::abs(work-expected_work)<1e-5*(1+std::abs(work)),"prescribed press work and reaction balance");
  std::printf("MPM press driven=%u volume=%g work=%g reaction=%g minJ=%g maxSpeed=%g maxForce=%g\n",driven,volume,work,reaction,min_j,max_speed,max_force);
  if(mechanism){
    std::printf("MPM mechanism loaded=%u jointImpulse=%g materialImpulse=%g compressed=%g recovered=%g\n",loaded,joint_impulse,reaction,compressed,volume);
    if(loaded)require(joint_impulse>mechanism_unloaded_impulse+.05 && reaction>.05 && compressed<.99f*.046656f && volume>1.01f*compressed && volume<1.05f*.046656f,"material load reaches actuator and recovers");
    else {mechanism_unloaded_impulse=joint_impulse;require(std::abs(reaction)<1e-6,"uncoupled control has no material load");}
  }
  else if(cycle)require(volume>1.01f*compressed && volume<1.05f*.046656f,"GPU scheduled retraction recovers volume");
  else if(driven)require(press_control_volume>0 && volume<.99f*press_control_volume && work>0 && reaction>0,"press compression and load versus stationary control");
  else press_control_volume=volume;
  if(++test_case==137)sapp_request_quit();
#endif
  sg_destroy_pipeline(pipeline);sg_destroy_shader(shader);
}
void run_kinematic_retry() {
  mpm_scene_world.shutdown();
  SceneDescription scene;scene.world.timestep=.1;scene.world.gravity_z=scene.world.damping=0;
  scene.world.max_step_halvings=test_case==105?2:0;
  SceneMpm material;material.grid.size={5,5,5};material.grid.spacing=.25f;
  MpmPoint p;p.position={.5f,.5f,.5f};p.velocity={0,0,-1};p.mass=1;p.rest_volume=.01f;p.material={0,0,0};
  material.points.push_back(p);scene.mpm.push_back(material);
  BodyDesc body;body.motion=Motion::kinematic;body.position={3,3,3};body.size={.1f,.1f,.1f};
  scene.bodies.push_back({"Scheduled boundary",body});
  scene.kinematic_velocities={{0,0,{.2f,0,0},{}},{0,0,{.1f,0,0},{0,0,.2f}}};
  RigidWorldCapacity caps;caps.pairs=caps.contacts=16;caps.colors=caps.coloring_rounds=1;caps.mpm_contacts=64;
  require(mpm_scene_world.setup(scene,caps),"scheduled retry setup");
#if defined(__EMSCRIPTEN__)
  EM_ASM({window.__mpmAudit.begin();});
#endif
  mpm_scene_world.step();sg_commit();
#if defined(__EMSCRIPTEN__)
  EM_ASM({window.__mpmAudit.end();window.mpmFixtureResult=({testCase:$0});},test_case);
#else
  const auto clock=read(mpm_scene_world.clock()),poses=read(mpm_scene_world.poses()),velocities=read(mpm_scene_world.velocities());
  const bool accepted=test_case==105;
  require(clock[0].x==(accepted?1u:0u)&&clock[0].y==0&&clock[0].z==(accepted?0u:mpm_step_exceeded),"scheduled retry clock");
  float pose[4],velocity[4],angular[4];std::memcpy(pose,poses.data(),16);std::memcpy(velocity,velocities.data(),16);std::memcpy(angular,&velocities[2],16);
  require(std::abs(pose[0]-(accepted?3.01f:3.f))<2e-6f&&pose[1]==3&&pose[2]==3,"scheduled retry pose");
  require(velocity[0]==(accepted?.1f:0)&&velocity[1]==0&&velocity[2]==0&&velocities[0].w==2,"scheduled retry linear command");
  require(angular[0]==0&&angular[1]==0&&angular[2]==(accepted?.2f:0),"scheduled retry angular command");
  std::printf("Scheduled velocity case=%u accepted=%u passed\n",test_case,accepted);
  ++test_case;
#endif
}
