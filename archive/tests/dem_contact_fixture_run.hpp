#pragma once
bool dem_running=false;
sg_shader dem_gate_shader{};
sg_pipeline dem_gate_pipeline{};
DemContacts dem_contacts;
Storage dem_kinematics,dem_materials,dem_history,dem_settings,dem_metadata,dem_external_gate;
fidgets::tests::DemCase dem_data,dem_expected;
void cleanup_dem_fixture(){dem_contacts.shutdown();if(dem_gate_pipeline.id)sg_destroy_pipeline(dem_gate_pipeline);if(dem_gate_shader.id)sg_destroy_shader(dem_gate_shader);dem_gate_pipeline={};dem_gate_shader={};for(auto *s:{&dem_kinematics,&dem_materials,&dem_history,&dem_settings,&dem_metadata,&dem_external_gate})s->shutdown();}
void run_dem(){
    dem_data=fidgets::tests::dem_case(test_case,operation);dem_expected=fidgets::tests::dem_reference(dem_data);const auto &f=dem_data;capacity=f.capacity;
    require(dem_contacts.setup(capacity),"DEM contact stage setup");
    require(dem_kinematics.setup(2*capacity,"physics-state-fixture-dem-kinematics",f.kinematics.data()),"DEM kinematics");
    require(dem_materials.setup(2*capacity,"physics-state-fixture-dem-materials",f.materials.data()),"DEM materials");
    require(dem_history.setup(2*capacity,"physics-state-fixture-dem-history",f.history.data()),"DEM history");
    require(dem_settings.setup(1,"physics-state-fixture-dem-settings",&f.settings),"DEM settings");
    require(dem_metadata.setup(1,"physics-state-fixture-dem-metadata",&f.metadata),"DEM metadata");
    // Use an existing device copy fixture to merge a late parent rejection into
    // the same gate. No host update or observation participates in evaluation.
    const Record rejected{capacity,capacity,8,0};require(dem_external_gate.setup(1,"physics-state-fixture-dem-parent-gate",&rejected),"DEM parent gate");
    if(!dem_gate_shader.id){dem_gate_shader=sg_make_shader(world_surface_history_shader_desc(sg_query_backend()));require(sg_query_shader_state(dem_gate_shader)==SG_RESOURCESTATE_VALID,"DEM fixture gate shader");sg_pipeline_desc p{};p.compute=true;p.shader=dem_gate_shader;p.label="dem-fixture-gate";dem_gate_pipeline=sg_make_pipeline(&p);require(sg_query_pipeline_state(dem_gate_pipeline)==SG_RESOURCESTATE_VALID,"DEM fixture gate pipeline");}
    const DemContactInput in{dem_kinematics,dem_materials,dem_history,dem_settings,dem_metadata};
    const auto rejects=[&](auto call){bool threw=false;try{call();}catch(const std::invalid_argument&){threw=true;}require(threw,"DEM input validation");};
    rejects([&]{dem_contacts.evaluate({dem_kinematics,dem_kinematics,dem_history,dem_settings,dem_metadata});});
    rejects([&]{dem_contacts.commit(dem_history,dem_external_gate);});
#if defined(__EMSCRIPTEN__)
    EM_ASM({window.computeDemExpected=({force:Array.from(HEAPU32.subarray($0>>>2,($0>>>2)+$3*4)),history:Array.from(HEAPU32.subarray($1>>>2,($1>>>2)+$3*8)),diagnostics:Array.from(HEAPU32.subarray($2>>>2,($2>>>2)+$3*4))});if(window.__computeAudit)window.__computeAudit.begin();},dem_expected.forces.data(),dem_expected.history.data(),dem_expected.diagnostics.data(),capacity);
#endif
    for(unsigned step=0;step<f.repeats;++step){dem_contacts.evaluate(in);
        if(test_case==13){
            // Reuse the copy program without allocating during execution.
            sg_pass p{};p.compute=true;sg_begin_pass(&p);sg_apply_pipeline(dem_gate_pipeline);sg_bindings b{};b.views[0]=dem_external_gate.view();b.views[1]=dem_metadata.view();sg_apply_bindings(&b);sg_dispatch(1,1,1);sg_end_pass();
        }
        dem_contacts.commit(dem_history,dem_metadata);
    }
}
#if defined(__linux__) && defined(SOKOL_GLCORE) && !defined(__EMSCRIPTEN__)
void check_dem(){
    const auto meta=read(dem_metadata)[0];require(meta.z==dem_data.error,"DEM expected acceptance flags");
    const auto history=read(dem_history),force=read(dem_contacts.forces()),diagnostics=read(dem_contacts.diagnostics());
    for(unsigned i=0;i<2*capacity;++i){
        if(dem_data.error){require(std::memcmp(&history[i],&dem_data.history[i],sizeof(Record))==0,"DEM rejection preserves history exactly");continue;}
        auto a=fidgets::tests::unpack(history[i]),e=fidgets::tests::unpack(dem_expected.history[i]);for(unsigned k=0;k<3;++k)require(std::isfinite(a[k])&&std::abs(a[k]-e[k])<2e-6f+2e-5f*std::abs(e[k]),"DEM CPU history");require(history[i].w==dem_expected.history[i].w,"DEM history active/padding");
    }
    if(!dem_data.error)for(unsigned i=0;i<capacity;++i){auto a=fidgets::tests::unpack(force[i]),e=fidgets::tests::unpack(dem_expected.forces[i]);for(unsigned k=0;k<4;++k)require(std::isfinite(a[k])&&std::abs(a[k]-e[k])<2e-5f+2e-5f*std::abs(e[k]),"DEM CPU force");
        const auto d=fidgets::tests::unpack(diagnostics[i]),ed=fidgets::tests::unpack(dem_expected.diagnostics[i]);require(std::abs(d[0]-ed[0])<1e-5f+2e-5f*std::abs(ed[0]),"DEM elastic energy");require(diagnostics[i].y==dem_expected.diagnostics[i].y&&diagnostics[i].z==0&&diagnostics[i].w==0,"DEM Coulomb branch and padding");}
    std::printf("dem case=%u operation=%u contacts=%u error=%u passed\n",test_case,operation,capacity,meta.z);
}
#endif
