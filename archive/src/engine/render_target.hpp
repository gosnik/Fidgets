#pragma once
#include "sokol_gfx.h"
#include <algorithm>

namespace fidgets::engine {
// A depth-tested scene texture keeps 3D rendering below all ImGui popups/widgets.
class RenderTarget {
public:
    static bool supports_transparency() {
        const auto a=sg_query_pixelformat(SG_PIXELFORMAT_RGBA16F), b=sg_query_pixelformat(SG_PIXELFORMAT_R16F);
        return a.render&&a.blend&&a.sample&&b.render&&b.blend&&b.sample;
    }
    bool resize(int width,int height,bool transparency=false) {
        transparency=transparency&&supports_transparency();
        const float scale=std::min(1.0f,4096.0f/std::max({1,width,height}));
        width=std::max(1,int(width*scale));height=std::max(1,int(height*scale));
        if(width==width_ && height==height_ && transparency==transparency_) return ready_;
        shutdown();width_=width;height_=height;transparency_=transparency;
        sg_image_desc image{};image.width=width;image.height=height;image.sample_count=1;
        image.pixel_format=SG_PIXELFORMAT_RGBA8;image.usage.color_attachment=true;
        color_=sg_make_image(&image);
        image.pixel_format=SG_PIXELFORMAT_DEPTH;image.usage={};image.usage.depth_stencil_attachment=true;
        depth_=sg_make_image(&image);
        sg_view_desc view{};view.color_attachment.image=color_;color_view_=sg_make_view(&view);
        view={};view.depth_stencil_attachment.image=depth_;depth_view_=sg_make_view(&view);
        view={};view.texture.image=color_;texture_=sg_make_view(&view);
        if(transparency_){
            image={};image.width=width;image.height=height;image.sample_count=1;image.usage.color_attachment=true;
            image.pixel_format=SG_PIXELFORMAT_RGBA16F;image.label="mpm-oit-accumulation";accum_=sg_make_image(&image);
            image.pixel_format=SG_PIXELFORMAT_R16F;image.label="mpm-oit-weight";weight_=sg_make_image(&image);
            view={};view.color_attachment.image=accum_;accum_attachment_=sg_make_view(&view);
            view={};view.color_attachment.image=weight_;weight_attachment_=sg_make_view(&view);
            view={};view.texture.image=accum_;accum_texture_=sg_make_view(&view);
            view={};view.texture.image=weight_;weight_texture_=sg_make_view(&view);
            if(sg_query_view_state(accum_attachment_)!=SG_RESOURCESTATE_VALID || sg_query_view_state(weight_attachment_)!=SG_RESOURCESTATE_VALID ||
               sg_query_view_state(accum_texture_)!=SG_RESOURCESTATE_VALID || sg_query_view_state(weight_texture_)!=SG_RESOURCESTATE_VALID)return false;
        }
        ready_=sg_query_view_state(texture_)==SG_RESOURCESTATE_VALID && sg_query_view_state(depth_view_)==SG_RESOURCESTATE_VALID;
        return ready_;
    }
    void begin(bool clear=true) const {
        sg_pass pass{};pass.attachments.colors[0]=color_view_;pass.attachments.depth_stencil=depth_view_;
        pass.action.colors[0].load_action=clear?SG_LOADACTION_CLEAR:SG_LOADACTION_LOAD;pass.action.colors[0].clear_value={.075f,.11f,.15f,1};
        pass.action.depth.load_action=clear?SG_LOADACTION_CLEAR:SG_LOADACTION_LOAD;pass.action.depth.store_action=SG_STOREACTION_STORE;pass.action.depth.clear_value=1;
        sg_begin_pass(&pass);
    }
    bool transparency() const {return transparency_;}
    sg_view accumulation()const{return accum_texture_;}
    sg_view weight()const{return weight_texture_;}
    void begin_transparency()const{
        sg_pass pass{};pass.attachments.colors[0]=accum_attachment_;pass.attachments.colors[1]=weight_attachment_;pass.attachments.depth_stencil=depth_view_;
        pass.action.colors[0].load_action=SG_LOADACTION_CLEAR;pass.action.colors[0].clear_value={0,0,0,1};
        pass.action.colors[1].load_action=SG_LOADACTION_CLEAR;pass.action.colors[1].clear_value={0,0,0,0};
        pass.action.depth.load_action=SG_LOADACTION_LOAD;pass.action.depth.store_action=SG_STOREACTION_STORE;
        sg_begin_pass(&pass);
    }
    sg_view texture() const {return texture_;}
    void shutdown() {
        for(auto v:{accum_attachment_,weight_attachment_,accum_texture_,weight_texture_})if(v.id)sg_destroy_view(v);
        if(accum_.id)sg_destroy_image(accum_);if(weight_.id)sg_destroy_image(weight_);
        if(texture_.id) sg_destroy_view(texture_);
        if(color_view_.id) sg_destroy_view(color_view_);
        if(depth_view_.id) sg_destroy_view(depth_view_);
        if(color_.id) sg_destroy_image(color_);
        if(depth_.id) sg_destroy_image(depth_);
        *this={};
    }
private:
    int width_=0,height_=0;
    bool transparency_=false,ready_=false;
    sg_image accum_{},weight_{};
    sg_view accum_attachment_{},weight_attachment_{},accum_texture_{},weight_texture_{};
    sg_image color_{},depth_{};
    sg_view color_view_{},depth_view_{},texture_{};
};
} // namespace fidgets::engine
