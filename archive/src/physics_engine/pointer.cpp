#include "pointer.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace fidgets::physics {
namespace {
bool finite(avbd::float3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
float sphere(avbd::float3 origin, avbd::float3 direction, float radius, float limit) {
    // Double precision reference; project before subtracting the squared radius.
    const double middle =
        -(double(origin.x) * direction.x + double(origin.y) * direction.y + double(origin.z) * direction.z);
    const double x = origin.x + middle * direction.x, y = origin.y + middle * direction.y,
                 z = origin.z + middle * direction.z;
    const double remainder = double(radius) * radius - x * x - y * y - z * z;
    if (remainder < 0)
        return INFINITY;
    const double delta = std::sqrt(remainder), near = middle - delta, far = middle + delta;
    const double t = near >= 0 ? near : far;
    return t >= 0 && t <= limit ? float(t) : INFINITY;
}
float box(avbd::float3 origin, avbd::float3 direction, avbd::float3 half, float limit) {
    double near = -INFINITY, far = INFINITY;
    for (unsigned k = 0; k < 3; ++k) {
        if (direction[k] == 0) {
            if (origin[k] < -half[k] || origin[k] > half[k])
                return INFINITY;
            continue;
        }
        const double a = (-double(half[k]) - origin[k]) / direction[k],
                     b = (double(half[k]) - origin[k]) / direction[k];
        near = std::max(near, std::min(a, b));
        far = std::min(far, std::max(a, b));
    }
    const double t = near >= 0 ? near : far;
    return far >= near && t >= 0 && t <= limit ? float(t) : INFINITY;
}
float triangle(PointerRay ray, avbd::float3 a, avbd::float3 b, avbd::float3 c) {
    const auto e1 = b - a, e2 = c - a, p = avbd::cross(ray.direction, e2);
    const double determinant = avbd::dot(e1, p);
    if (std::abs(determinant) <= 1e-8 * double(avbd::length(e1)) * avbd::length(e2))
        return INFINITY;
    const auto offset = ray.origin - a, q = avbd::cross(offset, e1);
    const double u = avbd::dot(offset, p) / determinant, v = avbd::dot(ray.direction, q) / determinant;
    const double t = avbd::dot(e2, q) / determinant;
    return u >= 0 && v >= 0 && u + v <= 1 && t >= 0 && t <= ray.max_distance ? float(t) : INFINITY;
}

} // namespace
PointerRay validated_pointer_ray(PointerRay ray) {
    if (!finite(ray.origin) || !finite(ray.direction) || !std::isfinite(ray.max_distance) ||
        ray.max_distance <= 0 || ray.max_distance > 1024 ||
        std::max({std::abs(ray.origin.x), std::abs(ray.origin.y), std::abs(ray.origin.z)}) > 1024)
        throw std::invalid_argument("Invalid pointer ray");
    const double norm =
        std::sqrt(double(ray.direction.x) * ray.direction.x + double(ray.direction.y) * ray.direction.y +
                  double(ray.direction.z) * ray.direction.z);
    if (norm < 1e-8)
        throw std::invalid_argument("Zero pointer direction");
    ray.direction = {float(ray.direction.x / norm), float(ray.direction.y / norm),
                     float(ray.direction.z / norm)};
    return ray;
}
void validate_pointer_settings(PointerSettings s) {
    if (!std::isfinite(s.stiffness) || s.stiffness <= 0 || s.stiffness > 10000 ||
        !std::isfinite(s.node_radius) || s.node_radius <= 0 || s.node_radius > 1 ||
        !std::isfinite(s.max_target_speed) || s.max_target_speed <= 0 || s.max_target_speed > 50)
        throw std::invalid_argument("Invalid pointer settings");
}
PointerHit pick_world(const PhysicsWorld &world, PointerRay ray, float radius) {
    ray = validated_pointer_ray(ray);
    validate_pointer_settings({350, radius, 10});
    PointerHit hit;
    for (auto id : world.bodies()) {
        const auto &b = world.reference_body(id);
        const auto q = avbd::conjugate(b.positionAng);
        const auto origin = avbd::rotate(q, ray.origin - b.positionLin),
                   direction = avbd::rotate(q, ray.direction);
        const float t = b.shape == avbd::Rigid::Shape::sphere
                            ? sphere(origin, direction, b.size.x * .5f, ray.max_distance)
                            : box(origin, direction, b.size * .5f, ray.max_distance);
        if (t < hit.distance) {
            hit = {};
            hit.kind = b.mass > 0 ? PointerHit::rigid : PointerHit::fixed_rigid;
            hit.body = id;
            hit.distance = t;
            hit.point = ray.origin + ray.direction * t;
            hit.local = avbd::rotate(q, hit.point - b.positionLin);
        }
    }
    for (auto mesh : world.deformables()) {
        const auto &nodes = world.deformable(mesh).nodes();
        for (unsigned i = 0; i < nodes.size(); ++i) {
            const float t = sphere(ray.origin - nodes[i].position, ray.direction, radius, ray.max_distance);
            if (t < hit.distance) {
                hit = {};
                hit.kind = nodes[i].inverse_mass > 0 ? PointerHit::node : PointerHit::fixed_node;
                hit.mesh = mesh;
                hit.node_index = i;
                hit.distance = t;
                hit.point = ray.origin + ray.direction * t;
                hit.local = nodes[i].position - hit.point;
            }
        }
    }
    for (auto mesh : world.deformables()) {
        const auto &domain = world.deformable(mesh);
        for (unsigned i = 0; i < domain.description().surface.size(); ++i) {
            const auto face = domain.description().surface[i];
            const float t = triangle(ray, domain.nodes()[face[0]].position, domain.nodes()[face[1]].position,
                                     domain.nodes()[face[2]].position);
            if (t < hit.distance) {
                hit = {};
                hit.kind = PointerHit::surface;
                hit.mesh = mesh;
                hit.face_index = i;
                hit.distance = t;
                hit.point = ray.origin + ray.direction * t;
            }
        }
    }
    for (auto id : world.grains()) {
        const auto state = world.state(id);
        const float t = sphere(ray.origin - state.position, ray.direction, state.radius, ray.max_distance);
        if (t < hit.distance) {
            hit = {};
            hit.kind = PointerHit::grain;
            hit.grain_id = id;
            hit.distance = t;
            hit.point = ray.origin + ray.direction * t;
            hit.local = avbd::rotate(avbd::conjugate(state.rotation), hit.point - state.position);
        }
    }
    for(auto id:world.mpm_domains()) {
        const auto &domain=world.mpm(id);
        for(unsigned i=0;i<domain.points().size();++i){
            const auto &p=domain.points()[i];
            const float r=.625f*std::cbrt(p.rest_volume*p.volume_ratio);
            const float t=sphere(ray.origin-p.position,ray.direction,r,ray.max_distance);
            if(t<hit.distance){hit={};hit.kind=PointerHit::material;hit.material_id=id;hit.node_index=i;
                hit.distance=t;hit.point=ray.origin+ray.direction*t;hit.local=p.position-hit.point;}
        }
    }
    return hit;
}
void WorldPointer::release() {
    if (world_) {
        if (world_->contains(joint_))
            world_->remove_constraint(joint_);
        world_->set_node_targets({});
        world_->set_grain_targets({});
        world_->set_mpm_targets({});
    }
    material_targets_.clear();material_offsets_.clear();
    world_ = nullptr;
    joint_ = {};
    hit_ = {};
}
void WorldPointer::begin(PhysicsWorld &world, PointerRay ray, PointerSettings settings) {
    ray = validated_pointer_ray(ray);
    validate_pointer_settings(settings);
    activate(world,ray,settings,pick_world(world,ray,settings.node_radius));
}
void WorldPointer::activate(PhysicsWorld &world,PointerRay ray,PointerSettings settings,PointerHit hit){
    release();
    world_ = &world;
    settings_ = settings;
    hit_ = hit;
    normal_ = ray.direction;
    target_ = desired_ = (hit_.kind == PointerHit::node || hit_.kind == PointerHit::material) ? hit_.point + hit_.local : hit_.point;
    if (std::max({std::abs(target_.x), std::abs(target_.y), std::abs(target_.z), std::abs(hit_.local.x),
                  std::abs(hit_.local.y), std::abs(hit_.local.z)}) > 1024) {
        hit_ = {};
        target_ = desired_ = {};
    }
    base_target_ = target_;
    target_step_ = UINT64_MAX;
    if(hit_.kind==PointerHit::material){
        const auto &domain=world.mpm(hit_.material_id);
        for(unsigned i=0;i<domain.points().size();++i){
            const auto delta=domain.points()[i].position-target_;
            if(avbd::length(delta)<=4*domain.grid_spacing()){
                material_targets_.push_back({hit_.material_id,i,domain.points()[i].position});
                material_offsets_.push_back(delta);
            }
        }
    }
    if (hit_.kind == PointerHit::rigid)
        joint_ = world.create_joint({{}, hit_.body, target_, hit_.local, settings.stiffness, 0});
}
void WorldPointer::move(PointerRay ray) {
    ray = validated_pointer_ray(ray);
    if (!world_ ||
        (hit_.kind != PointerHit::rigid && hit_.kind != PointerHit::node && hit_.kind != PointerHit::grain && hit_.kind != PointerHit::material))
        return;
    const float denominator = avbd::dot(ray.direction, normal_);
    if (std::abs(denominator) < 1e-6f)
        return;
    const float t = avbd::dot(hit_.point - ray.origin, normal_) / denominator;
    const auto point =
        ray.origin + ray.direction * t + ((hit_.kind == PointerHit::node || hit_.kind == PointerHit::material) ? hit_.local : avbd::float3{});
    if (t < 0 || !finite(point) || std::max({std::abs(point.x), std::abs(point.y), std::abs(point.z)}) > 1024)
        return;
    desired_ = point;
}
void WorldPointer::advance(float dt) {
    if (!world_)
        return;
    if (!std::isfinite(dt) || dt <= 0)
        throw std::invalid_argument("Invalid pointer interval");
    if (target_step_ != world_->step_count()) {
        base_target_ = target_;
        target_step_ = world_->step_count();
    }
    target_ = base_target_;
    const auto delta = desired_ - target_;
    const float distance = avbd::length(delta);
    if (distance > 0)
        target_ += delta * std::min(1.f, settings_.max_target_speed * dt / distance);
    if (hit_.kind == PointerHit::rigid) {
        if (!world_->contains(joint_)) {
            release();
            return;
        }
        world_->set_joint_world_anchor(joint_, target_);
    } else if (hit_.kind == PointerHit::grain) {
        if (!world_->contains(hit_.grain_id)) {
            release();
            return;
        }
        const auto state = world_->state(hit_.grain_id);
        const float response = 1 / state.mass + avbd::lengthSq(hit_.local) / state.inertia;
        const float damping = 2 * std::sqrt(settings_.stiffness / response);
        world_->set_grain_targets({{hit_.grain_id, target_, hit_.local, settings_.stiffness, damping}});
    } else if(hit_.kind==PointerHit::material){
        if(!world_->contains(hit_.material_id)){release();return;}
        const auto &grid=world_->mpm(hit_.material_id).description();
        for(unsigned i=0;i<material_targets_.size();++i){
            auto position=target_+material_offsets_[i];
            for(unsigned k=0;k<3;++k)position[k]=std::clamp(position[k],grid.origin[k]+1.6f*grid.spacing,
                grid.origin[k]+(grid.size[k]-1.6f)*grid.spacing);
            material_targets_[i].position=position;
        }
        world_->set_mpm_targets(material_targets_);
    } else if (hit_.kind == PointerHit::node) {
        if (!world_->contains(hit_.mesh)) {
            release();
            return;
        }
        world_->set_node_targets({{hit_.mesh, hit_.node_index, target_, settings_.stiffness}});
    }
}
} // namespace fidgets::physics
