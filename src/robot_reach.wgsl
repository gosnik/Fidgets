// How far a shape can move within one interval.
const CONTACT_MARGIN: f32 = 0.002;

fn robot_bounding_radius(shape: RobotGeometry) -> f32 {
    if (shape.kind == 0u || shape.kind == 4u) { return shape.radius + select(0.0, shape.half_length, shape.kind == 0u); }
    return length(shape.extents);
}

fn motion_reach(body: Body, shape: RobotGeometry) -> f32 {
    if (!moving_body(body)) { return 0.0; }
    let arm = length(shape.center - body.position_radius.xyz) + robot_bounding_radius(shape);
    return params.dt * (length(body.linear_velocity_inv_mass.xyz) + arm * length(body.angular_velocity.xyz));
}
