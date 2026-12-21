fn accepts_pair(a: ColliderRecord, b: ColliderRecord) -> bool {
    return a.ids.y != 3u && b.ids.y != 3u;
}

fn soil_box_geometry(geometry: RobotGeometry, depth: f32) -> RobotGeometry {
    if (geometry.kind != 1u || depth <= 0.0) { return geometry; }
    // Keep the authored top face. Extend the backing box downwards so a
    // shallow platform cannot switch to its underside before the firm layer.
    var box = geometry;
    box.center -= box.orientation[1] * depth;
    box.extents.y += depth;
    return box;
}

fn pair_geometry(ca: ColliderRecord, cb: ColliderRecord, a: Body, b: Body) -> GeometryManifold {
    let ga = soil_box_geometry(robot_geometry(ca, a), robot_soil_depth(ca));
    let gb = soil_box_geometry(robot_geometry(cb, b), robot_soil_depth(cb));
    let reach = motion_reach(robot_body(ca.ids.x, true), ga) + motion_reach(robot_body(cb.ids.x, true), gb);
    let margin = CONTACT_MARGIN + reach;
    let finite_a = ga.kind != 2u;
    let finite_b = gb.kind != 2u;
    if (finite_a && finite_b &&
        distance(ga.center, gb.center) > robot_bounding_radius(ga) + robot_bounding_radius(gb) + margin) {
        return manifold_empty();
    }
    if (ga.kind == 4u || gb.kind == 4u) { return robot_convex_manifold(ca, ga, cb, gb, margin); }
    return robot_manifold(ga, gb, margin);
}

