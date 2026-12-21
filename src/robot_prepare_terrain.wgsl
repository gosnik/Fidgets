fn accepts_pair(a: ColliderRecord, b: ColliderRecord) -> bool {
    return a.ids.y == 3u || b.ids.y == 3u;
}

fn pair_geometry(ca: ColliderRecord, cb: ColliderRecord, a: Body, b: Body) -> GeometryManifold {
    // The current footprint bounds grid traversal. Widening the speculative
    // normal gap does not require visiting extra cells at the same pose.
    if (ca.ids.y == 3u) {
        let shape = robot_geometry(cb, b);
        let margin = CONTACT_MARGIN + motion_reach(robot_body(cb.ids.x, true), shape);
        return manifold_flip(robot_height_manifold(cb, shape, ca, CONTACT_MARGIN, margin));
    }
    let shape = robot_geometry(ca, a);
    let margin = CONTACT_MARGIN + motion_reach(robot_body(ca.ids.x, true), shape);
    return robot_height_manifold(ca, shape, cb, CONTACT_MARGIN, margin);
}
