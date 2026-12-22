/* A tour of what the engine does, checked along the way.
 *
 *   cargo build --release
 *   cc examples/tour.c -Iinclude -Ltarget/release -lfidgets_c -lm -o target/tour
 *   LD_LIBRARY_PATH=target/release target/tour        (or: target/tour gpu)
 */
#include "fidgets.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define STEP (1.0f / 60.0f)

static void check(bool good, const char *what) {
    if (!good) {
        fprintf(stderr, "failed: %s (%s)\n", what, fidgets_error());
        exit(1);
    }
}

static FidgetsVec3 vec(float x, float y, float z) {
    FidgetsVec3 v = {x, y, z};
    return v;
}

static void run(FidgetsWorld *world, float seconds) {
    for (int step = 0; step < (int)lroundf(seconds / STEP); ++step)
        check(fidgets_world_step(world, STEP), "a step");
}

/* A body with one collider. Frees the shape. */
static FidgetsBodyId add(FidgetsWorld *world, FidgetsBodyKind kind, FidgetsVec3 place, FidgetsShape *shape,
                         const FidgetsCollider *collider) {
    FidgetsBody body = fidgets_default_body(kind);
    body.pose.position = place;
    FidgetsBodyId name = fidgets_add_body(world, &body);
    check(name && fidgets_add_collider(world, name, shape, collider), "a body");
    fidgets_shape_free(shape);
    return name;
}

static FidgetsBodyState look(const FidgetsWorld *world, FidgetsBodyId body) {
    FidgetsBodyState state;
    check(fidgets_body_state(world, body, &state), "the state of a body");
    return state;
}

static void stack(FidgetsWorld *world) {
    FidgetsBodyId boxes[8];
    for (int i = 0; i < 8; ++i)
        boxes[i] = add(world, FIDGETS_DYNAMIC, vec(0, 0.26f + 0.52f * i, 0), fidgets_cuboid(vec(0.25f, 0.25f, 0.25f)), NULL);
    run(world, 3);
    FidgetsBodyState top = look(world, boxes[7]);
    check(fabsf(top.pose.position.y - 3.75f) < 0.02f, "the stack stands");
    check(fabsf(top.mass - 125) < 0.01f, "1000 kg/m3 by default");

    FidgetsHit hit;
    check(fidgets_cast_ray(world, vec(0, 10, 0), vec(0, -1, 0), 20, NULL, &hit), "a ray hits");
    check(hit.body == boxes[7] && fabsf(hit.distance - 6) < 0.02f && hit.normal.y > 0.99f, "the ray hits the top");
    FidgetsFilter filter = fidgets_default_filter();
    filter.without = boxes[7];
    check(fidgets_cast_ray(world, vec(0, 10, 0), vec(0, -1, 0), 20, &filter, &hit) && hit.body == boxes[6],
          "the ray skips the top");
    FidgetsShape *ball = fidgets_ball(0.4f);
    FidgetsPose at = {{0, 0.75f, 0}, {0, 0, 0, 1}};
    FidgetsColliderId found[2];
    size_t count = fidgets_overlap(world, ball, at, NULL, found, 2);
    check(count == 3, "a ball around the second box overlaps three");
    at.position = vec(-5, 1, 0);
    check(fidgets_cast_shape(world, ball, at, vec(1, 0, 0), 10, NULL, &hit) && fabsf(hit.distance - 4.35f) < 0.01f,
          "a ball flies against the stack");
    fidgets_shape_free(ball);
    check(fidgets_closest_point(world, vec(1, 1, 0), 2, NULL, &hit) && fabsf(hit.distance - 0.75f) < 0.01f,
          "the closest point");
    for (int i = 0; i < 8; ++i)
        check(fidgets_remove_body(world, boxes[i]), "a body goes");
    check(!fidgets_body_state(world, boxes[0], NULL) && strstr(fidgets_error(), "names nothing"), "it is gone");
    printf("a stack of 8 boxes stood, and rays, shapes and points found it\n");
}

static void door(FidgetsWorld *world, FidgetsBodyId ground) {
    FidgetsBodyId leaf = add(world, FIDGETS_DYNAMIC, vec(0.5f, 1.2f, 0), fidgets_cuboid(vec(0.45f, 1, 0.03f)), NULL);
    FidgetsJoint hinge = fidgets_default_joint(FIDGETS_HINGE, ground, leaf);
    /* The axis is X in each frame, so turn it up. */
    FidgetsQuat up = {0, 0, sqrtf(0.5f), sqrtf(0.5f)};
    hinge.frames[0].position = vec(0, 1.2f, 0);
    hinge.frames[1].position = vec(-0.5f, 0, 0);
    hinge.frames[0].rotation = hinge.frames[1].rotation = up;
    hinge.has_limits = true;
    hinge.limits[0] = 0;
    hinge.limits[1] = 1.5f;
    hinge.has_motor = true;
    hinge.motor_speed = 1;
    hinge.motor_strength = 5000;
    FidgetsJointId joint = fidgets_add_joint(world, &hinge);
    check(joint, "a hinge");
    run(world, 1);
    float angle, force;
    check(fidgets_joint_position(world, joint, &angle) && fabsf(angle - 1) < 0.05f, "the motor turns 1 rad/s");
    run(world, 2);
    check(fidgets_joint_position(world, joint, &angle) && fabsf(angle - 1.5f) < 0.02f, "the hinge has a limit");
    check(fidgets_joint_load(world, joint, &force, NULL), "the load of a joint");
    float weight = look(world, leaf).mass * 9.81f;
    check(force > 0.9f * weight, "the hinge carries the door");
    hinge.motor_speed = -1;
    check(fidgets_set_joint(world, joint, &hinge), "the motor turns back");
    run(world, 1);
    check(fidgets_joint_position(world, joint, &angle) && angle < 0.6f, "the door closes");
    check(fidgets_remove_body(world, leaf) && !fidgets_remove_joint(world, joint), "the joint goes with its body");
    printf("a motor opened a door to its limit and closed it, with %.0f N in the hinge\n", force);
}

static void events(FidgetsWorld *world) {
    FidgetsCollider loud = fidgets_default_collider();
    loud.events = true;
    FidgetsBodyId ball = add(world, FIDGETS_DYNAMIC, vec(0, 3, 0), fidgets_ball(0.2f), &loud);
    FidgetsCollider sensor = fidgets_default_collider();
    sensor.sensor = true;
    FidgetsBodyId gate = add(world, FIDGETS_FIXED, vec(0, 1.5f, 0), fidgets_cuboid(vec(0.5f, 0.1f, 0.5f)), &sensor);
    int counts[6] = {0};
    float impulse = 0;
    for (int step = 0; step < 90; ++step) {
        run(world, STEP);
        size_t count;
        const FidgetsEvent *all = fidgets_events(world, &count);
        for (size_t i = 0; i < count; ++i) {
            ++counts[all[i].kind];
            if (all[i].kind == FIDGETS_SENSOR_ENTERED)
                check(all[i].bodies[0] == gate && all[i].bodies[1] == ball, "the ball enters the gate");
            if (all[i].kind == FIDGETS_CONTACT_BEGAN)
                impulse = all[i].impulse;
        }
    }
    check(counts[FIDGETS_SENSOR_ENTERED] == 1 && counts[FIDGETS_SENSOR_LEFT] == 1, "through the gate once");
    check(counts[FIDGETS_CONTACT_BEGAN] == 1 && counts[FIDGETS_CONTACT_STAYED] > 10, "one landing");
    /* It fell 2.8 m, and weighs 33.5 kg. */
    float expected = 33.51f * sqrtf(2 * 9.81f * 2.8f);
    check(fabsf(impulse / expected - 1) < 0.05f, "the ground takes its momentum");
    check(fidgets_remove_body(world, ball) && fidgets_remove_body(world, gate), "both go");
    printf("a ball fell through a sensor and hit the ground with %.0f N s of %.0f\n", impulse, expected);
}

static void matter(FidgetsWorld *world) {
    FidgetsBodyId walls[4];
    for (int i = 0; i < 4; ++i) {
        float side = i % 2 ? 1.1f : -1.1f;
        walls[i] = i < 2 ? add(world, FIDGETS_FIXED, vec(side, 0.5f, 0), fidgets_cuboid(vec(0.1f, 0.5f, 1.2f)), NULL)
                         : add(world, FIDGETS_FIXED, vec(0, 0.5f, side), fidgets_cuboid(vec(1.2f, 0.5f, 0.1f)), NULL);
    }
    FidgetsVec3 low = vec(-0.9f, 0.05f, -0.9f), high = vec(0.9f, 0.5f, 0.9f);
    size_t count = fidgets_fill_box(low, high, 0.1f, NULL, 0);
    FidgetsVec3 *places = malloc(count * sizeof *places);
    check(places && fidgets_fill_box(low, high, 0.1f, places, count) == count, "room for sand");
    FidgetsMatterId sand = fidgets_add_grains(world, NULL, places, count);
    check(sand, "sand");
    free(places);
    FidgetsBodyId stone = add(world, FIDGETS_DYNAMIC, vec(0, 1.2f, 0), fidgets_ball(0.2f), NULL);
    uint32_t cells[3] = {3, 3, 3};
    FidgetsMatterId jelly = fidgets_add_soft_box(world, vec(3, 0.5f, 0), vec(0.6f, 0.6f, 0.6f), cells, 1000, 50000);
    check(jelly, "a soft box");
    run(world, 3);
    size_t seen;
    const FidgetsVec3 *points = fidgets_points(world, sand, &seen);
    check(points && seen == count, "the grains");
    for (size_t i = 0; i < seen; ++i)
        check(points[i].y > 0.03f && fabsf(points[i].x) < 1 && fabsf(points[i].z) < 1, "the sand stays in its box");
    float height = look(world, stone).pose.position.y;
    check(height > 0.3f && height < 0.8f, "the sand carries a stone");
    points = fidgets_points(world, jelly, &seen);
    check(points && seen == 64, "the nodes");
    check(fidgets_remove_matter(world, jelly) && !fidgets_points(world, jelly, &seen) && seen == 0, "the jelly goes");
    check(fidgets_remove_matter(world, sand) && fidgets_remove_body(world, stone), "so does the sand");
    for (int i = 0; i < 4; ++i)
        fidgets_remove_body(world, walls[i]);
    printf("%zu grains of sand carried a stone of 34 kg at %.2f m\n", count, height);
}

static void walk(FidgetsWorld *world) {
    FidgetsBodyId stair = add(world, FIDGETS_FIXED, vec(3, 0.15f, 0), fidgets_cuboid(vec(1, 0.15f, 1)), NULL);
    FidgetsBodyId crate = add(world, FIDGETS_DYNAMIC, vec(-2, 0.3f, 0), fidgets_cuboid(vec(0.3f, 0.3f, 0.3f)), NULL);
    FidgetsCharacterSettings settings = fidgets_default_character();
    settings.strength = 3000;
    FidgetsCharacter *one = fidgets_character_new(&settings, vec(0, 0.95f, 0));
    check(one, "a character");
    FidgetsVec3 ways[2] = {{2, 0, 0}, {-2, 0, 0}};
    float heights[2];
    for (int way = 0; way < 2; ++way) {
        for (int step = 0; step < 90 + 120 * way; ++step) {
            check(fidgets_character_step(one, world, ways[way], STEP, NULL), "a step of the character");
            run(world, STEP);
        }
        heights[way] = fidgets_character_position(one).y - 0.92f;
    }
    check(fabsf(heights[0] - 0.3f) < 0.01f && fabsf(heights[1]) < 0.01f, "up the stair and down again");
    check(fidgets_character_ground(one) != 0 && look(world, crate).pose.position.x < -2.3f, "it pushes a crate");
    fidgets_character_jump(one, 4);
    fidgets_character_step(one, world, vec(0, 0, 0), STEP, NULL);
    check(fidgets_character_ground(one) == 0 && fidgets_character_velocity(one).y > 3.5f, "it jumps");
    fidgets_character_free(one);
    fidgets_remove_body(world, stair);
    fidgets_remove_body(world, crate);
    printf("a character climbed a stair, pushed a crate of 216 kg and jumped\n");
}

static void mistakes(FidgetsWorld *world) {
    check(!fidgets_ball(-1) && strstr(fidgets_error(), "radius"), "no ball of -1 m");
    check(!fidgets_world_step(NULL, STEP) && strstr(fidgets_error(), "null"), "no step without a world");
    check(!fidgets_world_step(world, NAN), "no step of no time");
    check(!fidgets_remove_body(world, 0) && !fidgets_remove_body(world, 1234567), "no body without a name");
    FidgetsBody body = fidgets_default_body((FidgetsBodyKind)7);
    check(!fidgets_add_body(world, &body) && strstr(fidgets_error(), "kind"), "no seventh kind of body");
    memset(&body, 0, sizeof body);
    check(!fidgets_add_body(world, &body) && strstr(fidgets_error(), "rotation"), "no rotation of zeros");
    fidgets_world_free(NULL);
    fidgets_shape_free(NULL);
    printf("mistakes came back as errors\n");
}

int main(int count, char **words) {
    check(fidgets_version() == FIDGETS_VERSION, "the header belongs to the library");
    FidgetsWorld *world = fidgets_world_new(NULL);
    check(world, "a world");
    bool gpu = count > 1 && !strcmp(words[1], "gpu");
    if (gpu)
        check(fidgets_world_use_gpu(world, FIDGETS_GPU), "a GPU");
    FidgetsBodyId ground = add(world, FIDGETS_FIXED, vec(0, 0, 0), fidgets_half_space(vec(0, 1, 0)), NULL);
    if (gpu) {
        add(world, FIDGETS_DYNAMIC, vec(9, 0.5f, 9), fidgets_ball(0.5f), NULL);
        run(world, 0.5f);
        check(fidgets_world_gpu_bodies(world) == 1, "the ball is on the GPU");
        printf("a GPU moves the bodies, seen %u steps later\n", fidgets_world_gpu_delay(world));
    } else {
        stack(world);
        door(world, ground);
        events(world);
        matter(world);
        walk(world);
        mistakes(world);
    }
    fidgets_world_free(world);
    return 0;
}
