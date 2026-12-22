/* Physics for games: rigid bodies, joints, sand, slime and soft bodies.
 *
 * Y is up. Units are meters, kilograms, seconds and radians.
 *
 * Names of bodies and other things are numbers. 0 names nothing. A name never
 * stands for another thing after its own is gone.
 *
 * What can fail returns false, 0 or NULL. fidgets_error() then says why.
 *
 * A world belongs to one thread at a time. Different threads can use different
 * worlds. Pointers that a world returns are valid until its next change.
 */
#ifndef FIDGETS_H
#define FIDGETS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Counts up when something here changes its meaning. */
#define FIDGETS_VERSION 1
uint32_t fidgets_version(void);

/* What went wrong last on this thread. Valid until something else does. */
const char *fidgets_error(void);

typedef struct FidgetsWorld FidgetsWorld;
typedef struct FidgetsShape FidgetsShape;
typedef struct FidgetsCharacter FidgetsCharacter;

typedef uint64_t FidgetsBodyId;
typedef uint64_t FidgetsColliderId;
typedef uint64_t FidgetsJointId;
typedef uint64_t FidgetsMatterId;

typedef struct { float x, y, z; } FidgetsVec3;
typedef struct { float x, y, z, w; } FidgetsQuat;
typedef struct { FidgetsVec3 position; FidgetsQuat rotation; } FidgetsPose;

/* ---- The world ---- */

typedef struct {
    FidgetsVec3 gravity;
    /* 1 to 64. More of them make stacks and joints stiffer. */
    uint32_t substeps;
    /* 0 lets the machine decide. The result doesn't depend on it. */
    uint32_t threads;
    bool can_sleep;
    /* How slow bodies have to be for how long before they rest. */
    float sleep_speed, sleep_spin, sleep_delay;
    /* The fastest that overlapping bodies are pushed apart. */
    float push_speed;
    /* Slower impacts don't bounce. */
    float bounce_speed;
} FidgetsSettings;

FidgetsSettings fidgets_default_settings(void);
/* NULL stands for the default settings. */
FidgetsWorld *fidgets_world_new(const FidgetsSettings *settings);
void fidgets_world_free(FidgetsWorld *world);
/* 1/60 is a good time for a step. Keep it the same. */
bool fidgets_world_step(FidgetsWorld *world, float seconds);

typedef enum {
    /* Whatever is faster. */
    FIDGETS_AUTO = 0,
    FIDGETS_CPU = 1,
    /* The GPU, but for what it can't do. */
    FIDGETS_GPU = 2
} FidgetsProcessor;

/* Let the fastest GPU take part, on a device of its own. */
bool fidgets_world_use_gpu(FidgetsWorld *world, FidgetsProcessor processor);
/* How many bodies move there, and how many steps ago the CPU saw them. */
uint32_t fidgets_world_gpu_bodies(const FidgetsWorld *world);
uint32_t fidgets_world_gpu_delay(const FidgetsWorld *world);

/* ---- Shapes ----
 * Any number of colliders can share one. Free it whenever you like: they keep
 * what they need. */

FidgetsShape *fidgets_ball(float radius);
/* By half of its edge lengths. */
FidgetsShape *fidgets_cuboid(FidgetsVec3 half_size);
/* These three stand along Y. The length of a capsule goes between the centers
 * of its ends. */
FidgetsShape *fidgets_capsule(float half_length, float radius);
FidgetsShape *fidgets_cylinder(float half_height, float radius);
FidgetsShape *fidgets_cone(float half_height, float radius);
FidgetsShape *fidgets_hull(const FidgetsVec3 *points, size_t count);
FidgetsShape *fidgets_compound(const FidgetsShape *const *shapes, const FidgetsPose *poses, size_t count);
/* The rest is not for bodies that move by forces. */
FidgetsShape *fidgets_half_space(FidgetsVec3 up);
/* Three indices for each triangle. */
FidgetsShape *fidgets_mesh(const FidgetsVec3 *vertices, size_t vertex_count,
                           const uint32_t *indices, size_t triangle_count);
/* Rows along Z, one after the other, over a rectangle around the origin. */
FidgetsShape *fidgets_height_field(const float *heights, size_t rows, size_t columns,
                                   float size_x, float size_z);
void fidgets_shape_free(FidgetsShape *shape);

/* ---- Bodies ---- */

typedef enum {
    /* Moves by forces, contacts and joints. */
    FIDGETS_DYNAMIC = 0,
    /* Moves only by its velocity, and pushes what is in the way. */
    FIDGETS_KINEMATIC = 1,
    FIDGETS_FIXED = 2
} FidgetsBodyKind;

typedef enum {
    FIDGETS_HOME_ANY = 0,
    FIDGETS_HOME_CPU = 1,
    FIDGETS_HOME_GPU = 2
} FidgetsHome;

typedef struct {
    int32_t kind; /* FidgetsBodyKind */
    int32_t home; /* FidgetsHome */
    FidgetsPose pose;
    /* Of the center of mass. */
    FidgetsVec3 velocity;
    /* About the axes of the world. */
    FidgetsVec3 spin;
    /* How fast they fade, per second. */
    float damping, spin_damping;
    float gravity_scale;
    /* 0 lets the colliders tell. */
    float mass;
    /* World axes along or about which it can't move. */
    bool lock_movement[3], lock_turning[3];
    bool can_sleep;
    /* It can't pass through others within a step. */
    bool continuous;
    uint64_t user_data;
} FidgetsBody;

FidgetsBody fidgets_default_body(FidgetsBodyKind kind);
FidgetsBodyId fidgets_add_body(FidgetsWorld *world, const FidgetsBody *body);
/* With its colliders and joints. */
bool fidgets_remove_body(FidgetsWorld *world, FidgetsBodyId body);

typedef struct {
    FidgetsPose pose;
    FidgetsVec3 velocity, spin;
    FidgetsVec3 center_of_mass;
    float mass;
    bool sleeping;
    uint64_t user_data;
} FidgetsBodyState;

bool fidgets_body_state(const FidgetsWorld *world, FidgetsBodyId body, FidgetsBodyState *state);
/* Put it somewhere at once. */
bool fidgets_set_pose(FidgetsWorld *world, FidgetsBodyId body, FidgetsPose pose);
/* Let a kinematic body get there within the next step. */
bool fidgets_move_to(FidgetsWorld *world, FidgetsBodyId body, FidgetsPose pose, float seconds);
bool fidgets_set_velocity(FidgetsWorld *world, FidgetsBodyId body, FidgetsVec3 velocity, FidgetsVec3 spin);
/* In N s, at a point of the world. */
bool fidgets_apply_impulse(FidgetsWorld *world, FidgetsBodyId body, FidgetsVec3 impulse, FidgetsVec3 point);
/* In N, during the next step. */
bool fidgets_apply_force(FidgetsWorld *world, FidgetsBodyId body, FidgetsVec3 force, FidgetsVec3 point);
bool fidgets_wake(FidgetsWorld *world, FidgetsBodyId body);

typedef struct {
    /* On its body. */
    FidgetsPose pose;
    float density;
    float friction;
    float restitution;
    /* It is in some groups and touches those in its mask. Both must agree. */
    uint32_t groups, mask;
    /* It reports what overlaps it, but touches nothing. */
    bool sensor;
    /* Report what it touches. */
    bool events;
    uint64_t user_data;
} FidgetsCollider;

FidgetsCollider fidgets_default_collider(void);
/* NULL stands for the default collider. */
FidgetsColliderId fidgets_add_collider(FidgetsWorld *world, FidgetsBodyId body, const FidgetsShape *shape,
                                       const FidgetsCollider *collider);
bool fidgets_remove_collider(FidgetsWorld *world, FidgetsColliderId collider);

/* ---- Joints ---- */

typedef enum {
    /* Holds everything, or only as much as its spring gives. */
    FIDGETS_WELD = 0,
    /* Turns about the anchor. */
    FIDGETS_BALL_JOINT = 1,
    /* Turns about the X axis of its frames. */
    FIDGETS_HINGE = 2,
    /* Slides along it. */
    FIDGETS_SLIDER = 3,
    /* Keeps the distance between the anchors within its limits. */
    FIDGETS_DISTANCE = 4,
    /* The first body turns `ratio` times as fast as the second one, the
     * other way around. Both need hinges of their own. */
    FIDGETS_GEAR = 5
} FidgetsJointKind;

typedef struct {
    int32_t kind; /* FidgetsJointKind */
    FidgetsBodyId bodies[2];
    /* Where it is on each body. */
    FidgetsPose frames[2];
    /* Of a hinge, a slider or a distance: the lowest and the highest. */
    bool has_limits;
    float limits[2];
    /* Of a hinge or a slider: hold a speed with so much force at most. */
    bool has_motor;
    float motor_speed;
    float motor_strength;
    /* Of a motor: pull to a place instead, with the spring. */
    bool has_target;
    float target;
    /* Of a motor with a target, a soft weld or a distance: 0 for none. */
    float stiffness, damping;
    /* The length that the spring of a distance rests at. */
    float rest;
    float ratio;
    /* Let the two bodies touch each other. */
    bool collide;
    /* It breaks above these. */
    float break_force, break_torque;
} FidgetsJoint;

FidgetsJoint fidgets_default_joint(FidgetsJointKind kind, FidgetsBodyId a, FidgetsBodyId b);
FidgetsJointId fidgets_add_joint(FidgetsWorld *world, const FidgetsJoint *joint);
/* Change limits, motors and springs while it works. Bodies, frames, `collide`
 * and what breaks it stay. */
bool fidgets_set_joint(FidgetsWorld *world, FidgetsJointId joint, const FidgetsJoint *changed);
bool fidgets_remove_joint(FidgetsWorld *world, FidgetsJointId joint);
/* The angle of a hinge, or how far a slider or a distance is out. */
bool fidgets_joint_position(const FidgetsWorld *world, FidgetsJointId joint, float *position);
/* The force and torque of the last step. */
bool fidgets_joint_load(const FidgetsWorld *world, FidgetsJointId joint, float *force, float *torque);

/* ---- Sand, slime and soft bodies ---- */

typedef struct { float radius, density, friction; } FidgetsGrains;
typedef struct {
    /* Between points at rest. */
    float spacing;
    float density;
    /* Resistance to changes of shape and of volume, in Pa. */
    float shear, bulk;
    /* How fast it forgets its shape, per second. 0 makes it a jelly. */
    float flow;
    float damping, friction;
} FidgetsSlime;

FidgetsGrains fidgets_default_grains(void);
FidgetsSlime fidgets_default_slime(void);
FidgetsMatterId fidgets_add_grains(FidgetsWorld *world, const FidgetsGrains *grains,
                                   const FidgetsVec3 *points, size_t count);
FidgetsMatterId fidgets_add_slime(FidgetsWorld *world, const FidgetsSlime *slime,
                                  const FidgetsVec3 *points, size_t count);
/* Points that fill a box. Returns how many there are, and writes as many of
 * them as have room. */
size_t fidgets_fill_box(FidgetsVec3 low, FidgetsVec3 high, float spacing, FidgetsVec3 *points, size_t room);

/* A soft body: nodes, and four of them for each tetrahedron. */
typedef struct {
    const FidgetsVec3 *nodes;
    size_t node_count;
    const uint32_t *tetrahedra;
    size_t tetrahedron_count;
    float density;
    /* Resistance to stretching, in Pa. */
    float young;
    /* How much it gets thinner when stretched, below 0.5. */
    float poisson;
    float damping;
    /* Of the nodes, which are the balls that touch other things. */
    float radius;
    float friction;
} FidgetsSoft;

FidgetsSoft fidgets_default_soft(void);
FidgetsMatterId fidgets_add_soft(FidgetsWorld *world, const FidgetsSoft *soft);
/* A soft box from cubes. */
FidgetsMatterId fidgets_add_soft_box(FidgetsWorld *world, FidgetsVec3 center, FidgetsVec3 size,
                                     const uint32_t cells[3], float density, float young);
bool fidgets_remove_matter(FidgetsWorld *world, FidgetsMatterId matter);
/* Where all points are, in the order in which they came. */
const FidgetsVec3 *fidgets_points(const FidgetsWorld *world, FidgetsMatterId matter, size_t *count);

/* ---- Events of the last step ---- */

typedef enum {
    /* These three only for colliders with `events`. */
    FIDGETS_CONTACT_BEGAN = 0,
    FIDGETS_CONTACT_STAYED = 1,
    FIDGETS_CONTACT_ENDED = 2,
    /* The first collider is the sensor, and the second body entered it. */
    FIDGETS_SENSOR_ENTERED = 3,
    FIDGETS_SENSOR_LEFT = 4,
    /* It is gone. */
    FIDGETS_JOINT_BROKE = 5
} FidgetsEventKind;

typedef struct {
    int32_t kind; /* FidgetsEventKind */
    FidgetsColliderId colliders[2];
    FidgetsBodyId bodies[2];
    /* Of a contact. The normal goes from the first to the second. */
    FidgetsVec3 point, normal;
    /* In N s over the step. */
    float impulse;
    FidgetsJointId joint;
    float force, torque;
} FidgetsEvent;

const FidgetsEvent *fidgets_events(const FidgetsWorld *world, size_t *count);

/* ---- Questions ---- */

typedef struct {
    uint32_t groups, mask;
    bool sensors;
    /* Don't see this one, if it isn't 0. */
    FidgetsBodyId without;
} FidgetsFilter;

FidgetsFilter fidgets_default_filter(void);

typedef struct {
    FidgetsColliderId collider;
    FidgetsBodyId body;
    float distance;
    FidgetsVec3 point;
    /* Out of the surface. */
    FidgetsVec3 normal;
} FidgetsHit;

/* These return whether they found something, and false as well for wrong
 * input. A filter of NULL sees everything but sensors. */
bool fidgets_cast_ray(const FidgetsWorld *world, FidgetsVec3 origin, FidgetsVec3 direction, float length,
                      const FidgetsFilter *filter, FidgetsHit *hit);
bool fidgets_cast_shape(const FidgetsWorld *world, const FidgetsShape *shape, FidgetsPose pose,
                        FidgetsVec3 direction, float length, const FidgetsFilter *filter, FidgetsHit *hit);
/* The normal of this hit is zero. */
bool fidgets_closest_point(const FidgetsWorld *world, FidgetsVec3 point, float within,
                           const FidgetsFilter *filter, FidgetsHit *hit);
/* Returns how many there are, and writes as many as have room. */
size_t fidgets_overlap(const FidgetsWorld *world, const FidgetsShape *shape, FidgetsPose pose,
                       const FidgetsFilter *filter, FidgetsColliderId *colliders, size_t room);

/* ---- Characters ---- */

typedef struct {
    /* An upright capsule. */
    float half_length, radius;
    FidgetsVec3 up;
    /* The steepest slope to walk on. */
    float steepest;
    float step_height;
    /* The gap that it keeps to everything. */
    float skin;
    float mass;
    /* The strongest push against bodies in the way, in N. */
    float strength;
} FidgetsCharacterSettings;

FidgetsCharacterSettings fidgets_default_character(void);
FidgetsCharacter *fidgets_character_new(const FidgetsCharacterSettings *settings, FidgetsVec3 position);
void fidgets_character_free(FidgetsCharacter *character);
/* Move it, before each step of the world and with the same time. */
bool fidgets_character_step(FidgetsCharacter *character, FidgetsWorld *world, FidgetsVec3 walk, float seconds,
                            const FidgetsFilter *filter);
/* In the next step, if it stands. */
void fidgets_character_jump(FidgetsCharacter *character, float speed);
/* Let a kinematic body follow it, so that others bump into it. 0 for none. */
void fidgets_character_attach(FidgetsCharacter *character, FidgetsBodyId body);
FidgetsVec3 fidgets_character_position(const FidgetsCharacter *character);
FidgetsVec3 fidgets_character_velocity(const FidgetsCharacter *character);
/* The body that it stands on, or 0. */
FidgetsBodyId fidgets_character_ground(const FidgetsCharacter *character);

#ifdef __cplusplus
}
#endif

#endif
