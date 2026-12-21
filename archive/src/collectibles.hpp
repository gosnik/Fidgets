#pragma once
#include <array>
#include <string_view>

namespace fidgets {
enum class Collectible {
    elastic_lattice,
    chain_curtain,
    spring_platform,
    collapsing_tower,
    folding_shapes,
    suspension_bridge,
    ball_bowl_tray,
    pendulum_sculpture,
    soft_block_press,
    chain_reaction_table,
    gear_board,
    rainbow_sand_tray,
    slime_dish
};

struct CollectibleDescription {
    Collectible id;
    std::string_view name;
    std::string_view interaction;
    std::string_view response;
    bool playable;
};

// Stable scene IDs, authored interactions and availability for the playable collection.
inline constexpr std::array<CollectibleDescription,13> collectible_catalogue{{
    {Collectible::elastic_lattice,"Elastic lattice","Grab and stretch the colourful framework.",
        "The whole structure bends, compresses and springs back.",true},
    {Collectible::chain_curtain,"Hanging chain curtain","Sweep through rows of chunky chains.",
        "Ripples spread, links collide and gradually settle.",true},
    {Collectible::spring_platform,"Spring platform","Drop weighted balls onto a suspended platform.",
        "Different weights produce different bounces and tilts.",true},
    {Collectible::collapsing_tower,"Collapsing tower","Pull blocks out or push the tower over.",
        "A large reaction from one small touch; instant rebuild.",true},
    {Collectible::folding_shapes,"Linked folding shapes","Pull and twist connected panels.",
        "A compact object unfolds into surprising configurations.",true},
    {Collectible::suspension_bridge,"Suspension bridge","Pull the deck or roll balls across it.",
        "Sagging, swaying and weight transfer.",true},
    {Collectible::ball_bowl_tray,"Ball-and-bowl tray","Tilt, swirl and scatter colourful balls.",
        "Rolling, collisions and collective motion.",true},
    {Collectible::pendulum_sculpture,"Pendulum sculpture","Pull one or several weights and release.",
        "Intersecting rhythms and changing patterns.",true},
    {Collectible::soft_block_press,"Soft block press","Push a platen down onto squishy shapes.",
        "Compression, bulging and recovery.",true},
    {Collectible::chain_reaction_table,"Chain reaction table","Release a ball into levers, ramps and hanging weights.",
        "A sequence of visibly connected events.",true},
    {Collectible::gear_board,"Gear board","Turn a gear, connect different sizes, reverse direction.",
        "Interlocking motion, changing speeds and gentle clicks.",true},
    {Collectible::rainbow_sand_tray,"Rainbow sand tray","Pour colours, rake patterns, dig channels, tilt the tray.",
        "Layers form, little avalanches fall and colours mix.",true},
    {Collectible::slime_dish,"Slime dish","Poke, stretch, fold, twist and release.",
        "Glossy deformation, slow recovery and embedded glitter moving.",true}
}};

constexpr const CollectibleDescription& describe(Collectible id) {
    return collectible_catalogue[static_cast<std::size_t>(id)];
}
} // namespace fidgets
