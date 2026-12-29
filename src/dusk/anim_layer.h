#pragma once

#include <dolphin/types.h>

class J3DModel;
class fopAc_ac_c;
class cXyz;

// Modern motion on top of the game's animations. Everything here only changes the matrices
// that are DRAWN: the joints the game keeps (used for sword hits, collision, held items,
// ledges...) are never touched, so timing, reach and controls stay exactly as they were.
//
//  - Inertia: when the game switches animation, joints keep the speed they had and settle.
//  - Weight: Link, Epona and enemies lean into turns, starts and stops.
//  - Hit reactions: enemies (and Link) are shoved away from where the blow came from.
//  - Breathing and glances for Link and living enemies.
//  - Feet: planted feet stay put and follow the slope or step under them.
//  - The smooth curves between frames live in interp/frame_interpolation.cpp.
//
// Models that belong to the same actor (hat, hands, sword, armour...) follow the joint they
// are attached to.
namespace dusk::anim {

// Everything on or off at once (F7), to compare with the original. Not saved.
bool active();
void set_active(bool on);

// Kick of the drawn camera on a solid hit, `step` of the way through the current frame.
void camera_punch(cXyz& eye, cXyz& center, f32& fovy, f32 step);
bool combat_impact();

// Around the recording of a simulated frame.
void begin_tick();
void end_tick();

// Whose code is running: models calculated meanwhile belong to that actor.
class ActorScope {
public:
    explicit ActorScope(fopAc_ac_c* actor);
    ~ActorScope();
    ActorScope(const ActorScope&) = delete;
    ActorScope& operator=(const ActorScope&) = delete;

private:
    fopAc_ac_c* m_previous;
};

// From J3DModel. True when the layer recorded the matrices itself.
bool on_model_calc(J3DModel* model);
bool on_set_joint(J3DModel* model, int joint);
// After the game recalculates a model's skin matrices by hand.
bool on_weights_changed(J3DModel* model);

// The current actor starts blending into another animation over `frames` frames.
void on_transition(f32 frames);

// `actor` was hit by something at `from`.
void on_hit(fopAc_ac_c* actor, const cXyz& from, f32 power);

// Moves points that belong to Epona's tack (the reins) with her lean.
void apply_horse_lean(cXyz* points, int count);

}  // namespace dusk::anim
