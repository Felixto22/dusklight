// Modern motion on top of the game's animations (see anim_layer.h).

#include "dusk/anim_layer.h"

#include "JSystem/J3DGraphAnimator/J3DJointTree.h"
#include "JSystem/J3DGraphAnimator/J3DModel.h"
#include "JSystem/J3DGraphAnimator/J3DModelData.h"
#include "JSystem/JUtility/JUTNameTab.h"
#include "d/actor/d_a_alink.h"
#include "d/actor/d_a_horse.h"
#include "d/d_bg_s.h"
#include "d/d_bg_s_gnd_chk.h"
#include "d/d_com_inf_game.h"
#include "dusk/anim_math.h"
#include "dusk/interp/frame_interpolation.h"
#include "dusk/logging.h"
#include "dusk/settings.h"
#include "f_op/f_op_actor_mng.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

namespace dusk::anim {
namespace {

constexpr f32 kPi = 3.14159265f;
constexpr f32 kAngle = kPi / 32768.0f;  // game angle units to radians

u32 g_tick = 1;
fopAc_ac_c* g_actor = nullptr;
bool g_active = true;

// For the log: how far the drawn Link is from the game's, and what ran.
struct Stats {
    f32 head = 0.0f, foot = 0.0f, lean = 0.0f;
    int link = 0, others = 0, hits = 0;
} g_stats;

const auto& cfg() { return dusk::getSettings().game; }
f32 strength() { return cfg().animStrength.getValue() / 100.0f; }
bool any_enabled() {
    if (!g_active) return false;
    const auto& c = cfg();
    return c.animArcs.getValue() || c.animInertia.getValue() || c.animWeight.getValue() ||
           c.animHitReact.getValue() || c.animIdleLife.getValue() || c.animFeet.getValue();
}

f32 wrap(f32 a) { return std::remainder(a, 2.0f * kPi); }
f32 ease(f32 cur, f32 target, f32 k) { return cur + (target - cur) * k; }
V3 v3(const cXyz& p) { return {p.x, p.y, p.z}; }
bool finite(const V3& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

u32 g_rng = 0x2545F491u;
f32 rnd() {  // -1..1
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return (g_rng & 0xFFFFFF) / f32(0x800000) - 1.0f;
}

// ---------------------------------------------------------------------------------------
// Who is who

struct LegJoints {
    s8 hip, knee, ankle;
};

struct EnemyInfo {
    s16 name;
    bool breathes;
    bool looks;      // turn the head to Link (those that already do it in the game: no)
    s8 spine[2];     // -1: worked out from the pose
    s8 head;         // -1: by joint name
    LegJoints legs[2];
};

constexpr LegJoints kNoLeg{-1, -1, -1};

// Joint numbers from the actors' own joint lists. Enemies not listed here still get
// inertia, smooth curves and hit reactions.
const EnemyInfo kEnemies[] = {
    {fpcNm_E_RD_e, true, false, {10, 11}, 13, {{3, 4, 5}, {7, 8, 9}}},           // Bulblin
    {fpcNm_E_RDY_e, true, false, {10, 11}, 13, {{3, 4, 5}, {7, 8, 9}}},          // Twilit Bulblin
    {fpcNm_E_SF_e, false, false, {1, 2}, 4, {{17, 18, 19}, {21, 22, 23}}},       // Stalfos
    {fpcNm_E_DN_e, true, true, {1, 2}, 6, {{23, 24, 25}, {27, 28, 29}}},         // lizard warrior
    {fpcNm_E_WW_e, true, false, {-1, -1}, 4, {kNoLeg, kNoLeg}},                  // White Wolfos
    {fpcNm_E_RDB_e, true, true, {1, 2}, -1, {kNoLeg, kNoLeg}},                   // King Bulblin
    {fpcNm_E_OC_e, true, false, {-1, -1}, -1, {kNoLeg, kNoLeg}},                 // Bokoblin
    {fpcNm_E_MF_e, true, true, {-1, -1}, -1, {kNoLeg, kNoLeg}},                  // lizard warrior
    {fpcNm_E_S1_e, true, true, {-1, -1}, -1, {kNoLeg, kNoLeg}},                  // Shadow Beast
    {fpcNm_E_TH_e, true, false, {-1, -1}, -1, {kNoLeg, kNoLeg}},                 // Darkhammer
};

const EnemyInfo* enemy_info(s16 name) {
    for (const EnemyInfo& e : kEnemies) {
        if (e.name == name) return &e;
    }
    return nullptr;
}

enum class Role { Other, Link, Horse, Midna, Enemy };

Role role_of(fopAc_ac_c* a) {
    const s16 name = fopAcM_GetName(a);
    if (name == fpcNm_ALINK_e) return Role::Link;
    if (name == fpcNm_HORSE_e) return Role::Horse;
    if (name == fpcNm_MIDNA_e) return Role::Midna;
    // Carries riders whose seat follows its joints: smooth curves only.
    if (name == fpcNm_E_WB_e) return Role::Other;
    if (fopAcM_GetGroup(a) == fopAc_ENEMY_e) return Role::Enemy;
    return Role::Other;
}

// Actors whose models are drawn along smooth curves.
bool is_character(fopAc_ac_c* a, Role role) {
    return role != Role::Other || fopAcM_GetGroup(a) == fopAc_NPC_e ||
           fopAcM_GetGroup(a) == fopAc_ENEMY_e;
}

// ---------------------------------------------------------------------------------------
// State

struct JointState {
    Quat q, mean;  // now, and the slow average the pose swings around
    V3 extra;      // that swing, made bigger
    V3 w;
    Carry carry;
    bool valid = false;
};

struct ModelState {
    J3DModelData* data = nullptr;
    fpc_ProcID owner = 0;
    const void* group = nullptr;
    u32 tick = 0;
    u32 carried = 0;
    bool main = false;
    std::vector<int> order, parent;  // parents first
    std::vector<JointState> prev, cur;
    Carry rootPrev, rootCur;
    V3 rootPos[2]{};  // root joint relative to the actor, last two frames
    V3 rootPosPrev[2]{};
    std::vector<M34> raw, vis, delta;
    std::vector<M34> skin;
    std::vector<uintptr_t> keys, skinKeys;
    M34 attach = identity();
    int bend[3] = {-1, -1, -1};  // spine joints for enemies without a known skeleton
    int head = -1;
    f32 height = 0.0f;
};

struct Foot {
    bool locked = false, seen = false;
    V3 lock, last, offset, tilt;
    f32 low = 0.0f, drop = 0.0f;
};

struct ActorState {
    fopAc_ac_c* ptr = nullptr;
    Role role = Role::Other;
    J3DModel* mainModel = nullptr;
    u32 tick = 0, liveTick = 0;
    V3 pos, vel;
    f32 yaw = 0.0f;
    int still = 0;
    int window = 0;          // frames of animation change left
    f32 windowFrames = 0.0f;
    f32 weight = 1.0f;       // fades out during events
    Spring lean, flinch;     // world lean vectors (x, z), radians
    Spring knock;            // the body pushed back, units
    Spring lag;              // arms trailing the body, world lean vector
    Spring squash;           // x: knees giving way under a load, units
    f32 swing = 0.0f;        // how much of the pose's own swing to add
    f32 lead = 0.0f;         // shoulders turning ahead of the hips
    f32 sway = 0.0f;
    bool grounded = true;
    bool cutting = false;
    f32 twist = 0.0f, twistV = 0.0f;
    f32 idle = 0.0f, effort = 0.0f, breath = 0.0f;
    f32 gazeYaw = 0.0f, gazePitch = 0.0f, glanceYaw = 0.0f, glancePitch = 0.0f;
    int glanceTimer = 60;
    Foot feet[2];
    f32 feetWeight = 0.0f, pelvis = 0.0f;
    M34 rigid = identity();
    M34 seat = identity();   // for actors riding on another one
    u32 seatTick = 0;
};

std::unordered_map<J3DModel*, std::unique_ptr<ModelState>> g_models;
std::unordered_map<fpc_ProcID, ActorState> g_actors;

ActorState& actor_state(fopAc_ac_c* a) {
    ActorState& s = g_actors[fopAcM_GetID(a)];
    if (s.ptr != a) {
        s = ActorState{};
        s.ptr = a;
        s.role = role_of(a);
        s.breath = rnd() * kPi;
    }
    return s;
}

ModelState* find_model(J3DModel* model) {
    auto it = g_models.find(model);
    return it != g_models.end() && it->second->data == model->getModelData() ? it->second.get() :
                                                                               nullptr;
}

M34 load(MtxP m) {
    M34 r;
    std::memcpy(r.m, m, sizeof(r.m));
    return r;
}

ModelState& ensure_model(J3DModel* model, fopAc_ac_c* actor, const void* group) {
    auto& slot = g_models[model];
    J3DModelData* data = model->getModelData();
    const int joints = data->getJointNum();
    if (!slot || slot->data != data || slot->owner != fopAcM_GetID(actor)) {
        slot = std::make_unique<ModelState>();
        ModelState& s = *slot;
        s.data = data;
        s.owner = fopAcM_GetID(actor);
        s.raw.resize(joints);
        s.vis.resize(joints);
        s.delta.assign(joints, identity());
        s.skin.resize(data->getWEvlpMtxNum());
        s.parent.assign(joints, -1);
        // Depth first, parents before children.
        std::vector<std::pair<J3DJoint*, int>> stack;
        if (J3DJoint* root = data->getJointTree().getRootNode()) stack.push_back({root, -1});
        while (!stack.empty() && (int)s.order.size() < joints) {
            auto [joint, parent] = stack.back();
            stack.pop_back();
            const int no = joint->getJntNo();
            if (no >= joints) continue;
            s.order.push_back(no);
            s.parent[no] = parent;
            if (joint->getYounger() != nullptr) stack.push_back({joint->getYounger(), parent});
            if (joint->getChild() != nullptr) stack.push_back({joint->getChild(), no});
        }
        for (int i = 0; i < joints; i++) s.keys.push_back(reinterpret_cast<uintptr_t>(model->getAnmMtx(i)));
        for (u16 i = 0; i < data->getWEvlpMtxNum(); i++) {
            s.skinKeys.push_back(reinterpret_cast<uintptr_t>(model->getWeightAnmMtx(i)));
        }
    }
    slot->group = group;
    return *slot;
}

// ---------------------------------------------------------------------------------------
// Recording

void record(const ModelState& s) {
    for (size_t i = 0; i < s.vis.size(); i++) {
        interp::record_final_mtx_grouped(s.vis[i].m, reinterpret_cast<const void*>(s.keys[i]), s.group);
    }
    for (size_t i = 0; i < s.skin.size(); i++) {
        interp::record_final_mtx_grouped(s.skin[i].m, reinterpret_cast<const void*>(s.skinKeys[i]),
                                         s.group);
    }
}

// Skin matrices for the drawn pose, with the game's own code pointed at our matrices.
void calc_skin(J3DModel* model, ModelState& s) {
    if (s.skin.empty()) return;
    for (size_t i = 0; i < s.skin.size(); i++) s.skin[i] = load(model->getWeightAnmMtx(i));
    J3DMtxBuffer* buffer = model->getMtxBuffer();
    Mtx* const anm = buffer->mpAnmMtx;
    Mtx* const skin = buffer->mpWeightEvlpMtx;
    buffer->mpAnmMtx = reinterpret_cast<Mtx*>(s.vis.data());
    buffer->mpWeightEvlpMtx = reinterpret_cast<Mtx*>(s.skin.data());
    model->calcWeightEnvelopeMtx();
    buffer->mpAnmMtx = anm;
    buffer->mpWeightEvlpMtx = skin;
}

// Smooth curves only: the game's pose, drawn along a curve.
void record_plain(J3DModel* model, const void* group) {
    J3DModelData* data = model->getModelData();
    for (u16 i = 0; i < data->getJointNum(); i++) {
        interp::record_final_mtx_grouped(model->getAnmMtx(i), model->getAnmMtx(i), group);
    }
    for (u16 i = 0; i < data->getWEvlpMtxNum(); i++) {
        interp::record_final_mtx_grouped(model->getWeightAnmMtx(i), model->getWeightAnmMtx(i), group);
    }
}

// ---------------------------------------------------------------------------------------
// The actor as a whole: speed, lean, breathing, looking

// World lean vector to the rotation that tips "up" that way.
V3 tip(const V3& lean) { return {lean.z, 0.0f, -lean.x}; }

void step_actor(ActorState& s) {
    fopAc_ac_c* a = s.ptr;
    if (s.tick == g_tick) return;
    const bool fresh = s.tick == 0 || g_tick - s.tick > 10;
    s.tick = g_tick;

    const V3 pos = v3(a->current.pos);
    const f32 yaw = a->shape_angle.y * kAngle;
    V3 vel = pos - s.pos;
    if (fresh || !finite(vel) || len(vel) > 250.0f) {
        vel = {};
        s.vel = {};
        s.yaw = yaw;
        s.lean = {};
        s.flinch = {};
        s.knock = {};
        s.lag = {};
        s.squash = {};
        s.window = 0;
        s.feet[0] = {};
        s.feet[1] = {};
        s.pelvis = s.feetWeight = 0.0f;
    }
    const V3 accel = vel - s.vel;
    const f32 turn = wrap(yaw - s.yaw);
    const f32 fall = s.vel.y;
    s.pos = pos;
    s.vel = vel;
    s.yaw = yaw;

    s.weight = std::clamp(s.weight + (dComIfGp_event_runCheck() ? -0.15f : 0.15f), 0.0f, 1.0f);

    const V3 fwd{std::sin(yaw), 0.0f, std::cos(yaw)};
    const V3 side{std::cos(yaw), 0.0f, -std::sin(yaw)};
    const f32 speed = std::sqrt(vel.x * vel.x + vel.z * vel.z);
    const f32 along = dot(vel, fwd);
    s.still = speed < 1.0f ? s.still + 1 : 0;

    // Lean
    f32 kAccel = 0.0f, kTurn = 0.0f, maxAccel = 0.0f, maxTurn = 0.0f, stance = 0.0f;
    bool grounded = true;
    s.cutting = false;
    if (cfg().animWeight.getValue()) {
        if (s.role == Role::Link) {
            daAlink_c* link = static_cast<daAlink_c*>(a);
            if (!link->checkRide() && !link->checkModeFlg(0x78C52) && link->mLinkAcch.ChkGroundHit() &&
                !link->checkMagneBootsOn())
            {
                kAccel = 0.0085f, kTurn = 0.16f, maxAccel = 0.13f, maxTurn = 0.36f;
                // Into the run, not just carried by it.
                if (!link->checkWolf()) stance = 0.27f * std::clamp((along - 8.0f) / 15.0f, 0.0f, 1.0f);
                s.cutting = link->mProcID >= daAlink_c::PROC_CUT_NORMAL &&
                            link->mProcID <= daAlink_c::PROC_CUT_LARGE_JUMP_LAND;
            }
            grounded = link->mLinkAcch.ChkGroundHit();
        } else if (s.role == Role::Horse) {
            kAccel = 0.0018f, kTurn = 0.110f, maxAccel = 0.02f, maxTurn = 0.17f;
        } else if (s.role == Role::Enemy && enemy_info(fopAcM_GetName(a)) != nullptr && a->health > 0) {
            kAccel = 0.0070f, kTurn = 0.090f, maxAccel = 0.10f, maxTurn = 0.26f;
        }
    }
    const f32 g = strength() * s.weight;
    const f32 gain = dot(accel, fwd);
    const V3 target = clamp_len(fwd * (stance * g) +
                                    side * (std::clamp(along * turn * kTurn, -maxTurn, maxTurn) * g),
                                s.role == Role::Horse ? 0.22f : 0.48f);
    // Starting and stopping push the body the way inertia does: the whole change of speed
    // counts, however few frames it takes.
    s.lean.v += fwd * (std::clamp(gain * kAccel, -maxAccel, maxAccel) * g);
    s.lean.step(target, 0.15f, 0.70f);
    s.lean.x = clamp_len(s.lean.x, s.role == Role::Horse ? 0.22f : 0.52f);

    // Arms trail the body and swing past when it stops.
    const V3 flat{accel.x, 0.0f, accel.z};
    s.lag.step(kAccel > 0.0f ? clamp_len(flat * -0.045f, 0.35f) * g : V3{}, 0.18f, 0.76f);
    s.lead = ease(s.lead, kTurn > 0.0f ? std::clamp(turn * 1.8f, -0.30f, 0.30f) * g : 0.0f, 0.3f);
    s.swing = ease(s.swing, kAccel <= 0.0f ? 0.0f : s.cutting ? 1.0f : std::clamp(speed / 23.0f, 0.0f, 1.0f) * 0.6f, 0.25f);

    // Knees give on landings and hard stops.
    if (cfg().animWeight.getValue() && kAccel > 0.0f) {
        if (grounded && !s.grounded && fall < -10.0f) s.squash.v.x += std::min(-fall * 0.22f, 8.0f) * g;
        if (gain < -4.5f && along > -2.0f) s.squash.v.x += std::min(-gain * 0.22f, 2.2f) * g;
    }
    s.grounded = grounded;
    s.squash.step({}, 0.17f, 0.70f);
    s.squash.x.x = std::clamp(s.squash.x.x, -4.0f, 16.0f);
    s.knock.step({}, 0.10f, 0.72f);
    s.sway = wrap(s.sway + 2.0f * kPi * 0.11f / 30.0f);

    // Hit reaction springs back on its own.
    s.flinch.step({}, 0.12f, 0.72f);
    s.twistV = (s.twistV - s.twist * 0.12f) * 0.72f;
    s.twist += s.twistV;

    // Breathing: slow when calm, deep and quick after running or fighting.
    const bool alive = s.role == Role::Link || a->health > 0;
    const f32 push = std::clamp(speed / 23.0f, 0.0f, 1.3f);
    s.effort = std::clamp(s.effort + (push > 0.6f || s.window > 0 ? 0.008f : -0.004f), 0.0f, 1.0f);
    s.idle = ease(s.idle, alive && s.still > 3 ? 1.0f : 0.0f, 0.08f);
    s.breath = wrap(s.breath + 2.0f * kPi * (0.24f + 0.42f * s.effort) / 30.0f);

    // Where to look
    f32 wantYaw = 0.0f, wantPitch = 0.0f;
    if (cfg().animIdleLife.getValue()) {
        if (s.role == Role::Link) {
            // Eyes lead the turn; standing around, short glances here and there.
            if (speed > 4.0f) {
                wantYaw = std::clamp(turn * 3.0f, -0.50f, 0.50f);
                s.glanceTimer = 50;
                s.glanceYaw = s.glancePitch = 0.0f;
            } else if (s.still > 40 && static_cast<daAlink_c*>(a)->checkModeFlg(1) &&
                       static_cast<daAlink_c*>(a)->checkNoUpperAnime())
            {
                if (--s.glanceTimer <= 0) {
                    s.glanceTimer = 60 + int(35.0f * rnd());
                    const bool ahead = rnd() > 0.4f;
                    const f32 to = rnd();
                    s.glanceYaw = ahead ? 0.0f : (to < 0.0f ? -0.35f : 0.35f) + 0.35f * to;
                    s.glancePitch = ahead ? 0.0f : 0.14f * rnd();
                }
                wantYaw = s.glanceYaw;
                wantPitch = s.glancePitch;
            }
        } else if (s.role == Role::Enemy && alive) {
            const EnemyInfo* info = enemy_info(fopAcM_GetName(a));
            fopAc_ac_c* link = dComIfGp_getLinkPlayer();
            if (info != nullptr && info->looks && link != nullptr) {
                const V3 to = v3(link->eyePos) - v3(a->eyePos);
                const f32 flat = std::sqrt(to.x * to.x + to.z * to.z);
                const f32 off = wrap(std::atan2(to.x, to.z) - yaw);
                if (flat > 60.0f && flat < 1500.0f && std::fabs(to.y) < 500.0f && std::fabs(off) < 1.9f) {
                    wantYaw = std::clamp(off, -0.65f, 0.65f);
                    wantPitch = std::clamp(std::atan2(to.y, flat), -0.30f, 0.30f);
                }
            }
        }
    }
    s.gazeYaw = ease(s.gazeYaw, wantYaw * s.weight, 0.16f);
    s.gazePitch = ease(s.gazePitch, wantPitch * s.weight, 0.16f);

    if (s.window > 0) s.window--;
}

// Epona's lean, shared by everything that rides on her.
const M34* horse_rigid() {
    fopAc_ac_c* horse = dComIfGp_getHorseActor();
    if (horse == nullptr) return nullptr;
    ActorState& s = actor_state(horse);
    if (s.tick != g_tick) {
        step_actor(s);
        s.rigid = rot_about(tip(s.lean.x), s.pos);
    }
    return &s.rigid;
}

// ---------------------------------------------------------------------------------------
// Skeleton

struct Pose {
    J3DModel* model;
    ModelState& m;
    ActorState& a;
    std::vector<V3> turn;  // extra world rotation per joint
};

bool valid_joint(const ModelState& m, int j) { return j >= 0 && j < (int)m.raw.size(); }

// Spine and head of a skeleton we have no list for: the way down from its highest joint.
void find_spine(ModelState& m, const EnemyInfo* info, f32 floor) {
    int top = -1;
    f32 high = -1e30f;
    for (size_t j = 0; j < m.raw.size(); j++) {
        if (origin(m.raw[j]).y > high) {
            high = origin(m.raw[j]).y;
            top = int(j);
        }
    }
    const f32 height = high - floor;
    if (top < 0 || height < m.height * 1.1f || height < 20.0f) return;
    m.height = height;
    m.bend[0] = m.bend[1] = m.bend[2] = -1;
    int n = 0;
    for (int j = top; j >= 0 && n < 3; j = m.parent[j]) {
        const f32 h = (origin(m.raw[j]).y - floor) / height;
        if (h > 0.30f && h < 0.75f && m.parent[j] >= 0) m.bend[n++] = j;
    }
    if (info != nullptr && info->looks && info->head < 0 && m.head < 0) {
        if (JUTNameTab* names = m.data->getJointName()) {
            for (size_t j = 0; j < m.raw.size(); j++) {
                const char* name = names->getName(u16(j));
                if (name != nullptr && (std::strcmp(name, "head") == 0 || std::strcmp(name, "Head") == 0 ||
                                        std::strcmp(name, "atama") == 0))
                {
                    m.head = int(j);
                }
            }
        }
    }
}

f32 swing_gain(const Pose& p, int j) {
    if (!cfg().animWeight.getValue()) return 0.0f;
    if (p.a.role == Role::Link) {
        if (static_cast<daAlink_c*>(p.a.ptr)->checkWolf()) return 0.0f;
        switch (j) {
        case 1: case 2: return 0.50f;
        case 16: return 0.25f;
        case 5: case 10: return 0.30f;
        case 7: case 12: return p.a.cutting ? 0.0f : 0.35f;
        default: return 0.0f;
        }
    }
    if (p.a.role != Role::Enemy) return 0.0f;
    const EnemyInfo* info = enemy_info(fopAcM_GetName(p.a.ptr));
    if (info != nullptr && info->spine[0] >= 0) {
        return j == info->spine[0] || j == info->spine[1] ? 0.35f : 0.0f;
    }
    return j == p.m.bend[0] || j == p.m.bend[1] ? 0.30f : 0.0f;
}

void step_inertia(Pose& p, bool continuing) {
    ModelState& m = p.m;
    ActorState& a = p.a;
    const int n = int(m.raw.size());
    m.cur.resize(n);
    const bool on = cfg().animInertia.getValue();
    const bool riding = a.role == Role::Link && static_cast<daAlink_c*>(a.ptr)->checkRide();
    const bool active = on && continuing && a.window > 0;
    // The shorter the game's own blend, the harder the cut to hide.
    const bool hard = a.windowFrames < 3.0f;
    f32 kick = a.role == Role::Enemy ? (hard ? 0.30f : 0.15f) : (hard ? 0.15f : 0.11f);
    kick *= std::min(strength(), 1.5f) * a.weight * (riding ? 0.5f : 1.0f);
    const f32 omega = a.role == Role::Enemy ? 0.60f : 0.65f;

    for (int j : m.order) {
        const JointState before = continuing && j < (int)m.prev.size() ? m.prev[j] : JointState{};
        JointState& s = m.cur[j];
        s = JointState{};
        Quat q, qp;
        if (!rotation_of(m.raw[j], q)) continue;
        if (m.parent[j] >= 0) {
            if (!rotation_of(m.raw[m.parent[j]], qp)) continue;
        } else {
            qp = {0.0f, std::sin(a.yaw * 0.5f), 0.0f, std::cos(a.yaw * 0.5f)};
        }
        s.q = mul(conj(qp), q);
        s.valid = true;
        // Epona: legs only. Her neck, back and tail carry the reins, Link and the hair.
        const bool allowed = a.role != Role::Horse || (j >= 2 && j <= 10) || (j >= 26 && j <= 34);
        if (!before.valid || !allowed) continue;
        s.w = log_rot(mul(conj(before.q), s.q));
        s.carry = before.carry;
        s.carry.step(active ? clamp_len(before.w - s.w, kick) : V3{}, omega, 0.55f);
        if (!on) s.carry = {};
    }

    // The torso's own swing, made bigger: strides and sword cuts come from the whole body.
    for (int j : m.order) {
        JointState& s = m.cur[j];
        if (!s.valid) continue;
        const JointState* before = continuing && j < (int)m.prev.size() && m.prev[j].valid ? &m.prev[j] : nullptr;
        s.mean = before != nullptr ? toward(before->mean, s.q, 0.07f) : s.q;
        const f32 k = swing_gain(p, j) * a.swing * std::min(strength(), 1.5f) * a.weight;
        s.extra = k > 0.0f ? clamp_len(log_rot(mul(conj(s.mean), s.q)) * k, 0.32f) : V3{};
    }

    // The hips too: a change of stance shouldn't jerk the whole body up or down.
    m.rootCur = {};
    if (a.role != Role::Horse && !riding && !m.order.empty()) {
        const V3 rel = rotate(Quat{0.0f, -std::sin(a.yaw * 0.5f), 0.0f, std::cos(a.yaw * 0.5f)},
                              origin(m.raw[m.order[0]]) - a.pos);
        m.rootPos[0] = rel;
        m.rootPos[1] = continuing ? m.rootPosPrev[0] : rel;
        if (continuing && on) {
            const V3 now = rel - m.rootPosPrev[0];
            const V3 was = m.rootPosPrev[0] - m.rootPosPrev[1];
            m.rootCur = m.rootPrev;
            m.rootCur.step(active ? clamp_len(was - now, 3.0f * a.weight) : V3{}, omega, 8.0f);
        }
    }
}

void add_turn(Pose& p, int joint, const V3& r) {
    if (valid_joint(p.m, joint)) p.turn[joint] += r;
}

void apply_extras(Pose& p) {
    ActorState& a = p.a;
    const f32 g = strength() * a.weight;
    const V3 fwd{std::sin(a.yaw), 0.0f, std::cos(a.yaw)};
    const V3 right = tip(fwd) * -1.0f;  // positive turn about this raises the chest
    const V3 flinch = tip(a.flinch.x);
    const V3 twist{0.0f, a.twist, 0.0f};
    const f32 wave = std::sin(a.breath);
    const bool life = cfg().animIdleLife.getValue();

    if (a.role == Role::Link) {
        daAlink_c* link = static_cast<daAlink_c*>(a.ptr);
        if (link->checkWolf()) {
            // Four legs: only the head, a little.
            if (life) add_turn(p, 3, right * (wave * 0.010f * a.idle * g));
            return;
        }
        const V3 lean = tip(a.lean.x);
        const V3 body = lean * 0.33f + (flinch + twist) * 0.5f + V3{0.0f, a.lead * 0.5f, 0.0f};
        const V3 trail = tip(a.lag.x);
        add_turn(p, 7, trail);
        add_turn(p, 12, trail);
        add_turn(p, 1, body);
        add_turn(p, 2, body);
        add_turn(p, 4, (lean * 0.60f + flinch * 0.4f) * -1.0f);  // the head stays level
        if (life) {
            const f32 amp = (0.026f + 0.050f * a.effort) * a.idle * g;
            add_turn(p, 1, right * (wave * amp * 0.5f));
            add_turn(p, 2, right * (wave * amp));
            add_turn(p, 4, right * (-wave * amp * 1.1f));
            if (valid_joint(p.m, 10)) {
                // Shoulders rise with the breath.
                const V3 axis = origin(p.m.raw[5]) - origin(p.m.raw[10]);
                const V3 lift = clamp_len(cross(axis, {0.0f, 1.0f, 0.0f}), 1.0f) * (wave * amp * 0.9f);
                add_turn(p, 5, lift);
                add_turn(p, 10, lift * -1.0f);
            }
            // Leave the head alone when the game is already pointing it at something.
            const f32 busy = std::max(std::abs(int(link->field_0x3124.x)), std::abs(int(link->field_0x3124.y))) /
                             f32(0x0A00);
            const f32 free = std::max(0.0f, 1.0f - busy) * (link->checkRide() ? 0.0f : 1.0f) *
                             (link->checkAttentionLock() ? 0.0f : 1.0f) * std::min(g, 1.3f);
            const V3 look = V3{0.0f, a.gazeYaw, 0.0f} + right * a.gazePitch;
            add_turn(p, 3, look * (0.35f * free));
            add_turn(p, 4, look * (0.65f * free));
        }
        return;
    }

    if (a.role == Role::Horse) {
        if (life) add_turn(p, 11, right * (wave * 0.012f * a.idle * g));
        return;
    }

    const EnemyInfo* info = enemy_info(fopAcM_GetName(a.ptr));
    int spine[3] = {p.m.bend[0], p.m.bend[1], p.m.bend[2]};
    if (info != nullptr && info->spine[0] >= 0) {
        spine[0] = info->spine[0];
        spine[1] = info->spine[1];
        spine[2] = -1;
    }
    const int count = (spine[0] >= 0) + (spine[1] >= 0) + (spine[2] >= 0);
    if (count == 0) return;
    V3 each = (tip(a.lean.x) * 0.6f + (flinch + twist) * 0.8f) * (1.0f / count);
    if (life && info != nullptr && info->breathes) {
        each += right * (wave * (0.034f + 0.040f * a.effort) * a.idle * g / count);
    }
    for (int j : spine) add_turn(p, j, each);
    if (life && info != nullptr && info->looks) {
        const int head = info->head >= 0 ? info->head : p.m.head;
        add_turn(p, head, (V3{0.0f, a.gazeYaw, 0.0f} + right * a.gazePitch) * std::min(g, 1.2f));
    }
}

// The drawn pose: the game's, plus every joint's extra turn, from the root out.
void build_pose(Pose& p, const M34& base) {
    ModelState& m = p.m;
    for (int j : m.order) {
        const M34& up = m.parent[j] >= 0 ? m.delta[m.parent[j]] : base;
        const M34 at = mul(up, m.raw[j]);
        V3 r = p.turn[j];
        const JointState& s = m.cur[j];
        Quat q;
        const V3 own = s.carry.off + s.extra;
        if (s.valid && dot(own, own) > 1e-10f && rotation_of(at, q)) {
            r += rotate(q, own);
        }
        if (dot(r, r) > 1e-10f) {
            m.delta[j] = mul(rot_about(r, origin(at)), up);
            m.vis[j] = mul(m.delta[j], m.raw[j]);
        } else {
            m.delta[j] = up;
            m.vis[j] = at;
        }
    }
}

void move_branch(ModelState& m, int top, const M34& by) {
    std::vector<char> in(m.raw.size(), 0);
    for (int j : m.order) {
        if (j == top || (m.parent[j] >= 0 && in[m.parent[j]])) {
            in[j] = 1;
            m.delta[j] = mul(by, m.delta[j]);
            m.vis[j] = mul(m.delta[j], m.raw[j]);
        }
    }
}

// ---------------------------------------------------------------------------------------
// Feet

bool ground_at(const V3& p, f32 up, f32 down, f32& height, V3& normal) {
    static dBgS_ObjGndChk check;
    cXyz from(p.x, p.y + up, p.z);
    check.SetPos(&from);
    const f32 y = dComIfG_Bgsp().GroundCross(&check);
    if (!(y > p.y - down)) return false;
    cM3dGPla plane;
    if (!dComIfG_Bgsp().GetTriPla(check, &plane) || plane.mNormal.y < 0.6f) return false;
    height = y;
    normal = {plane.mNormal.x, plane.mNormal.y, plane.mNormal.z};
    return true;
}

void place_feet(Pose& p) {
    ActorState& a = p.a;
    ModelState& m = p.m;
    LegJoints legs[2] = {kNoLeg, kNoLeg};
    bool allowed = cfg().animFeet.getValue();
    bool gameFits = false;  // the game itself already fits the feet to the ground

    if (a.role == Role::Link) {
        daAlink_c* link = static_cast<daAlink_c*>(a.ptr);
        if (link->checkWolf()) return;
        legs[0] = {18, 19, 20};
        legs[1] = {23, 24, 25};
        allowed = allowed && link->mLinkAcch.ChkGroundHit() && !link->checkMagneBootsOn() &&
                  !link->checkModeFlg(0x78C52) && !link->checkRide() && link->mGroundCode != 8 &&
                  link->mSinkShapeOffset > -0.5f;
        gameFits = link->checkModeFlg(1);
    } else if (a.role == Role::Enemy) {
        const EnemyInfo* info = enemy_info(fopAcM_GetName(a.ptr));
        if (info == nullptr || info->legs[0].hip < 0) return;
        legs[0] = info->legs[0];
        legs[1] = info->legs[1];
        fopAc_ac_c* link = dComIfGp_getLinkPlayer();
        allowed = allowed && a.ptr->health > 0 && link != nullptr &&
                  len(v3(link->current.pos) - a.pos) < 2500.0f && std::fabs(a.vel.y) < 25.0f;
        f32 y;
        V3 n;
        allowed = allowed && ground_at(a.pos, 40.0f, 30.0f, y, n) && std::fabs(y - a.pos.y) < 12.0f;
    } else {
        return;
    }
    if (!valid_joint(m, legs[0].ankle) || !valid_joint(m, legs[1].ankle)) return;

    const f32 goal = allowed ? a.weight : 0.0f;
    a.feetWeight = goal > a.feetWeight ? std::min(goal, a.feetWeight + 0.2f) :
                                         std::max(goal, a.feetWeight - 0.34f);
    if (a.feetWeight <= 0.0f) {
        a.feet[0] = a.feet[1] = {};
        a.pelvis = 0.0f;
        return;
    }

    const f32 bodySpeed = std::sqrt(a.vel.x * a.vel.x + a.vel.z * a.vel.z);
    f32 lowest = 0.0f;
    f32 size[2];
    for (int i = 0; i < 2; i++) {
        Foot& f = a.feet[i];
        const V3 hip = origin(m.vis[legs[i].hip]), knee = origin(m.vis[legs[i].knee]);
        const V3 ankle = origin(m.vis[legs[i].ankle]);
        size[i] = (len(knee - hip) + len(ankle - knee)) / 70.0f;  // 1 for Link
        const f32 k = size[i];
        const f32 h = ankle.y - a.pos.y;
        if (!f.seen) {
            f = {};
            f.seen = true;
            f.low = h;
            f.last = ankle;
        }
        const f32 dx = ankle.x - f.last.x, dz = ankle.z - f.last.z;
        const f32 slide = std::sqrt(dx * dx + dz * dz);
        f.last = ankle;
        f.low = h < f.low ? h : std::min(h, f.low + 0.12f * k);
        const f32 above = h - f.low;
        const bool planted = allowed && above < 4.5f * k && slide < 1.2f * k + 0.40f * bodySpeed;

        // Hold a planted foot where it landed; let go of it gently.
        if (planted) {
            if (!f.locked) {
                f.locked = true;
                f.lock = ankle + f.offset;
            }
            V3 want{f.lock.x - ankle.x, 0.0f, f.lock.z - ankle.z};
            if (len(want) > 17.0f * k) {
                f.locked = false;
                f.offset = f.offset * 0.65f;
            } else {
                f.offset = want;
            }
        } else {
            f.locked = false;
            f.offset = f.offset * 0.65f;
        }

        f32 drop = 0.0f;
        V3 tilt;
        f32 y;
        V3 n;
        const V3 probe{ankle.x + f.offset.x, a.pos.y, ankle.z + f.offset.z};
        if (!gameFits && allowed && ground_at(probe, 35.0f * k, 26.0f * k, y, n)) {
            const f32 closeness = std::clamp(1.0f - above / (22.0f * k), 0.0f, 1.0f);
            drop = (y - a.pos.y) * closeness;
            // On the way up a slope the game already lifts Link's feet itself.
            if (a.role == Role::Link) drop = std::min(drop, 0.0f);
            tilt = clamp_len(rot_between({0.0f, 1.0f, 0.0f}, n), 0.38f) * closeness;
        }
        f.drop = ease(f.drop, drop, 0.42f);
        f.tilt = f.tilt + (tilt - f.tilt) * 0.42f;
        lowest = std::min(lowest, f.drop);
    }

    // The hips come down so the lower foot can reach.
    a.pelvis = ease(a.pelvis, lowest * 0.9f, 0.35f);
    const f32 w = a.feetWeight;
    const f32 sink = (a.pelvis - std::max(a.squash.x.x, 0.0f) * std::min(size[0], size[1])) * w;
    if (sink < -0.05f) {
        const M34 down = rot_about({}, {}, {0.0f, sink, 0.0f});
        for (size_t j = 0; j < m.vis.size(); j++) {
            m.delta[j] = mul(down, m.delta[j]);
            m.vis[j] = mul(m.delta[j], m.raw[j]);
        }
    }
    for (int i = 0; i < 2; i++) {
        const Foot& f = a.feet[i];
        const V3 target = f.last + V3{f.offset.x, f.drop, f.offset.z} * w;
        const V3 now = origin(m.vis[legs[i].ankle]);
        V3 back;
        if (len(target - now) > 0.05f) {
            const V3 hip = origin(m.vis[legs[i].hip]);
            const LegSolve leg = solve_leg(hip, origin(m.vis[legs[i].knee]), now, target);
            if (leg.ok) {
                Quat before, after;
                const bool known = rotation_of(m.vis[legs[i].ankle], before);
                move_branch(m, legs[i].hip, rot_about(leg.hipRot, hip));
                move_branch(m, legs[i].knee, rot_about(leg.kneeRot, origin(m.vis[legs[i].knee])));
                // Keep the sole at the angle it had.
                if (known && rotation_of(m.vis[legs[i].ankle], after)) {
                    back = log_rot(mul(before, conj(after)));
                }
            }
        }
        if (dot(back, back) > 1e-8f) {
            move_branch(m, legs[i].ankle, rot_about(back, origin(m.vis[legs[i].ankle])));
        }
        const V3 tilt = f.tilt * w;
        if (dot(tilt, tilt) > 1e-8f) {
            move_branch(m, legs[i].ankle, rot_about(tilt, origin(m.vis[legs[i].ankle])));
        }
    }
}

// ---------------------------------------------------------------------------------------
// Models

bool is_main(J3DModel* model, ActorState& a) {
    if (a.role == Role::Link) return model == static_cast<daAlink_c*>(a.ptr)->mpLinkModel;
    if (a.role == Role::Horse) return model == static_cast<daHorse_c*>(a.ptr)->m_model;
    if (a.role != Role::Enemy) return false;
    if (a.mainModel == model) return true;
    if (model->getModelData()->getJointNum() < 6) return false;
    // The biggest skeleton the enemy animates.
    ModelState* now = a.mainModel != nullptr && g_models.count(a.mainModel) ? g_models[a.mainModel].get() : nullptr;
    return now == nullptr || g_tick - now->tick > 10 || model->getModelData()->getJointNum() > now->raw.size();
}

// The matrix that the drawn pose of `skeleton` adds to something at `at`.
bool delta_near(const ModelState& skeleton, const M34& at, f32 reach, M34& out) {
    int best = -1;
    f32 bestDist = reach;
    for (size_t j = 0; j < skeleton.raw.size(); j++) {
        if (std::memcmp(&skeleton.raw[j], &at, sizeof(at)) == 0) {
            out = skeleton.delta[j];
            return true;
        }
        const f32 d = len(origin(skeleton.raw[j]) - origin(at));
        if (d < bestDist) {
            bestDist = d;
            best = int(j);
        }
    }
    if (best < 0) return false;
    out = skeleton.delta[best];
    return true;
}

ModelState* skeleton_of(ActorState& a) {
    if (a.mainModel == nullptr) return nullptr;
    auto it = g_models.find(a.mainModel);
    if (it == g_models.end() || g_tick - it->second->tick > 1) return nullptr;
    return it->second.get();
}

ActorState* link_state() {
    fopAc_ac_c* link = dComIfGp_getLinkPlayer();
    return link != nullptr ? &actor_state(link) : nullptr;
}

// What the matrices of `a` move with: riders share their mount's root so both are drawn
// along the same line.
const void* group_of(ActorState& a) {
    fopAc_ac_c* root = a.ptr;
    if (a.role == Role::Midna) {
        if (fopAc_ac_c* link = dComIfGp_getLinkPlayer()) root = link;
    }
    if (root == static_cast<fopAc_ac_c*>(dComIfGp_getLinkPlayer()) && dComIfGp_getHorseActor() != nullptr &&
        static_cast<daAlink_c*>(root)->checkHorseRide())
    {
        root = dComIfGp_getHorseActor();
    }
    interp::set_group_root(root, root->current.pos);
    return root;
}

void do_skeleton(J3DModel* model, ActorState& a, const void* group) {
    step_actor(a);
    a.mainModel = model;
    ModelState& m = ensure_model(model, a.ptr, group);
    m.main = true;
    if (m.tick != g_tick) {
        // First time this frame. Some actors calculate the same model again later on: that
        // starts over from last frame's state.
        const bool continuing = m.tick != 0 && (m.tick == g_tick - 1) && m.carried <= 12;
        if (continuing) {
            m.prev = m.cur;
            m.rootPrev = m.rootCur;
            m.rootPosPrev[0] = m.rootPos[0];
            m.rootPosPrev[1] = m.rootPos[1];
        } else {
            m.prev.clear();
        }
        m.tick = g_tick;
        m.carried = 0;
    }
    for (size_t j = 0; j < m.raw.size(); j++) m.raw[j] = load(model->getAnmMtx(j));

    Pose p{model, m, a, std::vector<V3>(m.raw.size())};
    if (a.role == Role::Enemy) find_spine(m, enemy_info(fopAcM_GetName(a.ptr)), a.pos.y);
    step_inertia(p, !m.prev.empty());
    apply_extras(p);

    // The part of the lean that tips the whole body, about the ground under it.
    M34 base = identity();
    const bool onHorse = a.role == Role::Link && static_cast<daAlink_c*>(a.ptr)->checkHorseRide();
    if (a.role == Role::Horse) {
        const M34* rigid = horse_rigid();
        base = rigid != nullptr ? *rigid : base;
    } else if (onHorse) {
        const M34* rigid = horse_rigid();
        base = rigid != nullptr ? *rigid : base;
    } else {
        const V3 whole = tip(a.lean.x * 0.35f + (a.role == Role::Enemy ? a.flinch.x * 0.25f : V3{}));
        const V3 slip = rotate(Quat{0.0f, std::sin(a.yaw * 0.5f), 0.0f, std::cos(a.yaw * 0.5f)}, m.rootCur.off);
        V3 shift = slip + a.knock.x;
        if (a.role == Role::Link && cfg().animIdleLife.getValue() && a.feetWeight > 0.5f) {
            // Standing: the weight goes slowly from one leg to the other.
            const V3 side{std::cos(a.yaw), 0.0f, -std::sin(a.yaw)};
            shift += side * (std::sin(a.sway) * 2.4f * a.idle * a.weight * std::min(strength(), 1.5f));
        }
        base = rot_about(whole, a.pos, shift);
    }
    build_pose(p, base);
    m.attach = base;
    place_feet(p);

    bool fine = true;
    for (const M34& v : m.vis) {
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 4; j++) fine = fine && std::isfinite(v.m[i][j]);
        }
    }
    if (!fine) {
        // Never draw a broken pose: back to the game's, and forget what led here.
        m.vis = m.raw;
        m.delta.assign(m.raw.size(), identity());
        m.attach = identity();
        m.cur.clear();
        m.rootCur = {};
        a.lean = a.flinch = a.knock = a.lag = a.squash = {};
        a.feet[0] = a.feet[1] = {};
        a.pelvis = a.twist = a.twistV = a.gazeYaw = a.gazePitch = 0.0f;
    }
    calc_skin(model, m);
    record(m);

    if (a.role == Role::Link) {
        g_stats.link++;
        g_stats.lean = std::max(g_stats.lean, len(a.lean.x));
        if (valid_joint(m, 25)) {
            g_stats.head = std::max(g_stats.head, len(origin(m.vis[4]) - origin(m.raw[4])));
            g_stats.foot = std::max(g_stats.foot, len(origin(m.vis[20]) - origin(m.raw[20])));
        }
    } else {
        g_stats.others++;
    }
}

void do_attached(J3DModel* model, ActorState& a, const void* group) {
    const M34 at = load(model->getBaseTRMtx());
    M34 delta = identity();
    if (a.role == Role::Midna) {
        // Everything of hers moves as one with the wolf's back.
        if (a.seatTick != g_tick) {
            a.seatTick = g_tick;
            a.seat = identity();
            ActorState* link = link_state();
            ModelState* wolf = link != nullptr ? skeleton_of(*link) : nullptr;
            if (wolf != nullptr && static_cast<daAlink_c*>(link->ptr)->checkWolf()) {
                delta_near(*wolf, at, 150.0f, a.seat);
            }
        }
        delta = a.seat;
    } else if (ModelState* skeleton = skeleton_of(a)) {
        const M34 body = load(a.mainModel->getBaseTRMtx());
        if (std::memcmp(&body, &at, sizeof(at)) == 0) {
            delta = skeleton->attach;
        } else {
            delta_near(*skeleton, at, 150.0f, delta);
        }
    }
    ModelState& m = ensure_model(model, a.ptr, group);
    m.main = false;
    m.tick = g_tick;
    m.carried = 0;
    m.attach = delta;
    for (size_t j = 0; j < m.raw.size(); j++) {
        m.raw[j] = load(model->getAnmMtx(j));
        m.delta[j] = delta;
        m.vis[j] = mul(delta, m.raw[j]);
    }
    calc_skin(model, m);
    record(m);
}

}  // namespace

// ---------------------------------------------------------------------------------------

namespace {
Spring g_kick, g_zoom;
V3 g_kickWas;
f32 g_zoomWas = 0.0f;
}  // namespace

bool active() { return g_active; }
void set_active(bool on) {
    g_active = on;
    DuskLog.info("anim layer: {}", on ? "on" : "off");
}
bool combat_impact() { return g_active && cfg().animCombat.getValue(); }

void camera_punch(cXyz& eye, cXyz& center, f32& fovy, f32 step) {
    if (!combat_impact()) return;
    const V3 k = g_kickWas + (g_kick.x - g_kickWas) * step;
    eye.set(eye.x + k.x, eye.y + k.y, eye.z + k.z);
    center.set(center.x + k.x * 0.6f, center.y + k.y * 0.6f, center.z + k.z * 0.6f);
    fovy -= g_zoomWas + (g_zoom.x.x - g_zoomWas) * step;
}

void begin_tick() {
    g_tick++;
    g_kickWas = g_kick.x;
    g_zoomWas = g_zoom.x.x;
    g_kick.step({}, 0.45f, 0.62f);
    g_zoom.step({}, 0.16f, 0.66f);
    if (g_tick % 300 == 0) {
        DuskLog.info("anim layer: active={} strength={} link={} others={} hits={} head={:.1f} foot={:.1f} lean={:.2f}",
                     g_active, cfg().animStrength.getValue(), g_stats.link, g_stats.others, g_stats.hits,
                     g_stats.head, g_stats.foot, g_stats.lean);
        g_stats = {};
    }
}

void end_tick() {
    if (!any_enabled()) {
        g_models.clear();
        g_actors.clear();
        return;
    }
    // Actors stop for a few frames on a hit, in menus or off screen: keep showing the pose
    // they stopped in.
    std::unordered_map<fpc_ProcID, bool> alive;
    const auto is_alive = [&](fpc_ProcID id, fopAc_ac_c* ptr) {
        auto it = alive.find(id);
        if (it == alive.end()) it = alive.emplace(id, fopAcM_SearchByID(id) == ptr).first;
        return it->second;
    };
    for (auto it = g_models.begin(); it != g_models.end();) {
        ModelState& m = *it->second;
        auto owner = g_actors.find(m.owner);
        bool keep = owner != g_actors.end() && g_tick - m.tick <= 1 && is_alive(m.owner, owner->second.ptr);
        if (keep && m.tick != g_tick) {
            // Moved by hand since, or its memory now holds something else: the game's pose
            // is the right one.
            keep = std::memcmp(reinterpret_cast<const void*>(m.keys.front()), &m.raw.front(), sizeof(M34)) == 0 &&
                   std::memcmp(reinterpret_cast<const void*>(m.keys.back()), &m.raw.back(), sizeof(M34)) == 0;
        }
        if (!keep) {
            if (owner != g_actors.end() && owner->second.mainModel == it->first) owner->second.mainModel = nullptr;
            it = g_models.erase(it);
            continue;
        }
        if (m.tick != g_tick) {
            m.tick = g_tick;
            m.carried++;
            m.group = group_of(owner->second);
            record(m);
        }
        ++it;
    }
    if (g_tick % 64 == 0) {
        for (auto it = g_actors.begin(); it != g_actors.end();) {
            it = is_alive(it->first, it->second.ptr) ? std::next(it) : g_actors.erase(it);
        }
    }
}

ActorScope::ActorScope(fopAc_ac_c* actor) : m_previous(g_actor) { g_actor = actor; }
ActorScope::~ActorScope() { g_actor = m_previous; }

bool on_model_calc(J3DModel* model) {
    if (g_actor == nullptr || !interp::is_recording() || !any_enabled()) return false;
    // Skinned on the CPU: its vertices already hold the game's pose.
    if (model->checkFlag(J3DMdlFlag_SkinPosCpu) || model->checkFlag(J3DMdlFlag_SkinNrmCpu)) return false;
    // Joints kept relative to the model instead of in the world.
    if (model->checkFlag(J3DMdlFlag_UseDefaultJ3D)) return false;
    if (model->getModelData()->getJointNum() == 0) return false;
    const Role role = role_of(g_actor);
    if (!is_character(g_actor, role)) return false;

    ActorState& a = actor_state(g_actor);
    const void* group = group_of(a);
    if (role == Role::Other) {
        record_plain(model, group);
    } else if (is_main(model, a)) {
        do_skeleton(model, a, group);
    } else {
        do_attached(model, a, group);
    }
    return true;
}

bool on_set_joint(J3DModel* model, int joint) {
    if (g_actor == nullptr || !interp::is_recording() || !any_enabled()) return false;
    const Role role = role_of(g_actor);
    if (role != Role::Link && role != Role::Midna && role != Role::Horse) return false;
    ActorState& a = actor_state(g_actor);
    ModelState* m = find_model(model);
    if (m == nullptr || m->tick != g_tick || joint >= (int)m->raw.size()) {
        if (role != Role::Midna) return false;
        // Midna's body is a copy of another of her models, never calculated itself.
        m = &ensure_model(model, g_actor, group_of(a));
        if (m->tick != g_tick) {
            for (size_t j = 0; j < m->raw.size(); j++) {
                m->raw[j] = load(model->getAnmMtx(j));
                m->vis[j] = mul(a.seat, m->raw[j]);
                m->delta[j] = a.seat;
            }
            m->attach = a.seat;
            m->tick = g_tick;
        }
    }
    const M34 at = load(model->getAnmMtx(joint));
    M34 delta = m->attach;
    ModelState* skeleton = skeleton_of(a);
    if (skeleton != nullptr && skeleton != m) {
        // Hands, boots and stirrups are put right on one of Link's joints.
        delta_near(*skeleton, at, 16.0f, delta);
    }
    m->raw[joint] = at;
    m->delta[joint] = delta;
    m->vis[joint] = mul(delta, at);
    interp::record_final_mtx_grouped(m->vis[joint].m, model->getAnmMtx(joint), m->group);
    return true;
}

bool on_weights_changed(J3DModel* model) {
    if (!interp::is_recording() || !any_enabled()) return false;
    ModelState* m = find_model(model);
    if (m == nullptr || m->tick != g_tick) return false;
    calc_skin(model, *m);
    record(*m);
    return true;
}

void on_transition(f32 frames) {
    frames = std::fabs(frames);
    if (g_actor == nullptr || !(frames > 0.0f) || !cfg().animInertia.getValue()) return;
    const Role role = role_of(g_actor);
    if (role == Role::Other || role == Role::Midna) return;
    ActorState& a = actor_state(g_actor);
    a.windowFrames = frames;
    // Covers the start and the end of the game's own blend. One more because the frame that
    // is about to be calculated counts too.
    a.window = std::max(a.window, int(std::min(frames, 12.0f)) + 3);
}

void on_hit(fopAc_ac_c* actor, const cXyz& from, f32 power) {
    if (actor == nullptr || !any_enabled()) return;
    ActorState& a = actor_state(actor);
    if (a.role != Role::Enemy && a.role != Role::Link) return;
    if (a.role == Role::Link && static_cast<daAlink_c*>(actor)->checkRide()) return;
    V3 away = v3(actor->current.pos) - v3(from);
    away.y = 0.0f;
    const f32 l = len(away);
    if (!(l > 0.5f)) return;
    // Big bodies give less.
    ModelState* m = skeleton_of(a);
    const f32 size = m != nullptr && m->height > 260.0f ? 260.0f / m->height : 1.0f;
    away = away * (1.0f / l);
    g_stats.hits++;
    if (combat_impact()) {
        const ActorState* link = link_state();
        if (a.role == Role::Link || (link != nullptr && len(link->pos - v3(actor->current.pos)) < 500.0f)) {
            const f32 hit = (0.55f + 0.45f * std::clamp(power, 0.0f, 1.0f)) * std::min(strength(), 1.5f);
            g_kick.v = clamp_len(g_kick.v + (away * 6.0f + V3{0.0f, -4.0f, 0.0f}) * hit, 12.0f);
            g_zoom.v.x = std::min(g_zoom.v.x + 1.3f * hit, 2.2f);
        }
    }
    if (!cfg().animHitReact.getValue()) return;
    const f32 v = (a.role == Role::Link ? 0.15f : 0.20f + 0.10f * std::clamp(power, 0.0f, 1.0f)) * size *
                  std::min(strength(), 1.6f) * a.weight;
    a.flinch.v = clamp_len(a.flinch.v + away * v, 0.36f);
    a.twistV = std::clamp(a.twistV + rnd() * v * 0.8f, -0.20f, 0.20f);
    a.knock.v = clamp_len(a.knock.v + away * (v * 26.0f), 8.0f);
    a.squash.v.x = std::min(a.squash.v.x + v * 16.0f, 5.0f);
}

void apply_horse_lean(cXyz* points, int count) {
    if (!interp::is_recording() || !cfg().animWeight.getValue()) return;
    const M34* rigid = horse_rigid();
    if (rigid == nullptr) return;
    for (int i = 0; i < count; i++) {
        const V3 p = xform(*rigid, v3(points[i]));
        points[i].set(p.x, p.y, p.z);
    }
}

}  // namespace dusk::anim
