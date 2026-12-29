#include "dusk/interp/frame_interpolation.h"

#include "dusk/anim_layer.h"
#include "dusk/anim_math.h"
#include "dusk/game_clock.h"
#include "dusk/interp/lerp.h"
#include "dusk/interp/material.h"
#include "dusk/interp/particle.h"
#include "dusk/interp/samples.h"
#include "dusk/interp/vertex.h"
#include "dusk/settings.h"

#include "mtx.h"

#include <absl/container/flat_hash_map.h>
#include <algorithm>
#include <cmath>
#include <vector>

namespace dusk::interp {
void camera_on_sim_tick();
void camera_on_begin_record();
bool camera_apply_presentation();
void camera_restore_presentation();
void camera_invalidate_snapshots();
void clear_weather_samples();
}  // namespace dusk::interp

namespace {

struct Sample {
    Mtx m;
    const void* group;
};

struct Recording {
    absl::flat_hash_map<uintptr_t, Sample> matrix_values;
    absl::flat_hash_map<const void*, Vec> group_roots;
};

// One grouped matrix over the current tick: line from `from` by `delta`, plus the second
// differences (relative to the group's root) that bend it into a curve.
struct Curve {
    uintptr_t key;
    const void* group;
    Mtx from, delta, a1, a0;
};
struct GroupMotion {
    float moved = 0.0f, bent = 0.0f, amount = 0.0f;
};

bool s_recording = false;
bool s_replacementsActive = false;
bool s_syncPresentation = false;

float s_step = 0.0f;
uint64_t s_simTickSeq = 0;
uint64_t s_observedPresentationEpoch = 0;

Recording s_currentRecording;
Recording s_previousRecording;
Recording s_olderRecording;
Recording s_oldestRecording;

std::vector<Curve> s_curves;
bool s_curvesReady = false;
bool s_syncShown = false;  // g_replacements holds the poses of a frame that isn't interpolated

// Frame interpolation off: the matrices to draw instead of the game's.
bool s_staticRecording = false;
absl::flat_hash_map<uintptr_t, Mtx> s_static;

absl::flat_hash_map<uintptr_t, Mtx> g_replacements;

int s_presentationDepth = 0;
bool s_cameraPresentationActive = false;

const Mtx* find_replacement(const void* key) {
    const auto address = reinterpret_cast<uintptr_t>(key);
    if (!dusk::interp::is_enabled()) {
        if (s_static.empty()) {
            return nullptr;
        }
        auto it = s_static.find(address);
        return it != s_static.end() ? &it->second : nullptr;
    }
    if (!s_replacementsActive || (dusk::interp::presentation_sync_active() && !s_syncShown)) {
        return nullptr;
    }
    auto it = g_replacements.find(address);
    return it != g_replacements.end() ? &it->second : nullptr;
}

const Mtx* resolve_replacement(const Mtx* source, Mtx* scratch) {
    if (source == nullptr) {
        return source;
    }
    const Mtx* found = find_replacement(source);
    if (found == nullptr) {
        return source;
    }

    MTXCopy(*found, *scratch);
    return scratch;
}

bool has_recording_data(const Recording& recording) {
    return !recording.matrix_values.empty();
}

void clear_replacements() {
    g_replacements.clear();
}

// The matrix of `key` in `recording`, relative to its group's root there.
bool relative_sample(const Recording& recording, uintptr_t key, const void* group, Mtx out) {
    auto it = recording.matrix_values.find(key);
    if (it == recording.matrix_values.end() || it->second.group != group) {
        return false;
    }
    auto root = recording.group_roots.find(group);
    if (root == recording.group_roots.end()) {
        return false;
    }
    MTXCopy(it->second.m, out);
    out[0][3] -= root->second.x;
    out[1][3] -= root->second.y;
    out[2][3] -= root->second.z;
    return true;
}

void build_curves() {
    s_curvesReady = true;
    s_curves.clear();
    const bool arcs = dusk::anim::active() && dusk::getSettings().game.animArcs.getValue();
    absl::flat_hash_map<const void*, GroupMotion> motions;
    for (auto const& [key, cur] : s_currentRecording.matrix_values) {
        if (cur.group == nullptr) {
            continue;
        }
        auto prev = s_previousRecording.matrix_values.find(key);
        if (prev == s_previousRecording.matrix_values.end()) {
            continue;
        }
        Curve& c = s_curves.emplace_back();
        c.key = key;
        c.group = nullptr;
        MTXCopy(prev->second.m, c.from);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 4; ++j) {
                c.delta[i][j] = cur.m[i][j] - c.from[i][j];
            }
        }
        Mtx r0, r1, r2, r3;
        if (!arcs || !relative_sample(s_currentRecording, key, cur.group, r3) ||
            !relative_sample(s_previousRecording, key, cur.group, r2) ||
            !relative_sample(s_olderRecording, key, cur.group, r1))
        {
            continue;
        }
        const bool full = relative_sample(s_oldestRecording, key, cur.group, r0);
        c.group = cur.group;
        GroupMotion& motion = motions[cur.group];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 4; ++j) {
                c.a1[i][j] = r3[i][j] - 2.0f * r2[i][j] + r1[i][j];
                c.a0[i][j] = full ? r2[i][j] - 2.0f * r1[i][j] + r0[i][j] : 0.0f;
                const float unit = j == 3 ? 1.0f : 30.0f;
                const float d = (r3[i][j] - r2[i][j]) * unit;
                motion.moved += d * d;
                motion.bent += (c.a1[i][j] * c.a1[i][j] + c.a0[i][j] * c.a0[i][j]) * unit * unit;
            }
        }
    }
    // Back to the straight line when the pose jumped instead of moving.
    for (auto& [group, motion] : motions) {
        motion.amount = motion.bent > 1e-6f && std::isfinite(motion.bent) ?
                            std::min(1.0f, 1.5f * std::sqrt(motion.moved / motion.bent)) :
                            0.0f;
    }
    for (Curve& c : s_curves) {
        if (c.group == nullptr) {
            continue;
        }
        const float amount = motions[c.group].amount;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 4; ++j) {
                c.a1[i][j] *= amount;
                c.a0[i][j] *= amount;
            }
        }
    }
}

void interpolate_replacements() {
    clear_replacements();
    s_syncShown = false;
    s_replacementsActive =
        dusk::interp::is_enabled() && !s_recording && has_recording_data(s_currentRecording);
    if (!s_replacementsActive) {
        return;
    }
    if (s_syncPresentation) {
        // A camera cut: animated models are shown exactly as recorded, everything else as it
        // is in the game.
        for (auto const& [key, cur] : s_currentRecording.matrix_values) {
            if (cur.group != nullptr) {
                MTXCopy(cur.m, g_replacements[key]);
            }
        }
        s_syncShown = true;
        return;
    }
    for (auto const& [key, cur] : s_currentRecording.matrix_values) {
        auto old = s_previousRecording.matrix_values.find(key);
        if (old != s_previousRecording.matrix_values.end()) {
            if (cur.group == nullptr) {
                dusk::interp::lerp(g_replacements[key], old->second.m, cur.m, s_step);
            }
        } else if (cur.group != nullptr) {
            MTXCopy(cur.m, g_replacements[key]);
        }
    }
    if (!s_curvesReady) {
        build_curves();
    }
    const auto w = dusk::anim::curve_weights(s_step);
    for (const Curve& c : s_curves) {
        Mtx& out = g_replacements[c.key];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 4; ++j) {
                out[i][j] = c.from[i][j] + c.delta[i][j] * s_step;
                if (c.group != nullptr) {
                    out[i][j] += c.a1[i][j] * w.a1 + c.a0[i][j] * w.a0;
                }
            }
        }
    }
}

struct InterpolationCallBackWork {
    dusk::interp::InterpolationCallBack pCallBack;
    void* pUserWork;
    std::shared_ptr<void> owner;
};

std::vector<InterpolationCallBackWork> s_interpolationCallBackWork;

void clear_callbacks() {
    s_interpolationCallBackWork.clear();
}

void callbacks_run() {
    for (const auto& work : s_interpolationCallBackWork) {
        if (work.pCallBack != nullptr) {
            work.pCallBack(work.pUserWork);
        }
    }
}

void clear_interpolation_history() {
    s_recording = false;
    s_replacementsActive = false;
    s_syncPresentation = false;
    s_previousRecording = {};
    s_currentRecording = {};
    s_olderRecording = {};
    s_oldestRecording = {};
    s_curves.clear();
    s_curvesReady = false;
    s_syncShown = false;
    clear_replacements();
    clear_callbacks();
    dusk::interp::camera_invalidate_snapshots();
    dusk::interp::clear_owned_samples();
    dusk::interp::clear_weather_samples();
    dusk::interp::material::clear();
    dusk::interp::particle::clear();
    dusk::interp::vertex::clear();
    s_presentationDepth = 0;
    s_cameraPresentationActive = false;
}

}  // namespace

namespace dusk::interp {

void begin_sim_tick() {
    if (!is_enabled()) {
        return;
    }

    clear_callbacks();
    camera_on_sim_tick();
    ++s_simTickSeq;
    material::prune();
    particle::prune();
    vertex::prune();
}

uint64_t sim_tick_seq() {
    return s_simTickSeq;
}

void begin_frame(float step) {
    const game_clock::FrameTiming& timing = game_clock::g_frameTiming;
    if (s_observedPresentationEpoch != timing.presentationEpoch) {
        s_observedPresentationEpoch = timing.presentationEpoch;
        clear_interpolation_history();
    }

    s_step = std::clamp(step, 0.0f, 1.0f);
    if (!is_enabled()) {
        clear_interpolation_history();
    }
}

bool is_enabled() {
    return game_clock::g_frameTiming.interpolating;
}

bool should_capture() {
    return is_enabled() && game_clock::is_sim_frame();
}

void begin_record() {
    s_static.clear();
    if (!is_enabled()) {
        clear_interpolation_history();
        s_staticRecording = true;
        return;
    }

    s_staticRecording = false;
    s_syncPresentation = false;
    s_syncShown = false;
    s_curvesReady = false;
    s_oldestRecording = std::move(s_olderRecording);
    s_olderRecording = std::move(s_previousRecording);
    s_previousRecording = std::move(s_currentRecording);
    s_currentRecording = {};
    s_recording = true;
    s_replacementsActive = false;
    clear_replacements();
    camera_on_begin_record();
}

void end_record() {
    s_recording = false;
    s_staticRecording = false;
}

bool is_recording() {
    return s_recording || s_staticRecording;
}

void set_group_root(const void* group, const Vec& root) {
    if (s_recording) {
        s_currentRecording.group_roots[group] = root;
    }
}

void record_final_mtx_grouped(const Mtx m, const void* key, const void* group) {
    if (s_recording) {
        Sample& sample = s_currentRecording.matrix_values[reinterpret_cast<uintptr_t>(key)];
        MTXCopy(m, sample.m);
        sample.group = group;
    } else if (s_staticRecording) {
        MTXCopy(m, s_static[reinterpret_cast<uintptr_t>(key)]);
    }
}

void request_presentation_sync() {
    if (!is_enabled()) {
        return;
    }
    s_syncPresentation = true;
}

bool presentation_sync_active() {
    if (!is_enabled()) {
        return false;
    }
    return s_syncPresentation;
}

float get_interpolation_step() {
    return presentation_sync_active() ? 1.0f : s_step;
}

void record_final_mtx(Mtx m, const void* key) {
    if (!s_recording || m == nullptr) {
        return;
    }

    Sample& sample = s_currentRecording.matrix_values[reinterpret_cast<uintptr_t>(key)];
    MTXCopy(m, sample.m);
    sample.group = nullptr;
}

void record_final_mtx(Mtx m) {
    record_final_mtx(m, m);
}

void forget_mtx(const void* key) {
    const auto address = reinterpret_cast<uintptr_t>(key);
    s_previousRecording.matrix_values.erase(address);
    s_currentRecording.matrix_values.erase(address);
    s_olderRecording.matrix_values.erase(address);
    s_oldestRecording.matrix_values.erase(address);
    s_static.erase(address);
    s_curvesReady = false;
    g_replacements.erase(address);
}

bool lookup_replacement(const void* key, Mtx out) {
    const Mtx* found = key != nullptr ? find_replacement(key) : nullptr;
    if (found == nullptr) {
        return false;
    }

    MTXCopy(*found, out);
    return true;
}

bool lookup_concat_replacement(const void* lhs, const void* rhs, Mtx out) {
    if (lhs == nullptr || rhs == nullptr) {
        return false;
    }

    Mtx lhs_scratch;
    Mtx rhs_scratch;
    const Mtx* resolved_lhs = resolve_replacement(reinterpret_cast<const Mtx*>(lhs), &lhs_scratch);
    const Mtx* resolved_rhs = resolve_replacement(reinterpret_cast<const Mtx*>(rhs), &rhs_scratch);
    if (resolved_lhs == reinterpret_cast<const Mtx*>(lhs) &&
        resolved_rhs == reinterpret_cast<const Mtx*>(rhs))
    {
        return false;
    }

    MTXConcat(*resolved_lhs, *resolved_rhs, out);
    return true;
}

void begin_presentation(float step) {
    begin_frame(step);
    if (!is_enabled()) {
        return;
    }

    interpolate_replacements();

    if (s_presentationDepth > 0) {
        s_presentationDepth++;
        return;
    }
    s_presentationDepth = 1;
    s_cameraPresentationActive = camera_apply_presentation();
    if (s_cameraPresentationActive) {
        callbacks_run();
    }
}

void end_presentation() {
    if (s_presentationDepth == 0) {
        return;
    }
    s_presentationDepth--;
    if (s_presentationDepth > 0) {
        return;
    }

    if (s_cameraPresentationActive) {
        camera_restore_presentation();
        s_cameraPresentationActive = false;
    }
}

bool is_presentation_active() {
    return s_presentationDepth > 0;
}

void add_interpolation_callback(InterpolationCallBack pCallBack, void* pUserWork) {
    if (!is_enabled() || is_presentation_active() || !game_clock::is_sim_frame()) {
        return;
    }
    if (pCallBack == nullptr) {
        return;
    }

    s_interpolationCallBackWork.push_back({pCallBack, pUserWork});
}

void add_interpolation_callback(InterpolationCallBack pCallBack, void* pUserWork,
                                std::shared_ptr<void> owner) {
    if (!should_capture() || is_presentation_active() || pCallBack == nullptr) {
        return;
    }
    s_interpolationCallBackWork.push_back({pCallBack, pUserWork, std::move(owner)});
}

}  // namespace dusk::interp
