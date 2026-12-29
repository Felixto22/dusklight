#pragma once

#include <dolphin/mtx.h>

#include <cstdint>
#include <memory>

#ifdef __cplusplus
namespace dusk::interp {

void begin_record();
void end_record();
void begin_sim_tick();
uint64_t sim_tick_seq();
void begin_frame(float step);
float get_interpolation_step();

void request_presentation_sync();
bool presentation_sync_active();

bool is_enabled();

bool should_capture();

void record_final_mtx(Mtx m, const void* key);
void record_final_mtx(Mtx m);

// Animated models: matrices recorded under the same group are drawn along a smooth curve
// (instead of a straight line) relative to the group's root, which keeps moving in a straight
// line like the camera does. All of a group's matrices are combined with the same weights, so
// joints, skin and held items stay together. Also shown when frame interpolation is off, so
// the matrix may differ from the one the game keeps at `key`.
bool is_recording();
void set_group_root(const void* group, const Vec& root);
void record_final_mtx_grouped(const Mtx m, const void* key, const void* group);

void forget_mtx(const void* key);

bool lookup_replacement(const void* key, Mtx out);
bool lookup_concat_replacement(const void* lhs, const void* rhs, Mtx out);

void begin_presentation(float step);
void end_presentation();
bool is_presentation_active();

typedef void (*InterpolationCallBack)(void* pUserWork);
void add_interpolation_callback(InterpolationCallBack pCallBack, void* pUserWork);
void add_interpolation_callback(InterpolationCallBack pCallBack, void* pUserWork, std::shared_ptr<void> owner);

}  // namespace dusk::interp
#endif
