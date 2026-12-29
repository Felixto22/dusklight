#pragma once

// Small math used by the animation layer (anim_layer.cpp). No game headers, so it can be
// tested on its own.

#include <algorithm>
#include <cmath>

namespace dusk::anim {

struct V3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    V3 operator+(const V3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    V3 operator-(const V3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    V3 operator*(float s) const { return {x * s, y * s, z * s}; }
    V3& operator+=(const V3& o) { x += o.x; y += o.y; z += o.z; return *this; }
};
inline float dot(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(const V3& a, const V3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len(const V3& a) { return std::sqrt(dot(a, a)); }
inline V3 clamp_len(const V3& v, float m) {
    const float l = len(v);
    return l > m && l > 1e-9f ? v * (m / l) : v;
}

struct Quat {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 1.0f;
};
inline Quat mul(const Quat& a, const Quat& b) {
    return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
inline Quat conj(const Quat& q) { return {-q.x, -q.y, -q.z, q.w}; }

// Shortest rotation vector (axis * angle) of a unit quaternion.
inline V3 log_rot(Quat q) {
    if (q.w < 0.0f) q = {-q.x, -q.y, -q.z, -q.w};
    const float s = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z);
    if (s < 1e-6f) return {2.0f * q.x, 2.0f * q.y, 2.0f * q.z};
    const float k = 2.0f * std::atan2(s, q.w) / s;
    return {q.x * k, q.y * k, q.z * k};
}

// `a` moved the fraction `t` of the way to `b`.
inline Quat toward(const Quat& a, Quat b, float t) {
    if (a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w < 0.0f) b = {-b.x, -b.y, -b.z, -b.w};
    Quat q{a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t};
    const float n = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    return n > 1e-4f ? Quat{q.x / n, q.y / n, q.z / n, q.w / n} : b;
}

// Row-major 3x4, same layout as the game's Mtx.
struct M34 {
    float m[3][4];
};
inline M34 identity() { return {{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}}; }
inline M34 mul(const M34& a, const M34& b) {
    M34 r;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 4; j++) {
            r.m[i][j] = a.m[i][0] * b.m[0][j] + a.m[i][1] * b.m[1][j] + a.m[i][2] * b.m[2][j] +
                        (j == 3 ? a.m[i][3] : 0.0f);
        }
    }
    return r;
}
inline V3 origin(const M34& a) { return {a.m[0][3], a.m[1][3], a.m[2][3]}; }
inline V3 xform(const M34& a, const V3& p) {
    return {a.m[0][0] * p.x + a.m[0][1] * p.y + a.m[0][2] * p.z + a.m[0][3],
            a.m[1][0] * p.x + a.m[1][1] * p.y + a.m[1][2] * p.z + a.m[1][3],
            a.m[2][0] * p.x + a.m[2][1] * p.y + a.m[2][2] * p.z + a.m[2][3]};
}

// World rotation by the rotation vector `r` about the point `p`, then a translation `t`.
inline M34 rot_about(const V3& r, const V3& p, const V3& t = {}) {
    const float a = len(r);
    M34 o = identity();
    if (a > 1e-7f) {
        const V3 k = r * (1.0f / a);
        const float c = std::cos(a), s = std::sin(a), q = 1.0f - c;
        o = {{{q * k.x * k.x + c, q * k.x * k.y - s * k.z, q * k.x * k.z + s * k.y, 0},
              {q * k.x * k.y + s * k.z, q * k.y * k.y + c, q * k.y * k.z - s * k.x, 0},
              {q * k.x * k.z - s * k.y, q * k.y * k.z + s * k.x, q * k.z * k.z + c, 0}}};
    }
    const V3 rp = xform(o, p);
    o.m[0][3] = p.x - rp.x + t.x;
    o.m[1][3] = p.y - rp.y + t.y;
    o.m[2][3] = p.z - rp.z + t.z;
    return o;
}

// Rotation part of a joint matrix. False when it has none to speak of: scaled to nothing
// (a hidden part) or mirrored.
inline bool rotation_of(const M34& a, Quat& out) {
    V3 c[3];
    for (int j = 0; j < 3; j++) {
        c[j] = {a.m[0][j], a.m[1][j], a.m[2][j]};
        const float l = len(c[j]);
        if (!(l > 1e-3f)) return false;
        c[j] = c[j] * (1.0f / l);
    }
    if (dot(cross(c[0], c[1]), c[2]) < 0.5f) return false;
    const float m00 = c[0].x, m11 = c[1].y, m22 = c[2].z, tr = m00 + m11 + m22;
    Quat q;
    if (tr > 0.0f) {
        const float s = std::sqrt(tr + 1.0f) * 2.0f;
        q = {(c[1].z - c[2].y) / s, (c[2].x - c[0].z) / s, (c[0].y - c[1].x) / s, 0.25f * s};
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        q = {0.25f * s, (c[1].x + c[0].y) / s, (c[2].x + c[0].z) / s, (c[1].z - c[2].y) / s};
    } else if (m11 > m22) {
        const float s = std::sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        q = {(c[1].x + c[0].y) / s, 0.25f * s, (c[2].y + c[1].z) / s, (c[2].x - c[0].z) / s};
    } else {
        const float s = std::sqrt(1.0f + m22 - m00 - m11) * 2.0f;
        q = {(c[2].x + c[0].z) / s, (c[2].y + c[1].z) / s, 0.25f * s, (c[0].y - c[1].x) / s};
    }
    const float n = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (!(n > 1e-3f)) return false;
    out = {q.x / n, q.y / n, q.z / n, q.w / n};
    return true;
}
inline V3 rotate(const Quat& q, const V3& v) {
    const V3 u{q.x, q.y, q.z};
    const V3 t = cross(u, v) * 2.0f;
    return v + t * q.w + cross(u, t);
}

// What is left of the previous motion: an offset over the game's pose that starts with the
// speed the joint had and dies away critically damped.
struct Carry {
    V3 off, vel;
    void step(const V3& kick, float omega, float limit) {
        vel += kick;
        const float e = std::exp(-omega);
        const V3 t = vel + off * omega;
        off = (off + t) * e;
        vel = (vel - t * omega) * e;
        const float l = len(off);
        if (l > limit) {
            off = off * (limit / l);
            vel = vel * 0.5f;
        }
    }
};

// Spring toward a target, slightly bouncy. For lean and hit reactions.
struct Spring {
    V3 x, v;
    void step(const V3& target, float k, float keep) {
        v += (target - x) * k;
        v = v * keep;
        x += v;
    }
};

// Smooth curve between samples 1 and 2 (s = 0..1), given as a correction on top of the
// straight line, from the second differences at both samples. The speed at a sample is
// worked out from the samples up to it only, so it needs no look-ahead, and it is the same
// from both sides: no corners.
struct CurveWeights {
    float a1, a0;
};
inline CurveWeights curve_weights(float s) {
    const float k = s * (1.0f - s);
    return {-k * ((1.0f - s) + 0.5f * s), k * (1.0f - s) * 0.5f};
}

// Two-bone leg: rotations that bring `ankle` to `target`, bending the knee in the plane it
// already bends in. First turn by `hipRot` about the hip, then by `kneeRot` about the moved
// knee.
struct LegSolve {
    V3 hipRot, kneeRot;
    bool ok = false;
};
inline V3 rot_between(const V3& a, const V3& b) {
    const V3 c = cross(a, b);
    const float s = len(c), d = dot(a, b);
    if (s < 1e-6f) return {};
    return c * (std::atan2(s, d) / s);
}
inline LegSolve solve_leg(const V3& hip, const V3& knee, const V3& ankle, const V3& target) {
    LegSolve r;
    const V3 u = knee - hip, l = ankle - knee, d0 = ankle - hip, d1 = target - hip;
    const float a = len(u), b = len(l), c0 = len(d0);
    if (a < 1.0f || b < 1.0f || c0 < 1.0f || len(d1) < 1.0f) return r;
    // Never ask for more than the leg can give, nor stretch it straighter than it was
    // unless there is room, so the knee doesn't snap.
    const float reach = std::max((a + b) * 0.995f, std::min(c0, a + b));
    const float c1 = std::clamp(len(d1), std::fabs(a - b) + 0.05f * (a + b), reach);
    V3 n = cross(u, l);
    const float nl = len(n);
    if (nl < 1e-3f * a * b) return r;  // dead straight: no plane to bend in
    n = n * (1.0f / nl);
    // Angle between thigh and shin for a given hip-ankle distance.
    const auto bend = [&](float c) {
        return std::acos(std::clamp((c * c - a * a - b * b) / (2.0f * a * b), -1.0f, 1.0f));
    };
    const float dk = bend(c1) - bend(c0);
    const M34 k = rot_about(n * dk, knee);
    const V3 ankle1 = xform(k, ankle);
    r.hipRot = rot_between(ankle1 - hip, d1);
    // Knee turn happens first in this derivation; carried through the hip turn it is the
    // same turn about the rotated axis.
    const M34 h = rot_about(r.hipRot, {});
    r.kneeRot = xform(h, n * dk);
    r.ok = true;
    return r;
}

}  // namespace dusk::anim
