// The captures compiled into a NAM patch.
//
// The table has a fixed number of slots and is defined in a separate, generated source file, so
// the patch reads it at run time instead of having its contents folded into the code. That makes
// it possible to put captures into an already-built patch: find the table in the .endl file by
// its magic string and overwrite the count, the loudness figures and the weights. The web page
// in docs/ does exactly that, starting from a patch built with no captures.
//
// Every field is four bytes wide or a multiple of it, so the structure has no padding, and the
// pedal is little-endian. Changing the layout means changing kCaptureTableVersion, and
// docs/nam_patch.js and tools/nam_to_captures.py with it.

#pragma once

#include <cstdint>

constexpr int kMaxCaptures = 8;
constexpr int kCaptureWeightCount = 1871;
constexpr uint32_t kCaptureTableVersion = 1;

// Stands for "this capture's file does not state its loudness".
constexpr float kNoLoudness = 1000.0f;

struct CaptureTable
{
    char magic[16];       // "NAM-A2-CAPTURES" and a terminating zero
    uint32_t version;     // kCaptureTableVersion
    uint32_t maxCaptures; // kMaxCaptures
    uint32_t weightCount; // kCaptureWeightCount
    uint32_t count;       // number of slots in use
    float loudnessDb[kMaxCaptures];
    // The A2-Lite weights of each capture, in .nam file order.
    float weights[kMaxCaptures][kCaptureWeightCount];
};

extern const CaptureTable kCaptureTable;

// Number of usable captures, whatever the table says.
inline int captureCount()
{
    const uint32_t count = kCaptureTable.count;
    return count > static_cast<uint32_t>(kMaxCaptures) ? kMaxCaptures : static_cast<int>(count);
}
