/**
 * @file        input/pad_remap.h
 * @brief       Controller button remapping (pad_remap)
 */

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <rex/input/input.h>

namespace rex::input {

// The remappable controls of an Xbox 360 pad.
enum class PadControl : uint8_t {
  kA, kB, kX, kY, kLeftShoulder, kRightShoulder, kLeftTrigger, kRightTrigger,
  kLeftThumb, kRightThumb, kBack, kStart, kDpadUp, kDpadDown, kDpadLeft, kDpadRight,
  kCount
};

constexpr size_t kPadControlCount = size_t(PadControl::kCount);

// Short names used in pad_remap ("A", "LB", "LT", "UP", ...).
std::string_view PadControlName(PadControl control);
std::optional<PadControl> PadControlFromName(std::string_view name);

// For each physical control, the control the title receives.
using PadRemap = std::array<PadControl, kPadControlCount>;

PadRemap IdentityPadRemap();
// Parses "PHYSICAL=GAME" pairs separated by commas; unknown names are
// ignored and unlisted controls map to themselves.
PadRemap ParsePadRemap(std::string_view text);
// The shortest text that parses back to `remap` (empty for identity).
std::string FormatPadRemap(const PadRemap& remap);

// The pad_remap cvar parsed (cached until the text changes).
PadRemap CurrentPadRemap();

// Rewrites `pad` through the pad_remap and pad_invert_right_stick_y cvars.
void ApplyPadRemap(X_INPUT_GAMEPAD& pad);

// The button bits of a chord such as "LS+RS" (names as in pad_remap; the
// triggers have no bits and are ignored); 0 when empty or unknown.
uint16_t PadChordButtons(std::string_view text);

// One '+'-joined chord term supporting standard Xbox buttons, GUIDE, triggers
// (LT/RT), extra buttons (P1..P4, L4, R4, MISC1..6, TOUCHPAD), and unmapped
// raw joystick/HID buttons (BTN0..BTN63).
struct PadChordTerm {
  uint16_t xbuttons = 0;
  uint32_t extra_buttons = 0;
  uint64_t raw_buttons = 0;
  bool left_trigger = false;
  bool right_trigger = false;

  bool empty() const {
    return !xbuttons && !extra_buttons && !raw_buttons && !left_trigger && !right_trigger;
  }
};

// Parses comma-separated chord alternatives (e.g. "L4,BACK+RB", "P1", "BTN14").
// Invalid terms are ignored; returns empty when no valid term is present.
std::vector<PadChordTerm> ParsePadChord(std::string_view text);
bool MatchPadChordTerm(const PadChordTerm& term, const PadExtraState& state);
bool AnyPadChordTermPressed(const PadChordTerm& term, const PadExtraState& state);
std::string FormatPadChordTerm(const PadChordTerm& term);
std::string FormatPadChordDisplay(std::string_view text);

}  // namespace rex::input
