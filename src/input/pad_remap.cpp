/**
 * @file        input/pad_remap.cpp
 * @brief       Controller button remapping (pad_remap)
 */

#include <rex/input/pad_remap.h>

#include <algorithm>
#include <cctype>
#include <mutex>

#include <rex/cvar.h>

REXCVAR_DEFINE_STRING(pad_remap, "", "Input",
                      "Controller remapping as PHYSICAL=GAME pairs, e.g. \"A=B,B=A\" swaps A and "
                      "B. Names: A B X Y LB RB LT RT LS RS BACK START UP DOWN LEFT RIGHT. "
                      "Applies to controllers, not to mouse and keyboard, and not to host menus")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(pad_invert_right_stick_y, false, "Input",
                    "Invert the right stick's vertical axis (camera look) on controllers")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

namespace rex::input {
namespace {

constexpr std::array<std::string_view, kPadControlCount> kNames = {
    "A",  "B",  "X",    "Y",     "LB", "RB",   "LT",   "RT",
    "LS", "RS", "BACK", "START", "UP", "DOWN", "LEFT", "RIGHT"};

// XINPUT_GAMEPAD button bits; triggers are analog and have none.
constexpr std::array<uint16_t, kPadControlCount> kBits = {
    X_INPUT_GAMEPAD_A,           X_INPUT_GAMEPAD_B,
    X_INPUT_GAMEPAD_X,           X_INPUT_GAMEPAD_Y,
    X_INPUT_GAMEPAD_LEFT_SHOULDER, X_INPUT_GAMEPAD_RIGHT_SHOULDER,
    0,                           0,
    X_INPUT_GAMEPAD_LEFT_THUMB,  X_INPUT_GAMEPAD_RIGHT_THUMB,
    X_INPUT_GAMEPAD_BACK,        X_INPUT_GAMEPAD_START,
    X_INPUT_GAMEPAD_DPAD_UP,     X_INPUT_GAMEPAD_DPAD_DOWN,
    X_INPUT_GAMEPAD_DPAD_LEFT,   X_INPUT_GAMEPAD_DPAD_RIGHT};

// A trigger counts as pressed past XINPUT_GAMEPAD_TRIGGER_THRESHOLD.
constexpr uint8_t kTriggerThreshold = 30;

std::string Trim(std::string_view text) {
  size_t begin = 0, end = text.size();
  while (begin < end && std::isspace(static_cast<unsigned char>(text[begin]))) ++begin;
  while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) --end;
  std::string result(text.substr(begin, end - begin));
  std::transform(result.begin(), result.end(), result.begin(),
                 [](unsigned char c) { return char(std::toupper(c)); });
  return result;
}

}  // namespace

uint16_t PadChordButtons(std::string_view text) {
  uint16_t buttons = 0;
  size_t start = 0;
  while (start <= text.size()) {
    const size_t plus = text.find('+', start);
    const auto control = PadControlFromName(
        text.substr(start, plus == std::string_view::npos ? std::string_view::npos : plus - start));
    if (!control) return 0;
    buttons |= kBits[size_t(*control)];
    if (plus == std::string_view::npos) break;
    start = plus + 1;
  }
  return buttons;
}

namespace {

struct ExtraNameEntry {
  std::string_view name;
  uint32_t bit;
};

constexpr std::array<ExtraNameEntry, 13> kExtraNames = {{
    {"L4", kPadExtraL4},
    {"R4", kPadExtraR4},
    {"P1", kPadExtraRightPaddle1},
    {"P2", kPadExtraLeftPaddle1},
    {"P3", kPadExtraRightPaddle2},
    {"P4", kPadExtraLeftPaddle2},
    {"MISC1", kPadExtraMisc1},
    {"MISC2", kPadExtraMisc2},
    {"MISC3", kPadExtraMisc3},
    {"MISC4", kPadExtraMisc4},
    {"MISC5", kPadExtraMisc5},
    {"MISC6", kPadExtraMisc6},
    {"TOUCHPAD", kPadExtraTouchpad},
}};

bool ParseSingleChordToken(std::string_view raw_token, PadChordTerm& term) {
  const std::string token = Trim(raw_token);
  if (token.empty()) return false;
  if (token == "GUIDE") {
    term.xbuttons |= X_INPUT_GAMEPAD_GUIDE;
    return true;
  }
  if (const auto ctrl = PadControlFromName(token)) {
    if (*ctrl == PadControl::kLeftTrigger) {
      term.left_trigger = true;
    } else if (*ctrl == PadControl::kRightTrigger) {
      term.right_trigger = true;
    } else {
      term.xbuttons |= kBits[size_t(*ctrl)];
    }
    return true;
  }
  for (const auto& entry : kExtraNames) {
    if (entry.name == token) {
      term.extra_buttons |= entry.bit;
      return true;
    }
  }
  if (token.size() > 3 && token.compare(0, 3, "BTN") == 0) {
    uint32_t idx = 0;
    for (size_t i = 3; i < token.size(); ++i) {
      if (!std::isdigit(static_cast<unsigned char>(token[i]))) return false;
      idx = idx * 10u + uint32_t(token[i] - '0');
      if (idx >= 64u) return false;
    }
    term.raw_buttons |= (uint64_t(1) << idx);
    return true;
  }
  return false;
}

}  // namespace

std::vector<PadChordTerm> ParsePadChord(std::string_view text) {
  std::vector<PadChordTerm> terms;
  while (!text.empty()) {
    const size_t comma = text.find(',');
    const std::string_view piece = text.substr(0, comma);
    text = comma == std::string_view::npos ? std::string_view() : text.substr(comma + 1);
    PadChordTerm term;
    bool ok = true;
    size_t start = 0;
    while (start <= piece.size()) {
      const size_t plus = piece.find('+', start);
      const std::string_view tok =
          piece.substr(start, plus == std::string_view::npos ? std::string_view::npos : plus - start);
      if (!ParseSingleChordToken(tok, term)) {
        ok = false;
        break;
      }
      if (plus == std::string_view::npos) break;
      start = plus + 1;
    }
    if (ok && !term.empty()) {
      terms.push_back(term);
    }
  }
  return terms;
}

bool MatchPadChordTerm(const PadChordTerm& term, const PadExtraState& state) {
  if (term.empty()) return false;
  if ((state.raw_xbuttons & term.xbuttons) != term.xbuttons) return false;
  if ((state.extra_buttons & term.extra_buttons) != term.extra_buttons) return false;
  if ((state.raw_buttons & term.raw_buttons) != term.raw_buttons) return false;
  if (term.left_trigger && state.left_trigger <= kTriggerThreshold) return false;
  if (term.right_trigger && state.right_trigger <= kTriggerThreshold) return false;
  return true;
}

bool AnyPadChordTermPressed(const PadChordTerm& term, const PadExtraState& state) {
  constexpr uint8_t kTriggerReleaseThreshold = 15;
  if (state.raw_xbuttons & term.xbuttons) return true;
  if (state.extra_buttons & term.extra_buttons) return true;
  if (state.raw_buttons & term.raw_buttons) return true;
  if (term.left_trigger && state.left_trigger > kTriggerReleaseThreshold) return true;
  if (term.right_trigger && state.right_trigger > kTriggerReleaseThreshold) return true;
  return false;
}

std::string FormatPadChordTerm(const PadChordTerm& term) {
  std::string out;
  auto append = [&](std::string_view s) {
    if (!out.empty()) out += '+';
    out.append(s);
  };
  for (const auto& entry : kExtraNames) {
    if (term.extra_buttons & entry.bit) append(entry.name);
  }
  for (uint32_t i = 0; i < 64u; ++i) {
    if (term.raw_buttons & (uint64_t(1) << i)) {
      append("BTN" + std::to_string(i));
    }
  }
  if (term.xbuttons & X_INPUT_GAMEPAD_GUIDE) append("GUIDE");
  for (size_t i = 0; i < kPadControlCount; ++i) {
    if (kBits[i] && (term.xbuttons & kBits[i])) {
      append(kNames[i]);
    }
  }
  if (term.left_trigger) append("LT");
  if (term.right_trigger) append("RT");
  return out;
}

std::string FormatPadChordDisplay(std::string_view text) {
  const auto terms = ParsePadChord(text);
  if (terms.empty()) return {};
  std::string out;
  for (size_t i = 0; i < terms.size(); ++i) {
    if (i) out += " / ";
    std::string formatted = FormatPadChordTerm(terms[i]);
    for (size_t pos = 0; (pos = formatted.find('+', pos)) != std::string::npos; pos += 3) {
      formatted.replace(pos, 1, " + ");
    }
    out += formatted;
  }
  return out;
}

std::string_view PadControlName(PadControl control) {
  return control < PadControl::kCount ? kNames[size_t(control)] : std::string_view();
}

std::optional<PadControl> PadControlFromName(std::string_view name) {
  const std::string upper = Trim(name);
  for (size_t i = 0; i < kPadControlCount; ++i) {
    if (kNames[i] == upper) {
      return PadControl(i);
    }
  }
  return std::nullopt;
}

PadRemap IdentityPadRemap() {
  PadRemap remap{};
  for (size_t i = 0; i < kPadControlCount; ++i) {
    remap[i] = PadControl(i);
  }
  return remap;
}

PadRemap ParsePadRemap(std::string_view text) {
  PadRemap remap = IdentityPadRemap();
  while (!text.empty()) {
    const size_t comma = text.find(',');
    const std::string_view pair = text.substr(0, comma);
    text = comma == std::string_view::npos ? std::string_view() : text.substr(comma + 1);
    const size_t equals = pair.find('=');
    if (equals == std::string_view::npos) continue;
    const auto physical = PadControlFromName(pair.substr(0, equals));
    const auto game = PadControlFromName(pair.substr(equals + 1));
    if (physical && game) {
      remap[size_t(*physical)] = *game;
    }
  }
  return remap;
}

std::string FormatPadRemap(const PadRemap& remap) {
  std::string text;
  for (size_t i = 0; i < kPadControlCount; ++i) {
    if (remap[i] != PadControl(i)) {
      if (!text.empty()) text += ',';
      text += kNames[i];
      text += '=';
      text += kNames[size_t(remap[i])];
    }
  }
  return text;
}

PadRemap CurrentPadRemap() {
  // Parsed again only when the cvar text changes.
  static std::mutex mutex;
  static std::string parsed_text;
  static PadRemap remap = IdentityPadRemap();
  std::lock_guard lock(mutex);
  const std::string& text = REXCVAR_GET(pad_remap);
  if (text != parsed_text) {
    parsed_text = text;
    remap = ParsePadRemap(text);
  }
  return remap;
}

void ApplyPadRemap(X_INPUT_GAMEPAD& pad) {
  if (REXCVAR_GET(pad_invert_right_stick_y)) {
    pad.thumb_ry = int16_t(std::clamp(-int32_t(int16_t(pad.thumb_ry)), -32768, 32767));
  }
  const PadRemap current = CurrentPadRemap();
  if (current == IdentityPadRemap()) return;
  const uint16_t buttons = uint16_t(pad.buttons);
  const uint8_t triggers[2] = {uint8_t(pad.left_trigger), uint8_t(pad.right_trigger)};
  uint16_t out_buttons = 0;
  uint8_t out_triggers[2] = {0, 0};
  for (size_t i = 0; i < kPadControlCount; ++i) {
    const auto source = PadControl(i);
    const bool is_trigger = source == PadControl::kLeftTrigger ||
                            source == PadControl::kRightTrigger;
    const uint8_t value = is_trigger ? triggers[i - size_t(PadControl::kLeftTrigger)]
                                     : ((buttons & kBits[i]) ? 255 : 0);
    if (!value) continue;
    const auto target = current[i];
    if (target == PadControl::kLeftTrigger || target == PadControl::kRightTrigger) {
      uint8_t& out = out_triggers[size_t(target) - size_t(PadControl::kLeftTrigger)];
      out = std::max(out, value);
    } else if (!is_trigger || value > kTriggerThreshold) {
      out_buttons |= kBits[size_t(target)];
    }
  }
  pad.buttons = out_buttons;
  pad.left_trigger = out_triggers[0];
  pad.right_trigger = out_triggers[1];
}

}  // namespace rex::input
