#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#include <rex/cvar.h>
#include <rex/input/device_assignment.h>
#include <rex/input/input_system.h>
#include <rex/input/nop/nop_input_driver.h>
#include <rex/input/pad_remap.h>
#include <rex/ui/keybinds.h>

// The X_STATUS_* / X_ERROR_* macros cast through these unqualified, so
// FakeDriver cannot match the base class signatures without them.
using rex::X_RESULT;
using rex::X_STATUS;

using rex::input::DeviceAssignment;
using rex::input::DeviceId;
using rex::input::DeviceInfo;
using rex::input::InputDriver;
using rex::input::InputSystem;
using rex::input::SharedAssignment;
using rex::input::SlotAssignment;
using rex::input::X_INPUT_CAPABILITIES;
using rex::input::X_INPUT_GAMEPAD_A;
using rex::input::X_INPUT_GAMEPAD_B;
using rex::input::X_INPUT_KEYSTROKE;
using rex::input::X_INPUT_STATE;
using rex::input::X_INPUT_VIBRATION;

namespace {

DeviceInfo Pad(uint64_t id, uint32_t ordinal) {
  DeviceInfo info;
  info.id = static_cast<DeviceId>(id);
  info.ordinal = ordinal;
  return info;
}

std::vector<DeviceId> For(const DeviceAssignment& a, uint32_t user) {
  std::vector<DeviceId> out;
  a.DevicesForUser(user, out);
  return out;
}

/// Exercises assignment with no SDL, window, or OS behind it.
class FakeDriver final : public InputDriver {
 public:
  FakeDriver() : InputDriver(nullptr, 0) {}

  X_STATUS Setup() override { return X_STATUS_SUCCESS; }

  void Add(uint64_t id, bool synthetic = false) {
    DeviceInfo info;
    info.id = static_cast<DeviceId>(id);
    info.synthetic = synthetic;
    devices_.push_back(info);
    states_[static_cast<DeviceId>(id)] = {};
  }

  void Remove(uint64_t id) {
    std::erase_if(devices_, [&](const DeviceInfo& d) { return d.id == static_cast<DeviceId>(id); });
    states_.erase(static_cast<DeviceId>(id));
  }

  void SetButtons(uint64_t id, uint16_t buttons) {
    states_[static_cast<DeviceId>(id)].gamepad.buttons = buttons;
  }

  void SetExtra(uint64_t id, uint32_t extra_buttons, uint64_t raw_buttons = 0) {
    auto& e = extras_[static_cast<DeviceId>(id)];
    e.extra_buttons = extra_buttons;
    e.raw_buttons = raw_buttons;
  }

  X_RESULT GetDeviceExtraState(DeviceId id, rex::input::PadExtraState* out_extra) override {
    auto it = states_.find(id);
    if (it == states_.end()) {
      return X_ERROR_DEVICE_NOT_CONNECTED;
    }
    *out_extra = extras_[id];
    out_extra->raw_xbuttons = uint16_t(it->second.gamepad.buttons);
    out_extra->left_trigger = it->second.gamepad.left_trigger;
    out_extra->right_trigger = it->second.gamepad.right_trigger;
    return X_ERROR_SUCCESS;
  }

  void QueueKeystroke(uint64_t id, uint16_t vk) {
    X_INPUT_KEYSTROKE ks = {};
    ks.virtual_key = vk;
    keystrokes_[static_cast<DeviceId>(id)] = ks;
  }

  void EnumerateDevices(std::vector<DeviceInfo>& out) override { out = devices_; }

  X_RESULT GetDeviceState(DeviceId id, X_INPUT_STATE* out_state) override {
    auto it = states_.find(id);
    if (it == states_.end()) {
      return X_ERROR_DEVICE_NOT_CONNECTED;
    }
    *out_state = it->second;
    return X_ERROR_SUCCESS;
  }

  X_RESULT GetDeviceCapabilities(DeviceId id, uint32_t, X_INPUT_CAPABILITIES* out) override {
    if (states_.find(id) == states_.end()) {
      return X_ERROR_DEVICE_NOT_CONNECTED;
    }
    *out = {};
    // Stamp the id so the test can tell which device answered.
    out->sub_type = static_cast<uint8_t>(id);
    return X_ERROR_SUCCESS;
  }

  X_RESULT SetDeviceVibration(DeviceId id, X_INPUT_VIBRATION*) override {
    return states_.count(id) ? X_ERROR_SUCCESS : X_ERROR_DEVICE_NOT_CONNECTED;
  }

  X_RESULT GetDeviceKeystroke(DeviceId id, uint32_t, X_INPUT_KEYSTROKE* out) override {
    if (states_.find(id) == states_.end()) {
      return X_ERROR_DEVICE_NOT_CONNECTED;
    }
    auto it = keystrokes_.find(id);
    if (it == keystrokes_.end()) {
      return X_ERROR_EMPTY;
    }
    *out = it->second;
    return X_ERROR_SUCCESS;
  }

 private:
  std::vector<DeviceInfo> devices_;
  std::map<DeviceId, X_INPUT_STATE> states_;
  std::map<DeviceId, rex::input::PadExtraState> extras_;
  std::map<DeviceId, X_INPUT_KEYSTROKE> keystrokes_;
};

std::unique_ptr<InputSystem> SharedSystem(FakeDriver** out_driver) {
  auto driver = std::make_unique<FakeDriver>();
  *out_driver = driver.get();
  auto system = std::make_unique<InputSystem>(nullptr);
  system->AddDriver(std::move(driver));
  system->SetDeviceAssignment(std::make_unique<SharedAssignment>());
  return system;
}

}  // namespace

TEST_CASE("SharedAssignment puts every device on user 0", "[input]") {
  SharedAssignment shared;
  shared.OnDevicesChanged({Pad(10, 0), Pad(11, 1)});

  REQUIRE(For(shared, 0) ==
          std::vector<DeviceId>{static_cast<DeviceId>(10), static_cast<DeviceId>(11)});
  REQUIRE(For(shared, 1).empty());
}

TEST_CASE("SlotAssignment does not renumber survivors when a pad is unplugged", "[input]") {
  SlotAssignment slots;
  slots.OnDevicesChanged({Pad(10, 0), Pad(11, 1)});
  slots.OnDevicesChanged({Pad(11, 1)});

  REQUIRE(For(slots, 0).empty());
  REQUIRE(For(slots, 1) == std::vector<DeviceId>{static_cast<DeviceId>(11)});
}

TEST_CASE("Both controllers reach one guest user", "[input]") {
  FakeDriver* driver = nullptr;
  auto system = SharedSystem(&driver);
  driver->Add(1);
  driver->Add(2);
  driver->SetButtons(1, X_INPUT_GAMEPAD_A);
  driver->SetButtons(2, X_INPUT_GAMEPAD_B);

  X_INPUT_STATE state = {};
  REQUIRE(system->GetState(0, &state) == X_ERROR_SUCCESS);
  REQUIRE(static_cast<uint16_t>(state.gamepad.buttons) == (X_INPUT_GAMEPAD_A | X_INPUT_GAMEPAD_B));
}

TEST_CASE("Unplugging one controller leaves the other working", "[input]") {
  FakeDriver* driver = nullptr;
  auto system = SharedSystem(&driver);
  driver->Add(1);
  driver->Add(2);

  X_INPUT_STATE state = {};
  REQUIRE(system->GetState(0, &state) == X_ERROR_SUCCESS);

  driver->Remove(1);
  driver->SetButtons(2, X_INPUT_GAMEPAD_B);
  REQUIRE(system->GetState(0, &state) == X_ERROR_SUCCESS);
  REQUIRE(static_cast<uint16_t>(state.gamepad.buttons) == X_INPUT_GAMEPAD_B);
}

TEST_CASE("Capabilities follow the controller in hand", "[input]") {
  FakeDriver* driver = nullptr;
  auto system = SharedSystem(&driver);
  driver->Add(1);
  driver->Add(2);

  driver->SetButtons(2, X_INPUT_GAMEPAD_B);
  X_INPUT_STATE state = {};
  REQUIRE(system->GetState(0, &state) == X_ERROR_SUCCESS);

  X_INPUT_CAPABILITIES caps = {};
  REQUIRE(system->GetCapabilities(0, 0, &caps) == X_ERROR_SUCCESS);
  REQUIRE(caps.sub_type == 2);
}

TEST_CASE("A physical controller answers capabilities before keyboard emulation", "[input]") {
  FakeDriver* driver = nullptr;
  auto system = SharedSystem(&driver);
  // Keyboard emulation enumerates first and nothing has been used yet.
  driver->Add(1, true);
  driver->Add(2);
  X_INPUT_CAPABILITIES caps = {};
  REQUIRE(system->GetCapabilities(0, 0, &caps) == X_ERROR_SUCCESS);
  CHECK(caps.sub_type == 2);

  // A key pressed last still leaves the controller answering.
  driver->SetButtons(1, X_INPUT_GAMEPAD_A);
  X_INPUT_STATE state = {};
  REQUIRE(system->GetState(0, &state) == X_ERROR_SUCCESS);
  REQUIRE(system->GetCapabilities(0, 0, &caps) == X_ERROR_SUCCESS);
  CHECK(caps.sub_type == 2);
}

TEST_CASE("Keyboard emulation answers capabilities when it is alone", "[input]") {
  FakeDriver* driver = nullptr;
  auto system = SharedSystem(&driver);
  driver->Add(1, true);
  X_INPUT_CAPABILITIES caps = {};
  REQUIRE(system->GetCapabilities(0, 0, &caps) == X_ERROR_SUCCESS);
  CHECK(caps.sub_type == 1);
}

TEST_CASE("A keystroke from the second controller reaches the guest", "[input]") {
  FakeDriver* driver = nullptr;
  auto system = SharedSystem(&driver);
  driver->Add(1);
  driver->Add(2);
  driver->QueueKeystroke(2, 0x5800);

  X_INPUT_KEYSTROKE ks = {};
  REQUIRE(system->GetKeystroke(0, 0, &ks) == X_ERROR_SUCCESS);
  REQUIRE(static_cast<uint16_t>(ks.virtual_key) == 0x5800);
}

TEST_CASE("A reconnected pad comes back to guest user 0", "[input]") {
  auto owned = std::make_unique<FakeDriver>();
  FakeDriver* driver = owned.get();
  auto system = std::make_unique<InputSystem>(nullptr);
  system->AddDriver(std::move(owned));
  system->SetDeviceAssignment(std::make_unique<SlotAssignment>());

  driver->Add(1);
  X_INPUT_STATE state = {};
  REQUIRE(system->GetState(0, &state) == X_ERROR_SUCCESS);

  // Replugging arrives as a new device id, not as the old one coming back.
  driver->Remove(1);
  driver->Add(2);
  driver->SetButtons(2, X_INPUT_GAMEPAD_B);
  REQUIRE(system->GetState(0, &state) == X_ERROR_SUCCESS);
  REQUIRE(static_cast<uint16_t>(state.gamepad.buttons) == X_INPUT_GAMEPAD_B);
}

TEST_CASE("A synthetic device does not push the first pad off guest user 0", "[input]") {
  auto owned = std::make_unique<FakeDriver>();
  FakeDriver* driver = owned.get();
  auto system = std::make_unique<InputSystem>(nullptr);
  system->AddDriver(std::move(owned));
  system->SetDeviceAssignment(std::make_unique<SlotAssignment>());

  // The NOP stand-in is always present and enumerates before any pad connects.
  driver->Add(1, true);
  X_INPUT_STATE state = {};
  REQUIRE(system->GetState(0, &state) == X_ERROR_SUCCESS);

  driver->Add(2);
  driver->SetButtons(2, X_INPUT_GAMEPAD_B);
  REQUIRE(system->GetState(0, &state) == X_ERROR_SUCCESS);
  REQUIRE(static_cast<uint16_t>(state.gamepad.buttons) == X_INPUT_GAMEPAD_B);
  REQUIRE(system->GetState(1, &state) == X_ERROR_DEVICE_NOT_CONNECTED);
}

TEST_CASE("ParsePadChord and MatchPadChordTerm support paddles, L4/R4, raw buttons and alternatives",
          "[input]") {
  using namespace rex::input;
  const auto terms = ParsePadChord("L4, BACK+RB, BTN14+LT");
  REQUIRE(terms.size() == 3);
  REQUIRE(FormatPadChordTerm(terms[0]) == "L4");
  REQUIRE(FormatPadChordTerm(terms[1]) == "RB+BACK");
  REQUIRE(FormatPadChordTerm(terms[2]) == "BTN14+LT");
  REQUIRE(FormatPadChordDisplay("L4,BACK+RB") == "L4 / RB + BACK");

  PadExtraState s = {};
  REQUIRE_FALSE(MatchPadChordTerm(terms[0], s));
  s.extra_buttons = kPadExtraL4;
  REQUIRE(MatchPadChordTerm(terms[0], s));
  REQUIRE_FALSE(MatchPadChordTerm(terms[1], s));

  s = {};
  s.raw_buttons = (uint64_t(1) << 14);
  s.left_trigger = 128;
  REQUIRE(MatchPadChordTerm(terms[2], s));
  REQUIRE(ParsePadChord("INVALID_TOKEN").empty());
}

TEST_CASE("Extra buttons trigger host chords without leaking into guest X_INPUT_STATE", "[input]") {
  using namespace rex::input;
  auto owned = std::make_unique<FakeDriver>();
  FakeDriver* driver = owned.get();
  auto system = std::make_unique<InputSystem>(nullptr);
  system->AddDriver(std::move(owned));
  system->SetDeviceAssignment(std::make_unique<SlotAssignment>());

  driver->Add(1);
  driver->SetButtons(1, X_INPUT_GAMEPAD_A);
  driver->SetExtra(1, kPadExtraL4, uint64_t(1) << 15);

  PadExtraState extra = {};
  REQUIRE(system->GetHostPadExtraState(0, &extra) == X_ERROR_SUCCESS);
  REQUIRE((extra.extra_buttons & kPadExtraL4) != 0);
  REQUIRE((extra.raw_buttons & (uint64_t(1) << 15)) != 0);
  REQUIRE((extra.raw_xbuttons & X_INPUT_GAMEPAD_A) != 0);

  // Guest state still sees A untouched while L4 is pressed and bound.
  rex::cvar::SetFlagByName("pad_chord_renderer_toggle", "L4");
  X_INPUT_STATE state = {};
  REQUIRE(system->GetState(0, &state) == X_ERROR_SUCCESS);
  REQUIRE(static_cast<uint16_t>(state.gamepad.buttons) == X_INPUT_GAMEPAD_A);

  // Suppression pauses chord firing during interactive capture without touching extra state.
  system->SetChordCaptureSuppressed(true);
  REQUIRE(system->GetHostPadExtraState(0, &extra) == X_ERROR_SUCCESS);
  REQUIRE((extra.extra_buttons & kPadExtraL4) != 0);
  system->SetChordCaptureSuppressed(false);
  rex::cvar::SetFlagByName("pad_chord_renderer_toggle", "");
}

TEST_CASE("Pad chord fires strictly once per press even with NopInputDriver and idle pads",
          "[input]") {
  using namespace rex::input;
  auto owned = std::make_unique<FakeDriver>();
  FakeDriver* driver = owned.get();
  auto system = std::make_unique<InputSystem>(nullptr);
  system->AddDriver(std::move(owned));
  system->AddDriver(std::make_unique<rex::input::nop::NopInputDriver>(nullptr, 0));
  system->SetDeviceAssignment(std::make_unique<SharedAssignment>());

  driver->Add(1);  // active pad
  driver->Add(2);  // second idle physical pad

  int fire_count = 0;
  rex::ui::RegisterBind("bind_renderer_toggle", "", "Test toggle", [&] { ++fire_count; });
  rex::cvar::SetFlagByName("pad_chord_renderer_toggle", "L4");

  // Ensure initial released state.
  X_INPUT_STATE state = {};
  REQUIRE(system->GetState(0, &state) == X_ERROR_SUCCESS);
  REQUIRE(fire_count == 0);

  // Hold L4 across 20 consecutive polls (guest + host): must fire strictly once!
  driver->SetExtra(1, kPadExtraL4, 0);
  for (int i = 0; i < 20; ++i) {
    REQUIRE(system->GetState(0, &state) == X_ERROR_SUCCESS);
    REQUIRE(system->GetHostPadState(0, &state) == X_ERROR_SUCCESS);
  }
  REQUIRE(fire_count == 1);

  // Release L4, poll, then press a second time: must fire a second time and no more.
  driver->SetExtra(1, 0, 0);
  REQUIRE(system->GetState(0, &state) == X_ERROR_SUCCESS);
  driver->SetExtra(1, kPadExtraL4, 0);
  for (int i = 0; i < 10; ++i) {
    REQUIRE(system->GetState(0, &state) == X_ERROR_SUCCESS);
  }
  REQUIRE(fire_count == 2);

  // Release while leaving capture clean.
  driver->SetExtra(1, 0, 0);
  REQUIRE(system->GetState(0, &state) == X_ERROR_SUCCESS);
  rex::cvar::SetFlagByName("pad_chord_renderer_toggle", "");
  rex::ui::UnregisterBind("bind_renderer_toggle");
}
