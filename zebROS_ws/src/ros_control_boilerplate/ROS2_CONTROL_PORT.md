# Porting the hardware interface to ros2_control

Notes from an experiment on 2026-12-31. The question was how our ros_control hardware interface, with its many custom interface types, could move to ros2_control.

**Short answer:** it ports, and the custom `HWState` / `HWCommand` structs can stay almost unchanged. Most of the work is in the controllers.

A small test version was built in throwaway containers and has since been deleted. Nothing in this repo was changed to support ROS 2. The one piece worth keeping, the pointer bridge, is in the [appendix](#appendix-the-bridge-code).

## What was tested

The test ran on two ROS 2 releases:

| Release | Ubuntu | ros2_control |
|---|---|---|
| Lyrical | 26.04 | 6.14.0 |
| Jazzy | 24.04 | 4.50.0 |

It used these parts of our real code and config:

- the joint list in [2025_compbot_base_jetson.yaml](config/2025_compbot_base_jetson.yaml)
- the TalonFXPro state and command structs, the latency compensation state and the match data state
- the handle registration code from `TalonFXProDevice::registerInterfaces()`

The motors were a simple simulation, not Phoenix. Four controllers were ported: voltage output, position voltage, follower, and a cut-down TalonFXPro state controller.

All 19 end-to-end checks passed on both releases. They covered:

- commands and state passing through the structs, including enable and disable
- exclusive claiming of a motor, and handing it from one controller to another
- unloading and reloading a controller
- remote digital inputs
- recovery after a hardware read error

## The main problem: structs vs. scalars

Our interfaces give a controller a pointer to a large struct. A ros2_control handle carries one scalar value. There are two ways around that.

| | One handle per struct field | One handle per struct, holding a pointer |
|---|---|---|
| Handles for the 12 motors on the 2025 Jetson config | About 3,700 | 24 |
| Strings, vectors, maps (match data, CANdle, orchestra) | Don't fit | Work |
| Existing device and controller code | Rewritten | Mostly kept |
| Visible to standard ROS 2 tools | Yes | No, unless also exported as scalars |

**Recommendation: one handle per struct.** ros2_control still handles names, discovery and exclusive claims, and only the value is a pointer. This works because the hardware and controllers are plugins in one process, and read, update and write run in order on one thread.

Speed is not the deciding factor. Reading and writing 3,720 handles took about 45 µs per cycle on a desktop PC, against a 4,000 µs budget at 250 Hz.

Position, velocity and effort can also be exported as ordinary scalars, so standard tools such as `joint_state_broadcaster` still work.

## What maps to what

| Now | ros2_control |
|---|---|
| [generic_hw_control_loop.cpp](src/generic_hw_control_loop.cpp) and the `main()` files | Deleted. The stock `ros2_control_node` runs the same read/update/write loop |
| `loop_hz` | `update_rate` on the controller manager |
| [FRCRobotInterface](src/frc_robot_interface.cpp) | One `SystemInterface` plugin that keeps the `Devices` classes |
| YAML joint list | Stays. Export the handles as "unlisted" interfaces, which don't need to be in the URDF |
| `HardwareResourceManager` with `ClaimResources` | Command interface (one owner) |
| `HardwareResourceManager` without it | State interface (shared) |
| `hw->getHandle(name)` | Claim by name, then unpack the handle in `on_activate` |
| `hw->getNames()` | A regex claim, such as `.*/TalonFXProStateInterface` |
| Controller `init()` | Read parameters in `on_configure`. Get handles and write config in `on_activate` |
| Controller `starting()` / `stopping()` | `on_activate` / `on_deactivate` |
| `Remote*` interfaces and the [state_listener](../state_listener) controllers | The device subscribes to the topic itself. Controllers can't write state interfaces in ros2_control |
| Dynamic reconfigure | ROS 2 parameters |

Keep all devices in a single system plugin. Orchestra, latency compensation and the simulators need direct access to other devices, and separate plugins can't see each other.

## How much existing code carries over

- **Interface files:** 53 of 54 compiled unmodified with about 80 lines of compatibility headers. The exception, `talonfxpro_state_types.h`, needs `#include <cstddef>`.
- **Interface classes:** there are 51. The 18 `Remote*` ones would go away, leaving 14 command and 19 state interfaces.
- **Messages:** 56 of 173 `.msg`, `.srv` and `.action` files need edits.
  - 37 use a bare `Header`, which has to become `std_msgs/Header`.
  - 31 have names ROS 2 rejects, such as camelCase fields, or `---` separator errors. Some files have both problems.
- **CTRE library:** the x86-64 Phoenix 6 library loaded and ran inside a ROS 2 program on both releases.
- **Controllers:** about 70 source files export controllers or other plugins. Each controller has to be ported by hand.

## Things to watch for

- **A single read error stops everything.** When `read()` returned `ERROR` once, the hardware and every controller shut down. Log a CAN glitch and return `OK`. Recovery means reactivating the hardware and then the controllers.
- **Deactivating the hardware doesn't stop the controllers.** They stayed active after the hardware component was set to inactive.
- **`on_activate` runs on the control loop thread.** Keep parameter reads and anything slow in `on_configure`.
- **Don't use ros2_control's async mode with the pointer approach.** Its locks would protect the pointer, not the struct behind it. Keep the existing read threads, which copy into the state struct under a mutex.
- **`joint_state_broadcaster` skips joints that aren't in the URDF.** On Jazzy, set `use_urdf_to_filter: false`. On Lyrical, also list `joints` and `interfaces` explicitly.
- **Initialize pointer handles to 0.** The defaults are NaN or the largest integer, so reading a handle before the hardware had published it crashed the process. The appendix code includes the fix.
- **Our controllers don't stop motors when they stop.** The TalonFXPro controllers don't override `stopping()`, so the last command stays in effect. The test version commanded `NeutralOut` in `on_deactivate`, except in the follower, which still needs it.

## Lyrical or Jazzy

Lyrical is the better target. Its handles can hold a 64-bit integer, so the pointer has a proper type and standard tools ignore it. On Jazzy the pointer has to be stored in a `double`, and it showed up as a garbage value in `/dynamic_joint_states`.

## Not tested

- Real motors, the Phoenix simulator, or any CAN traffic
- **roboRIO:** cross-compiling ROS 2 for it wasn't looked at, and could be the biggest unknown
- **Gazebo:** our plugin uses Gazebo Classic and would need a rewrite for the current Gazebo
- CANcoder, Pigeon 2, CANdle, PDH, joysticks and the other device types
- The swerve drive controller and the year-specific mechanism controllers
- The full TalonFXPro parameter handling (only `joint`, `neutral_mode` and slot 0 `kP` were ported)

## Suggested order for a real port

1. Find out whether ROS 2 can run on the roboRIO, or whether that side has to work differently.
2. Fix the message definitions.
3. Add the compatibility headers and bridge, and get the interface packages building.
4. Port the system plugin with only the TalonFXPro devices, and test it on one motor.
5. Port the TalonFXPro controller interface and its parameters, which most mechanism controllers depend on.
6. Add the other device types and controllers one at a time.

## Appendix: the bridge code

This is the code that was tested. `state_handle/command_handle.h` is our existing header, unchanged.

### `hardware_interface/internal/hardware_resource_manager.h`

Replaces the ros_control class that our interfaces derive from. It goes ahead of the ROS 2 headers on the include path. Small stand-ins are also needed for `hardware_interface/hardware_interface.h` (`HardwareInterfaceException`), `ros/ros.h` (`ros::Time`, `ros::Duration`) and `ros/console.h` (the `ROS_*` logging macros).

```cpp
#pragma once
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>
#include <hardware_interface/hardware_interface.h>

namespace hardware_interface
{
struct ClaimResources {};
struct DontClaimResources {};

template <class H, class ClaimPolicy = DontClaimResources>
class HardwareResourceManager
{
public:
	using HandleType = H;
	static constexpr bool claims = std::is_same_v<ClaimPolicy, ClaimResources>;
	virtual ~HardwareResourceManager() = default;
	void registerHandle(const H &h) { handles_.insert_or_assign(h.getName(), h); }
	H getHandle(const std::string &name)
	{
		const auto it = handles_.find(name);
		if (it == handles_.end()) throw HardwareInterfaceException("Could not find resource '" + name + "'");
		return it->second;
	}
	std::vector<std::string> getNames() const
	{
		std::vector<std::string> n;
		for (const auto &[k, v] : handles_) n.push_back(k);
		return n;
	}
	std::map<std::string, H> &handles() { return handles_; }  // std::map: addresses stay stable
private:
	std::map<std::string, H> handles_;
};
}
```

### `struct_interface.hpp`

```cpp
#pragma once
// Carries a ros_control-style handle (a pointer to one of our HWState / HWCommand structs)
// through a ros2_control interface.
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <typeinfo>
#include <vector>

#include <hardware_interface/hardware_info.hpp>
#include <hardware_interface/version.h>
#include <cxxabi.h>
#include <hardware_interface/internal/hardware_resource_manager.h>
#include <state_handle/command_handle.h>

namespace zebros
{
#if HARDWARE_INTERFACE_VERSION_GTE(6, 0, 0)
using Carrier = uint64_t;                       // Lyrical: handles can be uint64
inline constexpr const char *CARRIER_NAME = "uint64";
#else
using Carrier = double;                         // Jazzy: bit-cast into a double
inline constexpr const char *CARRIER_NAME = "double";
#endif
static_assert(sizeof(Carrier) == sizeof(void *));

// Catches a controller built against a different version of the struct than the hardware.
// Only compares sizes, so it won't notice reordered fields.
template <class H> struct Layout;
template <class T> struct Layout<hardware_interface::StateHandle<T>>
{ static constexpr size_t value = sizeof(T); };
template <class C, class S, class SH> struct Layout<hardware_interface::CommandHandle<C, S, SH>>
{ static constexpr size_t value = sizeof(C) * 65536 + sizeof(S); };

struct Box
{
	static constexpr uint64_t MAGIC = 0x5A4542524F533031ULL;
	uint64_t    magic{MAGIC};
	const char *type{nullptr};
	size_t      layout{0};
	void       *handle{nullptr};
};

// "TalonFXProCommandInterface" from hardware_interface::talonfxpro::TalonFXProCommandInterface
template <class Manager> std::string interfaceName()
{
	char *d = abi::__cxa_demangle(typeid(Manager).name(), nullptr, nullptr, nullptr);
	const std::string full{d ? d : typeid(Manager).name()};
	std::free(d);
	const auto pos = full.rfind("::");
	return pos == std::string::npos ? full : full.substr(pos + 2);
}
template <class Manager> std::string resourceName(const std::string &joint)
{ return joint + "/" + interfaceName<Manager>(); }

// Controller side: what hw->getHandle(name) used to do.
template <class Manager, class Loaned>
typename Manager::HandleType getHandle(const Loaned &loaned)
{
	using H = typename Manager::HandleType;
	const auto fail = [&](const std::string &why) -> H {
		throw hardware_interface::HardwareInterfaceException(loaned.get_name() + ": " + why);
	};
	const auto raw = loaned.template get_optional<Carrier>();
	if (!raw) return fail("could not read interface");
	const auto box = reinterpret_cast<const Box *>(std::bit_cast<uintptr_t>(*raw));
	if (loaned.get_interface_name() != interfaceName<Manager>()) return fail("is not a " + interfaceName<Manager>());
	if (!box || box->magic != Box::MAGIC) return fail("hardware has not published this handle");
	if (std::strcmp(box->type, typeid(H).name()) || box->layout != Layout<H>::value)
		return fail("struct layout mismatch, rebuild the workspace");
	return *static_cast<H *>(box->handle);
}

// Hardware side: walks everything the device classes registered.
class InterfaceExporter
{
public:
	struct Entry { hardware_interface::InterfaceDescription desc; Box box; bool command; };

	template <class Manager> void add(Manager &m)
	{
		using H = typename Manager::HandleType;
		for (auto &[name, handle] : m.handles())
		{
			hardware_interface::InterfaceInfo info;
			info.name = interfaceName<Manager>();
			info.data_type = CARRIER_NAME;
			info.initial_value = "0";   // null until publish(); the defaults are NaN / UINT64_MAX
			info.size = 1;
			info.enable_limits = false;
			entries_.push_back({{name, info}, {Box::MAGIC, typeid(H).name(), Layout<H>::value, &handle}, Manager::claims});
		}
	}
	std::vector<hardware_interface::InterfaceDescription> descriptions(bool command) const
	{
		std::vector<hardware_interface::InterfaceDescription> d;
		for (const auto &e : entries_) if (e.command == command) d.push_back(e.desc);
		return d;
	}
	// set(name, carrier, is_command). Call once all entries are added: it hands out &e.box.
	template <class F> void publish(F &&set)
	{
		for (auto &e : entries_)
			set(e.desc.get_name(), std::bit_cast<Carrier>(reinterpret_cast<uintptr_t>(&e.box)), e.command);
	}
	size_t size() const { return entries_.size(); }
private:
	std::vector<Entry> entries_;
};
}  // namespace zebros
```

### Using it in the system plugin

```cpp
// on_init: register handles as the device classes do today, then export them
for (const auto &m : motors_) m->registerInterfaces(state_if_, command_if_);
exporter_.add(state_if_);
exporter_.add(command_if_);

// Interfaces that aren't in the URDF. This is what lets the YAML joint list stay.
std::vector<hardware_interface::InterfaceDescription> export_unlisted_state_interface_descriptions() override
{ return exporter_.descriptions(false); }
std::vector<hardware_interface::InterfaceDescription> export_unlisted_command_interface_descriptions() override
{ return exporter_.descriptions(true); }

// on_configure: hand out the pointers
exporter_.publish([this](const std::string &name, zebros::Carrier v, bool command) {
	if (command) set_command(name, v); else set_state(name, v); });
```

### Using it in a controller

```cpp
InterfaceConfiguration command_interface_configuration() const override
{ return {interface_configuration_type::INDIVIDUAL, {zebros::resourceName<TalonFXProCommandInterface>(joint_)}}; }

CallbackReturn on_activate(const State &) override
{
	try { talon_ = zebros::getHandle<TalonFXProCommandInterface>(command_interfaces_[0]); }
	catch (const std::exception &e) { RCLCPP_ERROR(get_node()->get_logger(), "%s", e.what()); return CallbackReturn::ERROR; }
	talon_->setNeutralMode(brake_ ? NeutralMode::Brake : NeutralMode::Coast);
	talon_->setControlMode(MODE);
	return CallbackReturn::SUCCESS;
}

CallbackReturn on_deactivate(const State &) override
{
	talon_->setControlMode(TalonMode::NeutralOut);
	talon_ = {};
	return CallbackReturn::SUCCESS;
}
```
