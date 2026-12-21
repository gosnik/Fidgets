#pragma once
#include "solver.h"
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <typeindex>
#include <unordered_map>

namespace fidgets::physics {
// Opaque copies preserve even not-yet-initialised reference scratch fields
// without evaluating them as floats. Never copy a polymorphic Force object or
// its vtable.
template <class T> struct FieldImage {
  static_assert(std::is_trivially_copyable_v<T>);
  std::array<unsigned char, sizeof(T)> bytes;
  explicit FieldImage(const T &value) {
    std::memcpy(bytes.data(), &value, sizeof(T));
  }
  void restore(T &value) const noexcept {
    std::memcpy(&value, bytes.data(), sizeof(T));
  }
};
template <class... T> std::function<void()> save_fields(T &...fields) {
  return [images = std::make_tuple(FieldImage<T>(fields)...),
          pointers = std::make_tuple(&fields...)] {
    std::apply(
        [&](auto *...p) {
          std::apply([&](const auto &...image) { (image.restore(*p), ...); },
                     images);
        },
        pointers);
  };
}
inline bool finite_history(float value) { return std::isfinite(value); }
inline bool finite_history(avbd::float3 value) {
  return std::isfinite(value.x) && std::isfinite(value.y) &&
         std::isfinite(value.z);
}
inline bool finite_history(avbd::quat value) {
  return std::isfinite(value.x) && std::isfinite(value.y) &&
         std::isfinite(value.z) && std::isfinite(value.w);
}
template <class... T> bool finite_histories(const T &...values) {
  return (finite_history(values) && ...);
}
inline std::function<void()> joint_history(avbd::Joint &f) {
  return save_fields(f.rA, f.rB, f.C0Lin, f.C0Ang, f.penaltyLin, f.penaltyAng,
                     f.lambdaLin, f.lambdaAng, f.stiffnessLin, f.stiffnessAng,
                     f.fracture, f.torqueArm, f.broken);
}
inline std::function<void()> spring_history(avbd::Spring &f) {
  return save_fields(f.rA, f.rB, f.rest, f.stiffness);
}
// The reference solver's built-in forces have stable, non-polymorphic history
// fields.  WorldStep stores these records directly so a retry does not create
// one heap-backed callback for every ordinary constraint/contact.
struct JointHistoryImage {
  avbd::Joint *force = nullptr;
  std::array<unsigned char, sizeof(avbd::Joint) - sizeof(avbd::Force)> bytes{};
  explicit JointHistoryImage(avbd::Joint &f) : force(&f) {
    std::memcpy(bytes.data(),
                reinterpret_cast<unsigned char *>(&f) + sizeof(avbd::Force),
                bytes.size());
  }
  void restore() const noexcept {
    std::memcpy(reinterpret_cast<unsigned char *>(force) + sizeof(avbd::Force),
                bytes.data(), bytes.size());
  }
};
struct SpringHistoryImage {
  avbd::Spring *force = nullptr;
  std::array<unsigned char, sizeof(avbd::Spring) - sizeof(avbd::Force)> bytes{};
  explicit SpringHistoryImage(avbd::Spring &f) : force(&f) {
    std::memcpy(bytes.data(),
                reinterpret_cast<unsigned char *>(&f) + sizeof(avbd::Force),
                bytes.size());
  }
  void restore() const noexcept {
    std::memcpy(reinterpret_cast<unsigned char *>(force) + sizeof(avbd::Force),
                bytes.data(), bytes.size());
  }
};
struct ManifoldHistoryImage {
  avbd::Manifold *force = nullptr;
  std::array<unsigned char, sizeof(avbd::Manifold) - sizeof(avbd::Force)>
      bytes{};
  explicit ManifoldHistoryImage(avbd::Manifold &f) : force(&f) {
    std::memcpy(bytes.data(),
                reinterpret_cast<unsigned char *>(&f) + sizeof(avbd::Force),
                bytes.size());
  }
  void restore() const noexcept {
    std::memcpy(reinterpret_cast<unsigned char *>(force) + sizeof(avbd::Force),
                bytes.data(), bytes.size());
  }
};
class ForceHistories {
public:
  using Restore = std::function<void()>;
  template <class T, class Capture, class Validate>
  void add(Capture capture, Validate validate) {
    handlers_[std::type_index(typeid(T))] = {
        [capture](avbd::Force &f) { return capture(static_cast<T &>(f)); },
        [validate](const avbd::Force &f) {
          return validate(static_cast<const T &>(f));
        }};
  }
  Restore capture(avbd::Force &force) const {
    return handler(force).capture(force);
  }
  bool valid(const avbd::Force &force) const {
    return handler(force).validate(force);
  }

private:
  struct Handler {
    std::function<Restore(avbd::Force &)> capture;
    std::function<bool(const avbd::Force &)> validate;
  };
  const Handler &handler(const avbd::Force &f) const {
    auto it = handlers_.find(std::type_index(typeid(f)));
    if (it == handlers_.end())
      throw std::logic_error("Force type has no transactional history adapter");
    return it->second;
  }
  std::unordered_map<std::type_index, Handler> handlers_;
};
} // namespace fidgets::physics
