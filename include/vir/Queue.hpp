#pragma once

#include <array>

#include "vir/Access.hpp"
#include "vir/Fwd.hpp"

namespace vir {
struct QueueSlot {
  QueueID id = QueueID::Invalid;
  u32 family = ~0_u32;

  auto operator==(const QueueSlot&) const -> bool = default;
};

constexpr auto queue_index(DomainFlag domain) -> usize {
  switch (domain) {
    case DomainFlag::Compute : return 1;
    case DomainFlag::Transfer: return 2;
    default                  : return 0;
  }
}

struct QueueTopology {
  std::array<QueueSlot, 3> slots = {};

  constexpr auto slot(this const QueueTopology& self, DomainFlag domain) -> const QueueSlot& {
    return self.slots[queue_index(domain)];
  }

  constexpr auto resolve(this const QueueTopology& self, DomainFlag domain) -> DomainFlag {
    if (domain != DomainFlag::Compute && domain != DomainFlag::Transfer) {
      return DomainFlag::Graphics;
    }

    const auto& slot = self.slot(domain);
    if (slot.id == QueueID::Invalid || slot.id == self.slot(DomainFlag::Graphics).id) {
      return DomainFlag::Graphics;
    }

    return domain;
  }

  constexpr auto family(this const QueueTopology& self, DomainFlag domain) -> u32 {
    return self.slot(self.resolve(domain)).family;
  }

  auto operator==(const QueueTopology&) const -> bool = default;
};
} // namespace vir
