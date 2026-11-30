#include <algorithm>
#include <ankerl/svector.h>
#include <ankerl/unordered_dense.h>
#include <tracy/Tracy.hpp>

#include "vir/Log.hpp"
#include "vir/Module.hpp"
#include "vir/Types.hpp"

namespace vir {
enum class ScheduleKind : u8 { Value, Compute, Graphics, Transfer };

enum class ScheduleRoot : u8 { Unknown, Image, Buffer };

struct ScheduleAccess {
  ValueID root = ValueID::Invalid;
  Subresource range = {};
  Access access = Access::Empty;
  bool is_exclusive = false;
};

struct ScheduleUse {
  usize unit = 0;
  Subresource range = {};
  Access access = Access::Empty;
  bool is_exclusive = false;
};

struct ScheduleUnit {
  usize first = 0;
  usize last = 0;
  ScheduleKind kind = ScheduleKind::Value;
  DomainFlag queue = DomainFlag::Graphics;
  bool is_host = false;
  bool is_fence = false;
  u32 batch = 0;
  std::vector<ScheduleAccess> accesses = {};
  ankerl::svector<usize, 4> order = {};
};

static auto root_kind(const Module& module, ValueID root) -> ScheduleRoot {
  if (!is_valid(root) || index_of(root) >= module.instructions.size()) {
    return ScheduleRoot::Unknown;
  }

  const auto& ir = module.get(root);
  if (std::holds_alternative<ir::ConstructBuffer>(ir)) {
    return ScheduleRoot::Buffer;
  }

  if (const auto* variable = std::get_if<ir::Variable>(&ir)) {
    return variable->kind.tag == ir::VariableKindTag::Buffer ? ScheduleRoot::Buffer : ScheduleRoot::Image;
  }

  if (std::holds_alternative<ir::ConstructImage>(ir) || std::holds_alternative<ir::SwapchainImage>(ir)) {
    return ScheduleRoot::Image;
  }

  return ScheduleRoot::Unknown;
}

static auto is_pinned(const IR& ir) -> bool { return is_global(ir) || contains(side_effects(ir), SideEffect::Control); }

static auto is_command(SideEffect effects) -> bool {
  return intersects(effects, SideEffect::Command | SideEffect::External);
}

static auto queue_of(const IR& ir) -> DomainFlag {
  if (const auto* compute = std::get_if<ir::BeginCompute>(&ir)) {
    return compute->domain;
  }

  return DomainFlag::Graphics;
}

// every instruction between a begin and its end has to belong to the pass, which is what a unit can move as one
static auto build_units(std::span<const Instr> run, std::vector<ScheduleUnit>& units) -> bool {
  for (usize index = 0; index < run.size(); index++) {
    const auto& ir = run[index].ir;
    if (closes_region(ir)) {
      return false;
    }

    auto unit = ScheduleUnit{.first = index, .last = index};
    const auto effects = side_effects(ir);
    if (opens_region(ir)) {
      auto members = ankerl::unordered_dense::set<ValueID>{run[index].id};
      auto is_closed = false;
      for (usize next = index + 1; next < run.size() && !is_closed; next++) {
        if (opens_region(run[next].ir)) {
          return false;
        }

        auto is_member = false;
        visit_operands(run[next].ir, [&](ValueID operand) { is_member |= members.contains(operand); });
        if (!is_member) {
          return false;
        }

        members.insert(run[next].id);
        unit.last = next;
        is_closed = closes_region(run[next].ir);
      }

      if (!is_closed) {
        return false;
      }

      unit.kind = std::holds_alternative<ir::BeginCompute>(ir) ? ScheduleKind::Compute : ScheduleKind::Graphics;
      unit.queue = queue_of(ir);
    } else if (is_command(effects)) {
      unit.kind = ScheduleKind::Transfer;
    }

    for (auto at = unit.first; at <= unit.last; at++) {
      unit.is_host |= intersects(side_effects(run[at].ir), SideEffect::Host | SideEffect::External);
    }

    index = unit.last;
    units.push_back(std::move(unit));
  }

  return true;
}

static auto skip_run(
  std::span<Instr> run,
  std::vector<Instr>& result,
  ankerl::unordered_dense::map<ValueID, ScheduledBatch>& batches,
  u32& next_batch
) -> void {
  for (auto& node : run) {
    if (is_command(side_effects(node.ir))) {
      batches.insert_or_assign(node.id, ScheduledBatch{.index = next_batch++, .queue = queue_of(node.ir)});
    }

    result.push_back(std::move(node));
  }
}

static auto schedule_run(
  const Module& module,
  const ankerl::unordered_dense::map<ValueID, Access>& access_values,
  std::span<Instr> run,
  std::vector<Instr>& result,
  ankerl::unordered_dense::map<ValueID, ScheduledBatch>& batches,
  u32& next_batch
) -> void {
  ZoneScoped;

  if (run.empty()) {
    return;
  }

  auto units = std::vector<ScheduleUnit>{};
  if (!build_units(run, units)) {
    VIR_LOG_WARN("a pass is not contiguous in its block, keeping the order recorded");
    skip_run(run, result, batches, next_batch);
    return;
  }

  auto unit_of = ankerl::unordered_dense::map<ValueID, usize>{};
  for (usize unit_index = 0; unit_index < units.size(); unit_index++) {
    for (auto at = units[unit_index].first; at <= units[unit_index].last; at++) {
      unit_of.emplace(run[at].id, unit_index);
    }
  }

  const auto resolve = [&](ValueID id) -> Access {
    if (const auto it = access_values.find(id); it != access_values.end()) {
      return it->second;
    }

    return module.resolve_access(id);
  };

  auto uses = ankerl::unordered_dense::map<ValueID, std::vector<ScheduleUse>>{};
  auto last_host = option<usize>{};
  auto last_fence = option<usize>{};
  auto max_command_batch = option<u32>{};
  auto max_batch = 0_u32;
  for (usize unit_index = 0; unit_index < units.size(); unit_index++) {
    auto& unit = units[unit_index];
    const auto is_value = unit.kind == ScheduleKind::Value;

    for (auto at = unit.first; at <= unit.last; at++) {
      visit_operands(run[at].ir, [&](ValueID operand) {
        const auto it = unit_of.find(operand);
        if (
          it != unit_of.end() && it->second != unit_index &&
          std::ranges::find(unit.order, it->second) == unit.order.end()
        ) {
          unit.order.push_back(it->second);
        }
      });

      visit_resource_side_effects(run[at].ir, [&](const ResourceSideEffect& effect) {
        if (!is_valid(effect.resource)) {
          return;
        }

        const auto access = is_valid(effect.access_operand) ? resolve(effect.access_operand) : effect.access;
        if (access == Access::None || access == Access::Empty) {
          return;
        }

        const auto is_export = std::holds_alternative<ir::Export>(run[at].ir);
        for (const auto element : module.resource_elements(effect.resource)) {
          const auto root = module.resource_root(element);
          const auto kind = root_kind(module, root);
          if (kind == ScheduleRoot::Unknown) {
            unit.is_fence = true;
            continue;
          }

          const auto range = kind == ScheduleRoot::Buffer ? Subresource{} : module.resource_range(element);
          auto held = std::ranges::find_if(unit.accesses, [&](const ScheduleAccess& other) {
            return other.root == root && other.range == range;
          });
          if (held == unit.accesses.end()) {
            unit.accesses.push_back({.root = root, .range = range});
            held = unit.accesses.end() - 1;
          }

          held->access |= access;
          held->is_exclusive |= is_export;
        }
      });
    }

    if (unit.is_host) {
      if (last_host.has_value() && std::ranges::find(unit.order, *last_host) == unit.order.end()) {
        unit.order.push_back(*last_host);
      }

      last_host = unit_index;
    }

    auto batch = 0_u32;
    for (const auto dependency : unit.order) {
      batch = std::max(batch, units[dependency].batch);
    }

    for (auto& held : unit.accesses) {
      held.is_exclusive |= writes(held.access);
    }

    if (!is_value) {
      for (const auto& held : unit.accesses) {
        // a batch's barriers open it, so a root defined in this run (an acquired swapchain image) has to exist
        // before the batch that waits on it starts
        if (const auto defined = unit_of.find(held.root); defined != unit_of.end() && defined->second != unit_index) {
          batch = std::max(batch, units[defined->second].batch + 1);
        }

        const auto is_image = root_kind(module, held.root) == ScheduleRoot::Image;
        const auto it = uses.find(held.root);
        if (it == uses.end()) {
          continue;
        }

        for (const auto& earlier : it->second) {
          if (is_image && !earlier.range.overlaps(held.range)) {
            continue;
          }

          const auto is_split = is_image && to_image_layout(earlier.access) != to_image_layout(held.access);
          if (held.is_exclusive || earlier.is_exclusive || is_split) {
            batch = std::max(batch, units[earlier.unit].batch + 1);
          }
        }
      }

      if (unit.is_fence && max_command_batch.has_value()) {
        batch = std::max(batch, *max_command_batch + 1);
      }

      if (last_fence.has_value()) {
        batch = std::max(batch, units[*last_fence].batch + 1);
      }

      for (const auto& held : unit.accesses) {
        uses[held.root].push_back({
          .unit = unit_index,
          .range = held.range,
          .access = held.access,
          .is_exclusive = held.is_exclusive,
        });
      }

      if (unit.is_fence) {
        last_fence = unit_index;
      }

      max_command_batch = std::max(max_command_batch.value_or(0), batch);
    }

    unit.batch = batch;
    max_batch = std::max(max_batch, batch);
  }

  auto batch_units = std::vector<std::vector<usize>>(max_batch + 1);
  for (usize unit_index = 0; unit_index < units.size(); unit_index++) {
    batch_units[units[unit_index].batch].push_back(unit_index);
  }

  auto dependents = std::vector<ankerl::svector<usize, 4>>(units.size());
  auto waiting = std::vector<usize>(units.size(), 0);
  for (usize unit_index = 0; unit_index < units.size(); unit_index++) {
    for (const auto dependency : units[unit_index].order) {
      if (units[dependency].batch == units[unit_index].batch) {
        dependents[dependency].push_back(unit_index);
        waiting[unit_index] += 1;
      }
    }
  }

  auto ready = std::vector<usize>{};
  // carried across batches so a batch opens with the kind and queue the previous one ended on
  auto last_kind = ScheduleKind::Value;
  auto last_queue = DomainFlag::Graphics;
  for (usize batch = 0; batch <= max_batch; batch++) {
    ready.clear();
    for (const auto unit_index : batch_units[batch]) {
      if (waiting[unit_index] == 0) {
        ready.push_back(unit_index);
      }
    }

    while (!ready.empty()) {
      // ready stays sorted by body order, so the first match is the earliest one
      auto pick = ready.end();
      for (auto it = ready.begin(); it != ready.end() && pick == ready.end(); ++it) {
        if (units[*it].kind == ScheduleKind::Value) {
          pick = it;
        }
      }

      for (auto it = ready.begin(); it != ready.end() && pick == ready.end(); ++it) {
        if (units[*it].kind == last_kind && units[*it].queue == last_queue) {
          pick = it;
        }
      }

      // a queue's units stay together so each queue's batch opens with one run of barriers
      for (auto it = ready.begin(); it != ready.end() && pick == ready.end(); ++it) {
        if (units[*it].queue == last_queue) {
          pick = it;
        }
      }

      // async work is recorded first so its submission splits off before graphics waits on it
      for (auto it = ready.begin(); it != ready.end() && pick == ready.end(); ++it) {
        if (units[*it].queue != DomainFlag::Graphics) {
          pick = it;
        }
      }

      if (pick == ready.end()) {
        pick = ready.begin();
      }

      const auto unit_index = *pick;
      ready.erase(pick);
      const auto& unit = units[unit_index];
      if (unit.kind != ScheduleKind::Value) {
        last_kind = unit.kind;
        last_queue = unit.queue;
        batches.insert_or_assign(
          run[unit.first].id,
          ScheduledBatch{.index = next_batch + static_cast<u32>(batch), .queue = unit.queue}
        );
      }

      for (auto at = unit.first; at <= unit.last; at++) {
        result.push_back(std::move(run[at]));
      }

      for (const auto dependent : dependents[unit_index]) {
        waiting[dependent] -= 1;
        if (waiting[dependent] == 0) {
          ready.insert(std::ranges::upper_bound(ready, dependent), dependent);
        }
      }
    }
  }

  next_batch += max_batch + 1;
}

auto Module::schedule_passes(
  this const Module& self, std::vector<Instr> nodes, ankerl::unordered_dense::map<ValueID, ScheduledBatch>& batches
) -> std::vector<Instr> {
  ZoneScoped;

  auto access_values = ankerl::unordered_dense::map<ValueID, Access>{};
  for (const auto& node : nodes) {
    if (
      const auto* constant = std::get_if<ir::Constant>(&node.ir);
      constant && constant->kind == ir::Constant::Kind::Access
    ) {
      access_values.emplace(node.id, constant->as_access());
    }
  }

  auto result = std::vector<Instr>{};
  result.reserve(nodes.size());
  auto next_batch = 0_u32;
  auto run_begin = 0_sz;
  const auto span = std::span<Instr>(nodes);
  for (usize index = 0; index < nodes.size(); index++) {
    if (!is_pinned(nodes[index].ir)) {
      continue;
    }

    schedule_run(self, access_values, span.subspan(run_begin, index - run_begin), result, batches, next_batch);
    result.push_back(std::move(nodes[index]));
    run_begin = index + 1;
  }

  schedule_run(self, access_values, span.subspan(run_begin), result, batches, next_batch);
  return result;
}
} // namespace vir
