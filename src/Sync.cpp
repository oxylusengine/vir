#include <array>
#include <bit>
#include <cstddef>
#include <tracy/Tracy.hpp>

#include "vir/Log.hpp"
#include "vir/Module.hpp"

namespace vir {
// a state resting at MemoryRead made earlier writes visible to every kind of read
static auto covers(Access held, Access wanted) -> bool {
  return contains(held, wanted) || (contains(held, Access::MemoryRead) && !writes(wanted));
}

struct ImageState {
  VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
  ValueID last_access = ValueID::Invalid;
  Access access = Access::Empty;
  // the barrier that moved a read-only state here, later reads in its block widen it instead of
  // waiting again
  ValueID opened_by = ValueID::Invalid;
  // the queues whose accesses later work waits on, more than one only where branches joined
  DomainFlag owner = DomainFlag::None;
  // reads on other queues that waited on the owner instead of taking the contents over, by queue index. a write
  // or layout change waits on them, the owner's own reads do not
  std::array<Access, 3> shared = {};

  auto is_same(this const ImageState& self, const ImageState& other) -> bool {
    return self.layout == other.layout && self.last_access == other.last_access && self.access == other.access &&
           self.owner == other.owner && self.shared == other.shared;
  }
};

// the states the parts of one image are in, as rectangles of mips and layers that never overlap
struct ImageSegment {
  Subresource range = {};
  ImageState state = {};
};

using ImageStates = ankerl::unordered_dense::map<ValueID, std::vector<ImageSegment>>;

struct BufferState {
  ValueID last_access = ValueID::Invalid;
  Access access = Access::Empty;
  ValueID opened_by = ValueID::Invalid;
  DomainFlag owner = DomainFlag::None;
  std::array<Access, 3> shared = {};
};

static auto is_single(DomainFlag domains) -> bool { return std::popcount(std::to_underlying(domains)) == 1; }

static auto sharers_of(const std::array<Access, 3>& shared) -> DomainFlag {
  auto result = DomainFlag::None;
  for (const auto domain : {DomainFlag::Graphics, DomainFlag::Compute, DomainFlag::Transfer}) {
    if (shared[queue_index(domain)] != Access::Empty) {
      result |= domain;
    }
  }

  return result;
}

template <typename F>
static auto for_each_domain(DomainFlag domains, F&& visit) -> void {
  for (const auto domain : {DomainFlag::Graphics, DomainFlag::Compute, DomainFlag::Transfer}) {
    if (intersects(domains, domain)) {
      visit(domain);
    }
  }
}

using BufferStates = ankerl::unordered_dense::map<ValueID, BufferState>;

static auto make_range(u64 base_level, u64 level_end, u64 base_layer, u64 layer_end) -> Subresource {
  return {
    .base_level = static_cast<u32>(base_level),
    .level_count = level_end == REMAINING ? REMAINING : static_cast<u32>(level_end - base_level),
    .base_layer = static_cast<u32>(base_layer),
    .layer_count = layer_end == REMAINING ? REMAINING : static_cast<u32>(layer_end - base_layer),
  };
}

// cuts `segment` along `cut` so every piece lies either wholly inside it or wholly outside
static auto split(const ImageSegment& segment, const Subresource& cut, std::vector<ImageSegment>& out) -> void {
  const auto& range = segment.range;
  if (!range.overlaps(cut) || cut.contains(range)) {
    out.push_back(segment);
    return;
  }

  const auto inner = range.intersect(cut);
  const u64 level_end = range.level_end();
  const u64 inner_level_end = inner.level_end();
  if (inner.base_level > range.base_level) {
    out.push_back({make_range(range.base_level, inner.base_level, range.base_layer, range.layer_end()), segment.state});
  }

  if (inner_level_end < level_end) {
    out.push_back({make_range(inner_level_end, level_end, range.base_layer, range.layer_end()), segment.state});
  }

  if (inner.base_layer > range.base_layer) {
    out.push_back({make_range(inner.base_level, inner_level_end, range.base_layer, inner.base_layer), segment.state});
  }

  if (inner.layer_end() < range.layer_end()) {
    out.push_back({make_range(inner.base_level, inner_level_end, inner.layer_end(), range.layer_end()), segment.state});
  }

  out.push_back({inner, segment.state});
}

// merges neighbours left in the same state, so whole-image accesses go back to one barrier
static auto coalesce(std::vector<ImageSegment>& segments) -> void {
  auto is_merged = true;
  while (is_merged) {
    is_merged = false;
    for (usize i = 0; i < segments.size() && !is_merged; i++) {
      for (usize j = i + 1; j < segments.size() && !is_merged; j++) {
        auto& a = segments[i].range;
        const auto& b = segments[j].range;
        if (!segments[i].state.is_same(segments[j].state)) {
          continue;
        }

        const auto same_layers = a.base_layer == b.base_layer && a.layer_count == b.layer_count;
        const auto same_levels = a.base_level == b.base_level && a.level_count == b.level_count;
        if (same_layers && a.level_end() == b.base_level) {
          a = make_range(a.base_level, b.level_end(), a.base_layer, a.layer_end());
        } else if (same_layers && b.level_end() == a.base_level) {
          a = make_range(b.base_level, a.level_end(), a.base_layer, a.layer_end());
        } else if (same_levels && a.layer_end() == b.base_layer) {
          a = make_range(a.base_level, a.level_end(), a.base_layer, b.layer_end());
        } else if (same_levels && b.layer_end() == a.base_layer) {
          a = make_range(a.base_level, a.level_end(), b.base_layer, a.layer_end());
        } else {
          continue;
        }

        if (segments[i].state.opened_by != segments[j].state.opened_by) {
          segments[i].state.opened_by = ValueID::Invalid;
        }

        segments.erase(segments.begin() + static_cast<std::ptrdiff_t>(j));
        is_merged = true;
      }
    }
  }
}

struct Construct {
  LabelID merge = LabelID::Invalid;
  ImageStates entry_images = {};
  BufferStates entry_buffers = {};
  struct Arm {
    usize at = 0;
    ImageStates images = {};
    BufferStates buffers = {};
  };
  std::vector<Arm> arms = {};
};

struct SyncState {
  const Module* module = nullptr;
  std::vector<Instr>* result = nullptr;
  u32* next_id = nullptr;
  const QueueTopology* topology = nullptr;
  DomainFlag queue = DomainFlag::Graphics;
  ImageStates images = {};
  BufferStates buffers = {};
  ValueID no_access = ValueID::Invalid;
  ValueID host_write = ValueID::Invalid;
  ankerl::unordered_dense::map<Access, ValueID> read_accesses = {};
  ankerl::unordered_dense::map<ValueID, Access> access_values = {};
  std::vector<std::tuple<Access, Access, ValueID>> emitted_memory = {};
  // a batch opens with ownership releases on the queues it takes resources from, then the wait on those
  // queues, then its own barriers, so a release is always recorded before the signal that hands it over
  usize release_at = 0;
  usize sync_at = 0;
  usize insert_at = 0;
  ValueID pending_sync = ValueID::Invalid;
  // transient images that pass between queue families, created shared instead of transferred
  ankerl::unordered_dense::set<ValueID> concurrent = {};
  bool is_failed = false;
  // an export sits at the end of the frame, widening an early barrier with it would make everything after that
  // barrier wait
  bool is_exporting = false;
  // a join cannot tell which arm's readers waited on the owner, so reads share a state only outside selections
  bool is_sharing = true;

  auto open_at(this SyncState& self, usize at) -> void {
    self.release_at = at;
    self.sync_at = at;
    self.insert_at = at;
    self.pending_sync = ValueID::Invalid;
  }

  auto place(this SyncState& self, Instr instr) -> void {
    self.result->insert(self.result->begin() + static_cast<std::ptrdiff_t>(self.insert_at), std::move(instr));
    self.insert_at += 1;
  }

  auto place_release(this SyncState& self, Instr instr) -> void {
    self.result->insert(self.result->begin() + static_cast<std::ptrdiff_t>(self.release_at), std::move(instr));
    self.release_at += 1;
    self.sync_at += 1;
    self.insert_at += 1;
  }

  auto place_sync(this SyncState& self, Instr instr) -> void {
    self.result->insert(self.result->begin() + static_cast<std::ptrdiff_t>(self.sync_at), std::move(instr));
    self.sync_at += 1;
    self.insert_at += 1;
  }

  auto find(this SyncState& self, ValueID id) -> Instr* {
    for (auto it = self.result->rbegin(); it != self.result->rend(); ++it) {
      if (it->id == id) {
        return &*it;
      }
    }

    return nullptr;
  }

  auto alloc(this SyncState& self) -> ValueID {
    VIR_ASSERT(*self.next_id != ~0_u32, "exhausted valid value ids");
    return static_cast<ValueID>((*self.next_id)++);
  }

  auto emit_access(this SyncState& self, Access access) -> ValueID {
    const auto id = self.alloc();
    self.place({.id = id, .ir = ir::Constant::from_access(access)});
    self.access_values.emplace(id, access);
    return id;
  }

  // a read is shared between every barrier that waits on it, a write always gets a constant of
  // its own so it stays a barrier point
  auto read_access(this SyncState& self, Access access) -> ValueID {
    if (const auto it = self.read_accesses.find(access); it != self.read_accesses.end()) {
      return it->second;
    }

    const auto id = self.emit_access(access);
    self.read_accesses.emplace(access, id);
    return id;
  }

  auto access_id(this SyncState& self, Access access) -> ValueID {
    return writes(access) ? self.emit_access(access) : self.read_access(access);
  }

  auto host_write_id(this SyncState& self) -> ValueID {
    if (!is_valid(self.host_write)) {
      self.host_write = self.emit_access(Access::HostWrite);
    }

    return self.host_write;
  }

  // what a resource rests at until the module touches it, a resource the graph allocates for this
  // run rests at nothing since there is no earlier use to wait for
  auto resting_access(this SyncState& self, Access access) -> ValueID {
    if (access == Access::None) {
      return self.no_access;
    }

    if (access == Access::HostWrite) {
      return self.host_write_id();
    }

    return self.access_id(access);
  }

  auto undefined(this const SyncState& self) -> ImageState {
    return {.layout = VK_IMAGE_LAYOUT_UNDEFINED, .last_access = self.no_access, .access = Access::None};
  }

  auto emit_image_barrier(
    this SyncState& self,
    const ImageState& from,
    ValueID dst_access,
    VkImageLayout new_layout,
    ValueID root,
    const Subresource& range
  ) -> ValueID {
    const auto id = self.alloc();
    self.place({
      .id = id,
      .ir = ir::ImageBarrier{
        .src_access = from.last_access,
        .dst_access = dst_access,
        .old_layout = from.layout,
        .new_layout = new_layout,
        .value = root,
        .range = range,
        .domain = self.queue,
      },
    });
    return id;
  }

  auto emit_memory_barrier(this SyncState& self, const BufferState& from, const BufferState& to) -> ValueID {
    for (const auto& [src, dst, id] : self.emitted_memory) {
      if (src == from.access && dst == to.access) {
        return id;
      }
    }

    const auto id = self.alloc();
    self.emitted_memory.emplace_back(from.access, to.access, id);
    self.place({
      .id = id,
      .ir = ir::MemoryBarrier{.src_access = from.last_access, .dst_access = to.last_access, .domain = self.queue},
    });
    return id;
  }

  // lets a barrier already in the block also make its writes visible to `access`, which only a barrier
  // recorded on this queue can
  auto widen(this SyncState& self, ValueID barrier, Access access) -> bool {
    auto* held = self.find(barrier);
    VIR_ASSERT(held != nullptr, "the barrier to widen is gone");
    return std::visit(
      [&](auto& node) -> bool {
        using T = std::decay_t<decltype(node)>;
        if constexpr (std::is_same_v<T, ir::ImageBarrier> || std::is_same_v<T, ir::MemoryBarrier>) {
          if (node.domain != self.queue) {
            return false;
          }

          const auto waited = self.access_values.find(node.dst_access);
          VIR_ASSERT(waited != self.access_values.end(), "a barrier waits on an access sync did not see");
          node.dst_access = self.read_access(waited->second | access);
          return true;
        }

        return false;
      },
      held->ir
    );
  }

  auto family(this const SyncState& self, DomainFlag domain) -> u32 { return self.topology->family(domain); }

  auto crosses_family(this const SyncState& self, DomainFlag others) -> bool {
    auto is_crossing = false;
    for_each_domain(others, [&](DomainFlag domain) { is_crossing |= self.family(domain) != self.family(self.queue); });
    return is_crossing;
  }

  // images the graph does not create keep their sharing mode, so moving their contents between
  // families takes an ownership transfer
  auto is_exclusive(this const SyncState& self, ValueID root) -> bool {
    if (const auto* image = std::get_if<ir::ConstructImage>(&self.module->get(root))) {
      return !image->image.is_null() || std::ranges::contains(self.module->variable_ids, root);
    }

    return true;
  }

  // a read on another queue can leave an image with its owner unless moving it between families takes an ownership
  // transfer
  auto is_shareable(this const SyncState& self, ValueID root, DomainFlag owner) -> bool {
    return self.is_sharing && is_single(owner) && (!self.is_exclusive(root) || !self.crosses_family(owner));
  }

  // the batch waits on the queues `others` last used a resource on before it touches it at `access`
  auto queue_sync(this SyncState& self, DomainFlag others, Access access) -> void {
    if (is_valid(self.pending_sync)) {
      auto& held = std::get<ir::QueueSync>(self.find(self.pending_sync)->ir);
      held.src |= others;
      held.dst_access = self.read_access(self.access_values.at(held.dst_access) | access);
      return;
    }

    const auto id = self.alloc();
    self.place_sync({
      .id = id,
      .ir = ir::QueueSync{.src = others, .dst = self.queue, .dst_access = self.read_access(access)},
    });
    self.pending_sync = id;
  }

  // takes over an image range other queues used last, the queue wait orders this queue after them and makes
  // their writes visible, so only a layout change or ownership transfer is left to record here
  auto cross(
    this SyncState& self,
    ValueID root,
    const Subresource& range,
    const ImageState& state,
    DomainFlag others,
    ValueID access_id,
    Access access,
    VkImageLayout new_layout
  ) -> ImageState {
    const auto is_crossing = self.crosses_family(others);
    const auto is_exclusive = self.is_exclusive(root);
    const auto is_transfer = is_crossing && is_exclusive && state.layout != VK_IMAGE_LAYOUT_UNDEFINED;
    if (is_transfer && !is_single(others)) {
      VIR_LOG_ERROR(
        "%{} may be owned by any of {} where it is used on {}, the ownership transfer needs one source queue",
        std::to_underlying(root),
        to_string(others),
        to_string(self.queue)
      );
      self.is_failed = true;
    }

    if (is_crossing && !is_exclusive) {
      self.concurrent.insert(root);
    }

    self.queue_sync(others, access);
    // a join or a shared read can leave this queue's own accesses in the state too, which the queue wait does not
    // order
    const auto held = state.shared[queue_index(self.queue)];
    const auto is_own = intersects(state.owner, self.queue) || held != Access::Empty;
    const auto own = (intersects(state.owner, self.queue) ? state.access : Access::Empty) | held | access;
    auto opened_by = ValueID::Invalid;
    if (is_transfer) {
      self.place_release({
        .id = self.alloc(),
        .ir = ir::ImageBarrier{
          .src_access = state.last_access,
          .dst_access = self.no_access,
          .old_layout = state.layout,
          .new_layout = new_layout,
          .value = root,
          .range = range,
          .domain = others,
          .src_owner = others,
          .dst_owner = self.queue,
        },
      });
      opened_by = self.alloc();
      self.place({
        .id = opened_by,
        .ir = ir::ImageBarrier{
          .src_access = is_own ? self.access_id(own) : access_id,
          .dst_access = access_id,
          .old_layout = state.layout,
          .new_layout = new_layout,
          .value = root,
          .range = range,
          .domain = self.queue,
          .src_owner = others,
          .dst_owner = self.queue,
        },
      });
    } else if (state.layout != new_layout || is_own) {
      const auto source = is_own ? self.access_id(own) : access_id;
      opened_by = self.emit_image_barrier(
        {.layout = state.layout, .last_access = source},
        access_id,
        new_layout,
        root,
        range
      );
    }

    return {
      .layout = new_layout,
      .last_access = access_id,
      .access = access,
      .opened_by = opened_by,
      .owner = self.queue,
    };
  }

  // a read on a queue that does not own an image waits on the owner and leaves the contents with it, so the
  // owner's later reads run alongside this one instead of waiting on it
  auto share(
    this SyncState& self,
    ValueID root,
    const Subresource& range,
    ImageState& state,
    ValueID access_id,
    Access access,
    VkImageLayout new_layout
  ) -> bool {
    const auto reader = queue_index(self.queue);
    if (state.layout == new_layout) {
      const auto held = state.shared[reader];
      if (held == Access::Empty) {
        self.queue_sync(state.owner, access);
      } else if (!covers(held, access)) {
        self.emit_image_barrier(
          {.layout = state.layout, .last_access = self.read_access(held)},
          access_id,
          new_layout,
          root,
          range
        );
      }
    } else {
      // the owner moves the layout ahead of its signal, only graphics has the stages of every reader
      const auto is_movable = state.owner == DomainFlag::Graphics && state.layout != VK_IMAGE_LAYOUT_UNDEFINED &&
                              is_empty(sharers_of(state.shared)) && !self.is_exporting;
      if (!is_movable) {
        return false;
      }

      const auto opened_by = self.alloc();
      self.place_release({
        .id = opened_by,
        .ir = ir::ImageBarrier{
          .src_access = state.last_access,
          .dst_access = access_id,
          .old_layout = state.layout,
          .new_layout = new_layout,
          .value = root,
          .range = range,
          .domain = state.owner,
        },
      });
      self.queue_sync(state.owner, access);
      state = {
        .layout = new_layout,
        .last_access = access_id,
        .access = access,
        .opened_by = opened_by,
        .owner = state.owner,
      };
    }

    if (self.crosses_family(state.owner)) {
      self.concurrent.insert(root);
    }

    state.shared[reader] |= access;
    return true;
  }

  // a branch's arms are reconciled on one queue each, so the owner waits on the other queues' reads of what a
  // selection touches before it opens
  auto settle(this SyncState& self, const ankerl::unordered_dense::set<ValueID>& roots) -> void {
    auto pending = std::array<DomainFlag, 3>{};
    const auto take = [&](DomainFlag owner, std::array<Access, 3>& shared) {
      const auto readers = difference(sharers_of(shared), owner);
      if (!is_empty(readers) && is_single(owner)) {
        pending[queue_index(owner)] |= readers;
      }

      shared = {};
    };
    for (const auto root : roots) {
      if (const auto it = self.images.find(root); it != self.images.end()) {
        for (auto& segment : it->second) {
          take(segment.state.owner, segment.state.shared);
        }
      }

      if (const auto it = self.buffers.find(root); it != self.buffers.end()) {
        take(it->second.owner, it->second.shared);
      }
    }

    const auto queue = self.queue;
    for (const auto domain : {DomainFlag::Graphics, DomainFlag::Compute, DomainFlag::Transfer}) {
      if (is_empty(pending[queue_index(domain)])) {
        continue;
      }

      self.queue = domain;
      self.open_at(self.result->size());
      self.queue_sync(pending[queue_index(domain)], Access::MemoryRead);
    }

    self.queue = queue;
    self.open_at(self.result->size());
  }

  // a barrier in an earlier block does not cover every way into the next one
  auto forget_openers(this SyncState& self) -> void {
    for (auto& [root, segments] : self.images) {
      for (auto& segment : segments) {
        segment.state.opened_by = ValueID::Invalid;
      }
    }

    for (auto& [root, state] : self.buffers) {
      state.opened_by = ValueID::Invalid;
    }
  }

  // a buffer the host filled is visible to the GPU only after a barrier, and stays visible until
  // something writes it again
  auto buffer_barrier(this SyncState& self, ValueID root, Access access) -> void {
    auto last = BufferState{.last_access = self.host_write_id(), .access = Access::HostWrite};
    if (const auto it = self.buffers.find(root); it != self.buffers.end()) {
      last = it->second;
    }

    // a read on another queue waits on the owner and leaves the buffer with it
    const auto others = difference(last.owner, self.queue);
    if (!is_empty(others) && !writes(access) && self.is_sharing && is_single(last.owner)) {
      auto& held = last.shared[queue_index(self.queue)];
      if (held == Access::Empty) {
        self.queue_sync(last.owner, access);
      } else if (!covers(held, access)) {
        self.emit_memory_barrier(
          {.last_access = self.read_access(held), .access = held},
          {.last_access = self.read_access(access), .access = access}
        );
      }

      held |= access;
      self.buffers.insert_or_assign(root, last);
      return;
    }

    // buffers are shared between families, so the queue wait alone hands one over. a write also waits on every
    // queue still reading
    const auto readers = difference(sharers_of(last.shared), self.queue);
    if (!is_empty(others) || (!is_empty(readers) && writes(access))) {
      self.queue_sync(others | readers, access);
      auto next = BufferState{.last_access = self.access_id(access), .access = access, .owner = self.queue};
      const auto shared = last.shared[queue_index(self.queue)];
      if (intersects(last.owner, self.queue) || shared != Access::Empty) {
        const auto held = (intersects(last.owner, self.queue) ? last.access : Access::Empty) | shared | access;
        next.opened_by = self.emit_memory_barrier({.last_access = self.access_id(held), .access = held}, next);
      }

      self.buffers.insert_or_assign(root, next);
      return;
    }

    // reads after reads share the barrier that opened them, a write already waits on every one
    if (!writes(last.access) && !writes(access) && last.access != Access::None) {
      if (covers(last.access, access)) {
        if (is_empty(last.owner)) {
          self.buffers[root].owner = self.queue;
        }

        return;
      }

      const auto merged = last.access | access;
      auto opened_by = last.opened_by;
      if (!is_valid(opened_by) || self.is_exporting || !self.widen(opened_by, access)) {
        opened_by = self.emit_memory_barrier(last, {.last_access = self.read_access(access), .access = access});
      }

      self.buffers.insert_or_assign(
        root,
        BufferState{
          .last_access = self.read_access(merged),
          .access = merged,
          .opened_by = opened_by,
          .owner = self.queue,
          .shared = last.shared,
        }
      );
      return;
    }

    auto next = BufferState{.last_access = self.access_id(access), .access = access, .owner = self.queue};
    if (!writes(access)) {
      next.shared = last.shared;
    }

    if (last.last_access != next.last_access) {
      if (last.access != Access::None) {
        next.opened_by = self.emit_memory_barrier(last, next);
      }

      self.buffers.insert_or_assign(root, next);
    }
  }

  auto segments_of(this SyncState& self, ValueID root) -> std::vector<ImageSegment>& {
    auto it = self.images.find(root);
    if (it == self.images.end()) {
      // swapchain images arrive through the graphics queue, which holds the acquire wait
      auto state = self.undefined();
      state.owner = DomainFlag::Graphics;
      it = self.images.emplace(root, std::vector{ImageSegment{.state = state}}).first;
    }

    return it->second;
  }

  auto transition(this SyncState& self, ValueID resource, ValueID access_id, Access access, Subresource relative = {})
    -> void {
    const auto root = self.module->resource_root(resource);
    const auto viewed = self.module->resource_range(resource);
    const auto range = viewed.intersect(
      Subresource{
        .base_level = viewed.base_level + relative.base_level,
        .level_count = relative.level_count,
        .base_layer = viewed.base_layer + relative.base_layer,
        .layer_count = relative.layer_count
      }
    );
    auto& segments = self.segments_of(root);

    auto pieces = std::vector<ImageSegment>{};
    for (const auto& segment : segments) {
      split(segment, range, pieces);
    }

    const auto new_layout = to_image_layout(access);
    for (auto& piece : pieces) {
      if (!range.contains(piece.range)) {
        continue;
      }

      auto& state = piece.state;
      const auto others = difference(state.owner, self.queue);
      if (
        !is_empty(others) && !writes(access) && self.is_shareable(root, state.owner) &&
        self.share(root, piece.range, state, access_id, access, new_layout)
      ) {
        continue;
      }

      // a write or a layout change also waits on every queue still reading
      const auto readers = difference(sharers_of(state.shared), self.queue);
      if (!is_empty(others) || (!is_empty(readers) && (writes(access) || state.layout != new_layout))) {
        state = self.cross(root, piece.range, state, others | readers, access_id, access, new_layout);
        continue;
      }

      if (state.layout == new_layout && !writes(state.access) && !writes(access)) {
        if (covers(state.access, access)) {
          if (is_empty(state.owner)) {
            state.owner = self.queue;
          }

          continue;
        }

        const auto merged = state.access | access;
        auto opened_by = state.opened_by;
        const auto is_widened = is_valid(opened_by) && !self.is_exporting && self.widen(opened_by, access);
        if (!is_widened && state.access != Access::None) {
          opened_by = self.emit_image_barrier(state, access_id, new_layout, root, piece.range);
        }

        state = {
          .layout = new_layout,
          .last_access = self.read_access(merged),
          .access = merged,
          .opened_by = opened_by,
          .owner = self.queue,
          .shared = state.shared,
        };
        continue;
      }

      const auto opened_by = self.emit_image_barrier(state, access_id, new_layout, root, piece.range);
      state = {
        .layout = new_layout,
        .last_access = access_id,
        .access = access,
        .opened_by = opened_by,
        .owner = self.queue,
        .shared = writes(access) ? std::array<Access, 3>{} : state.shared,
      };
    }

    coalesce(pieces);
    segments = std::move(pieces);
  }

  // the load op overwrites the contents, but the last writer is still waited on
  auto discard(this SyncState& self, ValueID resource) -> void {
    const auto root = self.module->resource_root(resource);
    const auto range = self.module->resource_range(resource);
    auto& segments = self.segments_of(root);
    auto pieces = std::vector<ImageSegment>{};
    for (const auto& segment : segments) {
      split(segment, range, pieces);
    }

    for (auto& piece : pieces) {
      if (range.contains(piece.range)) {
        piece.state.layout = VK_IMAGE_LAYOUT_UNDEFINED;
      }
    }

    coalesce(pieces);
    segments = std::move(pieces);
  }

  auto layout_of(this SyncState& self, ValueID resource) -> VkImageLayout {
    const auto root = self.module->resource_root(resource);
    const auto range = self.module->resource_range(resource);
    for (const auto& segment : self.segments_of(root)) {
      if (segment.range.overlaps(range)) {
        return segment.state.layout;
      }
    }

    return VK_IMAGE_LAYOUT_UNDEFINED;
  }
};

// a selection leaves a resource in one of two states, so every arm but the first is brought into
// agreement with the first before control joins
// both ways hold reads made visible by one barrier ahead of the selection, which already covers each of them
template <typename State>
static auto is_shared_read(const State& current, const State& target) -> bool {
  if constexpr (requires { current.layout; }) {
    if (current.layout != target.layout) {
      return false;
    }
  }

  return !writes(current.access) && !writes(target.access) && is_valid(current.opened_by) &&
         current.opened_by == target.opened_by;
}

static auto join_arms(
  SyncState& sync, Construct construct, usize predecessors, const ankerl::unordered_dense::set<ValueID>& live
) -> std::pair<ImageStates, BufferStates> {
  const auto is_join_from_arm = !construct.arms.empty() && construct.arms.size() == predecessors;
  auto join_images = is_join_from_arm ? construct.arms.front().images : construct.entry_images;
  auto join_buffers = is_join_from_arm ? construct.arms.front().buffers : construct.entry_buffers;

  auto images = std::vector<std::pair<ValueID, std::vector<ImageSegment>*>>{};
  for (auto& [root, segments] : join_images) {
    if (live.contains(root)) {
      images.emplace_back(root, &segments);
    }
  }

  std::ranges::sort(images, {}, [](const auto& entry) { return std::to_underlying(entry.first); });
  auto buffers = std::vector<std::pair<ValueID, BufferState*>>{};
  for (auto& [root, state] : join_buffers) {
    if (live.contains(root)) {
      buffers.emplace_back(root, &state);
    }
  }

  std::ranges::sort(buffers, {}, [](const auto& entry) { return std::to_underlying(entry.first); });

  // an arm's state is brought into agreement on the queue that left it there
  const auto patch_queue = [&](ValueID root, DomainFlag owner) -> DomainFlag {
    if (is_empty(owner)) {
      return DomainFlag::Graphics;
    }

    if (!is_single(owner)) {
      VIR_LOG_ERROR(
        "%{} leaves a branch with work from {} pending, which no single queue can reconcile",
        std::to_underlying(root),
        to_string(owner)
      );
      sync.is_failed = true;
      return DomainFlag::Graphics;
    }

    return owner;
  };

  // an insertion shifts everything after it, so arms are patched back to front
  const auto first_to_patch = is_join_from_arm ? 1_sz : 0_sz;
  for (auto arm_index = construct.arms.size(); arm_index > first_to_patch; arm_index--) {
    auto& arm = construct.arms[arm_index - 1];
    auto barriers = std::vector<Instr>{};
    auto patch = SyncState{.module = sync.module, .result = &barriers, .next_id = sync.next_id};

    for (const auto& [root, targets] : images) {
      auto current = std::vector<ImageSegment>{ImageSegment{.state = sync.undefined()}};
      if (const auto it = arm.images.find(root); it != arm.images.end()) {
        current = it->second;
      } else if (const auto entry = construct.entry_images.find(root); entry != construct.entry_images.end()) {
        current = entry->second;
      }

      for (auto& target : *targets) {
        for (const auto& segment : current) {
          if (!segment.range.overlaps(target.range)) {
            continue;
          }

          if (segment.state.layout == target.state.layout && segment.state.access == target.state.access) {
            continue;
          }

          if (is_shared_read(segment.state, target.state) && segment.range == target.range) {
            target.state.access |= segment.state.access;
            target.state.last_access = sync.read_access(target.state.access);
            continue;
          }

          patch.queue = patch_queue(root, segment.state.owner);
          patch.emit_image_barrier(
            segment.state,
            target.state.last_access,
            target.state.layout,
            root,
            segment.range.intersect(target.range)
          );
        }
      }
    }

    auto emitted = std::vector<std::tuple<Access, Access, DomainFlag>>{};
    for (const auto& [root, joined] : buffers) {
      auto& target = *joined;
      auto current = BufferState{.last_access = sync.no_access, .access = Access::None};
      if (const auto it = arm.buffers.find(root); it != arm.buffers.end()) {
        current = it->second;
      }

      if (current.access == target.access || current.access == Access::None) {
        continue;
      }

      if (is_shared_read(current, target)) {
        target.access |= current.access;
        target.last_access = sync.read_access(target.access);
        continue;
      }

      const auto domain = patch_queue(root, current.owner);
      if (std::ranges::find(emitted, std::tuple{current.access, target.access, domain}) != emitted.end()) {
        continue;
      }

      emitted.emplace_back(current.access, target.access, domain);
      barriers.push_back({
        .id = patch.alloc(),
        .ir = ir::MemoryBarrier{.src_access = current.last_access, .dst_access = target.last_access, .domain = domain},
      });
    }

    sync.result->insert(
      sync.result->begin() + static_cast<std::ptrdiff_t>(arm.at),
      std::make_move_iterator(barriers.begin()),
      std::make_move_iterator(barriers.end())
    );
  }

  // which way in was taken is only known when the program runs, so later work waits on every queue one used
  const auto ways_in = [&](auto member, const auto& entry_states, ValueID root, auto visit) {
    const auto entry = entry_states.find(root);
    for (const auto& arm : construct.arms) {
      if (const auto it = (arm.*member).find(root); it != (arm.*member).end()) {
        visit(it->second);
      } else if (entry != entry_states.end()) {
        visit(entry->second);
      }
    }

    if (!is_join_from_arm && entry != entry_states.end()) {
      visit(entry->second);
    }
  };
  for (auto& [root, segments] : join_images) {
    for (auto& segment : segments) {
      ways_in(&Construct::Arm::images, construct.entry_images, root, [&](const std::vector<ImageSegment>& held) {
        for (const auto& other : held) {
          if (other.range.overlaps(segment.range)) {
            segment.state.owner |= other.state.owner;
          }
        }
      });

      if (is_single(segment.state.owner) || is_empty(segment.state.owner)) {
        continue;
      }

      auto is_crossing = false;
      for_each_domain(segment.state.owner, [&](DomainFlag domain) {
        is_crossing |= sync.family(domain) != sync.family(DomainFlag::Graphics);
      });
      if (!is_crossing) {
        continue;
      }

      if (!sync.is_exclusive(root)) {
        sync.concurrent.insert(root);
      } else if (segment.state.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
        VIR_LOG_ERROR(
          "%{} is owned by {} depending on the branch taken, an imported image cannot move between families there",
          std::to_underlying(root),
          to_string(segment.state.owner)
        );
        sync.is_failed = true;
      }
    }
  }

  for (auto& [root, state] : join_buffers) {
    ways_in(&Construct::Arm::buffers, construct.entry_buffers, root, [&](const BufferState& held) {
      state.owner |= held.owner;
    });
  }

  // a barrier from the header runs on every way in, one from an arm does not
  for (auto& [root, segments] : join_images) {
    const auto entry = construct.entry_images.find(root);
    for (auto& segment : segments) {
      const auto is_from_entry = entry != construct.entry_images.end() &&
                                 std::ranges::any_of(entry->second, [&](const ImageSegment& held) {
                                   return held.range == segment.range &&
                                          held.state.opened_by == segment.state.opened_by;
                                 });
      if (!is_from_entry) {
        segment.state.opened_by = ValueID::Invalid;
      }
    }
  }

  for (auto& [root, state] : join_buffers) {
    const auto entry = construct.entry_buffers.find(root);
    if (entry == construct.entry_buffers.end() || entry->second.opened_by != state.opened_by) {
      state.opened_by = ValueID::Invalid;
    }
  }

  return {std::move(join_images), std::move(join_buffers)};
}

auto Module::sync(
  this const Module& self,
  std::vector<Instr> nodes,
  u32& next_id,
  const ankerl::unordered_dense::map<ValueID, ScheduledBatch>& batches,
  const QueueTopology& topology
) -> std::expected<std::vector<Instr>, VkResult> {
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

  const auto resolve = [&](ValueID id) -> Access {
    const auto it = access_values.find(id);
    VIR_ASSERT(it != access_values.end(), "%%%u is not an access constant", std::to_underlying(id));
    return it->second;
  };

  // how many ways there are into each block, deciding whether an arm's end state can stand as the
  // join or whether control can also fall straight through
  auto predecessors = ankerl::unordered_dense::map<LabelID, usize>{};
  for (const auto& node : nodes) {
    if (const auto* branch = std::get_if<ir::Branch>(&node.ir)) {
      predecessors[branch->target] += 1;
    } else if (const auto* conditional = std::get_if<ir::BranchConditional>(&node.ir)) {
      predecessors[conditional->true_label] += 1;
      predecessors[conditional->false_label] += 1;
    }
  }

  // what each pass touches besides its declared resources: descriptor writes and vertex input,
  // all of which are synchronized once when the pass opens
  struct RegionUse {
    ValueID resource = ValueID::Invalid;
    Access access = Access::Empty;
  };
  auto region_images = ankerl::unordered_dense::map<ValueID, std::vector<RegionUse>>{};
  auto region_buffers = ankerl::unordered_dense::map<ValueID, std::vector<RegionUse>>{};
  auto open_region = option<ValueID>{};
  const auto merge_use = [&](std::vector<RegionUse>& uses, ValueID resource, Access access, bool is_image) {
    const auto root = self.resource_root(resource);
    const auto range = self.resource_range(resource);
    auto it = std::ranges::find_if(uses, [&](const RegionUse& use) {
      return self.resource_root(use.resource) == root && (!is_image || self.resource_range(use.resource) == range);
    });
    if (it != uses.end()) {
      it->access |= access;
    } else {
      uses.push_back({.resource = is_image ? resource : root, .access = access});
    }
  };

  for (const auto& node : nodes) {
    if (opens_region(node.ir)) {
      open_region = node.id;
      continue;
    }

    if (closes_region(node.ir)) {
      open_region = nullopt;
      continue;
    }

    if (!open_region.has_value()) {
      continue;
    }

    if (const auto* write = std::get_if<ir::WriteDescriptor>(&node.ir)) {
      const auto access = resolve(write->access);
      if (access == Access::None) {
        continue;
      }

      if (const auto image = write->descriptor.image_value(); image.has_value()) {
        merge_use(region_images[*open_region], *image, access, true);
      } else if (const auto buffer = write->descriptor.buffer_value(); buffer.has_value()) {
        merge_use(region_buffers[*open_region], *buffer, access, false);
      }
    } else if (const auto* vertex = std::get_if<ir::BindVertexBuffers>(&node.ir)) {
      for (const auto buffer : self.array_elements(vertex->buffers)) {
        merge_use(region_buffers[*open_region], buffer, Access::AttributeRead, false);
      }
    } else if (const auto* index = std::get_if<ir::BindIndexBuffer>(&node.ir)) {
      merge_use(region_buffers[*open_region], index->buffer, Access::IndexRead, false);
    } else if (const auto* dispatch = std::get_if<ir::Dispatch>(&node.ir)) {
      if (dispatch->size.kind == ir::DispatchSize::Kind::Indirect) {
        merge_use(region_buffers[*open_region], dispatch->size.resource, Access::IndirectRead, false);
      }
    } else if (const auto* indirect = std::get_if<ir::DrawIndirect>(&node.ir)) {
      merge_use(region_buffers[*open_region], indirect->buffer, Access::IndirectRead, false);
      if (const auto counts = indirect->count.count_buffer(); counts.has_value()) {
        merge_use(region_buffers[*open_region], *counts, Access::IndirectRead, false);
      }
    } else if (const auto* mesh = std::get_if<ir::DrawMeshTasksIndirect>(&node.ir)) {
      merge_use(region_buffers[*open_region], mesh->buffer, Access::IndirectRead, false);
      if (const auto counts = mesh->count.count_buffer(); counts.has_value()) {
        merge_use(region_buffers[*open_region], *counts, Access::IndirectRead, false);
      }
    }
  }

  // which resources are still named past each label, walked backwards so every label sees what
  // comes after it
  auto live_after = ankerl::unordered_dense::map<LabelID, ankerl::unordered_dense::set<ValueID>>{};
  {
    auto live = ankerl::unordered_dense::set<ValueID>{};
    auto uses = std::vector<ValueID>{};
    for (auto it = nodes.rbegin(); it != nodes.rend(); ++it) {
      if (const auto* label = std::get_if<ir::Label>(&it->ir)) {
        live_after.insert_or_assign(label->label, live);
      }

      uses.clear();
      self.resource_uses(it->ir, uses);
      live.insert(uses.begin(), uses.end());
    }
  }

  // what each selection touches, whose readers on other queues are settled before it opens
  auto construct_roots = ankerl::unordered_dense::map<ValueID, ankerl::unordered_dense::set<ValueID>>{};
  {
    auto open = std::vector<std::pair<ValueID, LabelID>>{};
    auto uses = std::vector<ValueID>{};
    for (const auto& node : nodes) {
      if (const auto* merge = std::get_if<ir::SelectionMerge>(&node.ir)) {
        open.emplace_back(node.id, merge->merge);
        construct_roots[node.id];
        continue;
      }

      if (
        const auto* label = std::get_if<ir::Label>(&node.ir);
        label && !open.empty() && open.back().second == label->label
      ) {
        open.pop_back();
        continue;
      }

      if (open.empty()) {
        continue;
      }

      uses.clear();
      self.resource_uses(node.ir, uses);
      visit_operands(node.ir, [&](ValueID operand) { uses.push_back(self.resource_root(operand)); });
      for (const auto& [selection, merge] : open) {
        construct_roots[selection].insert(uses.begin(), uses.end());
      }
    }
  }

  auto result = std::vector<Instr>{};
  result.reserve(nodes.size() * 2);
  auto sync = SyncState{
    .module = &self,
    .result = &result,
    .next_id = &next_id,
    .topology = &topology,
    .access_values = access_values,
  };
  sync.no_access = sync.emit_access(Access::None);

  auto constructs = std::vector<Construct>{};
  auto current_batch = option<ScheduledBatch>{};
  for (auto& node : nodes) {
    sync.emitted_memory.clear();
    sync.is_sharing = constructs.empty();
    const auto id = node.id;
    auto& ir_node = node.ir;

    if (std::holds_alternative<ir::Label>(ir_node) || std::holds_alternative<ir::Return>(ir_node)) {
      current_batch = nullopt;
      sync.queue = DomainFlag::Graphics;
    } else if (const auto it = batches.find(id); it != batches.end() && current_batch != it->second) {
      sync.open_at(result.size());
      current_batch = it->second;
      sync.queue = it->second.queue;
    }

    if (!current_batch.has_value()) {
      sync.open_at(result.size());
    }

    auto is_merge = false;
    if (const auto* merge = std::get_if<ir::SelectionMerge>(&ir_node)) {
      sync.settle(construct_roots[id]);
      constructs.push_back({.merge = merge->merge, .entry_images = sync.images, .entry_buffers = sync.buffers});
    } else if (
      const auto* branch = std::get_if<ir::Branch>(&ir_node);
      branch && !constructs.empty() && constructs.back().merge == branch->target
    ) {
      auto& construct = constructs.back();
      construct.arms.push_back({
        .at = result.size(),
        .images = std::exchange(sync.images, construct.entry_images),
        .buffers = std::exchange(sync.buffers, construct.entry_buffers),
      });
    } else if (
      const auto* label = std::get_if<ir::Label>(&ir_node);
      label && !constructs.empty() && constructs.back().merge == label->label
    ) {
      auto construct = std::move(constructs.back());
      constructs.pop_back();
      is_merge = true;
      const auto ways_in = predecessors.contains(label->label) ? predecessors[label->label] : 0;
      const auto live = live_after.contains(label->label) ? live_after[label->label]
                                                          : ankerl::unordered_dense::set<ValueID>{};
      auto [images, buffers] = join_arms(sync, std::move(construct), ways_in, live);
      sync.images = std::move(images);
      sync.buffers = std::move(buffers);
    } else if (const auto* image = std::get_if<ir::ConstructImage>(&ir_node)) {
      const auto access = resolve(image->initial_access);
      sync.images.insert_or_assign(
        id,
        std::vector{ImageSegment{
          .state = {
            .layout = image->initial_layout,
            .last_access = sync.resting_access(access),
            .access = access,
            .owner = sync.is_exclusive(id) ? DomainFlag::Graphics : DomainFlag::None,
          },
        }}
      );
    } else if (const auto* buffer = std::get_if<ir::ConstructBuffer>(&ir_node)) {
      const auto access = resolve(buffer->initial_access);
      sync.buffers.insert_or_assign(id, BufferState{.last_access = sync.resting_access(access), .access = access});
    } else if (const auto* clear = std::get_if<ir::Clear>(&ir_node)) {
      sync.transition(clear->attachment, sync.emit_access(Access::Clear), Access::Clear);
    } else if (const auto* blit = std::get_if<ir::Blit>(&ir_node)) {
      sync.transition(blit->src, sync.emit_access(Access::BlitRead), Access::BlitRead);
      sync.transition(blit->dst, sync.emit_access(Access::BlitWrite), Access::BlitWrite);
    } else if (const auto* copy = std::get_if<ir::CopyBufferToImage>(&ir_node)) {
      sync.buffer_barrier(self.resource_root(copy->buffer), Access::CopyRead);
      const auto range = copy->region.has_value() ? Subresource{
        .base_level = copy->region->mip_level, .level_count = 1, .base_layer = copy->region->base_layer,
        .layer_count = copy->region->layer_count == 0 ? REMAINING : copy->region->layer_count} : Subresource{};
      sync.transition(copy->image, sync.emit_access(Access::CopyWrite), Access::CopyWrite, range);
    } else if (const auto* readback = std::get_if<ir::CopyImageToBuffer>(&ir_node)) {
      const auto range = readback->region.has_value() ? Subresource{
        .base_level = readback->region->mip_level, .level_count = 1, .base_layer = readback->region->base_layer,
        .layer_count = readback->region->layer_count == 0 ? REMAINING : readback->region->layer_count} : Subresource{};
      sync.transition(readback->image, sync.read_access(Access::CopyRead), Access::CopyRead, range);
      sync.buffer_barrier(self.resource_root(readback->buffer), Access::CopyWrite);
    } else if (const auto* copy_buffer = std::get_if<ir::CopyBuffer>(&ir_node)) {
      sync.buffer_barrier(self.resource_root(copy_buffer->src), Access::CopyRead);
      sync.buffer_barrier(self.resource_root(copy_buffer->dst), Access::CopyWrite);
    } else if (const auto* fill = std::get_if<ir::FillBuffer>(&ir_node)) {
      sync.buffer_barrier(self.resource_root(fill->buffer), Access::Clear);
    } else if (const auto* update = std::get_if<ir::UpdateBuffer>(&ir_node)) {
      sync.buffer_barrier(self.resource_root(update->buffer), Access::Clear);
    } else if (const auto* copy_image = std::get_if<ir::CopyImage>(&ir_node)) {
      const auto layers = copy_image->region.has_value() && copy_image->region->layer_count != 0
                            ? copy_image->region->layer_count
                            : REMAINING;
      const auto src_range =
        copy_image->region.has_value()
          ? Subresource{.base_level = copy_image->region->src_mip, .level_count = 1, .base_layer = copy_image->region->src_layer, .layer_count = layers}
          : Subresource{};
      const auto dst_range =
        copy_image->region.has_value()
          ? Subresource{.base_level = copy_image->region->dst_mip, .level_count = 1, .base_layer = copy_image->region->dst_layer, .layer_count = layers}
          : Subresource{};
      sync.transition(copy_image->src, sync.read_access(Access::CopyRead), Access::CopyRead, src_range);
      sync.transition(copy_image->dst, sync.emit_access(Access::CopyWrite), Access::CopyWrite, dst_range);
    } else if (const auto* resolved = std::get_if<ir::ResolveImage>(&ir_node)) {
      const auto layers = resolved->region.has_value() && resolved->region->layer_count != 0
                            ? resolved->region->layer_count
                            : REMAINING;
      const auto src_range =
        resolved->region.has_value()
          ? Subresource{.base_level = resolved->region->src_mip, .level_count = 1, .base_layer = resolved->region->src_layer, .layer_count = layers}
          : Subresource{};
      const auto dst_range =
        resolved->region.has_value()
          ? Subresource{.base_level = resolved->region->dst_mip, .level_count = 1, .base_layer = resolved->region->dst_layer, .layer_count = layers}
          : Subresource{};
      sync.transition(resolved->src, sync.read_access(Access::ResolveRead), Access::ResolveRead, src_range);
      sync.transition(resolved->dst, sync.emit_access(Access::ResolveWrite), Access::ResolveWrite, dst_range);
    } else if (const auto* builds = std::get_if<ir::BuildAccelerationStructures>(&ir_node)) {
      for (const auto& [resource, access] : builds->resources) {
        sync.buffer_barrier(self.resource_root(resource), resolve(access));
      }
    } else if (const auto* properties = std::get_if<ir::WriteAccelerationStructureProperties>(&ir_node)) {
      sync.buffer_barrier(self.resource_root(properties->source), Access::AccelerationStructureBuildRead);
    } else if (const auto* copied = std::get_if<ir::CopyAccelerationStructure>(&ir_node)) {
      sync.buffer_barrier(self.resource_root(copied->src), Access::AccelerationStructureBuildRead);
      sync.buffer_barrier(self.resource_root(copied->dst), Access::AccelerationStructureBuildWrite);
    } else if (opens_region(ir_node)) {
      const auto& declared = std::holds_alternative<ir::BeginRendering>(ir_node)
                               ? std::get<ir::BeginRendering>(ir_node).attachments
                               : std::get<ir::BeginCompute>(ir_node).attachments;
      if (const auto* rendering = std::get_if<ir::BeginRendering>(&ir_node)) {
        for (const auto& [cleared, color] : rendering->clears) {
          sync.discard(cleared);
        }
      }

      // descriptor images and declared images over the same range are moved to the state their
      // combined access needs in one transition
      auto image_uses = region_images.contains(id) ? region_images[id] : std::vector<RegionUse>{};
      auto buffer_uses = std::vector<RegionUse>{};
      for (const auto& [resource, access_id] : declared) {
        const auto access = resolve(access_id);
        for (const auto element : self.resource_elements(resource)) {
          if (self.is_buffer(element)) {
            buffer_uses.push_back({.resource = self.resource_root(element), .access = access});
          } else {
            merge_use(image_uses, element, access, true);
          }
        }
      }

      for (const auto& use : image_uses) {
        sync.transition(use.resource, sync.access_id(use.access), use.access);
      }

      for (const auto& use : buffer_uses) {
        sync.buffer_barrier(use.resource, use.access);
      }

      if (region_buffers.contains(id)) {
        for (const auto& use : region_buffers[id]) {
          sync.buffer_barrier(use.resource, use.access);
        }
      }
    } else if (auto* write = std::get_if<ir::WriteDescriptor>(&ir_node)) {
      if (const auto written = write->descriptor.image_value(); written.has_value()) {
        write->image_layout = sync.layout_of(*written);
      }
    } else if (const auto* dispatch = std::get_if<ir::Dispatch>(&ir_node)) {
      if (dispatch->size.kind == ir::DispatchSize::Kind::Indirect) {
        sync.buffer_barrier(self.resource_root(dispatch->size.resource), Access::IndirectRead);
      }
    } else if (const auto* indirect = std::get_if<ir::DrawIndirect>(&ir_node)) {
      sync.buffer_barrier(self.resource_root(indirect->buffer), Access::IndirectRead);
      if (const auto counts = indirect->count.count_buffer(); counts.has_value()) {
        sync.buffer_barrier(self.resource_root(*counts), Access::IndirectRead);
      }
    } else if (const auto* mesh = std::get_if<ir::DrawMeshTasksIndirect>(&ir_node)) {
      sync.buffer_barrier(self.resource_root(mesh->buffer), Access::IndirectRead);
      if (const auto counts = mesh->count.count_buffer(); counts.has_value()) {
        sync.buffer_barrier(self.resource_root(*counts), Access::IndirectRead);
      }
    } else if (const auto* exported = std::get_if<ir::Export>(&ir_node)) {
      const auto access = resolve(exported->access);
      sync.is_exporting = true;
      for (const auto element : self.resource_elements(exported->resource)) {
        if (self.is_buffer(element)) {
          sync.buffer_barrier(self.resource_root(element), access);
        } else {
          sync.transition(element, exported->access, access);
        }
      }

      sync.is_exporting = false;
    } else if (std::holds_alternative<ir::Return>(ir_node)) {
      // imported images rest with the graphics family between runs
      for (auto& [root, segments] : sync.images) {
        if (!sync.is_exclusive(root)) {
          continue;
        }

        for (auto& segment : segments) {
          const auto others = difference(segment.state.owner, DomainFlag::Graphics);
          if (is_empty(others) || segment.state.layout == VK_IMAGE_LAYOUT_UNDEFINED || !sync.crosses_family(others)) {
            continue;
          }

          const auto& state = segment.state;
          segment.state = sync.cross(root, segment.range, state, others, state.last_access, state.access, state.layout);
        }
      }
    }

    // an arm starts from its header's state, whose barriers run on every way into it, only a join can bring
    // states from barriers that did not
    if (const auto* label = std::get_if<ir::Label>(&ir_node); label && !is_merge && predecessors[label->label] > 1) {
      sync.forget_openers();
    }

    result.push_back(std::move(node));
  }

  if (sync.is_failed) {
    return std::unexpected(VK_ERROR_INITIALIZATION_FAILED);
  }

  for (auto& node : result) {
    if (auto* image = std::get_if<ir::ConstructImage>(&node.ir); image && sync.concurrent.contains(node.id)) {
      image->is_concurrent = true;
    }
  }

  return result;
}
} // namespace vir
