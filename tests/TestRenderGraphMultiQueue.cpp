#include <algorithm>
#include <memory>
#include <vector>

#include "RenderGraphTest.hpp"
#include "vir/RenderGraph.hpp"

namespace vir::tests {
static auto same_family_topology() -> QueueTopology {
  auto topology = QueueTopology{};
  topology.slots[queue_index(DomainFlag::Graphics)] = {.id = static_cast<QueueID>(0), .family = 0};
  topology.slots[queue_index(DomainFlag::Compute)] = {.id = static_cast<QueueID>(1), .family = 0};
  return topology;
}

static auto fake_image(u64 handle) -> Image {
  return Image::imported(reinterpret_cast<VkImage>(handle), FORMAT, {WIDTH, HEIGHT, 1}, vir::Samples::e1);
}

static auto import_general(Module& module, u64 handle) -> ValueID {
  auto attachment = ImageAttachment::from_image(fake_image(handle), VK_IMAGE_LAYOUT_GENERAL);
  attachment.image_view = reinterpret_cast<VkImageView>(handle + 100);
  return module.import_attachment(attachment, Access::ComputeRW);
}

static auto write_on(Module& module, ValueID resource, DomainFlag domain, Access access = Access::ComputeWrite)
  -> ValueID {
  return module.begin_compute({{resource, access}})
    .with_domain(domain)
    .bind_compute_pipeline(pipeline(0))
    .dispatch(1_u32, 1_u32, 1_u32)
    .end_compute()[0];
}

static auto draw_to(Module& module, ValueID image, Access access) -> ValueID {
  return module.begin_rendering({{image, access}})
    .bind_graphics_pipeline(pipeline(3))
    .draw(3_u32, 1_u32)
    .end_rendering()[0];
}

static auto round_trip(Module& module) -> ValueID {
  const auto image = module.transient_image(transient_info());
  const auto drawn = draw_to(module, image, Access::ColorWrite);
  const auto computed = write_on(module, drawn, DomainFlag::Compute, Access::ComputeSampled);
  return draw_to(module, computed, Access::ColorRW);
}

static auto queue_syncs(const Program& program) -> std::vector<std::pair<usize, ir::QueueSync>> {
  auto syncs = std::vector<std::pair<usize, ir::QueueSync>>{};
  for (usize index = 0; index < program.instructions.size(); index++) {
    if (const auto* sync = std::get_if<ir::QueueSync>(&program.instructions[index].ir)) {
      syncs.emplace_back(index, *sync);
    }
  }

  return syncs;
}

template <typename T>
static auto positions_of(const Program& program) -> std::vector<usize> {
  auto positions = std::vector<usize>{};
  for (usize index = 0; index < program.instructions.size(); index++) {
    if (std::holds_alternative<T>(program.instructions[index].ir)) {
      positions.push_back(index);
    }
  }

  return positions;
}

static auto image_barrier_entries(const Program& program) -> std::vector<std::pair<usize, ir::ImageBarrier>> {
  auto barriers = std::vector<std::pair<usize, ir::ImageBarrier>>{};
  for (usize index = 0; index < program.instructions.size(); index++) {
    if (const auto* barrier = std::get_if<ir::ImageBarrier>(&program.instructions[index].ir)) {
      barriers.emplace_back(index, *barrier);
    }
  }

  return barriers;
}

static auto is_ownership_transfer(const ir::ImageBarrier& barrier) -> bool {
  return barrier.src_owner != DomainFlag::None || barrier.dst_owner != DomainFlag::None;
}

static auto pass_domain(const IR& ir) -> option<DomainFlag> {
  if (const auto* compute = std::get_if<ir::BeginCompute>(&ir)) {
    return compute->domain;
  }

  if (std::holds_alternative<ir::BeginRendering>(ir)) {
    return DomainFlag::Graphics;
  }

  return nullopt;
}

static auto barrier_domain_of(const IR& ir) -> option<DomainFlag> {
  if (const auto* image = std::get_if<ir::ImageBarrier>(&ir)) {
    return image->domain;
  }

  if (const auto* memory = std::get_if<ir::MemoryBarrier>(&ir)) {
    return memory->domain;
  }

  return nullopt;
}

TEST(RenderGraphMultiQueue, AGraphicsComputeGraphicsRoundTripSyncsBothWaysOnAConcurrentImage) {
  auto module = Module{};
  const auto root = round_trip(module);
  const auto compiled = compile_on(module, root, async_topology());
  const auto syncs = queue_syncs(compiled);
  ASSERT_EQ(syncs.size(), 2u) << compiled.dump();
  EXPECT_EQ(syncs[0].second.src, DomainFlag::Graphics);
  EXPECT_EQ(syncs[0].second.dst, DomainFlag::Compute);
  EXPECT_EQ(syncs[1].second.src, DomainFlag::Compute);
  EXPECT_EQ(syncs[1].second.dst, DomainFlag::Graphics);

  const auto computes = find_all<ir::BeginCompute>(compiled);
  ASSERT_EQ(computes.size(), 1u) << compiled.dump();
  EXPECT_EQ(computes[0]->domain, DomainFlag::Compute);

  const auto images = find_all<ir::ConstructImage>(compiled);
  ASSERT_EQ(images.size(), 1u);
  EXPECT_TRUE(images[0]->is_concurrent) << compiled.dump();
  EXPECT_NE(compiled.dump().find("concurrent"), std::string::npos);

  for (const auto& [index, barrier] : image_barrier_entries(compiled)) {
    EXPECT_FALSE(is_ownership_transfer(barrier)) << compiled.dump();
  }
}

TEST(RenderGraphMultiQueue, EachQueueSyncSitsBetweenTheTwoPassesItOrders) {
  auto module = Module{};
  const auto root = round_trip(module);
  const auto compiled = compile_on(module, root, async_topology());
  const auto syncs = queue_syncs(compiled);
  const auto renderings = positions_of<ir::BeginRendering>(compiled);
  const auto computes = positions_of<ir::BeginCompute>(compiled);
  ASSERT_EQ(syncs.size(), 2u) << compiled.dump();
  ASSERT_EQ(renderings.size(), 2u) << compiled.dump();
  ASSERT_EQ(computes.size(), 1u) << compiled.dump();
  EXPECT_LT(renderings[0], syncs[0].first);
  EXPECT_LT(syncs[0].first, computes[0]);
  EXPECT_LT(computes[0], syncs[1].first);
  EXPECT_LT(syncs[1].first, renderings[1]);
}

TEST(RenderGraphMultiQueue, TheDefaultTopologyKeepsEverythingOnGraphics) {
  auto module = Module{};
  const auto root = round_trip(module);
  const auto compiled = compile(module, root);
  EXPECT_TRUE(queue_syncs(compiled).empty()) << compiled.dump();

  for (const auto& instruction : compiled.instructions) {
    if (const auto domain = barrier_domain_of(instruction.ir)) {
      EXPECT_EQ(*domain, DomainFlag::Graphics) << compiled.dump();
    }
  }

  for (const auto& [index, barrier] : image_barrier_entries(compiled)) {
    EXPECT_FALSE(is_ownership_transfer(barrier)) << compiled.dump();
  }

  const auto images = find_all<ir::ConstructImage>(compiled);
  ASSERT_EQ(images.size(), 1u);
  EXPECT_FALSE(images[0]->is_concurrent);

  const auto computes = find_all<ir::BeginCompute>(compiled);
  ASSERT_EQ(computes.size(), 1u);
  EXPECT_EQ(computes[0]->domain, DomainFlag::Graphics);
}

TEST(RenderGraphMultiQueue, ADistinctQueueInTheGraphicsFamilySyncsWithoutOwnershipOrConcurrency) {
  auto module = Module{};
  const auto root = round_trip(module);
  const auto compiled = compile_on(module, root, same_family_topology());
  EXPECT_EQ(queue_syncs(compiled).size(), 2u) << compiled.dump();

  for (const auto& [index, barrier] : image_barrier_entries(compiled)) {
    EXPECT_FALSE(is_ownership_transfer(barrier)) << compiled.dump();
  }

  const auto images = find_all<ir::ConstructImage>(compiled);
  ASSERT_EQ(images.size(), 1u);
  EXPECT_FALSE(images[0]->is_concurrent) << compiled.dump();

  const auto computes = find_all<ir::BeginCompute>(compiled);
  ASSERT_EQ(computes.size(), 1u);
  EXPECT_EQ(computes[0]->domain, DomainFlag::Compute);
}

TEST(RenderGraphMultiQueue, EveryBarrierBelongsToTheQueueOfThePassItPrecedes) {
  auto module = Module{};
  const auto root = round_trip(module);
  const auto compiled = compile_on(module, root, async_topology());
  auto expected = option<DomainFlag>{};
  for (auto index = compiled.instructions.size(); index > 0; index--) {
    const auto& ir = compiled.instructions[index - 1].ir;
    if (const auto domain = pass_domain(ir)) {
      expected = domain;
      continue;
    }

    // what runs ahead of a sync is recorded on the queue it waits on, before that queue signals
    if (const auto* sync = std::get_if<ir::QueueSync>(&ir)) {
      expected = sync->src;
      continue;
    }

    if (const auto domain = barrier_domain_of(ir)) {
      ASSERT_TRUE(expected.has_value()) << compiled.dump();
      EXPECT_EQ(*domain, *expected) << "instruction " << index - 1 << "\n" << compiled.dump();
    }
  }
}

TEST(RenderGraphMultiQueue, NoComputeBarrierFollowsTheSyncBackToGraphics) {
  auto module = Module{};
  const auto root = round_trip(module);
  const auto compiled = compile_on(module, root, async_topology());
  const auto syncs = queue_syncs(compiled);
  ASSERT_EQ(syncs.size(), 2u) << compiled.dump();
  for (usize index = syncs[1].first; index < compiled.instructions.size(); index++) {
    const auto domain = barrier_domain_of(compiled.instructions[index].ir);
    if (domain.has_value()) {
      EXPECT_EQ(*domain, DomainFlag::Graphics) << compiled.dump();
    }
  }
}

TEST(RenderGraphMultiQueue, AnImportedImageIsReleasedAndAcquiredAroundEachQueueSync) {
  auto module = Module{};
  const auto image = import_general(module, 7);
  const auto written = write_on(module, image, DomainFlag::Compute);
  const auto root = write_on(module, written, DomainFlag::Graphics, Access::ComputeRead);
  const auto compiled = compile_on(module, root, async_topology());
  const auto syncs = queue_syncs(compiled);
  ASSERT_EQ(syncs.size(), 2u) << compiled.dump();
  EXPECT_EQ(syncs[0].second.src, DomainFlag::Graphics);
  EXPECT_EQ(syncs[0].second.dst, DomainFlag::Compute);
  EXPECT_EQ(syncs[1].second.src, DomainFlag::Compute);
  EXPECT_EQ(syncs[1].second.dst, DomainFlag::Graphics);

  const auto find_transfer = [&](DomainFlag domain, DomainFlag src, DomainFlag dst) -> option<usize> {
    for (const auto& [index, barrier] : image_barrier_entries(compiled)) {
      if (barrier.domain == domain && barrier.src_owner == src && barrier.dst_owner == dst) {
        return index;
      }
    }

    return nullopt;
  };
  const auto release_out = find_transfer(DomainFlag::Graphics, DomainFlag::Graphics, DomainFlag::Compute);
  const auto acquire_in = find_transfer(DomainFlag::Compute, DomainFlag::Graphics, DomainFlag::Compute);
  const auto release_back = find_transfer(DomainFlag::Compute, DomainFlag::Compute, DomainFlag::Graphics);
  const auto acquire_back = find_transfer(DomainFlag::Graphics, DomainFlag::Compute, DomainFlag::Graphics);
  ASSERT_TRUE(release_out && acquire_in && release_back && acquire_back) << compiled.dump();
  EXPECT_LT(*release_out, syncs[0].first);
  EXPECT_GT(*acquire_in, syncs[0].first);
  EXPECT_LT(*acquire_in, position_of<ir::BeginCompute>(compiled));
  EXPECT_LT(*release_back, syncs[1].first);
  EXPECT_GT(*acquire_back, syncs[1].first);
  EXPECT_GT(*release_back, *acquire_in);

  for (const auto& [index, barrier] : image_barrier_entries(compiled)) {
    EXPECT_EQ(barrier.old_layout, VK_IMAGE_LAYOUT_GENERAL) << compiled.dump();
    EXPECT_EQ(barrier.new_layout, VK_IMAGE_LAYOUT_GENERAL) << compiled.dump();
  }

  for (const auto* construct : find_all<ir::ConstructImage>(compiled)) {
    EXPECT_FALSE(construct->is_concurrent);
  }
}

TEST(RenderGraphMultiQueue, NoComputeBarrierFollowsTheImportedImagesReturnToGraphics) {
  auto module = Module{};
  const auto image = import_general(module, 7);
  const auto written = write_on(module, image, DomainFlag::Compute);
  const auto root = write_on(module, written, DomainFlag::Graphics, Access::ComputeRead);
  const auto compiled = compile_on(module, root, async_topology());
  const auto syncs = queue_syncs(compiled);
  ASSERT_EQ(syncs.size(), 2u) << compiled.dump();
  for (usize index = syncs[1].first; index < compiled.instructions.size(); index++) {
    const auto domain = barrier_domain_of(compiled.instructions[index].ir);
    if (domain.has_value()) {
      EXPECT_EQ(*domain, DomainFlag::Graphics) << compiled.dump();
    }
  }
}

TEST(RenderGraphMultiQueue, AnImportedImageLeftOnComputeIsTransferredBackBeforeTheReturn) {
  auto module = Module{};
  const auto image = import_general(module, 7);
  const auto root = write_on(module, image, DomainFlag::Compute);
  const auto compiled = compile_on(module, root, async_topology());
  const auto syncs = queue_syncs(compiled);
  const auto returned = position_of<ir::Return>(compiled);
  ASSERT_EQ(syncs.size(), 2u) << compiled.dump();
  ASSERT_NE(returned, ~0_sz);

  const auto syncs_back = syncs.back();
  EXPECT_EQ(syncs_back.second.src, DomainFlag::Compute);
  EXPECT_EQ(syncs_back.second.dst, DomainFlag::Graphics);
  EXPECT_LT(syncs_back.first, returned);

  auto release = option<usize>{};
  auto acquire = option<usize>{};
  for (const auto& [index, barrier] : image_barrier_entries(compiled)) {
    if (
      index < syncs_back.first && barrier.domain == DomainFlag::Compute && barrier.src_owner == DomainFlag::Compute &&
      barrier.dst_owner == DomainFlag::Graphics
    ) {
      release = index;
    }

    if (
      index > syncs_back.first && barrier.domain == DomainFlag::Graphics && barrier.src_owner == DomainFlag::Compute &&
      barrier.dst_owner == DomainFlag::Graphics
    ) {
      acquire = index;
    }
  }

  ASSERT_TRUE(release.has_value() && acquire.has_value()) << compiled.dump();
  EXPECT_LT(*acquire, returned);
}

TEST(RenderGraphMultiQueue, AnImportedImageUsedOnlyOnGraphicsNeedsNoTransfer) {
  auto module = Module{};
  const auto image = import_general(module, 7);
  const auto root = write_on(module, image, DomainFlag::Graphics);
  const auto compiled = compile_on(module, root, async_topology());
  EXPECT_TRUE(queue_syncs(compiled).empty()) << compiled.dump();
  for (const auto& [index, barrier] : image_barrier_entries(compiled)) {
    EXPECT_FALSE(is_ownership_transfer(barrier)) << compiled.dump();
  }
}

TEST(RenderGraphMultiQueue, ABufferCrossesQueuesWithASyncAndNoBarrierOnTheDestination) {
  auto module = Module{};
  const auto buffer = module.transient_buffer({.size = 256});
  const auto written = write_on(module, buffer, DomainFlag::Graphics);
  const auto computed = write_on(module, written, DomainFlag::Compute, Access::ComputeRead);
  const auto compiled = compile_on(module, computed, async_topology());
  const auto syncs = queue_syncs(compiled);
  ASSERT_GE(syncs.size(), 1u) << compiled.dump();
  EXPECT_EQ(syncs.front().second.src, DomainFlag::Graphics);
  EXPECT_EQ(syncs.front().second.dst, DomainFlag::Compute);

  for (const auto& instruction : compiled.instructions) {
    if (const auto* barrier = std::get_if<ir::MemoryBarrier>(&instruction.ir)) {
      EXPECT_NE(barrier->domain, DomainFlag::Compute) << compiled.dump();
    }
  }
}

TEST(RenderGraphMultiQueue, ABufferComingBackToGraphicsSyncsWithoutAComputeBarrier) {
  auto module = Module{};
  const auto buffer = module.transient_buffer({.size = 256});
  const auto written = write_on(module, buffer, DomainFlag::Compute);
  const auto root = write_on(module, written, DomainFlag::Graphics, Access::ComputeRead);
  const auto compiled = compile_on(module, root, async_topology());
  const auto syncs = queue_syncs(compiled);
  ASSERT_EQ(syncs.size(), 1u) << compiled.dump();
  EXPECT_EQ(syncs[0].second.src, DomainFlag::Compute);
  EXPECT_EQ(syncs[0].second.dst, DomainFlag::Graphics);

  const auto computes = positions_of<ir::BeginCompute>(compiled);
  ASSERT_EQ(computes.size(), 2u) << compiled.dump();
  EXPECT_GT(syncs[0].first, computes[0]);
  EXPECT_LT(syncs[0].first, computes[1]);

  for (const auto& instruction : compiled.instructions) {
    if (const auto* barrier = std::get_if<ir::MemoryBarrier>(&instruction.ir)) {
      EXPECT_NE(barrier->domain, DomainFlag::Compute) << compiled.dump();
    }
  }
}

TEST(RenderGraphMultiQueue, ATransferCommandOnABufferSyncsToAComputeReader) {
  auto module = Module{};
  const auto buffer = module.transient_buffer({.size = 256});
  const auto filled = module.fill_buffer(buffer, 0);
  const auto root = write_on(module, filled, DomainFlag::Compute, Access::ComputeRead);
  const auto compiled = compile_on(module, root, async_topology());
  const auto syncs = queue_syncs(compiled);
  ASSERT_GE(syncs.size(), 1u) << compiled.dump();
  EXPECT_EQ(syncs.front().second.src, DomainFlag::Graphics);
  EXPECT_EQ(syncs.front().second.dst, DomainFlag::Compute);

  for (const auto& instruction : compiled.instructions) {
    if (const auto* barrier = std::get_if<ir::MemoryBarrier>(&instruction.ir)) {
      EXPECT_NE(barrier->domain, DomainFlag::Compute) << compiled.dump();
    }
  }
}

static auto read_on_both(Module& module, ValueID resource) -> ValueID {
  const auto written = write_on(module, resource, DomainFlag::Graphics);
  const auto read = write_on(module, written, DomainFlag::Compute, Access::ComputeSampled);
  return write_on(module, read, DomainFlag::Graphics, Access::ComputeSampled);
}

TEST(RenderGraphMultiQueue, ReadsOfOneImageOnTwoQueuesWaitOnlyOnTheWriter) {
  auto module = Module{};
  const auto root = read_on_both(module, module.transient_image(transient_info()));
  const auto compiled = compile_on(module, root, async_topology());
  const auto syncs = queue_syncs(compiled);
  ASSERT_EQ(syncs.size(), 1u) << compiled.dump();
  EXPECT_EQ(syncs[0].second.src, DomainFlag::Graphics);
  EXPECT_EQ(syncs[0].second.dst, DomainFlag::Compute);

  const auto images = find_all<ir::ConstructImage>(compiled);
  ASSERT_EQ(images.size(), 1u);
  EXPECT_TRUE(images[0]->is_concurrent) << compiled.dump();
}

TEST(RenderGraphMultiQueue, TheWriterMovesASharedReadLayoutBeforeItSignals) {
  auto module = Module{};
  const auto root = read_on_both(module, module.transient_image(transient_info()));
  const auto compiled = compile_on(module, root, async_topology());
  const auto syncs = queue_syncs(compiled);
  ASSERT_EQ(syncs.size(), 1u) << compiled.dump();

  auto moves = 0_sz;
  for (const auto& [index, barrier] : image_barrier_entries(compiled)) {
    EXPECT_EQ(barrier.domain, DomainFlag::Graphics) << compiled.dump();
    if (barrier.new_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
      moves += 1;
      EXPECT_LT(index, syncs[0].first) << compiled.dump();
    }
  }

  EXPECT_EQ(moves, 1u) << compiled.dump();
}

TEST(RenderGraphMultiQueue, AWriteAfterReadsOnTwoQueuesWaitsOnTheOtherReader) {
  auto module = Module{};
  const auto read = read_on_both(module, module.transient_image(transient_info()));
  const auto root = write_on(module, read, DomainFlag::Graphics);
  const auto compiled = compile_on(module, root, async_topology());
  const auto syncs = queue_syncs(compiled);
  ASSERT_EQ(syncs.size(), 2u) << compiled.dump();
  EXPECT_EQ(syncs[1].second.src, DomainFlag::Compute);
  EXPECT_EQ(syncs[1].second.dst, DomainFlag::Graphics);

  const auto computes = positions_of<ir::BeginCompute>(compiled);
  ASSERT_EQ(computes.size(), 4u) << compiled.dump();
  EXPECT_GT(syncs[1].first, computes[2]);
  EXPECT_LT(syncs[1].first, computes[3]);
}

TEST(RenderGraphMultiQueue, ReadsOfOneBufferOnTwoQueuesWaitOnlyOnTheWriter) {
  auto module = Module{};
  const auto buffer = module.transient_buffer({.size = 256});
  const auto written = write_on(module, buffer, DomainFlag::Graphics);
  const auto read = write_on(module, written, DomainFlag::Compute, Access::ComputeRead);
  const auto again = write_on(module, read, DomainFlag::Graphics, Access::ComputeRead);
  const auto root = write_on(module, again, DomainFlag::Graphics);
  const auto compiled = compile_on(module, root, async_topology());
  const auto syncs = queue_syncs(compiled);
  ASSERT_EQ(syncs.size(), 2u) << compiled.dump();
  EXPECT_EQ(syncs[0].second.src, DomainFlag::Graphics);
  EXPECT_EQ(syncs[0].second.dst, DomainFlag::Compute);
  EXPECT_EQ(syncs[1].second.src, DomainFlag::Compute);
  EXPECT_EQ(syncs[1].second.dst, DomainFlag::Graphics);

  const auto computes = positions_of<ir::BeginCompute>(compiled);
  ASSERT_EQ(computes.size(), 4u) << compiled.dump();
  EXPECT_GT(syncs[1].first, computes[2]);
}

TEST(RenderGraphMultiQueue, AnImportedImageReadOnTwoFamiliesIsStillHandedOver) {
  auto module = Module{};
  const auto root = read_on_both(module, import_general(module, 7));
  const auto compiled = compile_on(module, root, async_topology());
  const auto syncs = queue_syncs(compiled);
  ASSERT_EQ(syncs.size(), 2u) << compiled.dump();
  EXPECT_EQ(syncs[1].second.src, DomainFlag::Compute);
  EXPECT_EQ(syncs[1].second.dst, DomainFlag::Graphics);
}

TEST(RenderGraphMultiQueue, ASelectionThatWritesASharedImageWaitsOnTheOtherReaderFirst) {
  auto module = Module{};
  const auto read = read_on_both(module, module.transient_image(transient_info()));
  const auto is_written = module.declare_bool_var("is_written", true);
  const auto chosen = module.set_condition(
    is_written,
    [&](Module& arm) -> ValueID { return write_on(arm, read, DomainFlag::Graphics); },
    [&](Module&) -> ValueID { return read; }
  );
  const auto root = write_on(module, chosen, DomainFlag::Graphics, Access::ComputeRead);
  const auto compiled = compile_on(module, root, async_topology());
  const auto branch = position_of<ir::BranchConditional>(compiled);
  ASSERT_NE(branch, ~0_sz) << compiled.dump();

  auto is_settled = false;
  for (const auto& [index, sync] : queue_syncs(compiled)) {
    is_settled |= index < branch && sync.src == DomainFlag::Compute && sync.dst == DomainFlag::Graphics;
  }

  EXPECT_TRUE(is_settled) << compiled.dump();
}

TEST(RenderGraphMultiQueue, ASelectionThatLeavesASharedImageAloneDoesNotWaitOnItsReader) {
  auto module = Module{};
  const auto read = read_on_both(module, module.transient_image(transient_info()));
  const auto other = module.transient_buffer({.size = 256});
  const auto is_written = module.declare_bool_var("is_written", true);
  const auto chosen = module.set_condition(
    is_written,
    [&](Module& arm) -> ValueID { return write_on(arm, other, DomainFlag::Graphics); },
    [&](Module&) -> ValueID { return other; }
  );
  const auto image_root = write_on(module, read, DomainFlag::Graphics, Access::ComputeSampled);
  const auto roots = std::array{image_root, write_on(module, chosen, DomainFlag::Graphics, Access::ComputeRead)};
  auto bindings = PipelineBindings::unchecked();
  bindings.topology = async_topology();
  const auto compiled = module.compile_all(bindings, roots);
  ASSERT_TRUE(compiled.has_value());
  const auto syncs = queue_syncs(*compiled);
  ASSERT_EQ(syncs.size(), 1u) << compiled->dump();
  EXPECT_EQ(syncs[0].second.dst, DomainFlag::Compute);
}

static auto branched_write(Module& module, ValueID resource, Access after_access) -> ValueID {
  const auto is_compute = module.declare_bool_var("is_compute", true);
  const auto chosen = module.set_condition(
    is_compute,
    [&](Module& arm) -> ValueID { return write_on(arm, resource, DomainFlag::Compute); },
    [&](Module& arm) -> ValueID { return write_on(arm, resource, DomainFlag::Graphics); }
  );
  return write_on(module, chosen, DomainFlag::Graphics, after_access);
}

TEST(RenderGraphMultiQueue, ATransientImageWrittenOnDifferentQueuesPerBranchJoinsThroughASync) {
  auto module = Module{};
  const auto image = module.transient_image(transient_info());
  const auto root = branched_write(module, image, Access::ComputeRead);
  const auto compiled = compile_on(module, root, async_topology());
  const auto syncs = queue_syncs(compiled);
  const auto join = position_of<ir::Phi>(compiled);
  ASSERT_NE(join, ~0_sz) << compiled.dump();

  auto is_found = false;
  for (const auto& [index, sync] : syncs) {
    if (index > join && sync.dst == DomainFlag::Graphics && intersects(sync.src, DomainFlag::Compute)) {
      is_found = true;
    }
  }

  EXPECT_TRUE(is_found) << compiled.dump();
  const auto images = find_all<ir::ConstructImage>(compiled);
  ASSERT_EQ(images.size(), 1u);
  EXPECT_TRUE(images[0]->is_concurrent) << compiled.dump();
}

TEST(RenderGraphMultiQueue, AnImportedImageOwnedByDifferentFamiliesPerBranchFailsToCompile) {
  auto module = Module{};
  const auto image = import_general(module, 7);
  const auto root = branched_write(module, image, Access::ComputeRead);
  auto bindings = PipelineBindings::unchecked();
  bindings.topology = async_topology();
  const auto roots = std::array{root};
  const auto compiled = module.compile_all(bindings, roots);
  EXPECT_FALSE(compiled.has_value());
}

TEST(RenderGraphMultiQueue, AnImportedImageOwnedByTheSameQueueInBothBranchesStillCompiles) {
  auto module = Module{};
  const auto image = import_general(module, 7);
  const auto is_first = module.declare_bool_var("is_first", true);
  const auto chosen = module.set_condition(
    is_first,
    [&](Module& arm) -> ValueID { return write_on(arm, image, DomainFlag::Compute); },
    [&](Module& arm) -> ValueID { return write_on(arm, image, DomainFlag::Compute, Access::ComputeRW); }
  );
  const auto root = write_on(module, chosen, DomainFlag::Graphics, Access::ComputeRead);
  auto bindings = PipelineBindings::unchecked();
  bindings.topology = async_topology();
  const auto roots = std::array{root};
  const auto compiled = module.compile_all(bindings, roots);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_FALSE(queue_syncs(*compiled).empty()) << compiled->dump();
}

static const auto GRAPHICS_TIMELINE = reinterpret_cast<VkSemaphore>(0x1);
static const auto COMPUTE_TIMELINE = reinterpret_cast<VkSemaphore>(0x2);
constexpr u32 GRAPHICS_FAMILY = 0;
constexpr u32 COMPUTE_FAMILY = 1;

struct SemaphoreValue {
  VkSemaphore semaphore = VK_NULL_HANDLE;
  u64 value = 0;
  VkPipelineStageFlags2 stage = 0;

  auto operator==(const SemaphoreValue&) const -> bool = default;
};

struct RecordedSubmit {
  VkQueue queue = VK_NULL_HANDLE;
  std::vector<SemaphoreValue> waits = {};
  std::vector<SemaphoreValue> signals = {};
  std::vector<u32> families = {};

  auto signal_value(this const RecordedSubmit& self) -> u64 { return self.signals.back().value; }
};

struct StubCapture;

struct RecordedCommand {
  StubCapture* capture = nullptr;
  u32 family = 0;
};

struct RecordedImageBarrier {
  u32 family = 0;
  VkImageMemoryBarrier2 barrier = {};
};

struct QueueToken {
  StubCapture* capture = nullptr;
};

struct StubCapture {
  QueueToken graphics = {this};
  QueueToken compute = {this};
  std::vector<u32> pool_families = {};
  std::vector<std::unique_ptr<RecordedCommand>> commands = {};
  std::vector<RecordedSubmit> submits = {};
  std::vector<RecordedImageBarrier> image_barriers = {};
  VkQueue failing_queue = VK_NULL_HANDLE;
  u32 rejected_submits = 0;

  auto graphics_queue(this StubCapture& self) -> VkQueue { return reinterpret_cast<VkQueue>(&self.graphics); }
  auto compute_queue(this StubCapture& self) -> VkQueue { return reinterpret_cast<VkQueue>(&self.compute); }
};

static auto stub_capture(VkDevice device) -> StubCapture& { return *reinterpret_cast<StubCapture*>(device); }

static auto stub_capture(VkCommandBuffer command) -> StubCapture& {
  return *reinterpret_cast<RecordedCommand*>(command)->capture;
}

static auto stub_queue(VkQueue handle, VkSemaphore timeline, u32 family, DomainFlag domain)
  -> std::unique_ptr<CommandQueue> {
  auto queue = std::make_unique<CommandQueue>();
  queue->handle = handle;
  queue->domain = domain;
  queue->family_index = family;
  queue->timeline = timeline;
  return queue;
}

static auto stub_context(StubCapture& capture, bool has_compute) -> std::unique_ptr<Context> {
  auto context = std::make_unique<Context>();
  context->device = reinterpret_cast<VkDevice>(&capture);
  context->queues.push_back(
    stub_queue(capture.graphics_queue(), GRAPHICS_TIMELINE, GRAPHICS_FAMILY, DomainFlag::Graphics)
  );
  if (has_compute) {
    context->queues.push_back(
      stub_queue(capture.compute_queue(), COMPUTE_TIMELINE, COMPUTE_FAMILY, DomainFlag::Compute)
    );
  }

  auto& fn = context->fn;
  fn.vkDeviceWaitIdle = [](VkDevice) -> VkResult {
    return VK_SUCCESS;
  };
  fn.vkDestroySemaphore = [](VkDevice, VkSemaphore, const VkAllocationCallbacks*) -> void {
  };
  fn.vkWaitSemaphores = [](VkDevice, const VkSemaphoreWaitInfo*, u64) -> VkResult {
    return VK_SUCCESS;
  };
  fn.vkGetSemaphoreCounterValue = [](VkDevice, VkSemaphore, u64* value) -> VkResult {
    *value = ~0_u64;
    return VK_SUCCESS;
  };
  fn.vkCreateCommandPool =
    [](VkDevice device, const VkCommandPoolCreateInfo* info, const VkAllocationCallbacks*, VkCommandPool* pool)
    -> VkResult {
    auto& captured = stub_capture(device);
    *pool = reinterpret_cast<VkCommandPool>(captured.pool_families.size() + 10);
    captured.pool_families.push_back(info->queueFamilyIndex);
    return VK_SUCCESS;
  };
  fn.vkDestroyCommandPool = [](VkDevice, VkCommandPool, const VkAllocationCallbacks*) -> void {
  };
  fn.vkResetCommandPool = [](VkDevice, VkCommandPool, VkCommandPoolResetFlags) -> VkResult {
    return VK_SUCCESS;
  };
  fn.vkFreeCommandBuffers = [](VkDevice, VkCommandPool, u32, const VkCommandBuffer*) -> void {
  };
  fn.vkAllocateCommandBuffers =
    [](VkDevice device, const VkCommandBufferAllocateInfo* info, VkCommandBuffer* command) -> VkResult {
    auto& captured = stub_capture(device);
    const auto pool = reinterpret_cast<usize>(info->commandPool) - 10;
    captured.commands.push_back(
      std::make_unique<RecordedCommand>(RecordedCommand{.capture = &captured, .family = captured.pool_families[pool]})
    );
    *command = reinterpret_cast<VkCommandBuffer>(captured.commands.back().get());
    return VK_SUCCESS;
  };
  fn.vkBeginCommandBuffer = [](VkCommandBuffer, const VkCommandBufferBeginInfo*) -> VkResult {
    return VK_SUCCESS;
  };
  fn.vkEndCommandBuffer = [](VkCommandBuffer) -> VkResult {
    return VK_SUCCESS;
  };
  fn.vkQueueSubmit2 = [](VkQueue queue, u32, const VkSubmitInfo2* info, VkFence) -> VkResult {
    auto* captured = reinterpret_cast<QueueToken*>(queue)->capture;
    auto submit = RecordedSubmit{.queue = queue};
    for (u32 index = 0; index < info->waitSemaphoreInfoCount; index++) {
      const auto& wait = info->pWaitSemaphoreInfos[index];
      submit.waits.push_back({wait.semaphore, wait.value, wait.stageMask});
    }

    for (u32 index = 0; index < info->signalSemaphoreInfoCount; index++) {
      const auto& signal = info->pSignalSemaphoreInfos[index];
      submit.signals.push_back({signal.semaphore, signal.value, signal.stageMask});
    }

    for (u32 index = 0; index < info->commandBufferInfoCount; index++) {
      const auto* command = reinterpret_cast<RecordedCommand*>(info->pCommandBufferInfos[index].commandBuffer);
      submit.families.push_back(command->family);
    }

    if (captured->failing_queue == queue) {
      captured->rejected_submits += 1;
      return VK_ERROR_DEVICE_LOST;
    }

    captured->submits.push_back(std::move(submit));
    return VK_SUCCESS;
  };
  fn.vkCmdPipelineBarrier2 = [](VkCommandBuffer command, const VkDependencyInfo* info) -> void {
    auto& captured = stub_capture(command);
    const auto family = reinterpret_cast<RecordedCommand*>(command)->family;
    for (u32 index = 0; index < info->imageMemoryBarrierCount; index++) {
      captured.image_barriers.push_back({.family = family, .barrier = info->pImageMemoryBarriers[index]});
    }
  };
  return context;
}

struct QueueDevice {
  StubCapture capture = {};
  std::unique_ptr<Context> context;
  PersistentAllocator persistent;
  FrameAllocator frame;
  RenderGraph graph;

  explicit QueueDevice(bool has_compute)
      : context(stub_context(capture, has_compute)),
        persistent(*context),
        frame(persistent),
        graph(*context, persistent) {}

  auto submits_on(this const QueueDevice& self, VkQueue queue) -> std::vector<RecordedSubmit> {
    auto found = std::vector<RecordedSubmit>{};
    std::ranges::copy_if(
      self.capture.submits,
      std::back_inserter(found),
      [queue](const RecordedSubmit& submit) -> bool { return submit.queue == queue; }
    );
    return found;
  }

  auto compile(this QueueDevice& self, const Module& module, ValueID root) -> Program {
    return compile_on(module, root, self.context->topology());
  }
};

static auto fake_buffer() -> Buffer {
  return {.handle = reinterpret_cast<VkBuffer>(1_u64), .offset = 0, .size = 4096, .device_address = 0};
}

static auto empty_pass(Module& module, ValueID resource, DomainFlag domain, Access access) -> ValueID {
  return module.begin_compute({{resource, access}}).with_domain(domain).end_compute()[0];
}

static auto async_chain(Module& module) -> ValueID {
  const auto buffer = module.import_buffer(fake_buffer(), Access::None);
  const auto produced = empty_pass(module, buffer, DomainFlag::Graphics, Access::ComputeWrite);
  const auto filtered = empty_pass(module, produced, DomainFlag::Compute, Access::ComputeWrite);
  return empty_pass(module, filtered, DomainFlag::Graphics, Access::ComputeWrite);
}

static auto waits_on(const RecordedSubmit& submit, VkSemaphore semaphore) -> std::vector<u64> {
  auto values = std::vector<u64>{};
  for (const auto& wait : submit.waits) {
    if (wait.semaphore == semaphore) {
      values.push_back(wait.value);
    }
  }

  return values;
}

TEST(RenderGraphMultiQueueExecution, ARoundTripSubmitsToBothQueuesAndJoinsOnGraphics) {
  auto device = QueueDevice{true};
  auto module = Module{};
  const auto program = device.compile(module, async_chain(module));
  ASSERT_EQ(queue_syncs(program).size(), 2u) << program.dump();

  const auto ticket = device.graph.execute(program, device.frame);
  ASSERT_TRUE(ticket.has_value());

  const auto graphics = device.submits_on(device.capture.graphics_queue());
  const auto compute = device.submits_on(device.capture.compute_queue());
  ASSERT_EQ(graphics.size(), 3u);
  ASSERT_EQ(compute.size(), 1u);
  EXPECT_EQ(device.capture.submits.size(), 4u);

  EXPECT_EQ(compute[0].signals, (std::vector<SemaphoreValue>{{COMPUTE_TIMELINE, 1, to_stage_flags(Access::MemoryRW)}}));
  ASSERT_EQ(compute[0].families.size(), 1u);
  EXPECT_EQ(compute[0].families[0], COMPUTE_FAMILY);
  EXPECT_EQ(
    compute[0].waits,
    (std::vector<SemaphoreValue>{{GRAPHICS_TIMELINE, graphics[0].signal_value(), to_stage_flags(Access::ComputeWrite)}})
  );

  EXPECT_EQ(graphics[0].signal_value(), 1u);
  EXPECT_EQ(graphics[0].families, (std::vector<u32>{GRAPHICS_FAMILY}));
  EXPECT_EQ(graphics[1].signal_value(), 2u);
  EXPECT_EQ(graphics[1].families, (std::vector<u32>{GRAPHICS_FAMILY}));
  EXPECT_EQ(waits_on(graphics[1], COMPUTE_TIMELINE), (std::vector<u64>{compute[0].signal_value()}));

  EXPECT_EQ(graphics[2].signal_value(), 3u);
  EXPECT_TRUE(graphics[2].families.empty());
  EXPECT_EQ(
    graphics[2].waits,
    (std::vector<SemaphoreValue>{{COMPUTE_TIMELINE, compute[0].signal_value(), to_stage_flags(Access::MemoryRW)}})
  );

  EXPECT_EQ(ticket->queue, device.context->queue_id(DomainFlag::Graphics));
  EXPECT_EQ(ticket->value, graphics.back().signal_value());
  EXPECT_EQ(device.context->queues[0]->timeline_value, 3u);
  EXPECT_EQ(device.context->queues[1]->timeline_value, 1u);
}

TEST(RenderGraphMultiQueueExecution, EveryComputeSubmitSignalsItsOwnTimelineWithIncreasingValues) {
  auto device = QueueDevice{true};
  auto module = Module{};
  const auto buffer = module.import_buffer(fake_buffer(), Access::None);
  const auto first = empty_pass(module, buffer, DomainFlag::Compute, Access::ComputeWrite);
  const auto second = empty_pass(module, first, DomainFlag::Graphics, Access::ComputeWrite);
  const auto third = empty_pass(module, second, DomainFlag::Compute, Access::ComputeWrite);
  const auto program = device.compile(module, third);
  ASSERT_TRUE(device.graph.execute(program, device.frame).has_value());

  const auto compute = device.submits_on(device.capture.compute_queue());
  ASSERT_EQ(compute.size(), 2u);
  for (usize index = 0; index < compute.size(); index++) {
    ASSERT_FALSE(compute[index].signals.empty());
    EXPECT_EQ(compute[index].signals.back().semaphore, COMPUTE_TIMELINE);
    EXPECT_EQ(compute[index].signal_value(), index + 1);
  }

  for (const auto& submit : device.submits_on(device.capture.graphics_queue())) {
    EXPECT_EQ(submit.signals.back().semaphore, GRAPHICS_TIMELINE);
  }
}

TEST(RenderGraphMultiQueueExecution, ASecondExecutionWaitsOnWhereTheFirstLeftTheOtherQueue) {
  auto device = QueueDevice{true};
  auto module = Module{};
  const auto program = device.compile(module, async_chain(module));
  ASSERT_TRUE(device.graph.execute(program, device.frame).has_value());
  const auto graphics_reached = device.context->queues[0]->timeline_value;
  const auto compute_reached = device.context->queues[1]->timeline_value;
  ASSERT_TRUE(device.graph.execute(program, device.frame).has_value());

  const auto compute = device.submits_on(device.capture.compute_queue());
  ASSERT_EQ(compute.size(), 2u);
  const auto joined = waits_on(compute[1], GRAPHICS_TIMELINE);
  EXPECT_NE(std::ranges::find(joined, graphics_reached), joined.end());

  const auto graphics = device.submits_on(device.capture.graphics_queue());
  ASSERT_GT(graphics.size(), 3u);
  const auto graphics_joined = waits_on(graphics[3], COMPUTE_TIMELINE);
  EXPECT_NE(std::ranges::find(graphics_joined, compute_reached), graphics_joined.end());
  EXPECT_GT(compute[1].signal_value(), compute[0].signal_value());
}

TEST(RenderGraphMultiQueueExecution, AGraphicsOnlyProgramNeverTouchesTheComputeQueue) {
  auto device = QueueDevice{true};
  auto module = Module{};
  const auto buffer = module.import_buffer(fake_buffer(), Access::None);
  const auto program = device.compile(module, empty_pass(module, buffer, DomainFlag::Graphics, Access::ComputeWrite));
  EXPECT_TRUE(queue_syncs(program).empty()) << program.dump();

  const auto ticket = device.graph.execute(program, device.frame);
  ASSERT_TRUE(ticket.has_value());
  ASSERT_EQ(device.capture.submits.size(), 1u);
  EXPECT_EQ(device.capture.submits[0].queue, device.capture.graphics_queue());
  EXPECT_TRUE(device.submits_on(device.capture.compute_queue()).empty());
  EXPECT_TRUE(device.capture.submits[0].waits.empty());
  EXPECT_EQ(ticket->value, 1u);
  EXPECT_EQ(device.context->queues[1]->timeline_value, 0u);

  auto single = QueueDevice{false};
  auto single_module = Module{};
  const auto single_buffer = single_module.import_buffer(fake_buffer(), Access::None);
  const auto single_program = single.compile(
    single_module,
    empty_pass(single_module, single_buffer, DomainFlag::Graphics, Access::ComputeWrite)
  );
  ASSERT_TRUE(single.graph.execute(single_program, single.frame).has_value());
  EXPECT_EQ(single.capture.submits.size(), device.capture.submits.size());
}

TEST(RenderGraphMultiQueueExecution, ARejectedComputeSubmitReturnsItsTimelineValueAndKeepsGraphicsProgress) {
  auto device = QueueDevice{true};
  device.capture.failing_queue = device.capture.compute_queue();
  auto module = Module{};
  const auto program = device.compile(module, async_chain(module));
  const auto ticket = device.graph.execute(program, device.frame);
  ASSERT_FALSE(ticket.has_value());
  EXPECT_EQ(ticket.error(), VK_ERROR_DEVICE_LOST);
  EXPECT_EQ(device.capture.rejected_submits, 1u);

  EXPECT_EQ(device.context->queues[1]->timeline_value, 0u);
  const auto graphics = device.submits_on(device.capture.graphics_queue());
  EXPECT_EQ(device.context->queues[0]->timeline_value, graphics.size());
  EXPECT_GE(graphics.size(), 1u);
  EXPECT_TRUE(device.submits_on(device.capture.compute_queue()).empty());

  ASSERT_EQ(device.frame.timeline_waits.size(), 1u);
  EXPECT_EQ(device.frame.timeline_waits[0].queue, device.context->queue_id(DomainFlag::Graphics));
  EXPECT_EQ(device.frame.timeline_waits[0].value, graphics.back().signal_value());

  device.capture.failing_queue = VK_NULL_HANDLE;
  const auto retried = device.graph.execute(program, device.frame);
  ASSERT_TRUE(retried.has_value());
  EXPECT_EQ(device.submits_on(device.capture.compute_queue()).front().signal_value(), 1u);
}

TEST(RenderGraphMultiQueueExecution, AProgramForAQueueTheContextLacksIsRejectedBeforeSubmitting) {
  auto device = QueueDevice{false};
  auto module = Module{};
  const auto buffer = module.import_buffer(fake_buffer(), Access::None);
  const auto compiled = compile_on(
    module,
    empty_pass(module, buffer, DomainFlag::Compute, Access::ComputeWrite),
    async_topology()
  );
  ASSERT_EQ(find_all<ir::BeginCompute>(compiled).front()->domain, DomainFlag::Compute);

  const auto ticket = device.graph.execute(compiled, device.frame);
  ASSERT_FALSE(ticket.has_value());
  EXPECT_EQ(ticket.error(), VK_ERROR_INITIALIZATION_FAILED);
  EXPECT_TRUE(device.capture.submits.empty());
  EXPECT_EQ(device.capture.rejected_submits, 0u);
  EXPECT_EQ(device.context->queues[0]->timeline_value, 0u);
}

TEST(RenderGraphMultiQueueExecution, AProgramCompiledForAnotherComputeFamilyIsRejected) {
  auto device = QueueDevice{true};
  auto topology = device.context->topology();
  topology.slots[queue_index(DomainFlag::Compute)].family = COMPUTE_FAMILY + 3;
  auto module = Module{};
  const auto buffer = module.import_buffer(fake_buffer(), Access::None);
  const auto compiled = compile_on(
    module,
    empty_pass(module, buffer, DomainFlag::Compute, Access::ComputeWrite),
    topology
  );
  const auto ticket = device.graph.execute(compiled, device.frame);
  ASSERT_FALSE(ticket.has_value());
  EXPECT_EQ(ticket.error(), VK_ERROR_INITIALIZATION_FAILED);
  EXPECT_TRUE(device.capture.submits.empty());
}

TEST(RenderGraphMultiQueueExecution, CommandBuffersComeFromTheFamilyOfTheirQueue) {
  auto device = QueueDevice{true};
  auto module = Module{};
  const auto program = device.compile(module, async_chain(module));
  ASSERT_TRUE(device.graph.execute(program, device.frame).has_value());
  for (const auto& submit : device.capture.submits) {
    const auto expected = submit.queue == device.capture.compute_queue() ? COMPUTE_FAMILY : GRAPHICS_FAMILY;
    for (const auto family : submit.families) {
      EXPECT_EQ(family, expected);
    }
  }

  EXPECT_EQ(device.capture.pool_families.size(), 2u);
}

static auto transfers_between(const StubCapture& capture, u32 src, u32 dst) -> std::vector<RecordedImageBarrier> {
  auto found = std::vector<RecordedImageBarrier>{};
  for (const auto& recorded : capture.image_barriers) {
    if (recorded.barrier.srcQueueFamilyIndex == src && recorded.barrier.dstQueueFamilyIndex == dst) {
      found.push_back(recorded);
    }
  }

  return found;
}

TEST(RenderGraphMultiQueueExecution, AnImportedImageChangesFamilyThroughReleaseAndAcquireBarriers) {
  auto device = QueueDevice{true};
  auto module = Module{};
  const auto image = import_general(module, 7);
  const auto written = empty_pass(module, image, DomainFlag::Compute, Access::ComputeWrite);
  const auto root = empty_pass(module, written, DomainFlag::Graphics, Access::ComputeRead);
  const auto program = device.compile(module, root);
  ASSERT_EQ(queue_syncs(program).size(), 2u) << program.dump();
  ASSERT_TRUE(device.graph.execute(program, device.frame).has_value());

  const auto out = transfers_between(device.capture, GRAPHICS_FAMILY, COMPUTE_FAMILY);
  ASSERT_EQ(out.size(), 2u);
  EXPECT_EQ(out[0].family, GRAPHICS_FAMILY);
  EXPECT_EQ(out[1].family, COMPUTE_FAMILY);

  const auto back = transfers_between(device.capture, COMPUTE_FAMILY, GRAPHICS_FAMILY);
  ASSERT_EQ(back.size(), 2u);
  EXPECT_EQ(back[0].family, COMPUTE_FAMILY);
  EXPECT_EQ(back[1].family, GRAPHICS_FAMILY);

  for (const auto& recorded : device.capture.image_barriers) {
    EXPECT_EQ(recorded.barrier.image, reinterpret_cast<VkImage>(7));
    EXPECT_EQ(recorded.barrier.oldLayout, VK_IMAGE_LAYOUT_GENERAL);
    EXPECT_EQ(recorded.barrier.newLayout, VK_IMAGE_LAYOUT_GENERAL);
  }
}

TEST(RenderGraphMultiQueueExecution, AnImageStaysOnGraphicsWhenNothingRunsOnCompute) {
  auto device = QueueDevice{true};
  auto module = Module{};
  const auto image = import_general(module, 7);
  const auto program = device.compile(module, empty_pass(module, image, DomainFlag::Graphics, Access::ComputeWrite));
  ASSERT_TRUE(device.graph.execute(program, device.frame).has_value());
  for (const auto& recorded : device.capture.image_barriers) {
    EXPECT_EQ(recorded.barrier.srcQueueFamilyIndex, VK_QUEUE_FAMILY_IGNORED);
    EXPECT_EQ(recorded.barrier.dstQueueFamilyIndex, VK_QUEUE_FAMILY_IGNORED);
  }
}
} // namespace vir::tests
