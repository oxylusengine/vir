#include "RenderGraphTest.hpp"
#include "vir/Types.hpp"

namespace vir::tests {
static auto draw_into(Module& module, ValueID target) -> ValueID {
  return module.begin_rendering({{target, Access::ColorRW}})
    .bind_graphics_pipeline(pipeline(0))
    .draw(3_u32, 1_u32)
    .end_rendering()[0];
}

template <typename T>
static auto positions(const Program& program) -> std::vector<usize> {
  auto result = std::vector<usize>{};
  for (usize index = 0; index < program.instructions.size(); index++) {
    if (std::holds_alternative<T>(program.instructions[index].ir)) {
      result.push_back(index);
    }
  }
  return result;
}

TEST(RenderGraphOpt, UnrelatedClearsGatherTheirBarriersBeforeTheFirstClear) {
  auto module = Module{};
  const auto output = module.transient_image(transient_info());
  const auto first = module.clear(module.transient_image(transient_info()), clear::BLACK);
  const auto second = module.clear(module.transient_image(transient_info()), clear::BLACK);
  const auto third = module.clear(module.transient_image(transient_info()), clear::BLACK);
  const auto end = module
                     .begin_rendering(
                       {{output, Access::ColorRW},
                        {first, Access::FragmentSampled},
                        {second, Access::FragmentSampled},
                        {third, Access::FragmentSampled}}
                     )
                     .bind_graphics_pipeline(pipeline(0))
                     .draw(3_u32, 1_u32)
                     .end_rendering()[0];
  const auto compiled = compile(module, end);
  const auto clears = positions<ir::Clear>(compiled);
  const auto barriers = positions<ir::ImageBarrier>(compiled);
  ASSERT_EQ(clears.size(), 3u) << compiled.dump();
  ASSERT_GE(barriers.size(), 5u) << compiled.dump();
  EXPECT_EQ(clears[1], clears[0] + 1);
  EXPECT_EQ(clears[2], clears[0] + 2);
  for (usize index = 0; index < 4; index++) {
    EXPECT_EQ(barriers[index], clears[0] - 4 + index) << compiled.dump();
  }
  EXPECT_GT(barriers[4], clears[2]);
}

TEST(RenderGraphOpt, ABarrierDoesNotClimbAboveAPass) {
  auto module = Module{};
  const auto first = module.transient_image(transient_info());
  const auto second = module.transient_image(transient_info());
  const auto drawn = draw_into(module, first);
  const auto end = module.begin_rendering({{second, Access::ColorRW}, {drawn, Access::ColorRW}})
                     .bind_graphics_pipeline(pipeline(0))
                     .draw(3_u32, 1_u32)
                     .end_rendering()[1];
  const auto compiled = compile(module, end);
  const auto first_end = position_of<ir::EndRendering>(compiled);
  auto found = false;
  for (usize index = 0; index < compiled.instructions.size(); index++) {
    for (const auto& barrier : barrier_entries<ir::ImageBarrier>(compiled.instructions[index].ir)) {
      if (module.resource_root(barrier.value) == second) {
        EXPECT_GT(index, first_end) << compiled.dump();
        found = true;
      }
    }
  }
  EXPECT_TRUE(found);
}

TEST(RenderGraphOpt, AMemoryBarrierDoesNotClimbAboveAnUnrelatedBufferUse) {
  auto module = Module{};
  const auto target = module.transient_image(transient_info());
  const auto staging = module.declare_buffer_var("staging", Access::HostWrite);
  const auto vertices = module.declare_buffer_var("vertices", Access::HostWrite);
  const auto copied = module.copy_buffer_to_image(staging, target);
  const auto end = module.begin_rendering({{copied, Access::ColorRW}})
                     .bind_graphics_pipeline(pipeline(0))
                     .bind_vertex_buffer(0, vertices)
                     .draw(3_u32, 1_u32)
                     .end_rendering()[0];
  const auto compiled = compile(module, end);
  const auto waits = positions<ir::MemoryBarrier>(compiled);
  ASSERT_EQ(waits.size(), 2u) << compiled.dump();
  const auto copy = position_of<ir::CopyBufferToImage>(compiled);
  EXPECT_LT(waits[0], copy);
  EXPECT_LT(copy, waits[1]);
  EXPECT_EQ(
    memory_barriers(module, compiled),
    (std::vector<std::pair<Access, Access>>{
      {Access::HostWrite, Access::CopyRead},
      {Access::HostWrite, Access::AttributeRead}
    })
  );
}

TEST(RenderGraphOpt, FoldedColorClearBecomesALoadOpWithNoTransferUsage) {
  auto module = Module{};
  const auto target = module.transient_image(untyped_info());
  const auto end = draw_into(module, module.clear(target, clear::BLACK));
  const auto compiled = compile(module, end);
  EXPECT_TRUE(find_all<ir::Clear>(compiled).empty());
  const auto begins = find_all<ir::BeginRendering>(compiled);
  ASSERT_EQ(begins.size(), 1u);
  ASSERT_EQ(begins[0]->clears.size(), 1u);
  EXPECT_EQ(begins[0]->clears[0].first, target);
  EXPECT_EQ(image_usage(compiled, target), vir::ImageUsageFlags::ColorAttachment);
  const auto barriers = image_barriers(module, compiled);
  ASSERT_EQ(barriers.size(), 1u);
  EXPECT_EQ(barriers[0].old_layout, VK_IMAGE_LAYOUT_UNDEFINED);
  EXPECT_EQ(barriers[0].dst, Access::ColorRW);
}

TEST(RenderGraphOpt, FoldedDepthClearStillWaitsOnThePreviousWriter) {
  auto module = Module{};
  const auto color = module.transient_image(transient_info());
  const auto image = Image::imported(VK_NULL_HANDLE, DEPTH_FORMAT, {WIDTH, HEIGHT, 1}, vir::Samples::e1);
  const auto depth = module.import_image(image, VK_IMAGE_LAYOUT_UNDEFINED, Access::DepthStencilRW);
  const auto cleared = module.clear(depth, ClearValue::depth(1.0f));
  const auto end = module.begin_rendering({{color, Access::ColorRW}, {cleared, Access::DepthStencilRW}})
                     .bind_graphics_pipeline(pipeline(0))
                     .draw(3_u32, 1_u32)
                     .end_rendering()[0];
  const auto compiled = compile(module, end);
  EXPECT_TRUE(find_all<ir::Clear>(compiled).empty());
  const auto barriers = image_barriers(module, compiled);
  const auto transition = std::ranges::find(barriers, depth, &Barrier::resource);
  ASSERT_NE(transition, barriers.end()) << compiled.dump();
  EXPECT_EQ(transition->src, Access::DepthStencilRW);
}

TEST(RenderGraphOpt, AClearBeforeBothSelectionArmsFoldsIntoBothLoadOps) {
  auto module = Module{};
  const auto target = module.transient_image(transient_info());
  const auto enabled = module.declare_bool_var("enabled", true);
  const auto cleared = module.clear(target, clear::BLACK);
  const auto end = module.set_condition(
    enabled,
    [&](Module& arm) -> ValueID { return draw_into(arm, cleared); },
    [&](Module& arm) -> ValueID { return draw_into(arm, cleared); }
  );
  const auto compiled = compile(module, end);
  EXPECT_TRUE(find_all<ir::Clear>(compiled).empty());
  const auto begins = find_all<ir::BeginRendering>(compiled);
  ASSERT_EQ(begins.size(), 2u);
  for (const auto* begin : begins) {
    ASSERT_EQ(begin->clears.size(), 1u);
    EXPECT_EQ(begin->clears[0].first, target);
  }
}

TEST(RenderGraphOpt, AClearChosenByASelectionStaysATransferCommand) {
  auto module = Module{};
  const auto target = module.transient_image(transient_info());
  const auto enabled = module.declare_bool_var("enabled", true);
  const auto maybe = module.set_condition(
    enabled,
    [&](Module& arm) -> ValueID { return arm.clear(target, clear::BLACK); },
    [&](Module&) -> ValueID { return target; }
  );
  const auto compiled = compile(module, draw_into(module, maybe));
  EXPECT_EQ(find_all<ir::Clear>(compiled).size(), 1u) << compiled.dump();
}

TEST(RenderGraphOpt, ClearsCoveringMoreThanThePassPreservesItsTransfer) {
  for (const auto scenario : {0, 1, 2, 3}) {
    SCOPED_TRACE(scenario);
    auto module = Module{};
    auto info = transient_info();
    if (scenario == 0)
      info.format = vir::Format::D24UnormS8Uint;
    if (scenario == 2)
      info.mip_levels = 3;
    if (scenario == 3)
      info.array_layers = 4;
    const auto target = module.transient_image(info);
    const auto access = scenario == 0 ? Access::DepthStencilRW : Access::ColorRW;
    const auto cleared = module.clear(target, scenario == 0 ? ClearValue::depth(1.0f) : clear::BLACK);
    const auto end = module
                       .begin_rendering_area(
                         {{cleared, access}},
                         scenario == 1 ? vir::Extent2D{WIDTH / 2, HEIGHT / 2} : extent_2d()
                       )
                       .bind_graphics_pipeline(pipeline(0))
                       .draw(3_u32, 1_u32)
                       .end_rendering()[0];
    const auto compiled = compile(module, end);
    EXPECT_EQ(find_all<ir::Clear>(compiled).size(), 1u) << compiled.dump();
    EXPECT_TRUE(find_all<ir::BeginRendering>(compiled)[0]->clears.empty());
  }
}

TEST(RenderGraphOpt, AnEmptyArmIsThreadedToTheMergeAndItsPhiIsRewired) {
  auto module = Module{};
  const auto target = module.transient_image(transient_info());
  const auto enabled = module.declare_bool_var("enabled", true);
  const auto drawn = draw_into(module, target);
  const auto maybe = module.set_condition(
    enabled,
    [&](Module& arm) -> ValueID { return draw_into(arm, drawn); },
    [&](Module&) -> ValueID { return drawn; }
  );
  const auto compiled = compile(module, module.export_to(maybe, Access::BlitRead));
  const auto branches = find_all<ir::BranchConditional>(compiled);
  const auto labels = find_all<ir::Label>(compiled);
  const auto merges = find_all<ir::SelectionMerge>(compiled);
  ASSERT_EQ(branches.size(), 1u);
  ASSERT_EQ(merges.size(), 1u);
  ASSERT_EQ(labels.size(), 3u) << compiled.dump();
  EXPECT_EQ(branches[0]->false_label, merges[0]->merge);
  EXPECT_NE(branches[0]->true_label, merges[0]->merge);
  const auto phis = find_all<ir::Phi>(compiled);
  ASSERT_EQ(phis.size(), 1u);
  EXPECT_NE(std::ranges::find(phis[0]->incoming, std::pair{drawn, labels[0]->label}), phis[0]->incoming.end());
}

TEST(RenderGraphOpt, AnArmHoldingABarrierKeepsItsBlock) {
  auto module = Module{};
  const auto target = module.transient_image(transient_info());
  const auto enabled = module.declare_bool_var("enabled", true);
  const auto maybe = module.set_condition(
    enabled,
    [&](Module& arm) -> ValueID { return draw_into(arm, target); },
    [&](Module&) -> ValueID { return target; }
  );
  const auto compiled = compile(module, module.export_to(maybe, Access::BlitRead));
  const auto branches = find_all<ir::BranchConditional>(compiled);
  const auto merges = find_all<ir::SelectionMerge>(compiled);
  ASSERT_EQ(branches.size(), 1u);
  ASSERT_EQ(merges.size(), 1u);
  EXPECT_NE(branches[0]->true_label, branches[0]->false_label);
  EXPECT_NE(branches[0]->false_label, merges[0]->merge);
  EXPECT_EQ(find_all<ir::Label>(compiled).size(), 4u) << compiled.dump();
}

TEST(RenderGraphOpt, ASelectionWithTwoEmptyAgreeingArmsFoldsAway) {
  auto module = Module{};
  const auto target = module.transient_image(transient_info());
  const auto enabled = module.declare_bool_var("enabled", true);
  const auto drawn = draw_into(module, target);
  const auto maybe = module.set_condition(
    enabled,
    [&](Module&) -> ValueID { return drawn; },
    [&](Module&) -> ValueID { return drawn; }
  );
  const auto compiled = compile(module, module.export_to(maybe, Access::BlitRead));
  EXPECT_TRUE(find_all<ir::BranchConditional>(compiled).empty()) << compiled.dump();
  EXPECT_TRUE(find_all<ir::SelectionMerge>(compiled).empty());
  EXPECT_EQ(find_all<ir::Label>(compiled).size(), 2u);
  const auto phis = find_all<ir::Phi>(compiled);
  ASSERT_EQ(phis.size(), 1u);
  EXPECT_EQ(phis[0]->incoming.size(), 1u);
}

TEST(RenderGraphOpt, EmptyArmsCarryingDifferentValuesKeepSeparateEdges) {
  auto module = Module{};
  const auto first = module.transient_image(transient_info());
  const auto second = module.transient_image(transient_info());
  const auto enabled = module.declare_bool_var("enabled", true);
  const auto chosen = module.set_condition(
    enabled,
    [&](Module&) -> ValueID { return first; },
    [&](Module&) -> ValueID { return second; }
  );
  const auto compiled = compile(module, module.export_to(chosen, Access::BlitRead));
  const auto branches = find_all<ir::BranchConditional>(compiled);
  const auto phis = find_all<ir::Phi>(compiled);
  ASSERT_EQ(branches.size(), 1u);
  ASSERT_EQ(phis.size(), 1u);
  EXPECT_NE(branches[0]->true_label, branches[0]->false_label);
  EXPECT_EQ(phis[0]->incoming.size(), 2u);
}

TEST(RenderGraphOpt, BarriersSharingASourceMergeTheirDestinations) {
  auto module = Module{};
  const auto target = module.transient_image(transient_info());
  const auto vertices = module.declare_buffer_var("vertices", Access::HostWrite);
  const auto indices = module.declare_buffer_var("indices", Access::HostWrite);
  const auto end = module.begin_rendering({{target, Access::ColorRW}})
                     .bind_graphics_pipeline(pipeline(0))
                     .bind_vertex_buffer(0, vertices)
                     .bind_index_buffer(indices, VK_INDEX_TYPE_UINT32)
                     .draw_indexed(3_u32, 1_u32)
                     .end_rendering()[0];
  const auto compiled = compile(module, end);
  EXPECT_EQ(
    memory_barriers(module, compiled),
    (std::vector<std::pair<Access, Access>>{{Access::HostWrite, Access::AttributeRead | Access::IndexRead}})
  ) << compiled.dump();
}

TEST(RenderGraphOpt, BarriersWithAPassBetweenThemStaySeparate) {
  auto module = Module{};
  const auto first = module.transient_buffer({.size = 128});
  const auto second = module.transient_buffer({.size = 128});
  const auto written = module.begin_compute({{first, Access::ComputeWrite}, {second, Access::ComputeWrite}})
                         .bind_compute_pipeline(pipeline(0))
                         .dispatch(1_u32, 1_u32, 1_u32)
                         .end_compute();
  const auto read = module.begin_compute({{written[0], Access::ComputeWrite}})
                      .bind_compute_pipeline(pipeline(0))
                      .dispatch(1_u32, 1_u32, 1_u32)
                      .end_compute()[0];
  const auto end = module.begin_compute({{written[1], Access::ComputeRead}, {read, Access::ComputeRead}})
                     .bind_compute_pipeline(pipeline(0))
                     .dispatch(1_u32, 1_u32, 1_u32)
                     .end_compute()[0];
  const auto compiled = compile(module, end);
  EXPECT_EQ(memory_barriers(module, compiled).size(), 2u) << compiled.dump();
}

TEST(RenderGraphOpt, BarriersWithDifferentSourcesAndDestinationsMergeBothMasks) {
  auto module = Module{};
  const auto target = module.transient_image(transient_info());
  const auto vertices = module.declare_buffer_var("vertices", Access::HostWrite);
  const auto indices = module.declare_buffer_var("indices", Access::CopyWrite);
  const auto end = module.begin_rendering({{target, Access::ColorRW}})
                     .bind_graphics_pipeline(pipeline(0))
                     .bind_vertex_buffer(0, vertices)
                     .bind_index_buffer(indices, VK_INDEX_TYPE_UINT32)
                     .draw_indexed(3_u32, 1_u32)
                     .end_rendering()[0];
  const auto compiled = compile(module, end);
  EXPECT_EQ(
    memory_barriers(module, compiled),
    (std::vector<std::pair<Access, Access>>{
      {Access::HostWrite | Access::CopyWrite, Access::AttributeRead | Access::IndexRead}
    })
  ) << compiled.dump();
}
TEST(RenderGraphOpt, DisjointMipsHaveConsecutiveImageBarriers) {
  auto module = Module{};
  auto info = untyped_info();
  info.mip_levels = 4;
  const auto image = module.transient_image(info);
  const auto source = module.mip(image, 0);
  const auto target = module.mip(image, 1);
  const auto end = module.begin_compute({{source, Access::ComputeSampled}, {target, Access::ComputeWrite}})
                     .bind_compute_pipeline(pipeline(0))
                     .dispatch(1_u32, 1_u32, 1_u32)
                     .end_compute()[1];
  const auto compiled = compile(module, end);
  const auto barriers = find_all<ir::ImageBarrier>(compiled);
  ASSERT_EQ(barriers.size(), 2u) << compiled.dump();
  EXPECT_EQ(barriers[0]->range, Subresource::mip(0));
  EXPECT_EQ(barriers[1]->range, Subresource::mip(1));
  const auto first = std::ranges::find_if(compiled.instructions, [](const Instr& instruction) -> bool {
    return std::holds_alternative<ir::ImageBarrier>(instruction.ir);
  });
  ASSERT_NE(first + 1, compiled.instructions.end());
  EXPECT_TRUE(std::holds_alternative<ir::ImageBarrier>((first + 1)->ir));
}

TEST(RenderGraphOpt, CompatibleNeighboursAndDuplicatesFoldInsideTheRun) {
  const auto read = ValueID{0};
  const auto write = ValueID{1};
  const auto image = ValueID{2};
  auto nodes = std::vector<Instr>{
    {.id = read, .ir = ir::Constant::from_access(Access::None)},
    {.id = write, .ir = ir::Constant::from_access(Access::ComputeWrite)},
  };
  for (const auto mip : {0_u32, 0_u32, 2_u32, 1_u32, 1_u32, 0_u32}) {
    nodes.push_back(
      {.id = static_cast<ValueID>(nodes.size() + 1),
       .ir = ir::ImageBarrier{
         .src_access = read,
         .dst_access = write,
         .new_layout = VK_IMAGE_LAYOUT_GENERAL,
         .value = image,
         .range = Subresource::mip(mip),
       }}
    );
  }
  const auto compiled = Program(normalize_barriers(std::move(nodes)), {}, {});
  const auto barriers = find_all<ir::ImageBarrier>(compiled);
  ASSERT_EQ(barriers.size(), 1u);
  EXPECT_EQ(barriers[0]->range, (Subresource{.level_count = 3}));
}

TEST(RenderGraphOpt, OverlappingTransitionsStayOrdered) {
  for (const auto range : {Subresource::mip(0), Subresource::whole()}) {
    const auto image = ValueID{0};
    const auto access = ValueID{1};
    auto nodes = std::vector<Instr>{
      {.id = access, .ir = ir::Constant::from_access(Access::ComputeWrite)},
      {.id = ValueID{2},
       .ir =
         ir::ImageBarrier{
           .src_access = access,
           .dst_access = access,
           .new_layout = VK_IMAGE_LAYOUT_GENERAL,
           .value = image,
           .range = range
         }},
      {.id = ValueID{3},
       .ir = ir::ImageBarrier{
         .src_access = access,
         .dst_access = access,
         .old_layout = VK_IMAGE_LAYOUT_GENERAL,
         .new_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .value = image,
         .range = Subresource::mip(0)
       }},
    };
    const auto compiled = Program(normalize_barriers(std::move(nodes)), {}, {});
    const auto barriers = find_all<ir::ImageBarrier>(compiled);
    ASSERT_EQ(barriers.size(), 2u) << compiled.dump();
    EXPECT_EQ(barriers[0]->range, range);
    EXPECT_EQ(barriers[0]->new_layout, VK_IMAGE_LAYOUT_GENERAL);
    EXPECT_EQ(barriers[1]->old_layout, VK_IMAGE_LAYOUT_GENERAL);
    EXPECT_EQ(barriers[1]->new_layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  }
}

TEST(RenderGraphOpt, MemoryDependenciesPrecedeConsecutiveImageBarriers) {
  const auto image = ValueID{0};
  const auto access = ValueID{1};
  auto nodes = std::vector<Instr>{
    {.id = access, .ir = ir::Constant::from_access(Access::ComputeWrite)},
    {.id = ValueID{3},
     .ir =
       ir::ImageBarrier{
         .src_access = access,
         .dst_access = access,
         .new_layout = VK_IMAGE_LAYOUT_GENERAL,
         .value = image,
         .range = Subresource::layer(0)
       }},
    {.id = ValueID{2}, .ir = ir::MemoryBarrier{.src_access = access, .dst_access = access}},
    {.id = ValueID{4},
     .ir = ir::ImageBarrier{
       .src_access = access,
       .dst_access = access,
       .new_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
       .value = image,
       .range = Subresource::layer(1)
     }},
  };
  const auto compiled = Program(normalize_barriers(std::move(nodes)), {}, {});
  ASSERT_EQ(compiled.instructions.size(), 4u);
  EXPECT_TRUE(std::holds_alternative<ir::MemoryBarrier>(compiled.instructions[1].ir));
  EXPECT_TRUE(std::holds_alternative<ir::ImageBarrier>(compiled.instructions[2].ir));
  EXPECT_TRUE(std::holds_alternative<ir::ImageBarrier>(compiled.instructions[3].ir));
  EXPECT_NE(compiled.dump().find("3 barriers"), std::string::npos);
}

static auto write_pass(Module& module, std::string_view name, ValueID target) -> ValueID {
  return module.begin_compute({{target, Access::ComputeWrite}})
    .with_name(name)
    .bind_compute_pipeline(pipeline(0))
    .dispatch(1_u32, 1_u32, 1_u32)
    .end_compute()[0];
}

static auto chain_pass(Module& module, std::string_view name, ValueID source, ValueID target) -> ValueID {
  return module.begin_compute({{source, Access::ComputeSampled}, {target, Access::ComputeWrite}})
    .with_name(name)
    .bind_compute_pipeline(pipeline(0))
    .dispatch(1_u32, 1_u32, 1_u32)
    .end_compute()[1];
}

struct PassAt {
  std::string name = {};
  usize position = 0;
};

static auto passes_of(const Program& program) -> std::vector<PassAt> {
  auto passes = std::vector<PassAt>{};
  for (usize index = 0; index < program.instructions.size(); index++) {
    const auto& ir = program.instructions[index].ir;
    auto name = ValueID::Invalid;
    if (const auto* compute = std::get_if<ir::BeginCompute>(&ir)) {
      name = compute->name;
    } else if (const auto* rendering = std::get_if<ir::BeginRendering>(&ir)) {
      name = rendering->name;
    } else {
      continue;
    }

    auto label = std::string{};
    for (const auto& instruction : program.instructions) {
      if (instruction.id == name) {
        label = std::get<ir::Constant>(instruction.ir).string;
      }
    }

    passes.push_back({.name = label, .position = index});
  }

  return passes;
}

static auto pass_names(const Program& program) -> std::vector<std::string> {
  auto names = std::vector<std::string>{};
  for (const auto& pass : passes_of(program)) {
    names.push_back(pass.name);
  }

  return names;
}

static auto position_of_pass(const Program& program, std::string_view name) -> usize {
  for (const auto& pass : passes_of(program)) {
    if (pass.name == name) {
      return pass.position;
    }
  }

  ADD_FAILURE() << "no pass named " << name;
  return ~0_sz;
}

struct BarrierRun {
  usize first = 0;
  usize last = 0;
  usize images = 0;
  usize memories = 0;
};

static auto barrier_runs(const Program& program) -> std::vector<BarrierRun> {
  auto runs = std::vector<BarrierRun>{};
  auto is_open = false;
  for (usize index = 0; index < program.instructions.size(); index++) {
    const auto& ir = program.instructions[index].ir;
    if (!is_barrier(ir)) {
      is_open = false;
      continue;
    }

    if (!is_open) {
      runs.push_back({.first = index});
      is_open = true;
    }

    runs.back().last = index;
    runs.back().images += std::holds_alternative<ir::ImageBarrier>(ir) ? 1 : 0;
    runs.back().memories += std::holds_alternative<ir::MemoryBarrier>(ir) ? 1 : 0;
  }

  return runs;
}

static auto runs_between(const Program& program, usize lo, usize hi) -> std::vector<BarrierRun> {
  auto between = std::vector<BarrierRun>{};
  for (const auto& run : barrier_runs(program)) {
    if (run.first > lo && run.last < hi) {
      between.push_back(run);
    }
  }

  return between;
}

TEST(RenderGraphOpt, IndependentChainsGatherTheirBarriersPerBatch) {
  auto module = Module{};
  const auto a1 = write_pass(module, "A1", module.transient_image(transient_info()));
  const auto a2 = chain_pass(module, "A2", a1, module.transient_image(transient_info()));
  const auto b1 = write_pass(module, "B1", module.transient_image(transient_info()));
  const auto b2 = chain_pass(module, "B2", b1, module.transient_image(transient_info()));
  const auto roots = std::array{a2, b2};
  const auto compiled = module.compile_all(PipelineBindings::unchecked(), roots);
  ASSERT_TRUE(compiled.has_value());
  const auto names = pass_names(*compiled);
  ASSERT_EQ(names.size(), 4u) << compiled->dump();
  EXPECT_TRUE((names[0] == "A1" && names[1] == "B1") || (names[0] == "B1" && names[1] == "A1")) << compiled->dump();
  EXPECT_TRUE((names[2] == "A2" && names[3] == "B2") || (names[2] == "B2" && names[3] == "A2")) << compiled->dump();

  const auto passes = passes_of(*compiled);
  EXPECT_TRUE(runs_between(*compiled, passes[0].position, passes[1].position).empty()) << compiled->dump();
  EXPECT_EQ(runs_between(*compiled, passes[1].position, passes[2].position).size(), 1u) << compiled->dump();
  EXPECT_TRUE(runs_between(*compiled, passes[2].position, passes[3].position).empty()) << compiled->dump();
}

TEST(RenderGraphOpt, ThreeIndependentChainsInterleaveByBatch) {
  auto module = Module{};
  auto roots = std::vector<ValueID>{};
  for (u32 chain = 0; chain < 3; chain++) {
    const auto name = [&](u32 step) {
      return "C" + std::to_string(chain) + "P" + std::to_string(step);
    };
    auto current = write_pass(module, name(0), module.transient_image(transient_info()));
    current = chain_pass(module, name(1), current, module.transient_image(transient_info()));
    current = chain_pass(module, name(2), current, module.transient_image(transient_info()));
    roots.push_back(current);
  }

  const auto compiled = module.compile_all(PipelineBindings::unchecked(), roots);
  ASSERT_TRUE(compiled.has_value());
  const auto names = pass_names(*compiled);
  ASSERT_EQ(names.size(), 9u) << compiled->dump();
  for (usize index = 0; index < names.size(); index++) {
    EXPECT_EQ(names[index].back(), static_cast<char>('0' + index / 3)) << compiled->dump();
  }

  const auto passes = passes_of(*compiled);
  const auto after_first_batch = runs_between(*compiled, passes[0].position, passes[8].position);
  EXPECT_EQ(after_first_batch.size(), 2u) << compiled->dump();
  EXPECT_EQ(runs_between(*compiled, passes[0].position, passes[2].position).size(), 0u) << compiled->dump();
}

TEST(RenderGraphOpt, AWriteStaysBehindThePassThatReadTheImage) {
  for (const auto write_access : {Access::ComputeWrite, Access::ColorWrite}) {
    auto module = Module{};
    const auto image = write_pass(module, "init", module.transient_image(transient_info()));
    const auto read = module.begin_compute({{image, Access::ComputeSampled}})
                        .with_name("R")
                        .bind_compute_pipeline(pipeline(0))
                        .dispatch(1_u32, 1_u32, 1_u32)
                        .end_compute()[0];
    const auto unrelated = write_pass(module, "other", module.transient_image(transient_info()));
    const auto written = write_access == Access::ComputeWrite ? write_pass(module, "W", read)
                                                              : module.begin_rendering({{read, Access::ColorWrite}})
                                                                  .with_name("W")
                                                                  .bind_graphics_pipeline(pipeline(0))
                                                                  .draw(3_u32, 1_u32)
                                                                  .end_rendering()[0];
    const auto roots = std::array{written, unrelated};
    const auto compiled = module.compile_all(PipelineBindings::unchecked(), roots);
    ASSERT_TRUE(compiled.has_value());
    const auto read_at = position_of_pass(*compiled, "R");
    const auto write_at = position_of_pass(*compiled, "W");
    EXPECT_LT(read_at, write_at) << compiled->dump();
    EXPECT_FALSE(runs_between(*compiled, read_at, write_at).empty()) << compiled->dump();
  }
}

TEST(RenderGraphOpt, SameLayoutReadersShareOneBatchAndOneBarrier) {
  auto module = Module{};
  const auto image = write_pass(module, "init", module.transient_image(transient_info()));
  const auto first = module
                       .begin_compute(
                         {{image, Access::ComputeSampled},
                          {module.transient_image(transient_info()), Access::ComputeWrite}}
                       )
                       .with_name("R1")
                       .bind_compute_pipeline(pipeline(0))
                       .dispatch(1_u32, 1_u32, 1_u32)
                       .end_compute()[1];
  const auto copied = module.blit(image, module.transient_image(transient_info()));
  const auto second = module
                        .begin_compute(
                          {{image, Access::FragmentSampled},
                           {module.transient_image(transient_info()), Access::ComputeWrite}}
                        )
                        .with_name("R2")
                        .bind_compute_pipeline(pipeline(0))
                        .dispatch(1_u32, 1_u32, 1_u32)
                        .end_compute()[1];
  const auto roots = std::array{first, second, copied};
  const auto compiled = module.compile_all(PipelineBindings::unchecked(), roots);
  ASSERT_TRUE(compiled.has_value());

  const auto first_at = position_of_pass(*compiled, "R1");
  const auto second_at = position_of_pass(*compiled, "R2");
  const auto blit_at = position_of<ir::Blit>(*compiled);
  EXPECT_LT(std::max(first_at, second_at), blit_at) << compiled->dump();
  EXPECT_TRUE(runs_between(*compiled, std::min(first_at, second_at), std::max(first_at, second_at)).empty())
    << compiled->dump();

  const auto root = module.resource_root(image);
  const auto barriers = image_barriers(module, *compiled);
  const auto on_image = std::ranges::count_if(barriers, [&](const Barrier& barrier) {
    return barrier.resource == root;
  });
  ASSERT_EQ(on_image, 3) << compiled->dump();
  const auto reads = std::ranges::find_if(barriers, [&](const Barrier& barrier) {
    return barrier.resource == root && barrier.new_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  });
  ASSERT_NE(reads, barriers.end());
  EXPECT_EQ(reads->dst, Access::ComputeSampled | Access::FragmentSampled);
  const auto transfers = std::ranges::find_if(barriers, [&](const Barrier& barrier) {
    return barrier.resource == root && barrier.new_layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  });
  ASSERT_NE(transfers, barriers.end());
  EXPECT_EQ(transfers->old_layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  EXPECT_FALSE(runs_between(*compiled, std::max(first_at, second_at), blit_at).empty()) << compiled->dump();
}

TEST(RenderGraphOpt, BufferAndImageBarriersOfOneBatchShareARun) {
  auto module = Module{};
  const auto image = write_pass(module, "A1", module.transient_image(transient_info()));
  const auto buffer = write_pass(module, "B1", module.transient_buffer({.size = 128}));
  const auto a2 = chain_pass(module, "A2", image, module.transient_image(transient_info()));
  const auto b2 = module
                    .begin_compute(
                      {{buffer, Access::ComputeRead}, {module.transient_image(transient_info()), Access::ComputeWrite}}
                    )
                    .with_name("B2")
                    .bind_compute_pipeline(pipeline(0))
                    .dispatch(1_u32, 1_u32, 1_u32)
                    .end_compute()[1];
  const auto roots = std::array{a2, b2};
  const auto compiled = module.compile_all(PipelineBindings::unchecked(), roots);
  ASSERT_TRUE(compiled.has_value());

  const auto passes = passes_of(*compiled);
  ASSERT_EQ(passes.size(), 4u);
  const auto between = runs_between(*compiled, passes[1].position, passes[2].position);
  ASSERT_EQ(between.size(), 1u) << compiled->dump();
  EXPECT_GE(between[0].images, 1u);
  EXPECT_GE(between[0].memories, 1u);
}

TEST(RenderGraphOpt, HostCallbackPassesKeepTheirRelativeOrder) {
  auto module = Module{};
  const auto callback = module.declare_callback_var("host");
  const auto called = [&](std::string_view name, ValueID source, ValueID target) -> ValueID {
    if (!is_valid(source)) {
      return module.begin_compute({{target, Access::ComputeWrite}})
        .with_name(name)
        .record_from(callback)
        .end_compute()[0];
    }

    return module.begin_compute({{source, Access::ComputeSampled}, {target, Access::ComputeWrite}})
      .with_name(name)
      .record_from(callback)
      .end_compute()[1];
  };
  const auto a1 = called("H1", ValueID::Invalid, module.transient_image(transient_info()));
  const auto a2 = called("H2", a1, module.transient_image(transient_info()));
  const auto a3 = called("H3", a2, module.transient_image(transient_info()));
  const auto b1 = called("H4", ValueID::Invalid, module.transient_image(transient_info()));
  const auto roots = std::array{a3, b1};
  const auto compiled = module.compile_all(PipelineBindings::unchecked(), roots);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(pass_names(*compiled), (std::vector<std::string>{"H1", "H2", "H3", "H4"})) << compiled->dump();
}

TEST(RenderGraphOpt, APassInASelectionArmStaysInItsBlock) {
  auto module = Module{};
  const auto base = write_pass(module, "base", module.transient_image(transient_info()));
  const auto before = write_pass(module, "before", module.transient_image(transient_info()));
  const auto enabled = module.declare_bool_var("enabled", true);
  const auto chosen = module.set_condition(
    enabled,
    [&](Module& arm) -> ValueID {
      const auto first = chain_pass(arm, "T1", base, arm.transient_image(transient_info()));
      return chain_pass(arm, "T2", first, arm.transient_image(transient_info()));
    },
    [&](Module& arm) -> ValueID { return write_pass(arm, "E1", arm.transient_image(transient_info())); }
  );
  const auto after = chain_pass(module, "after", chosen, module.transient_image(transient_info()));
  const auto roots = std::array{after, before};
  const auto compiled = module.compile_all(PipelineBindings::unchecked(), roots);
  ASSERT_TRUE(compiled.has_value());

  const auto branches = find_all<ir::BranchConditional>(*compiled);
  ASSERT_EQ(branches.size(), 1u) << compiled->dump();
  const auto true_at = compiled->label_index(branches[0]->true_label);
  const auto false_at = compiled->label_index(branches[0]->false_label);
  ASSERT_TRUE(true_at.has_value());
  ASSERT_TRUE(false_at.has_value());
  const auto branch_at = positions<ir::BranchConditional>(*compiled)[0];
  const auto merge = find_all<ir::SelectionMerge>(*compiled)[0]->merge;
  const auto merge_at = compiled->label_index(merge);
  ASSERT_TRUE(merge_at.has_value());

  EXPECT_LT(position_of_pass(*compiled, "before"), branch_at) << compiled->dump();
  EXPECT_GT(position_of_pass(*compiled, "T1"), *true_at);
  EXPECT_LT(position_of_pass(*compiled, "T2"), *false_at);
  EXPECT_GT(position_of_pass(*compiled, "T2"), position_of_pass(*compiled, "T1"));
  EXPECT_GT(position_of_pass(*compiled, "E1"), *false_at);
  EXPECT_LT(position_of_pass(*compiled, "E1"), *merge_at);
  EXPECT_GT(position_of_pass(*compiled, "after"), *merge_at);
}

TEST(RenderGraphOpt, APerMipChainKeepsItsOrder) {
  auto module = Module{};
  auto info = untyped_info();
  info.mip_levels = 4;
  const auto pyramid = module.transient_image(info);
  auto current = pyramid;
  for (u32 level = 1; level < 4; level++) {
    current = module
                .begin_compute(
                  {{module.mip(current, level - 1), Access::ComputeSampled},
                   {module.mip(current, level), Access::ComputeWrite}}
                )
                .with_name("M" + std::to_string(level))
                .bind_compute_pipeline(pipeline(0))
                .dispatch(1_u32, 1_u32, 1_u32)
                .end_compute()[1];
  }

  const auto compiled = compile(module, module.export_to(module.whole(current), Access::FragmentSampled));
  EXPECT_EQ(pass_names(compiled), (std::vector<std::string>{"M1", "M2", "M3"})) << compiled.dump();
  const auto passes = passes_of(compiled);
  EXPECT_FALSE(runs_between(compiled, passes[0].position, passes[1].position).empty()) << compiled.dump();
  EXPECT_FALSE(runs_between(compiled, passes[1].position, passes[2].position).empty()) << compiled.dump();
}

TEST(RenderGraphOpt, BarriersOnAnAcquiredImageFollowTheAcquire) {
  auto module = Module{};
  const auto swapchain = module.declare_swapchain_var("swapchain");
  const auto panel = module.import_attachment(
    ImageAttachment::from_image(
      Image::imported(VK_NULL_HANDLE, FORMAT, {WIDTH, HEIGHT, 1}, vir::Samples::e1),
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
    ),
    Access::FragmentSampled
  );
  const auto image = module.acquire_next_image_from(swapchain, FORMAT, vir::Samples::e1);
  const auto drawn = module.begin_rendering({{image, Access::ColorRW}, {panel, Access::FragmentSampled}})
                       .with_name("ui")
                       .bind_graphics_pipeline(pipeline(1))
                       .draw(3_u32, 1_u32)
                       .end_rendering()[0];
  const auto compiled = compile(module, module.present(drawn));
  const auto defined_at = position_of<ir::SwapchainImage>(compiled);
  ASSERT_NE(defined_at, ~0_sz) << compiled.dump();
  for (usize index = 0; index < compiled.instructions.size(); index++) {
    const auto* barrier = std::get_if<ir::ImageBarrier>(&compiled.instructions[index].ir);
    if (barrier && module.resource_root(barrier->value) == image) {
      EXPECT_GT(index, defined_at) << compiled.dump();
    }
  }
}

} // namespace vir::tests
