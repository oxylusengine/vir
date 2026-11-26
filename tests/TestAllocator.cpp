#include <gtest/gtest.h>

#include "vir/Allocator.hpp"

namespace vir::tests {
TEST(Allocator, BlocksStartSmallAndDoubleUpToTheMaximum) {
  EXPECT_EQ(grown_block_size(0, 4, 16, 256), 16);
  EXPECT_EQ(grown_block_size(0, 40, 16, 256), 64);
  EXPECT_EQ(grown_block_size(16, 4, 16, 256), 32);
  EXPECT_EQ(grown_block_size(32, 100, 16, 256), 128);
  EXPECT_EQ(grown_block_size(256, 4, 16, 256), 256);
  EXPECT_EQ(grown_block_size(0, 200, 16, 256), 256);
}

TEST(Allocator, BlockGrowthSaturatesInsteadOfOverflowing) {
  EXPECT_EQ(grown_block_size(~0_u64, 4, 16, ~0_u64), ~0_u64);
  EXPECT_EQ(grown_block_size(0, (1_u64 << 63) + 1, 16, ~0_u64), ~0_u64);
}
} // namespace vir::tests
