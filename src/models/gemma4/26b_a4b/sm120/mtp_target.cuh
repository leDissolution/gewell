#pragma once
#include "gewell/mtp_cycle.h"
#include "batched_executor.cuh"

namespace gewell::gemma4_26b_a4b::sm120 {
// Ordinary segments that ride in front of the next verifier forward. `tokens`
// holds their rows with room for the verifier rows after them.
struct MtpRider {
  std::uint32_t* tokens{};
  unsigned rows{};
  std::vector<Segment> segments;
  const __nv_bfloat16* hidden{};  // Forward output, valid until the next forward.
};
// Borrows the resident executor (and its weights) and official assistant views.
// The executor and its bound stream must outlive this adapter and the cycle.
std::unique_ptr<mtp_cycle::BatchTarget> make_mtp_target(BatchedExecutor& executor,
    const std::array<const __nv_bfloat16*,48>& assistant, unsigned capacity_rows,
    cudaStream_t stream, MtpRider* rider = nullptr);
}  // namespace gewell::gemma4_26b_a4b::sm120
