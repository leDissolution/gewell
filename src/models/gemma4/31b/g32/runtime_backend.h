#pragma once

#include "gewell/models/gemma4/31b/artifact.h"
#include "gewell/runtime/backend.h"
#include "gewell/runtime/scheduler.h"
#include "gewell/steering.h"

#include <memory>
#include <string>

namespace gewell::gemma4_31b::g32 {

std::unique_ptr<runtime::ExecutionBackend> make_runtime_backend(
    artifact::ArtifactFile file, const runtime::BatchLimits& limits,
    const std::string& assistant_path = {}, const std::string& vision_path = {},
    const steering::Library* steering_library = nullptr);

}  // namespace gewell::gemma4_31b::g32
