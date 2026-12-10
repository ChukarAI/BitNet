// SDT Stage-1/2 GGUF loader (reader only). The writer is Python
// (utils/sdt_export.py); this side only reads, and rejects anything
// that does not match SDT_FORMAT.md exactly (fail-closed).
// Reads format v1 (2-bit packing) and v2 (trit packing).
#pragma once

#include <string>

#include "sdt_kernel.h"

namespace sdt {

// Loads an SDT GGUF file (v1 or v2). On failure returns false and
// sets `error`.
bool load_gguf(const std::string& path, Model& out, std::string& error);

}  // namespace sdt
