// SDT Stage-1 GGUF loader (reader only). The writer is Python
// (utils/sdt_export.py); this side only reads, and rejects anything
// that does not match SDT_FORMAT.md exactly (fail-closed).
#pragma once

#include <string>

#include "sdt_kernel.h"

namespace sdt {

// Loads an SDT GGUF v1 file. On failure returns false and sets `error`.
bool load_gguf(const std::string& path, Model& out, std::string& error);

}  // namespace sdt
