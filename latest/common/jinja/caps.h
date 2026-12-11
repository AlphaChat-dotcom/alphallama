#pragma once

#include "runtime.h"

#include <string>
#include <map>
#include <vector>

namespace jinja {

struct caps {
    bool supports_tools = true;
    bool supports_tool_calls = true;
    bool supports_system_role = true;
    bool supports_parallel_tool_calls = true;

    // supports preserve reasoning trace in the full history, not just the last assistant message
    bool supports_preserve_reasoning = false;

    // supports reasoning effort levels
    bool supports_reasoning_effort = false;

    // reasoning effort levels the template renders distinctly, from lowest to highest
    std::vector<std::string> reasoning_effort_levels;

    // reasoning effort levels the template raises on
    std::vector<std::string> reasoning_effort_rejected;

    // the template's own level that turns thinking off ("none", "no_think", ...), empty when it has none
    std::string reasoning_effort_off;

    // one of the 2 content capabilities must be true
    bool supports_string_content = true;
    bool supports_typed_content = false;

    bool supports_object_arguments = false;

    // for reporting on server
    std::map<std::string, bool> to_map() const;

    // for debugging
    std::string to_string() const;
};

// src: the template's source text, which may name levels beyond the common ones (empty: the common ones only)
caps caps_get(jinja::program & prog, const std::string & src = "");

// quoted level-like names written near reasoning_effort in a template's source
std::vector<std::string> caps_effort_names(const std::string & src);

void caps_apply_preserve_reasoning(jinja::context & ctx, bool enabled);
void caps_apply_reasoning_effort(jinja::context & ctx, const std::string & effort);

} // namespace jinja
