// SPDX-License-Identifier: Apache-2.0
// `alphallama-serve --models name=model,...`: one front port dispatching to one engine process per model (serve-front.cpp)
#pragma once

#include <string>

// runs the front until it is stopped; returns the exit code. self_exe: the path of this alphallama-serve binary.
int alpha_front_main(int argc, char ** argv, const std::string & self_exe);
