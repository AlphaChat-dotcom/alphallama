cmake_minimum_required(VERSION 3.14...3.28) # for add_link_options and implicit target directories.
project("llama.cpp" C CXX)
include(CheckIncludeFileCXX)

#set(CMAKE_WARN_DEPRECATED YES)
set(CMAKE_WARN_UNUSED_CLI YES)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if (NOT XCODE AND NOT MSVC AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

message("CMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}")

# Add path to modules
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/")

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(LLAMA_STANDALONE ON)

    include(git-vars)

    # configure project version
    # TODO
else()
    set(LLAMA_STANDALONE OFF)
endif()

# Release name and semantic version, shown by --version, the build-info line and the server banners.
set(ALPHALLAMA_VERSION      "2.0.14")
set(ALPHALLAMA_VERSION_NAME "AlphaLlama v2")

option(LLAMA_USE_SYSTEM_GGML "Use system libggml" OFF)

option(LLAMA_WASM_MEM64 "llama: use 64-bit memory in WASM builds" ON)

if (EMSCRIPTEN)
    set(BUILD_SHARED_LIBS_DEFAULT OFF)

    # Use 64-bit memory to support backend_get_memory queries
    # TODO: analyze performance impact, see https://spidermonkey.dev/blog/2025/01/15/is-memory64-actually-worth-using
    if (LLAMA_WASM_MEM64)
      add_compile_options("-sMEMORY64=1")
      add_link_options("-sMEMORY64=1")
    endif()
    add_link_options("-sALLOW_MEMORY_GROWTH=1")

    option(LLAMA_WASM_SINGLE_FILE "llama: embed WASM inside the generated llama.js" OFF)
    option(LLAMA_BUILD_HTML "llama: build HTML file" ON)
    if (LLAMA_BUILD_HTML)
        set(CMAKE_EXECUTABLE_SUFFIX ".html")
    endif()
else()
    if (MINGW)
        set(BUILD_SHARED_LIBS_DEFAULT OFF)
    else()
        set(BUILD_SHARED_LIBS_DEFAULT ON)
    endif()
endif()

option(BUILD_SHARED_LIBS "build shared libraries" ${BUILD_SHARED_LIBS_DEFAULT})

# Debug logging (--debug, ALPHA_LOG_DBG) compiled in. Defaults to BUILD_SHARED_LIBS, so the shared-library release
# packages keep it; with it OFF the build also strips symbols and source paths (the hardening block below).
option(ALPHA_DEBUG_BUILD "Include debug logging strings in binary" ${BUILD_SHARED_LIBS})
if (ALPHA_DEBUG_BUILD)
    add_compile_definitions(ALPHA_DEBUG_BUILD)
endif()

# Testing build: the retrieval endpoints also return the retrieved document text. OFF by default.
option(ALPHA_INTERNAL "Return retrieved document text from the retrieval endpoints (testing)" OFF)
if (ALPHA_INTERNAL)
    add_compile_definitions(ALPHA_INTERNAL)
endif()

option(ALPHA_DELTANET "Enable DeltaNet pre-scan and state save/load" OFF)
if (ALPHA_DELTANET)
    add_compile_definitions(ALPHA_DELTANET)
endif()

# FlashInfer serving backend for alphallama-serve. Needs the CUDA toolkit and a FlashInfer checkout in
# vendor/flashinfer; without the checkout it is turned off for this configure.
option(ALPHA_FLASHINFER "Build the FlashInfer serving backend (requires CUDA toolkit)" ON)
if (ALPHA_FLASHINFER AND NOT EXISTS ${CMAKE_SOURCE_DIR}/vendor/flashinfer/include/flashinfer)
    message(WARNING "vendor/flashinfer not found, building without the FlashInfer backend. "
                    "Clone https://github.com/flashinfer-ai/flashinfer into vendor/flashinfer to enable it.")
    set(ALPHA_FLASHINFER OFF)
endif()


# Release hardening: strip source paths, disable RTTI
if (NOT ALPHA_DEBUG_BUILD)
    if (MSVC)
        add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/GR->")
        add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/d1trimfile:${CMAKE_SOURCE_DIR}/>")
        # CUDA host compiler: strip paths from CUDA_CHECK __FILE__ stringification
        add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/d1trimfile:${CMAKE_SOURCE_DIR}/>")
    else()
        # Note: -fno-rtti removed — llama.cpp uses dynamic_cast (speculative decoding)
        add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-fmacro-prefix-map=${CMAKE_SOURCE_DIR}/=>")
        add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fmacro-prefix-map=${CMAKE_SOURCE_DIR}/=>")
        # Strip symbols from release binaries (removes function names from nm/objdump)
        add_link_options(-s)
    endif()
endif()

if (WIN32)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()

if (MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:C>:/utf-8>")
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/utf-8>")
    add_compile_options("$<$<COMPILE_LANGUAGE:C>:/bigobj>")
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/bigobj>")
endif()

if (LLAMA_STANDALONE)
    # enable parallel builds for msbuild
    list(APPEND CMAKE_VS_GLOBALS UseMultiToolTask=true)
    list(APPEND CMAKE_VS_GLOBALS EnforceProcessCountAcrossBuilds=true)
endif()

if (CMAKE_SYSTEM_NAME STREQUAL "iOS")
    set(LLAMA_TOOLS_INSTALL_DEFAULT OFF)
else()
    set(LLAMA_TOOLS_INSTALL_DEFAULT ${LLAMA_STANDALONE})
endif()

#
# option list
#

# debug
option(LLAMA_ALL_WARNINGS           "llama: enable all compiler warnings"                   ON)
option(LLAMA_ALL_WARNINGS_3RD_PARTY "llama: enable all compiler warnings in 3rd party libs" OFF)

# build
option(LLAMA_FATAL_WARNINGS "llama: enable -Werror flag" OFF)

# sanitizers
option(LLAMA_SANITIZE_THREAD    "llama: enable thread sanitizer"    OFF)
option(LLAMA_SANITIZE_ADDRESS   "llama: enable address sanitizer"   OFF)
option(LLAMA_SANITIZE_UNDEFINED "llama: enable undefined sanitizer" OFF)

# utils
option(LLAMA_BUILD_COMMON "llama: build common utils library" ${LLAMA_STANDALONE})

# extra artifacts
option(LLAMA_BUILD_TESTS    "llama: build tests"          ${LLAMA_STANDALONE})
option(LLAMA_BUILD_TOOLS    "llama: build tools"          ${LLAMA_STANDALONE})
option(LLAMA_BUILD_EXAMPLES "llama: build examples"       ${LLAMA_STANDALONE})
option(LLAMA_BUILD_SERVER   "llama: build server example" ${LLAMA_STANDALONE})
option(LLAMA_BUILD_WEBUI    "llama: build the embedded Web UI for server"  ON)
option(LLAMA_TOOLS_INSTALL  "llama: install tools"        ${LLAMA_TOOLS_INSTALL_DEFAULT})
option(LLAMA_TESTS_INSTALL  "llama: install tests"        ON)

# 3rd party libs
option(LLAMA_OPENSSL    "llama: use openssl to support HTTPS" ON)
option(LLAMA_LLGUIDANCE "llama-common: include LLGuidance library for structured output in common utils" OFF)


# Required for relocatable CMake package
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/build-info.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/common.cmake)

if (NOT DEFINED LLAMA_BUILD_NUMBER)
    set(LLAMA_BUILD_NUMBER        ${BUILD_NUMBER})
endif()
if (NOT DEFINED LLAMA_BUILD_COMMIT)
    set(LLAMA_BUILD_COMMIT        ${BUILD_COMMIT})
endif()
set(LLAMA_INSTALL_VERSION 0.0.${LLAMA_BUILD_NUMBER})

# override ggml options
set(GGML_ALL_WARNINGS   ${LLAMA_ALL_WARNINGS})
set(GGML_FATAL_WARNINGS ${LLAMA_FATAL_WARNINGS})

# change the default for these ggml options
if (NOT DEFINED GGML_LLAMAFILE)
    set(GGML_LLAMAFILE_DEFAULT ON)
endif()

if (NOT DEFINED GGML_CUDA_GRAPHS)
    set(GGML_CUDA_GRAPHS_DEFAULT ON)
endif()

# transition helpers
function (llama_option_depr TYPE OLD)
    if (${OLD})
        set(NEW "${ARGV2}")
        if(NEW)
            message(${TYPE} "${OLD} is deprecated, use ${NEW} instead")
            set(${NEW} ON PARENT_SCOPE)
        else()
            message(${TYPE} "${OLD} is deprecated and will be ignored")
        endif()
    endif()
endfunction()

llama_option_depr(FATAL_ERROR LLAMA_CUBLAS              GGML_CUDA)
llama_option_depr(WARNING     LLAMA_CUDA                GGML_CUDA)
llama_option_depr(WARNING     LLAMA_METAL               GGML_METAL)
llama_option_depr(WARNING     LLAMA_METAL_EMBED_LIBRARY GGML_METAL_EMBED_LIBRARY)
llama_option_depr(WARNING     LLAMA_NATIVE              GGML_NATIVE)
llama_option_depr(WARNING     LLAMA_RPC                 GGML_RPC)
llama_option_depr(WARNING     LLAMA_SYCL                GGML_SYCL)
llama_option_depr(WARNING     LLAMA_SYCL_F16            GGML_SYCL_F16)
llama_option_depr(WARNING     LLAMA_CANN                GGML_CANN)
llama_option_depr(WARNING     LLAMA_CURL)

include("cmake/license.cmake")
license_add_file("alphallama" "LICENSE")

#
# 3rd-party
#

if (LLAMA_USE_SYSTEM_GGML)
    message(STATUS "Using system-provided libggml, skipping ggml build")
    find_package(ggml REQUIRED)
    add_library(ggml ALIAS ggml::ggml)
endif()

if (NOT TARGET ggml AND NOT LLAMA_USE_SYSTEM_GGML)
    set(GGML_BUILD_NUMBER ${LLAMA_BUILD_NUMBER})
    set(GGML_BUILD_COMMIT ${LLAMA_BUILD_COMMIT})
    add_subdirectory(ggml)
    # ... otherwise assume ggml is added by a parent CMakeLists.txt
endif()

#
# build the library
#

add_subdirectory(src)

#
# utils, programs, examples and tests
#

if (LLAMA_BUILD_COMMON)
    add_subdirectory(common)
    add_subdirectory(vendor/cpp-httplib)
endif()

if (LLAMA_BUILD_COMMON AND LLAMA_BUILD_TESTS AND NOT CMAKE_JS_VERSION)
    include(CTest)
    add_subdirectory(tests)
endif()

if (LLAMA_BUILD_COMMON AND LLAMA_BUILD_EXAMPLES)
    add_subdirectory(examples)
    add_subdirectory(pocs)
endif()

# AlphaInfer: a second inference engine with hand-written forwards for selected model families (alphainfer/),
# built on this tree's ggml. Also enables the alphainfer backend of alphallama-serve. Needs CUDA.
option(ALPHA_ALPHAINFER "Build the AlphaInfer engine and its alphallama-serve backend (CUDA only)" OFF)
if (ALPHA_ALPHAINFER)
    if (NOT GGML_CUDA)
        message(FATAL_ERROR "ALPHA_ALPHAINFER=ON needs GGML_CUDA=ON")
    endif()
    if (MSVC)
        # Windows: the engine library (aicore) builds because alphallama-serve links it; the developer tools and
        # benchmarks in alphainfer/ are Linux-only and stay out of the default build
        add_subdirectory(alphainfer EXCLUDE_FROM_ALL)
    else()
        add_subdirectory(alphainfer)
    endif()
endif()

# alphallama-latest: a second engine on a recent llama.cpp release plus our kernels (latest/), for model families this
# tree does not implement yet. It is its own CMake project (its ggml is a different version), built as one static
# executable next to alphallama-serve, which hands such models over to it. The backend switches carry over.
option(ALPHA_LATEST "Build alphallama-latest, the engine for the newest model families (latest/)" OFF)
set(ALPHA_LATEST_JOBS "" CACHE STRING "parallel jobs for the alphallama-latest build (empty = the generator's default)")
if (ALPHA_LATEST)
    include(ExternalProject)
    set(ALPHA_LATEST_ARGS
        -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_APP=OFF
        -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF)
    # GGML_CUDA_NCCL too: latest/ defaults it ON and links libnccl when the toolkit has it, which the packages do not ship
    foreach(v GGML_CUDA GGML_CUDA_NCCL GGML_METAL GGML_METAL_EMBED_LIBRARY GGML_NATIVE GGML_AVX GGML_AVX2 GGML_AVX512 GGML_FMA GGML_F16C
              GGML_BMI2 GGML_OPENMP CMAKE_CUDA_ARCHITECTURES CMAKE_TOOLCHAIN_FILE CMAKE_OSX_ARCHITECTURES
              CMAKE_OSX_DEPLOYMENT_TARGET CMAKE_C_COMPILER CMAKE_CXX_COMPILER CMAKE_CUDA_COMPILER CMAKE_MSVC_RUNTIME_LIBRARY
              CUDAToolkit_ROOT)
        if (DEFINED ${v})
            string(REPLACE ";" "|" val "${${v}}")   # lists (CUDA architectures) pass through LIST_SEPARATOR
            list(APPEND ALPHA_LATEST_ARGS "-D${v}=${val}")
        endif()
    endforeach()
    # the toolkit of the CUDA compiler, so the CUDA runtime it links matches the headers it compiled against (a box with
    # a distro CUDA in /usr linked its older libcudart: undefined cudaGetDeviceProperties_v2)
    if (NOT DEFINED CUDAToolkit_ROOT AND DEFINED CMAKE_CUDA_COMPILER)
        get_filename_component(alpha_cuda_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
        get_filename_component(alpha_cuda_root "${alpha_cuda_bin}" DIRECTORY)
        list(APPEND ALPHA_LATEST_ARGS "-DCUDAToolkit_ROOT=${alpha_cuda_root}")
    endif()
    set(ALPHA_LATEST_PARALLEL "")
    if (ALPHA_LATEST_JOBS)
        set(ALPHA_LATEST_PARALLEL --parallel ${ALPHA_LATEST_JOBS})
    endif()
    # alphallama-gestalt: the Gestalt engine server (latest/tools/gestalt) that `alphallama-serve --models` starts.
    # Linux only in the first build: the server is POSIX-only (fork, pipes, signal thread) and has not run on macOS,
    # where the front's memory check (nvidia-smi) does not apply; Windows and macOS builds make only alphallama-latest.
    set(ALPHA_LATEST_TARGETS llama-server)
    set(ALPHA_GESTALT_COPY "")
    if (NOT WIN32 AND NOT APPLE)
        list(APPEND ALPHA_LATEST_TARGETS llama-gestalt-server)
        set(ALPHA_GESTALT_COPY COMMAND ${CMAKE_COMMAND} -E copy <BINARY_DIR>/bin/llama-gestalt-server${CMAKE_EXECUTABLE_SUFFIX}
                                       ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/alphallama-gestalt${CMAKE_EXECUTABLE_SUFFIX})
    endif()
    ExternalProject_Add(alphallama-latest
        SOURCE_DIR      ${CMAKE_CURRENT_SOURCE_DIR}/latest
        BINARY_DIR      ${CMAKE_BINARY_DIR}/latest
        LIST_SEPARATOR  |
        CMAKE_ARGS      ${ALPHA_LATEST_ARGS}
        BUILD_COMMAND   ${CMAKE_COMMAND} --build <BINARY_DIR> --config Release --target ${ALPHA_LATEST_TARGETS} ${ALPHA_LATEST_PARALLEL}
        INSTALL_COMMAND ${CMAKE_COMMAND} -E copy <BINARY_DIR>/bin/llama-server${CMAKE_EXECUTABLE_SUFFIX}
                        ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/alphallama-latest${CMAKE_EXECUTABLE_SUFFIX}
                        ${ALPHA_GESTALT_COPY}
        BUILD_ALWAYS    ON
        USES_TERMINAL_BUILD ON)
endif()

if (LLAMA_BUILD_COMMON AND LLAMA_BUILD_TOOLS)
    add_subdirectory(tools)
endif()

# Automatically add all files from the 'licenses' directory
file(GLOB EXTRA_LICENSES "${CMAKE_SOURCE_DIR}/licenses/LICENSE-*")

foreach(FILE_PATH ${EXTRA_LICENSES})
    get_filename_component(FILE_NAME "${FILE_PATH}" NAME)
    string(REGEX REPLACE "^LICENSE-" "" NAME "${FILE_NAME}")
    license_add_file("${NAME}" "${FILE_PATH}")
endforeach()

if (LLAMA_BUILD_COMMON)
    license_generate(llama-common)
endif()

#
# install
#

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(LLAMA_INCLUDE_INSTALL_DIR ${CMAKE_INSTALL_INCLUDEDIR} CACHE PATH "Location of header  files")
set(LLAMA_LIB_INSTALL_DIR     ${CMAKE_INSTALL_LIBDIR}     CACHE PATH "Location of library files")
set(LLAMA_BIN_INSTALL_DIR     ${CMAKE_INSTALL_BINDIR}     CACHE PATH "Location of binary  files")

set(LLAMA_PUBLIC_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/include/llama.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/llama-cpp.h)

set_target_properties(llama
    PROPERTIES
        PUBLIC_HEADER "${LLAMA_PUBLIC_HEADERS}")

install(TARGETS llama LIBRARY PUBLIC_HEADER)

if (LLAMA_BUILD_COMMON)
    install(TARGETS llama-common LIBRARY)
endif()

configure_package_config_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/llama-config.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/llama-config.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/llama
    PATH_VARS LLAMA_INCLUDE_INSTALL_DIR
              LLAMA_LIB_INSTALL_DIR
              LLAMA_BIN_INSTALL_DIR )

write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/llama-version.cmake
    VERSION ${LLAMA_INSTALL_VERSION}
    COMPATIBILITY SameMajorVersion)

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/llama-config.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/llama-version.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/llama)

install(
    FILES convert_hf_to_gguf.py
    PERMISSIONS
        OWNER_READ
        OWNER_WRITE
        OWNER_EXECUTE
        GROUP_READ
        GROUP_EXECUTE
        WORLD_READ
        WORLD_EXECUTE
    DESTINATION ${CMAKE_INSTALL_BINDIR})

configure_file(cmake/llama.pc.in
        "${CMAKE_CURRENT_BINARY_DIR}/llama.pc"
        @ONLY)

install(FILES "${CMAKE_CURRENT_BINARY_DIR}/llama.pc"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
