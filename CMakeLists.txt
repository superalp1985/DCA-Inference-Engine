cmake_minimum_required(VERSION 3.15)
project(dca_transformer VERSION 0.1.0 LANGUAGES CXX)

option(CA_BUILD_TESTS "Build local smoke tests" ON)
option(CA_ENABLE_OPENMP "Enable OpenMP when available" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/W4 /permissive- /Zc:__cplusplus /utf-8)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -Wno-unused-parameter -fwrapv)
endif()

add_library(dca_core STATIC
    src/dca_core/integer_ring.cpp
    src/dca_core/dca_ops_impl.cpp
)
target_include_directories(dca_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_library(dca_tensor STATIC
    src/dca_tensor/integer_matmul.cpp
)
target_link_libraries(dca_tensor PUBLIC dca_core)
target_include_directories(dca_tensor PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_library(dca_gguf STATIC
    src/gguf_reader/gguf.cpp
    src/gguf_reader/k_quant.cpp
    src/gguf_reader/weight_loader.cpp
)
target_link_libraries(dca_gguf PUBLIC dca_tensor)
target_include_directories(dca_gguf PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_library(dca_tokenizer STATIC
    src/tokenizer/qwen_vocab.cpp
)
target_link_libraries(dca_tokenizer PUBLIC dca_gguf)
target_include_directories(dca_tokenizer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_library(dca_transformer STATIC
    src/sampling/dca_sampler.cpp
    src/transformer/dca_layer.cpp
    src/transformer/dca_norm.cpp
    src/transformer/discrete_softmax.cpp
    src/transformer/kv_cache.cpp
    src/model/qwen3_5.cpp
)
target_link_libraries(dca_transformer PUBLIC dca_gguf dca_tokenizer)
target_include_directories(dca_transformer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)

if(CA_ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(dca_transformer PUBLIC OpenMP::OpenMP_CXX)
        target_compile_definitions(dca_transformer PUBLIC DCA_USE_OPENMP=1)
    endif()
endif()

add_executable(dca_transformer_exe src/main.cpp)
target_link_libraries(dca_transformer_exe PRIVATE dca_transformer)
set_target_properties(dca_transformer_exe PROPERTIES OUTPUT_NAME dca_transformer)

if(CA_BUILD_TESTS)
    enable_testing()

    add_executable(dca_test_components src/test_components.cpp)
    target_link_libraries(dca_test_components PRIVATE dca_transformer)
    add_test(NAME dca_test_components COMMAND dca_test_components)

    add_executable(dca_test_e2e src/test_e2e.cpp)
    target_link_libraries(dca_test_e2e PRIVATE dca_transformer)
    add_test(NAME dca_test_e2e COMMAND dca_test_e2e)
endif()

install(TARGETS dca_transformer dca_transformer_exe
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

install(DIRECTORY src/
    DESTINATION include/dca_transformer
    FILES_MATCHING PATTERN "*.hpp"
)

install(FILES README.md LICENSE NOTICE CONTRIBUTING.md SECURITY.md CODE_OF_CONDUCT.md
    DESTINATION share/dca_transformer
)
