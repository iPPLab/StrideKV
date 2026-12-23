cmake_minimum_required(VERSION 3.26.4 FATAL_ERROR)
project(freekv_cpp LANGUAGES CXX CUDA)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Python REQUIRED COMPONENTS Interpreter Development)
find_package(Torch REQUIRED)
find_library(TORCH_PYTHON_LIBRARY torch_python PATH "${TORCH_INSTALL_PREFIX}/lib")

add_subdirectory(${CMAKE_SOURCE_DIR}/../third_party/pybind11 ${CMAKE_BINARY_DIR}/pybind11)
file(GLOB CPP_SOURCES "src/*.cu" "src/*.cpp")
pybind11_add_module(freekv_cpp MODULE ${PYTORCH_CPP_SOURCES} ${CPP_SOURCES})

target_include_directories(freekv_cpp PRIVATE ${CMAKE_SOURCE_DIR}/../third_party/pybind11/include)
target_include_directories(freekv_cpp PRIVATE ${CMAKE_SOURCE_DIR}/../third_party/flashinfer/include)
target_include_directories(freekv_cpp PRIVATE ${CMAKE_SOURCE_DIR}/../third_party/freekv_cutlass/include)
target_include_directories(freekv_cpp PRIVATE ${CMAKE_SOURCE_DIR}/../third_party/freekv_cutlass/tools/util/include)
target_compile_options(freekv_cpp PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda --expt-relaxed-constexpr>
  # PyTorch 2.3's CUDA CMake package can leave the Release CUDA flags empty.
  # Keep custom scorer/selector/recall kernels optimized after a clean build.
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3>
)

target_compile_definitions(freekv_cpp PRIVATE FLASHINFER_ENABLE_BF16)

set_target_properties(freekv_cpp
PROPERTIES CXX_STANDARD                        17
           CXX_STANDARD_REQUIRED               ON
           CUDA_STANDARD                       17
           CUDA_STANDARD_REQUIRED              ON
           POSITION_INDEPENDENT_CODE           ON
           INTERFACE_POSITION_INDEPENDENT_CODE ON)

include(${CMAKE_SOURCE_DIR}/../third_party/raft/cpp/template/cmake/thirdparty/fetch_rapids.cmake)
include(rapids-cmake)
include(rapids-cpm)
include(rapids-cuda)
include(rapids-export)
include(rapids-find)

rapids_cpm_init()
set(LOCAL_RAFT_CPP_SOURCE_DIR ${CMAKE_SOURCE_DIR}/../third_party/raft/cpp)
set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(BUILD_PRIMS_BENCH OFF CACHE BOOL "" FORCE)
set(BUILD_ANN_BENCH OFF CACHE BOOL "" FORCE)
set(BUILD_CAGRA_HNSWLIB OFF CACHE BOOL "" FORCE)
set(RAFT_COMPILE_LIBRARY OFF CACHE BOOL "" FORCE)
add_subdirectory(${LOCAL_RAFT_CPP_SOURCE_DIR} ${CMAKE_BINARY_DIR}/raft_external)
# include(${CMAKE_SOURCE_DIR}/../../3rdparty/raft/cpp/template/cmake/thirdparty/get_raft.cmake)

target_link_libraries(freekv_cpp PRIVATE ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY} Python::Python pybind11::module raft::raft)
