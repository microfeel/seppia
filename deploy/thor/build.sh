#!/bin/bash
set -e
R=/zeekr_data/toolchain/rootfs
SRC=/zeekr_data/seppia/src
BLD=/zeekr_data/seppia/build
export PATH="$R/usr/bin:$R/usr/local/cuda-12.8/bin:$PATH"
export LD_LIBRARY_PATH="$R/usr/lib/aarch64-linux-gnu:$R/lib/aarch64-linux-gnu:$R/usr/local/cuda-12.8/targets/aarch64-linux/lib:$LD_LIBRARY_PATH"
cmake -S "$SRC" -B "$BLD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$R/usr/bin/gcc" -DCMAKE_CXX_COMPILER="$R/usr/bin/g++" \
  -DCMAKE_CUDA_COMPILER="$R/usr/local/cuda-12.8/bin/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER="$R/usr/bin/g++" \
  -DCUDAToolkit_ROOT="$R/usr/local/cuda-12.8" \
  -DCMAKE_C_FLAGS="--sysroot=$R" -DCMAKE_CXX_FLAGS="--sysroot=$R" \
  -DCMAKE_CUDA_FLAGS="-Xcompiler=--sysroot=$R" \
  -DCMAKE_EXE_LINKER_FLAGS="--sysroot=$R -Wl,--allow-shlib-undefined -L$R/usr/local/cuda-12.8/targets/aarch64-linux/lib" \
  -DCMAKE_SHARED_LINKER_FLAGS="--sysroot=$R -Wl,--allow-shlib-undefined -L$R/usr/local/cuda-12.8/targets/aarch64-linux/lib" \
  -DCMAKE_CUDA_ARCHITECTURES=101-real \
  -DSEPPIA_BUILD_TESTS=OFF -DSEPPIA_BUILD_CLI=ON \
  -DSEPPIA_PORTABLE_RUNTIME=OFF
