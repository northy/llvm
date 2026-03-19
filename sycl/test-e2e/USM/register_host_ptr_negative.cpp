//==-- register_host_ptr_negative.cpp - USM host ptr registration negatives -==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// RUN: %{build} -o %t.out
// RUN: %{run} %t.out

#include <sycl/detail/core.hpp>
#include <sycl/usm.hpp>

#include <cassert>
#include <cstdlib>

using namespace sycl;

int main() {
  queue Q;
  context Ctx = Q.get_context();

  if (!Q.get_device().has(sycl::aspect::usm_host_allocations))
    return 0;

  // Null pointer registration should fail with nullptr.
  auto *NullReg = sycl::ext::oneapi::experimental::register_host_ptr(
      static_cast<int *>(nullptr), 1, Q);
  assert(NullReg == nullptr);

  // Zero-size registration should fail with nullptr.
  int *Raw = static_cast<int *>(std::malloc(sizeof(int)));
  assert(Raw != nullptr);

  auto *ZeroSizeReg =
      sycl::ext::oneapi::experimental::register_host_ptr(Raw, 0, Q);
  assert(ZeroSizeReg == nullptr);

  // unregister_host_ptr(nullptr, ...) is a valid no-op.
  sycl::ext::oneapi::experimental::unregister_host_ptr(
      static_cast<const void *>(nullptr), Ctx);

  std::free(Raw);
  return 0;
}
