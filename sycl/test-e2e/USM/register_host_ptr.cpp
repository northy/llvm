//==------ register_host_ptr.cpp - USM host pointer registration test ------==//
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

  constexpr size_t N = 64;
  constexpr size_t Size = N * sizeof(int);

  // unregister_host_ptr should release USM registration but keep ownership
  // with the caller.
  int *HostPtr = static_cast<int *>(std::malloc(Size));
  assert(HostPtr != nullptr);
  for (size_t i = 0; i < N; ++i)
    HostPtr[i] = static_cast<int>(i);

  int *Registered =
      sycl::ext::oneapi::experimental::register_host_ptr(HostPtr, N, Q);
  assert(Registered == HostPtr);
  assert(get_pointer_type(Registered, Ctx) == usm::alloc::host);

  int *Tmp = sycl::malloc_shared<int>(N, Q);
  if (Tmp != nullptr) {
    Q.memcpy(Tmp, Registered, Size).wait();
    for (size_t i = 0; i < N; ++i)
      assert(Tmp[i] == static_cast<int>(i));
    sycl::free(Tmp, Q);
  }

  sycl::ext::oneapi::experimental::unregister_host_ptr(Registered, Q);
  assert(get_pointer_type(Registered, Ctx) == usm::alloc::unknown);
  std::free(Registered);

  // sycl::free should unregister and then free registered host allocations.
  int *OwnedBySycl = static_cast<int *>(std::malloc(Size));
  assert(OwnedBySycl != nullptr);
  for (size_t i = 0; i < N; ++i)
    OwnedBySycl[i] = static_cast<int>(N - i);

  Registered =
      sycl::ext::oneapi::experimental::register_host_ptr(OwnedBySycl, N, Ctx);
  assert(Registered == OwnedBySycl);
  assert(get_pointer_type(Registered, Ctx) == usm::alloc::host);

  sycl::free(Registered, Ctx);

  return 0;
}
