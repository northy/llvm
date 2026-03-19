//==- register_host_ptr_matmul.cpp - std::vector USM registration matmul test -==//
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
#include <cmath>
#include <vector>

using namespace sycl;

int main() {
  queue Q;
  context Ctx = Q.get_context();

  if (!Q.get_device().has(sycl::aspect::usm_host_allocations))
    return 0;

  constexpr size_t M = 32;
  constexpr size_t K = 48;
  constexpr size_t N = 24;

  std::vector<float> A(M * K);
  std::vector<float> B(K * N);
  std::vector<float> C(M * N, 0.0f);
  std::vector<float> Ref(M * N, 0.0f);

  for (size_t i = 0; i < M; ++i) {
    for (size_t j = 0; j < K; ++j) {
      A[i * K + j] = static_cast<float>((i + j) % 7 + 1);
    }
  }
  for (size_t i = 0; i < K; ++i) {
    for (size_t j = 0; j < N; ++j) {
      B[i * N + j] = static_cast<float>((i * 3 + j) % 5 + 1);
    }
  }

  for (size_t i = 0; i < M; ++i) {
    for (size_t j = 0; j < N; ++j) {
      float Sum = 0.0f;
      for (size_t k = 0; k < K; ++k) {
        Sum += A[i * K + k] * B[k * N + j];
      }
      Ref[i * N + j] = Sum;
    }
  }

  float *AReg =
      ext::oneapi::experimental::register_host_ptr(A.data(), A.size(), Q);
  float *BReg =
      ext::oneapi::experimental::register_host_ptr(B.data(), B.size(), Q);
  float *CReg =
      ext::oneapi::experimental::register_host_ptr(C.data(), C.size(), Q);

  assert(AReg == A.data());
  assert(BReg == B.data());
  assert(CReg == C.data());

  assert(get_pointer_type(AReg, Ctx) == usm::alloc::host);
  assert(get_pointer_type(BReg, Ctx) == usm::alloc::host);
  assert(get_pointer_type(CReg, Ctx) == usm::alloc::host);

  Q.parallel_for(range<2>(M, N), [=](id<2> Idx) {
     const size_t Row = Idx[0];
     const size_t Col = Idx[1];
     float Sum = 0.0f;
     for (size_t kk = 0; kk < K; ++kk) {
       Sum += AReg[Row * K + kk] * BReg[kk * N + Col];
     }
     CReg[Row * N + Col] = Sum;
   }).wait();

  ext::oneapi::experimental::unregister_host_ptr(AReg, Q);
  ext::oneapi::experimental::unregister_host_ptr(BReg, Q);
  ext::oneapi::experimental::unregister_host_ptr(CReg, Q);

  assert(get_pointer_type(A.data(), Ctx) == usm::alloc::unknown);
  assert(get_pointer_type(B.data(), Ctx) == usm::alloc::unknown);
  assert(get_pointer_type(C.data(), Ctx) == usm::alloc::unknown);

  constexpr float Eps = 1e-4f;
  for (size_t i = 0; i < M * N; ++i) {
    assert(std::fabs(C[i] - Ref[i]) < Eps);
  }

  return 0;
}
