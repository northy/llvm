//===--------- context.hpp - OpenCL Adapter ---------------------------===//
//
// Copyright (C) 2023 Intel Corporation
//
// Part of the Unified-Runtime Project, under the Apache License v2.0 with LLVM
// Exceptions. See LICENSE.TXT
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#pragma once

#include "adapter.hpp"
#include "common.hpp"
#include "common/ur_ref_count.hpp"
#include "device.hpp"

#include <cstdint>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

struct ur_context_handle_t_ : ur::opencl::handle_base {
  using native_type = cl_context;
  native_type CLContext;
  std::vector<ur_device_handle_t> Devices;
  uint32_t DeviceCount;
  bool IsNativeHandleOwned = true;
  ur::RefCount RefCount;
  mutable std::mutex ImportedHostPtrsMutex;
  std::unordered_map<void *, size_t> ImportedHostPtrs;

  ur_context_handle_t_(const ur_context_handle_t_ &) = delete;
  ur_context_handle_t_ &operator=(const ur_context_handle_t_ &) = delete;

  ur_context_handle_t_(native_type Ctx, uint32_t DevCount,
                       const ur_device_handle_t *phDevices)
      : handle_base(), CLContext(Ctx), DeviceCount(DevCount) {
    for (uint32_t i = 0; i < DeviceCount; i++) {
      Devices.emplace_back(phDevices[i]);
      urDeviceRetain(phDevices[i]);
    }
  }

  static ur_result_t makeWithNative(native_type Ctx, uint32_t DevCount,
                                    const ur_device_handle_t *phDevices,
                                    ur_context_handle_t &Context);

  void addImportedHostPtr(void *Ptr, size_t Size) {
    std::lock_guard<std::mutex> Lock(ImportedHostPtrsMutex);
    ImportedHostPtrs.insert_or_assign(Ptr, Size);
  }

  void removeImportedHostPtr(void *Ptr) {
    std::lock_guard<std::mutex> Lock(ImportedHostPtrsMutex);
    ImportedHostPtrs.erase(Ptr);
  }

  std::optional<std::pair<void *, size_t>>
  getImportedHostPtrInfo(const void *Ptr) const {
    std::lock_guard<std::mutex> Lock(ImportedHostPtrsMutex);
    const uintptr_t Addr = reinterpret_cast<uintptr_t>(Ptr);
    for (const auto &[Base, Size] : ImportedHostPtrs) {
      const uintptr_t BaseAddr = reinterpret_cast<uintptr_t>(Base);
      if (Addr >= BaseAddr && Addr < BaseAddr + Size) {
        return std::make_pair(Base, Size);
      }
    }
    return std::nullopt;
  }

  ~ur_context_handle_t_() noexcept {
    // If we're reasonably sure this context is about to be destroyed we should
    // clear the ext function pointer cache. This isn't foolproof sadly but it
    // should drastically reduce the chances of the pathological case described
    // in the comments in common.hpp.
    ur::cl::getAdapter()->fnCache.clearCache(CLContext);

    for (uint32_t i = 0; i < DeviceCount; i++) {
      urDeviceRelease(Devices[i]);
    }
    if (IsNativeHandleOwned) {
      clReleaseContext(CLContext);
    }
  }
};
