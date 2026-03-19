//===----------- usm.cpp - LLVM Offload Adapter  --------------------------===//
//
// Copyright (C) 2025 Intel Corporation
//
// Part of the Unified-Runtime Project, under the Apache License v2.0 with LLVM
// Exceptions. See LICENSE.TXT
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <OffloadAPI.h>
#include <unified-runtime/ur_api.h>
#include <ur/ur.hpp>

#include "context.hpp"
#include "device.hpp"
#include "ur2offload.hpp"

UR_APIEXPORT ur_result_t UR_APICALL urUSMHostAlloc(ur_context_handle_t hContext,
                                                   const ur_usm_desc_t *,
                                                   ur_usm_pool_handle_t,
                                                   size_t size, void **ppMem) {
  OL_RETURN_ON_ERR(olMemAlloc(hContext->Device->OffloadDevice,
                              OL_ALLOC_TYPE_HOST, size, ppMem));

  hContext->AllocTypeMap.insert_or_assign(
      *ppMem, alloc_info_t{OL_ALLOC_TYPE_HOST, size});
  return UR_RESULT_SUCCESS;
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMDeviceAlloc(
    ur_context_handle_t hContext, ur_device_handle_t, const ur_usm_desc_t *,
    ur_usm_pool_handle_t, size_t size, void **ppMem) {
  OL_RETURN_ON_ERR(olMemAlloc(hContext->Device->OffloadDevice,
                              OL_ALLOC_TYPE_DEVICE, size, ppMem));

  hContext->AllocTypeMap.insert_or_assign(
      *ppMem, alloc_info_t{OL_ALLOC_TYPE_DEVICE, size});
  return UR_RESULT_SUCCESS;
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMSharedAlloc(
    ur_context_handle_t hContext, ur_device_handle_t, const ur_usm_desc_t *,
    ur_usm_pool_handle_t, size_t size, void **ppMem) {
  OL_RETURN_ON_ERR(olMemAlloc(hContext->Device->OffloadDevice,
                              OL_ALLOC_TYPE_MANAGED, size, ppMem));

  hContext->AllocTypeMap.insert_or_assign(
      *ppMem, alloc_info_t{OL_ALLOC_TYPE_MANAGED, size});
  return UR_RESULT_SUCCESS;
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMFree(ur_context_handle_t hContext,
                                              void *pMem) {
  hContext->AllocTypeMap.erase(pMem);
  return offloadResultToUR(olMemFree(pMem));
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMGetMemAllocInfo(
    ur_context_handle_t hContext, const void *pMem, ur_usm_alloc_info_t propName,
    size_t propSize, void *pPropValue, size_t *pPropSizeRet) {
  UrReturnHelper ReturnValue(propSize, pPropValue, pPropSizeRet);
  auto Entry = hContext->getAllocEntry(pMem);
  if (!Entry)
    return UR_RESULT_ERROR_INVALID_VALUE;

  const alloc_info_t &Info = Entry->second;

  switch (propName) {
  case UR_USM_ALLOC_INFO_TYPE:
    switch (Info.Type) {
    case OL_ALLOC_TYPE_HOST:
      return ReturnValue(UR_USM_TYPE_HOST);
    case OL_ALLOC_TYPE_DEVICE:
      return ReturnValue(UR_USM_TYPE_DEVICE);
    case OL_ALLOC_TYPE_MANAGED:
      return ReturnValue(UR_USM_TYPE_SHARED);
    default:
      return ReturnValue(UR_USM_TYPE_UNKNOWN);
    }
  case UR_USM_ALLOC_INFO_BASE_PTR:
    return ReturnValue(Entry->first);
  case UR_USM_ALLOC_INFO_SIZE:
    return ReturnValue(Info.Size);
  case UR_USM_ALLOC_INFO_DEVICE:
    return ReturnValue(hContext->Device);
  default:
    return UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION;
  }
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMImportExp(ur_context_handle_t hContext,
                                                   void *HostPtr,
                                                   size_t Size) {
  UR_ASSERT(hContext, UR_RESULT_ERROR_INVALID_NULL_HANDLE);
  UR_ASSERT(HostPtr, UR_RESULT_ERROR_INVALID_NULL_POINTER);
  UR_ASSERT(Size > 0, UR_RESULT_ERROR_INVALID_SIZE);

  hContext->AllocTypeMap.insert_or_assign(
      HostPtr, alloc_info_t{OL_ALLOC_TYPE_HOST, Size});
  return UR_RESULT_SUCCESS;
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMReleaseExp(ur_context_handle_t hContext,
                                                    void *HostPtr) {
  UR_ASSERT(hContext, UR_RESULT_ERROR_INVALID_NULL_HANDLE);
  UR_ASSERT(HostPtr, UR_RESULT_ERROR_INVALID_NULL_POINTER);

  hContext->AllocTypeMap.erase(HostPtr);
  return UR_RESULT_SUCCESS;
}
