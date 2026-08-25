/* Regression test for explicit ROCm device selection.
 *
 * The command-line argument is a HIP-visible device index.  The allocation
 * uses logical tier 0, which must remain mapped to that configured device. */

#include "ds4_gpu.h"
#include "ds4_gpu_mgpu.h"

#include <hip/hip_runtime_api.h>

#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int parse_device_index(const char *arg, int *device_index) {
    char *end = NULL;

    errno = 0;
    long value = strtol(arg, &end, 10);
    if (errno == ERANGE || end == arg || *end != '\0' ||
        value < 0 || value > INT_MAX) {
        return 0;
    }
    *device_index = (int)value;
    return 1;
}

int main(int argc, char **argv) {
    int requested_device = 0;
    if (argc > 2 ||
        (argc == 2 && !parse_device_index(argv[1], &requested_device))) {
        fprintf(stderr, "usage: %s [hip-visible-device-index]\n", argv[0]);
        return 2;
    }

    ds4_gpu_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_gpus = 1;
    cfg.device_indices[0] = requested_device;
    cfg.vram_bytes[0] = 64u * 1024u * 1024u;

    if (!ds4_gpu_init_multi(&cfg)) {
        fprintf(stderr,
                "FAIL: could not initialize HIP-visible device %d\n",
                requested_device);
        return 1;
    }

    int status = 1;
    int active_device = -1;
    int tensor_tier = -1;
    hipError_t hip_status = hipSuccess;
    ds4_gpu_tensor tensor;
    memset(&tensor, 0, sizeof(tensor));
    tensor.device_id = -1;
    if (ds4_gpu_tensor_alloc_on(&tensor, 0, UINT64_C(4096)) != 0) {
        fprintf(stderr,
                "FAIL: allocation on tier 0 for HIP-visible device %d failed\n",
                requested_device);
        goto cleanup;
    }

    hip_status = hipGetDevice(&active_device);
    if (hip_status != hipSuccess || active_device != requested_device) {
        fprintf(stderr,
                "FAIL: requested HIP-visible device %d, active device is %d (%s)\n",
                requested_device,
                active_device,
                hip_status == hipSuccess ? "no HIP error" :
                                           hipGetErrorString(hip_status));
        ds4_gpu_tensor_free_in_place(&tensor);
        goto cleanup;
    }
    tensor_tier = ds4_gpu_tensor_device(&tensor);
    if (tensor_tier != 0) {
        fprintf(stderr,
                "FAIL: allocation on logical tier 0 reports tier %d\n",
                tensor_tier);
        ds4_gpu_tensor_free_in_place(&tensor);
        goto cleanup;
    }

    ds4_gpu_tensor_free_in_place(&tensor);
    status = 0;

cleanup:
    ds4_gpu_cleanup();
    if (status == 0) {
        printf("PASS: ROCm selected HIP-visible device %d as logical tier 0\n",
               requested_device);
    }
    return status;
}
