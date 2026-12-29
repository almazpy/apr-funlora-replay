"""Run a trial with fewer CUDA multiprocessors, without changing host settings."""

import runpy
import sys

import torch


def main():
    from cuda.bindings import driver
    from torch.cuda.green_contexts import GreenContext

    count = int(sys.argv[1])
    module = sys.argv[2]
    sys.argv = sys.argv[2:]
    torch.empty(1, device="cuda")
    context = GreenContext.create(count)
    context.set_context()
    try:
        stream = torch.cuda.Stream()
    finally:
        # The stream retains its SM allocation. Restore the primary context
        # before running training code, which can change the current context.
        context.pop_context()
    with torch.cuda.stream(stream):
        for candidate in (stream, torch.cuda.Stream()):
            status, green = driver.cuStreamGetGreenCtx(candidate.cuda_stream)
            if status or not int(green):
                raise RuntimeError("CUDA stream has no green context")
            status, resource = driver.cuGreenCtxGetDevResource(
                green, driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
            )
            if status or resource.sm.smCount > count:
                raise RuntimeError("unexpected CUDA SM allocation")
        print("CUDA green context", resource.sm.smCount, "SMs", flush=True)
        runpy.run_module(module, run_name="__main__", alter_sys=True)
        stream.synchronize()


if __name__ == "__main__":
    main()
