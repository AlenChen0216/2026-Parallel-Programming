#include "host_fe.h"
#include "helper.h"
#include <stdio.h>
#include <stdlib.h>
#ifdef HW6_PROFILE
#include <time.h>

static double elapsed_ms(struct timespec start, struct timespec end)
{
    return (end.tv_sec - start.tv_sec) * 1000.0 +
           (end.tv_nsec - start.tv_nsec) / 1000000.0;
}
#endif

void host_fe(int filter_width,
             float *filter,
             int image_height,
             int image_width,
             float *input_image,
             float *output_image,
             cl_device_id *device,
             cl_context *context,
             cl_program *program)
{
#ifdef HW6_PROFILE
    struct timespec start, setup_done, kernel_done, read_done, cleanup_done;
    cl_event kernel_event = NULL;
    cl_ulong device_start, device_end;
    const cl_queue_properties queue_properties[] = {
        CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0
    };
    clock_gettime(CLOCK_MONOTONIC, &start);
#else
    const cl_queue_properties *queue_properties = NULL;
#endif
    cl_int status;
    size_t filter_size = (size_t)filter_width * filter_width;
    cl_mem Input = NULL, Filter = NULL, Output = NULL;
    cl_command_queue queue = clCreateCommandQueueWithProperties(*context, *device, queue_properties, &status);
    cl_kernel kernel = clCreateKernel(*program, "convolution", &status);

    size_t img_size = (size_t)image_width * image_height;

    Input = clCreateBuffer(*context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (img_size * sizeof(float)), input_image, &status);
    Filter = clCreateBuffer(*context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (filter_size * sizeof(float)), filter, &status);
    Output = clCreateBuffer(*context, CL_MEM_WRITE_ONLY, (img_size * sizeof(float)), NULL, &status);

    cl_uint fw = (cl_uint) filter_width;
    cl_uint h = (cl_uint) image_height;
    cl_uint w = (cl_uint) image_width;

    status = clSetKernelArg(kernel, 0, sizeof(Input), &Input);
    status = clSetKernelArg(kernel, 1, sizeof(Filter), &Filter);
    status = clSetKernelArg(kernel, 2, sizeof(Output), &Output);
    status = clSetKernelArg(kernel, 3, sizeof(fw), &fw);
    status = clSetKernelArg(kernel, 4, sizeof(h), &h);
    status = clSetKernelArg(kernel, 5, sizeof(w), &w);

#ifdef HW6_PROFILE
    clock_gettime(CLOCK_MONOTONIC, &setup_done);
    status = clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &img_size, NULL, 0, NULL, &kernel_event);
    CHECK(status, "clEnqueueNDRangeKernel");
    status = clWaitForEvents(1, &kernel_event);
    CHECK(status, "clWaitForEvents");
    clock_gettime(CLOCK_MONOTONIC, &kernel_done);
    status = clGetEventProfilingInfo(kernel_event, CL_PROFILING_COMMAND_START,
                                     sizeof(device_start), &device_start, NULL);
    CHECK(status, "clGetEventProfilingInfo start");
    status = clGetEventProfilingInfo(kernel_event, CL_PROFILING_COMMAND_END,
                                     sizeof(device_end), &device_end, NULL);
    CHECK(status, "clGetEventProfilingInfo end");
    clReleaseEvent(kernel_event);
#else
    status = clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &img_size, NULL, 0, NULL, NULL);
#endif
    status = clEnqueueReadBuffer(queue, Output, CL_TRUE, 0, (img_size * sizeof(float)), output_image, 0, NULL, NULL);
#ifdef HW6_PROFILE
    CHECK(status, "clEnqueueReadBuffer");
    clock_gettime(CLOCK_MONOTONIC, &read_done);
#endif

    clReleaseMemObject(Input);
    clReleaseMemObject(Output);
    clReleaseMemObject(Filter);
    clReleaseKernel(kernel);
    clReleaseCommandQueue(queue);
#ifdef HW6_PROFILE
    clock_gettime(CLOCK_MONOTONIC, &cleanup_done);
    fprintf(stderr,
            "host_fe ms: setup %.3f, launch/wait %.3f, device kernel %.3f, read %.3f, cleanup %.3f, total %.3f\n",
            elapsed_ms(start, setup_done),
            elapsed_ms(setup_done, kernel_done),
            (device_end - device_start) / 1000000.0,
            elapsed_ms(kernel_done, read_done),
            elapsed_ms(read_done, cleanup_done),
            elapsed_ms(start, cleanup_done));
#endif
}
