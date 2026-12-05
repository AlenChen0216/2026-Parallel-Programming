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

struct event_times {
    cl_ulong queued, submitted, started, ended;
};

static struct event_times get_event_times(cl_event event)
{
    struct event_times times;
    cl_int status;
    status = clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_QUEUED, sizeof(times.queued), &times.queued, NULL);
    CHECK(status, "profiling queued");
    status = clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_SUBMIT, sizeof(times.submitted), &times.submitted, NULL);
    CHECK(status, "profiling submit");
    status = clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(times.started), &times.started, NULL);
    CHECK(status, "profiling start");
    status = clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(times.ended), &times.ended, NULL);
    CHECK(status, "profiling end");
    return times;
}

static void print_event_times(const char *name, struct event_times times)
{
    fprintf(stderr, "  %-12s queued->submit %.3f, submit->start %.3f, execution %.3f ms\n",
            name, (times.submitted - times.queued) / 1000000.0,
            (times.started - times.submitted) / 1000000.0,
            (times.ended - times.started) / 1000000.0);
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
    struct timespec start, setup_done, writes_done, kernel_enqueued, read_enqueued, read_done, cleanup_done;
    cl_event input_event = NULL, filter_event = NULL, kernel_event = NULL, read_event = NULL;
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
    const size_t local_size[2] = {32, 32};
    size_t global_size[2] = {
        ((size_t)image_width + local_size[0] - 1) / local_size[0] * local_size[0],
        ((size_t)image_height + local_size[1] - 1) / local_size[1] * local_size[1]
    };

#ifdef HW6_PROFILE
    Input = clCreateBuffer(*context, CL_MEM_READ_ONLY | CL_MEM_HOST_WRITE_ONLY, img_size * sizeof(float), NULL, &status);
    CHECK(status, "clCreateBuffer input");
    Filter = clCreateBuffer(*context, CL_MEM_READ_ONLY | CL_MEM_HOST_WRITE_ONLY, filter_size * sizeof(float), NULL, &status);
    CHECK(status, "clCreateBuffer filter");
#else
    Input = clCreateBuffer(*context, CL_MEM_READ_ONLY | CL_MEM_HOST_WRITE_ONLY, img_size * sizeof(float), NULL, &status);
    Filter = clCreateBuffer(*context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR | CL_MEM_HOST_NO_ACCESS, filter_size * sizeof(float), filter, &status);
#endif
    Output = clCreateBuffer(*context, CL_MEM_WRITE_ONLY | CL_MEM_HOST_READ_ONLY, img_size * sizeof(float), NULL, &status);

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
    status = clEnqueueWriteBuffer(queue, Input, CL_FALSE, 0, img_size * sizeof(float),
                                  input_image, 0, NULL, &input_event);
    CHECK(status, "clEnqueueWriteBuffer input");
    status = clEnqueueWriteBuffer(queue, Filter, CL_FALSE, 0, filter_size * sizeof(float),
                                  filter, 0, NULL, &filter_event);
    CHECK(status, "clEnqueueWriteBuffer filter");
    clock_gettime(CLOCK_MONOTONIC, &writes_done);
    status = clEnqueueNDRangeKernel(queue, kernel, 2, NULL, global_size, local_size, 0, NULL, &kernel_event);
    CHECK(status, "clEnqueueNDRangeKernel");
    clock_gettime(CLOCK_MONOTONIC, &kernel_enqueued);
    status = clEnqueueReadBuffer(queue, Output, CL_FALSE, 0, img_size * sizeof(float),
                                 output_image, 0, NULL, &read_event);
    CHECK(status, "clEnqueueReadBuffer");
    clock_gettime(CLOCK_MONOTONIC, &read_enqueued);
    status = clWaitForEvents(1, &read_event);
    CHECK(status, "clWaitForEvents read");
    clock_gettime(CLOCK_MONOTONIC, &read_done);
    struct event_times input_times = get_event_times(input_event);
    struct event_times filter_times = get_event_times(filter_event);
    struct event_times kernel_times = get_event_times(kernel_event);
    struct event_times read_times = get_event_times(read_event);
    clReleaseEvent(input_event);
    clReleaseEvent(filter_event);
    clReleaseEvent(kernel_event);
    clReleaseEvent(read_event);
#else
    status = clEnqueueWriteBuffer(queue, Input, CL_TRUE, 0, img_size * sizeof(float), input_image, 0, NULL, NULL);
    status = clEnqueueNDRangeKernel(queue, kernel, 2, NULL, global_size, local_size, 0, NULL, NULL);
    status = clEnqueueReadBuffer(queue, Output, CL_TRUE, 0, img_size * sizeof(float), output_image, 0, NULL, NULL);
#endif

    clReleaseMemObject(Input);
    clReleaseMemObject(Output);
    clReleaseMemObject(Filter);
    clReleaseKernel(kernel);
    clReleaseCommandQueue(queue);
#ifdef HW6_PROFILE
    clock_gettime(CLOCK_MONOTONIC, &cleanup_done);
    fprintf(stderr,
            "host_fe host ms: setup %.3f, enqueue writes %.3f, enqueue kernel %.3f, enqueue read %.3f, wait read %.3f, cleanup/profiling %.3f, total %.3f\n",
            elapsed_ms(start, setup_done),
            elapsed_ms(setup_done, writes_done),
            elapsed_ms(writes_done, kernel_enqueued),
            elapsed_ms(kernel_enqueued, read_enqueued),
            elapsed_ms(read_enqueued, read_done),
            elapsed_ms(read_done, cleanup_done),
            elapsed_ms(start, cleanup_done));
    print_event_times("input write", input_times);
    print_event_times("filter write", filter_times);
    print_event_times("kernel", kernel_times);
    print_event_times("output read", read_times);
#endif
}