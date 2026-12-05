#include "host_fe.h"
#include "helper.h"
#include <stdio.h>
#include <stdlib.h>

#define NUM_CHUNKS 4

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
    fprintf(stderr, "  %-14s queued->submit %.3f, submit->start %.3f, execution %.3f ms\n",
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
    struct timespec start, setup_done, pipeline_submitted, wait_done, cleanup_done;
    cl_event filter_event = NULL;
    const cl_queue_properties queue_properties[] = {
        CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0
    };
    clock_gettime(CLOCK_MONOTONIC, &start);
#else
    const cl_queue_properties *queue_properties = NULL;
#endif
    cl_int status;
    size_t filter_size = (size_t)filter_width * filter_width;
    size_t img_size = (size_t)image_width * image_height;
    size_t img_bytes = img_size * sizeof(float);
    size_t half_width = (size_t)(filter_width / 2);

    int num_chunks = NUM_CHUNKS;
    if (image_height < num_chunks)
    {
        num_chunks = image_height > 0 ? image_height : 1;
    }

    cl_command_queue h2d_queue = clCreateCommandQueueWithProperties(*context, *device, queue_properties, &status);
    cl_command_queue compute_queue = clCreateCommandQueueWithProperties(*context, *device, queue_properties, &status);
    cl_command_queue d2h_queue = clCreateCommandQueueWithProperties(*context, *device, queue_properties, &status);
    cl_kernel kernel = clCreateKernel(*program, "convolution", &status);

    cl_mem Input = clCreateBuffer(*context, CL_MEM_READ_ONLY, img_bytes, NULL, &status);
    cl_mem Filter = clCreateBuffer(*context, CL_MEM_READ_ONLY, filter_size * sizeof(float), NULL, &status);
    cl_mem Output = clCreateBuffer(*context, CL_MEM_WRITE_ONLY, img_bytes, NULL, &status);

    cl_uint fw = (cl_uint)filter_width;
    cl_uint h = (cl_uint)image_height;
    cl_uint w = (cl_uint)image_width;

    status = clSetKernelArg(kernel, 0, sizeof(Input), &Input);
    status = clSetKernelArg(kernel, 1, sizeof(Filter), &Filter);
    status = clSetKernelArg(kernel, 2, sizeof(Output), &Output);
    status = clSetKernelArg(kernel, 3, sizeof(fw), &fw);
    status = clSetKernelArg(kernel, 4, sizeof(h), &h);
    status = clSetKernelArg(kernel, 5, sizeof(w), &w);

    const size_t local_size[2] = {16, 16};
    size_t global_x = ((size_t)image_width + local_size[0] - 1) / local_size[0] * local_size[0];

#ifdef HW6_PROFILE
    clock_gettime(CLOCK_MONOTONIC, &setup_done);
    status = clEnqueueWriteBuffer(h2d_queue, Filter, CL_FALSE, 0, filter_size * sizeof(float),
                                  filter, 0, NULL, &filter_event);
    CHECK(status, "clEnqueueWriteBuffer filter");
#else
    status = clEnqueueWriteBuffer(h2d_queue, Filter, CL_FALSE, 0, filter_size * sizeof(float),
                                  filter, 0, NULL, NULL);
#endif

    cl_event h2d_events[NUM_CHUNKS] = {NULL};
    cl_event kernel_events[NUM_CHUNKS] = {NULL};
    cl_event d2h_events[NUM_CHUNKS] = {NULL};
    cl_event last_h2d_event = NULL;
    size_t prev_in_end = 0;

    for (int c = 0; c < num_chunks; ++c)
    {
        size_t row_start = (size_t)c * (size_t)image_height / (size_t)num_chunks;
        size_t row_end = (size_t)(c + 1) * (size_t)image_height / (size_t)num_chunks;
        size_t chunk_rows = row_end - row_start;

        size_t in_end = row_end + half_width;
        if (in_end > (size_t)image_height)
        {
            in_end = (size_t)image_height;
        }

        if (in_end > prev_in_end)
        {
            size_t elem_offset = prev_in_end * (size_t)image_width;
            size_t copy_bytes = (in_end - prev_in_end) * (size_t)image_width * sizeof(float);
            status = clEnqueueWriteBuffer(h2d_queue, Input, CL_FALSE,
                                          elem_offset * sizeof(float), copy_bytes,
                                          input_image + elem_offset, 0, NULL, &h2d_events[c]);
            clFlush(h2d_queue);
            last_h2d_event = h2d_events[c];
            prev_in_end = in_end;
        }

        cl_uint r_start = (cl_uint)row_start;
        cl_uint r_end = (cl_uint)row_end;
        size_t global_size[2] = {
            global_x,
            (chunk_rows + local_size[1] - 1) / local_size[1] * local_size[1]
        };

        status = clSetKernelArg(kernel, 6, sizeof(r_start), &r_start);
        status = clSetKernelArg(kernel, 7, sizeof(r_end), &r_end);

        status = clEnqueueNDRangeKernel(compute_queue, kernel, 2, NULL, global_size, local_size,
                                        last_h2d_event ? 1 : 0,
                                        last_h2d_event ? &last_h2d_event : NULL,
                                        &kernel_events[c]);
        clFlush(compute_queue);

        size_t out_elem_offset = row_start * (size_t)image_width;
        size_t out_bytes = chunk_rows * (size_t)image_width * sizeof(float);
        status = clEnqueueReadBuffer(d2h_queue, Output, CL_FALSE,
                                     out_elem_offset * sizeof(float), out_bytes,
                                     output_image + out_elem_offset,
                                     1, &kernel_events[c], &d2h_events[c]);
        clFlush(d2h_queue);
    }

#ifdef HW6_PROFILE
    clock_gettime(CLOCK_MONOTONIC, &pipeline_submitted);
#endif

    status = clWaitForEvents((cl_uint)num_chunks, d2h_events);

#ifdef HW6_PROFILE
    clock_gettime(CLOCK_MONOTONIC, &wait_done);
    struct event_times filter_times = get_event_times(filter_event);
    struct event_times h2d_times[NUM_CHUNKS];
    struct event_times kernel_times[NUM_CHUNKS];
    struct event_times d2h_times[NUM_CHUNKS];
    for (int c = 0; c < num_chunks; ++c)
    {
        if (h2d_events[c]) h2d_times[c] = get_event_times(h2d_events[c]);
        kernel_times[c] = get_event_times(kernel_events[c]);
        d2h_times[c] = get_event_times(d2h_events[c]);
    }
    clReleaseEvent(filter_event);
#endif

    for (int c = 0; c < num_chunks; ++c)
    {
        if (h2d_events[c]) clReleaseEvent(h2d_events[c]);
        if (kernel_events[c]) clReleaseEvent(kernel_events[c]);
        if (d2h_events[c]) clReleaseEvent(d2h_events[c]);
    }

    clReleaseMemObject(Input);
    clReleaseMemObject(Output);
    clReleaseMemObject(Filter);
    clReleaseKernel(kernel);
    clReleaseCommandQueue(h2d_queue);
    clReleaseCommandQueue(compute_queue);
    clReleaseCommandQueue(d2h_queue);

#ifdef HW6_PROFILE
    clock_gettime(CLOCK_MONOTONIC, &cleanup_done);
    fprintf(stderr,
            "host_fe host ms: setup %.3f, submit pipeline %.3f, wait d2h %.3f, cleanup %.3f, total %.3f\n",
            elapsed_ms(start, setup_done),
            elapsed_ms(setup_done, pipeline_submitted),
            elapsed_ms(pipeline_submitted, wait_done),
            elapsed_ms(wait_done, cleanup_done),
            elapsed_ms(start, cleanup_done));
    print_event_times("filter write", filter_times);
    for (int c = 0; c < num_chunks; ++c)
    {
        char label[32];
        if (h2d_events[c])
        {
            snprintf(label, sizeof(label), "h2d[%d]", c);
            print_event_times(label, h2d_times[c]);
        }
        snprintf(label, sizeof(label), "kernel[%d]", c);
        print_event_times(label, kernel_times[c]);
        snprintf(label, sizeof(label), "d2h[%d]", c);
        print_event_times(label, d2h_times[c]);
    }
#endif
}
