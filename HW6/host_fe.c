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

static void print_event_times(const char *name, struct event_times times, cl_ulong origin)
{
    fprintf(stderr,
            "  %-12s queued->submit %.3f, submit->start %.3f, execution %.3f, interval [%.3f, %.3f] ms\n",
            name, (times.submitted - times.queued) / 1000000.0,
            (times.started - times.submitted) / 1000000.0,
            (times.ended - times.started) / 1000000.0,
            (times.started - origin) / 1000000.0,
            (times.ended - origin) / 1000000.0);
}
#endif

struct image_tile {
    cl_command_queue queue;
    cl_kernel kernel;
    cl_mem input, output;
    cl_event write_event, kernel_event;
    cl_uint input_row, output_row;
    size_t input_bytes, output_bytes, pixels;
};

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
    if (image_width <= 0 || image_height <= 0) return;

    // A one-row image needs only one tile. All resources belong to this call.
    const int tile_count = image_height > 1 ? 2 : 1;
    struct image_tile tiles[2] = {0};
    cl_event read_events[2] = {NULL, NULL};
    cl_mem device_filter = NULL;
    cl_int status = CL_SUCCESS;
    cl_uint fw = (cl_uint)filter_width;
    cl_uint height = (cl_uint)image_height;
    cl_uint width = (cl_uint)image_width;
    size_t row_bytes = (size_t)image_width * sizeof(float);
    int radius = filter_width / 2;
#ifdef HW6_PROFILE
    struct timespec start, setup_done, enqueued, completed, cleanup_done;
    struct event_times write_times[2], kernel_times[2], read_times[2];
    const cl_queue_properties queue_properties[] = {
        CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0
    };
    clock_gettime(CLOCK_MONOTONIC, &start);
#else
    const cl_queue_properties *queue_properties = NULL;
#endif

    // Both queues read the same filter during this invocation.
    device_filter = clCreateBuffer(*context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                   (size_t)filter_width * filter_width * sizeof(float),
                                   filter, &status);
    if (status != CL_SUCCESS) goto cleanup;

    // Allocate both tiles before enqueueing work, so allocation cannot delay tile 1.
    for (int index = 0; index < tile_count; ++index) {
        struct image_tile *tile = &tiles[index];
        int output_start = (int)((size_t)image_height * index / tile_count);
        int output_end = (int)((size_t)image_height * (index + 1) / tile_count);
        int input_start = output_start > radius ? output_start - radius : 0;
        int input_end = radius < image_height - output_end ? output_end + radius : image_height;
        tile->input_row = (cl_uint)input_start;
        tile->output_row = (cl_uint)output_start;
        tile->input_bytes = (size_t)(input_end - input_start) * row_bytes;
        tile->output_bytes = (size_t)(output_end - output_start) * row_bytes;
        tile->pixels = (size_t)(output_end - output_start) * image_width;

        tile->queue = clCreateCommandQueueWithProperties(*context, *device, queue_properties, &status);
        if (status != CL_SUCCESS) goto cleanup;
        tile->kernel = clCreateKernel(*program, "convolution", &status);
        if (status != CL_SUCCESS) goto cleanup;
        tile->input = clCreateBuffer(*context, CL_MEM_READ_ONLY, tile->input_bytes, NULL, &status);
        if (status != CL_SUCCESS) goto cleanup;
        tile->output = clCreateBuffer(*context, CL_MEM_WRITE_ONLY, tile->output_bytes, NULL, &status);
        if (status != CL_SUCCESS) goto cleanup;

        status = clSetKernelArg(tile->kernel, 0, sizeof(tile->input), &tile->input);
        if (status != CL_SUCCESS) goto cleanup;
        status = clSetKernelArg(tile->kernel, 1, sizeof(device_filter), &device_filter);
        if (status != CL_SUCCESS) goto cleanup;
        status = clSetKernelArg(tile->kernel, 2, sizeof(tile->output), &tile->output);
        if (status != CL_SUCCESS) goto cleanup;
        status = clSetKernelArg(tile->kernel, 3, sizeof(fw), &fw);
        if (status != CL_SUCCESS) goto cleanup;
        status = clSetKernelArg(tile->kernel, 4, sizeof(height), &height);
        if (status != CL_SUCCESS) goto cleanup;
        status = clSetKernelArg(tile->kernel, 5, sizeof(width), &width);
        if (status != CL_SUCCESS) goto cleanup;
        status = clSetKernelArg(tile->kernel, 6, sizeof(tile->input_row), &tile->input_row);
        if (status != CL_SUCCESS) goto cleanup;
        status = clSetKernelArg(tile->kernel, 7, sizeof(tile->output_row), &tile->output_row);
        if (status != CL_SUCCESS) goto cleanup;
    }
#ifdef HW6_PROFILE
    clock_gettime(CLOCK_MONOTONIC, &setup_done);
#endif

    for (int index = 0; index < tile_count; ++index) {
        struct image_tile *tile = &tiles[index];
        cl_event *write_event = NULL;
        cl_event *kernel_event = NULL;
#ifdef HW6_PROFILE
        write_event = &tile->write_event;
        kernel_event = &tile->kernel_event;
#endif
        // Each in-order queue handles one independent write -> kernel -> read chain.
        status = clEnqueueWriteBuffer(tile->queue, tile->input, CL_FALSE, 0,
                                      tile->input_bytes,
                                      input_image + (size_t)tile->input_row * image_width,
                                      0, NULL, write_event);
        if (status != CL_SUCCESS) goto cleanup;
        status = clEnqueueNDRangeKernel(tile->queue, tile->kernel, 1, NULL,
                                        &tile->pixels, NULL, 0, NULL, kernel_event);
        if (status != CL_SUCCESS) goto cleanup;
        status = clEnqueueReadBuffer(tile->queue, tile->output, CL_FALSE, 0,
                                     tile->output_bytes,
                                     output_image + (size_t)tile->output_row * image_width,
                                     0, NULL, &read_events[index]);
        if (status != CL_SUCCESS) goto cleanup;
        status = clFlush(tile->queue);
        if (status != CL_SUCCESS) goto cleanup;
    }
#ifdef HW6_PROFILE
    clock_gettime(CLOCK_MONOTONIC, &enqueued);
#endif
    status = clWaitForEvents((cl_uint)tile_count, read_events);
    if (status != CL_SUCCESS) goto cleanup;
#ifdef HW6_PROFILE
    clock_gettime(CLOCK_MONOTONIC, &completed);
    for (int index = 0; index < tile_count; ++index) {
        write_times[index] = get_event_times(tiles[index].write_event);
        kernel_times[index] = get_event_times(tiles[index].kernel_event);
        read_times[index] = get_event_times(read_events[index]);
    }
#endif

cleanup:
    // On failure, finish pending transfers before the caller can free host memory.
    for (int index = 0; index < tile_count; ++index) {
        struct image_tile *tile = &tiles[index];
        if (status != CL_SUCCESS && tile->queue) clFinish(tile->queue);
        if (tile->write_event) clReleaseEvent(tile->write_event);
        if (tile->kernel_event) clReleaseEvent(tile->kernel_event);
        if (read_events[index]) clReleaseEvent(read_events[index]);
        if (tile->input) clReleaseMemObject(tile->input);
        if (tile->output) clReleaseMemObject(tile->output);
        if (tile->kernel) clReleaseKernel(tile->kernel);
        if (tile->queue) clReleaseCommandQueue(tile->queue);
    }
    if (device_filter) clReleaseMemObject(device_filter);
    if (status != CL_SUCCESS) abort();
#ifdef HW6_PROFILE
    clock_gettime(CLOCK_MONOTONIC, &cleanup_done);
    fprintf(stderr,
            "host_fe host ms: setup %.3f, enqueue tiles %.3f, wait reads %.3f, cleanup/profiling %.3f, total %.3f\n",
            elapsed_ms(start, setup_done), elapsed_ms(setup_done, enqueued),
            elapsed_ms(enqueued, completed), elapsed_ms(completed, cleanup_done),
            elapsed_ms(start, cleanup_done));
    // All events use the same device clock; intervals expose overlap across queues.
    cl_ulong origin = write_times[0].queued;
    for (int index = 0; index < tile_count; ++index) {
        fprintf(stderr, "tile %d: input row %u, output row %u, input bytes %zu, output bytes %zu\n",
                index, tiles[index].input_row, tiles[index].output_row,
                tiles[index].input_bytes, tiles[index].output_bytes);
        print_event_times("input write", write_times[index], origin);
        print_event_times("kernel", kernel_times[index], origin);
        print_event_times("output read", read_times[index], origin);
    }
#endif
}
