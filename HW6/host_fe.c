#include "host_fe.h"
#include <stdlib.h>
#include <string.h>
#ifdef HW6_PROFILE
#include <stdio.h>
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
    if (image_height <= 0 || image_width <= 0 || filter_width <= 0) return;

    cl_int status;
    cl_command_queue queue = NULL;
    cl_kernel kernel = NULL;
    cl_mem input_buffer = NULL, output_buffer = NULL, filter_buffer = NULL;
    void *mapped_input = NULL, *mapped_output = NULL;
    const size_t local_size[2] = {16, 16};
    const int stripe_count = image_height < 4 ? image_height : 4;
    const size_t max_output_rows = ((size_t)image_height + stripe_count - 1) / stripe_count;
    const size_t radius = (size_t)filter_width / 2;
    const size_t row_bytes = (size_t)image_width * sizeof(float);
    const size_t max_input_rows = max_output_rows + 2 * radius;
    const size_t filter_bytes = (size_t)filter_width * filter_width * sizeof(float);
    const cl_uint fw = (cl_uint)filter_width;
    const cl_uint height = (cl_uint)image_height;
    const cl_uint width = (cl_uint)image_width;
#ifdef HW6_PROFILE
    const cl_queue_properties queue_properties[] = {
        CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0
    };
    struct timespec start, end;
    double input_map_ms = 0, input_copy_ms = 0, output_map_ms = 0;
    double output_copy_ms = 0, kernel_ms = 0;
    cl_event kernel_event = NULL;
    clock_gettime(CLOCK_MONOTONIC, &start);
#else
    const cl_queue_properties *queue_properties = NULL;
#endif

    queue = clCreateCommandQueueWithProperties(*context, *device, queue_properties, &status);
    if (status != CL_SUCCESS) goto cleanup;
    kernel = clCreateKernel(*program, "convolution", &status);
    if (status != CL_SUCCESS) goto cleanup;
    input_buffer = clCreateBuffer(*context, CL_MEM_READ_ONLY,
                                  max_input_rows * row_bytes, NULL, &status);
    if (status != CL_SUCCESS) goto cleanup;
    output_buffer = clCreateBuffer(*context, CL_MEM_WRITE_ONLY,
                                   max_output_rows * row_bytes, NULL, &status);
    if (status != CL_SUCCESS) goto cleanup;
    filter_buffer = clCreateBuffer(*context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                   filter_bytes, filter, &status);
    if (status != CL_SUCCESS) goto cleanup;

    status = clSetKernelArg(kernel, 0, sizeof(input_buffer), &input_buffer);
    if (status != CL_SUCCESS) goto cleanup;
    status = clSetKernelArg(kernel, 1, sizeof(filter_buffer), &filter_buffer);
    if (status != CL_SUCCESS) goto cleanup;
    status = clSetKernelArg(kernel, 2, sizeof(output_buffer), &output_buffer);
    if (status != CL_SUCCESS) goto cleanup;
    status = clSetKernelArg(kernel, 3, sizeof(fw), &fw);
    if (status != CL_SUCCESS) goto cleanup;
    status = clSetKernelArg(kernel, 4, sizeof(height), &height);
    if (status != CL_SUCCESS) goto cleanup;
    status = clSetKernelArg(kernel, 5, sizeof(width), &width);
    if (status != CL_SUCCESS) goto cleanup;

    for (int stripe = 0; stripe < stripe_count; ++stripe) {
        const size_t output_start = (size_t)image_height * stripe / stripe_count;
        const size_t output_end = (size_t)image_height * (stripe + 1) / stripe_count;
        const size_t input_start = output_start > radius ? output_start - radius : 0;
        const size_t input_end = output_end + radius < (size_t)image_height
                                     ? output_end + radius : (size_t)image_height;
        const size_t input_bytes = (input_end - input_start) * row_bytes;
        const size_t output_bytes = (output_end - output_start) * row_bytes;
        const cl_uint input_row = (cl_uint)input_start;
        const cl_uint output_row = (cl_uint)output_start;
        const cl_uint output_rows = (cl_uint)(output_end - output_start);
        const size_t global_size[2] = {
            ((size_t)image_width + local_size[0] - 1) / local_size[0] * local_size[0],
            ((size_t)output_rows + local_size[1] - 1) / local_size[1] * local_size[1]
        };
#ifdef HW6_PROFILE
        struct timespec phase_start, phase_end;
        cl_ulong device_start, device_end;
        clock_gettime(CLOCK_MONOTONIC, &phase_start);
#endif
        mapped_input = clEnqueueMapBuffer(queue, input_buffer, CL_TRUE,
                                          CL_MAP_WRITE_INVALIDATE_REGION, 0, input_bytes,
                                          0, NULL, NULL, &status);
        if (status != CL_SUCCESS) goto cleanup;
#ifdef HW6_PROFILE
        clock_gettime(CLOCK_MONOTONIC, &phase_end);
        input_map_ms += elapsed_ms(phase_start, phase_end);
        phase_start = phase_end;
#endif
        memcpy(mapped_input, input_image + input_start * image_width, input_bytes);
#ifdef HW6_PROFILE
        clock_gettime(CLOCK_MONOTONIC, &phase_end);
        input_copy_ms += elapsed_ms(phase_start, phase_end);
#endif
        status = clEnqueueUnmapMemObject(queue, input_buffer, mapped_input, 0, NULL, NULL);
        if (status != CL_SUCCESS) goto cleanup;
        mapped_input = NULL;

        status = clSetKernelArg(kernel, 6, sizeof(input_row), &input_row);
        if (status != CL_SUCCESS) goto cleanup;
        status = clSetKernelArg(kernel, 7, sizeof(output_row), &output_row);
        if (status != CL_SUCCESS) goto cleanup;
        status = clSetKernelArg(kernel, 8, sizeof(output_rows), &output_rows);
        if (status != CL_SUCCESS) goto cleanup;
        status = clEnqueueNDRangeKernel(queue, kernel, 2, NULL, global_size, local_size,
                                        0, NULL,
#ifdef HW6_PROFILE
                                        &kernel_event);
#else
                                        NULL);
#endif
        if (status != CL_SUCCESS) goto cleanup;
#ifdef HW6_PROFILE
        clock_gettime(CLOCK_MONOTONIC, &phase_start);
#endif
        // A blocking map waits for the kernel and makes this stripe available to the host.
        mapped_output = clEnqueueMapBuffer(queue, output_buffer, CL_TRUE, CL_MAP_READ,
                                           0, output_bytes, 0, NULL, NULL, &status);
        if (status != CL_SUCCESS) goto cleanup;
#ifdef HW6_PROFILE
        clock_gettime(CLOCK_MONOTONIC, &phase_end);
        output_map_ms += elapsed_ms(phase_start, phase_end);
        status = clGetEventProfilingInfo(kernel_event, CL_PROFILING_COMMAND_START,
                                         sizeof(device_start), &device_start, NULL);
        if (status != CL_SUCCESS) goto cleanup;
        status = clGetEventProfilingInfo(kernel_event, CL_PROFILING_COMMAND_END,
                                         sizeof(device_end), &device_end, NULL);
        if (status != CL_SUCCESS) goto cleanup;
        kernel_ms += (device_end - device_start) / 1000000.0;
        clReleaseEvent(kernel_event);
        kernel_event = NULL;
        clock_gettime(CLOCK_MONOTONIC, &phase_start);
#endif
        memcpy(output_image + output_start * image_width, mapped_output, output_bytes);
#ifdef HW6_PROFILE
        clock_gettime(CLOCK_MONOTONIC, &phase_end);
        output_copy_ms += elapsed_ms(phase_start, phase_end);
#endif
        status = clEnqueueUnmapMemObject(queue, output_buffer, mapped_output, 0, NULL, NULL);
        if (status != CL_SUCCESS) goto cleanup;
        mapped_output = NULL;
    }
cleanup:
    if (queue && mapped_input) clEnqueueUnmapMemObject(queue, input_buffer, mapped_input, 0, NULL, NULL);
    if (queue && mapped_output) clEnqueueUnmapMemObject(queue, output_buffer, mapped_output, 0, NULL, NULL);
#ifdef HW6_PROFILE
    if (kernel_event) clReleaseEvent(kernel_event);
#endif
    if (queue) {
        cl_int finish_status = clFinish(queue);
        if (status == CL_SUCCESS) status = finish_status;
    }
    if (filter_buffer) clReleaseMemObject(filter_buffer);
    if (output_buffer) clReleaseMemObject(output_buffer);
    if (input_buffer) clReleaseMemObject(input_buffer);
    if (kernel) clReleaseKernel(kernel);
    if (queue) clReleaseCommandQueue(queue);
    if (status != CL_SUCCESS) abort();
#ifdef HW6_PROFILE
    clock_gettime(CLOCK_MONOTONIC, &end);
    fprintf(stderr,
            "host_fe ms: input map %.3f, input copy %.3f, output map/wait %.3f, output copy %.3f, device kernels %.3f, total %.3f\n",
            input_map_ms, input_copy_ms, output_map_ms, output_copy_ms,
            kernel_ms, elapsed_ms(start, end));
#endif
}
