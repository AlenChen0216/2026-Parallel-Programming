#include "host_fe.h"
#include "helper.h"
#include <stdio.h>
#include <stdlib.h>

#define MAX_SPARSE_TAPS 64
#ifndef NUM_STRIPS
#define NUM_STRIPS 4
#endif

typedef struct {
    cl_int count;
    cl_int half_w;
    cl_int dy[MAX_SPARSE_TAPS];
    cl_int dx[MAX_SPARSE_TAPS];
    cl_int off[MAX_SPARSE_TAPS];
    cl_float w[MAX_SPARSE_TAPS];
} SparseFilter;

#ifdef HW6_PROFILE
#include <time.h>

static double elapsed_ms(struct timespec start, struct timespec end)
{
    return (end.tv_sec - start.tv_sec) * 1000.0 +
           (end.tv_nsec - start.tv_nsec) / 1000000.0;
}
#endif

static int build_sparse_filter(int filter_width, int image_width, const float *filter, SparseFilter *sf)
{
    int half_w = filter_width / 2;
    int count = 0;
    for (int k = 0; k < filter_width; k++)
    {
        int dy = k - half_w;
        int row = k * filter_width;
        for (int l = 0; l < filter_width; l++)
        {
            float val = filter[row + l];
            if (val != 0.0f)
            {
                if (count >= MAX_SPARSE_TAPS)
                    return 0;
                int dx = l - half_w;
                sf->dy[count] = dy;
                sf->dx[count] = dx;
                sf->off[count] = dy * image_width + dx;
                sf->w[count] = val;
                count++;
            }
        }
    }
    sf->count = count;
    sf->half_w = half_w;
    return 1;
}

static void host_fe_fallback(int filter_width,
                             float *filter,
                             int image_height,
                             int image_width,
                             float *input_image,
                             float *output_image,
                             cl_device_id *device,
                             cl_context *context,
                             cl_program *program)
{
    cl_int status;
    size_t img_bytes = (size_t)image_width * image_height * sizeof(float);
    size_t filter_bytes = (size_t)filter_width * filter_width * sizeof(float);

    cl_command_queue queue = clCreateCommandQueueWithProperties(*context, *device, NULL, &status);
    cl_kernel kernel = clCreateKernel(*program, "convolution", &status);

    cl_mem Input = clCreateBuffer(*context, CL_MEM_READ_ONLY | CL_MEM_HOST_WRITE_ONLY, img_bytes, NULL, &status);
    cl_mem Filter = clCreateBuffer(*context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR | CL_MEM_HOST_NO_ACCESS, filter_bytes, filter, &status);
    cl_mem Output = clCreateBuffer(*context, CL_MEM_WRITE_ONLY | CL_MEM_HOST_READ_ONLY, img_bytes, NULL, &status);

    cl_int fw = filter_width;
    cl_int h = image_height;
    cl_int w = image_width;
    clSetKernelArg(kernel, 0, sizeof(Input), &Input);
    clSetKernelArg(kernel, 1, sizeof(Filter), &Filter);
    clSetKernelArg(kernel, 2, sizeof(Output), &Output);
    clSetKernelArg(kernel, 3, sizeof(fw), &fw);
    clSetKernelArg(kernel, 4, sizeof(h), &h);
    clSetKernelArg(kernel, 5, sizeof(w), &w);

    const size_t local_size[2] = {32, 8};
    size_t global_size[2] = {
        ((size_t)image_width + 31) / 32 * 32,
        ((size_t)image_height + 7) / 8 * 8
    };

    clEnqueueWriteBuffer(queue, Input, CL_TRUE, 0, img_bytes, input_image, 0, NULL, NULL);
    clEnqueueNDRangeKernel(queue, kernel, 2, NULL, global_size, local_size, 0, NULL, NULL);
    clEnqueueReadBuffer(queue, Output, CL_TRUE, 0, img_bytes, output_image, 0, NULL, NULL);

    clReleaseMemObject(Input);
    clReleaseMemObject(Output);
    clReleaseMemObject(Filter);
    clReleaseKernel(kernel);
    clReleaseCommandQueue(queue);
}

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
    SparseFilter sf;
    if (!build_sparse_filter(filter_width, image_width, filter, &sf))
    {
        host_fe_fallback(filter_width, filter, image_height, image_width,
                         input_image, output_image, device, context, program);
        return;
    }

#ifdef HW6_PROFILE
    struct timespec t_start, t_enqueued, t_finished, t_cleanup;
    clock_gettime(CLOCK_MONOTONIC, &t_start);
#endif

    cl_int status;
    const int num_strips = (image_height < NUM_STRIPS) ? image_height : NUM_STRIPS;
    const int half_w = sf.half_w;
    const int step = (image_height + num_strips - 1) / num_strips;

    cl_int y_start[NUM_STRIPS], y_end[NUM_STRIPS];
    cl_int in_y0[NUM_STRIPS], in_rows[NUM_STRIPS];
    cl_int in_off[NUM_STRIPS], out_off[NUM_STRIPS];

    int total_in_elems = 0;
    for (int s = 0; s < num_strips; s++)
    {
        y_start[s] = s * step;
        y_end[s] = (y_start[s] + step < image_height) ? (y_start[s] + step) : image_height;
        in_y0[s] = (y_start[s] - half_w > 0) ? (y_start[s] - half_w) : 0;
        int in_y1 = (y_end[s] + half_w < image_height) ? (y_end[s] + half_w) : image_height;
        in_rows[s] = in_y1 - in_y0[s];
        in_off[s] = total_in_elems;
        total_in_elems += in_rows[s] * image_width;
    }

    int total_out_elems = 0;
    for (int s = 0; s < num_strips; s++)
    {
        out_off[s] = total_in_elems + total_out_elems;
        total_out_elems += (y_end[s] - y_start[s]) * image_width;
    }

    size_t total_bytes = (size_t)(total_in_elems + total_out_elems) * sizeof(float);
    cl_mem buf = clCreateBuffer(*context, CL_MEM_READ_WRITE, total_bytes, NULL, &status);

    cl_command_queue queues[NUM_STRIPS];
    cl_kernel kernels[NUM_STRIPS];
    const size_t local_size[2] = {32, 8};
    const size_t global_x = ((size_t)image_width + 31) / 32 * 32;
    const cl_int h = image_height;
    const cl_int w = image_width;

    for (int s = 0; s < num_strips; s++)
    {
        queues[s] = clCreateCommandQueueWithProperties(*context, *device, NULL, &status);
        kernels[s] = clCreateKernel(*program, "convolution_sparse", &status);

        int out_rows = y_end[s] - y_start[s];
        size_t in_bytes = (size_t)in_rows[s] * image_width * sizeof(float);
        size_t out_bytes = (size_t)out_rows * image_width * sizeof(float);

        clEnqueueWriteBuffer(queues[s], buf, CL_FALSE,
                             (size_t)in_off[s] * sizeof(float), in_bytes,
                             input_image + (size_t)in_y0[s] * image_width, 0, NULL, NULL);

        clSetKernelArg(kernels[s], 0, sizeof(buf), &buf);
        clSetKernelArg(kernels[s], 1, sizeof(sf), &sf);
        clSetKernelArg(kernels[s], 2, sizeof(in_off[s]), &in_off[s]);
        clSetKernelArg(kernels[s], 3, sizeof(out_off[s]), &out_off[s]);
        clSetKernelArg(kernels[s], 4, sizeof(in_y0[s]), &in_y0[s]);
        clSetKernelArg(kernels[s], 5, sizeof(y_start[s]), &y_start[s]);
        clSetKernelArg(kernels[s], 6, sizeof(y_end[s]), &y_end[s]);
        clSetKernelArg(kernels[s], 7, sizeof(h), &h);
        clSetKernelArg(kernels[s], 8, sizeof(w), &w);

        size_t global_size[2] = {global_x, ((size_t)out_rows + 7) / 8 * 8};
        clEnqueueNDRangeKernel(queues[s], kernels[s], 2, NULL, global_size, local_size, 0, NULL, NULL);

        clEnqueueReadBuffer(queues[s], buf, CL_FALSE,
                            (size_t)out_off[s] * sizeof(float), out_bytes,
                            output_image + (size_t)y_start[s] * image_width, 0, NULL, NULL);
        clFlush(queues[s]);
    }

#ifdef HW6_PROFILE
    clock_gettime(CLOCK_MONOTONIC, &t_enqueued);
#endif

    for (int s = 0; s < num_strips; s++)
    {
        clFinish(queues[s]);
    }

#ifdef HW6_PROFILE
    clock_gettime(CLOCK_MONOTONIC, &t_finished);
#endif

    clReleaseMemObject(buf);
    for (int s = 0; s < num_strips; s++)
    {
        clReleaseKernel(kernels[s]);
        clReleaseCommandQueue(queues[s]);
    }

#ifdef HW6_PROFILE
    clock_gettime(CLOCK_MONOTONIC, &t_cleanup);
    fprintf(stderr,
            "host_fe (%d strips) ms: enqueue %.3f, wait %.3f, release %.3f, total %.3f\n",
            num_strips,
            elapsed_ms(t_start, t_enqueued),
            elapsed_ms(t_enqueued, t_finished),
            elapsed_ms(t_finished, t_cleanup),
            elapsed_ms(t_start, t_cleanup));
#endif
}
