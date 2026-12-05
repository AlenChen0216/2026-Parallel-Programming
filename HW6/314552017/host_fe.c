#include "host_fe.h"
#include "helper.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_SPARSE_TAPS 25
#define LOCAL_W 136

typedef struct {
    cl_int count;
    cl_int local_off[MAX_SPARSE_TAPS];
    cl_float w[MAX_SPARSE_TAPS];
} SparseFilterLocal;

#ifdef HW6_PROFILE
#include <time.h>

static double elapsed_ms(struct timespec start, struct timespec end)
{
    return (end.tv_sec - start.tv_sec) * 1000.0 +
           (end.tv_nsec - start.tv_nsec) / 1000000.0;
}
#endif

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
    const int n = image_height * image_width;
    const cl_int out_offset = (n + 3) & ~3;
    const size_t img_bytes = (size_t)n * sizeof(float);
    const size_t filter_bytes = (size_t)filter_width * filter_width * sizeof(float);

    cl_command_queue queue = clCreateCommandQueueWithProperties(*context, *device, NULL, &status);
    cl_kernel kernel = clCreateKernel(*program, "convolution", &status);
    cl_mem buf = clCreateBuffer(*context, CL_MEM_READ_WRITE, (size_t)(out_offset + n) * sizeof(float), NULL, &status);
    cl_mem Filter = clCreateBuffer(*context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR | CL_MEM_HOST_NO_ACCESS,
                                   filter_bytes, filter, &status);

    cl_int fw = filter_width;
    cl_int h = image_height;
    cl_int w = image_width;
    clSetKernelArg(kernel, 0, sizeof(buf), &buf);
    clSetKernelArg(kernel, 1, sizeof(Filter), &Filter);
    clSetKernelArg(kernel, 2, sizeof(out_offset), &out_offset);
    clSetKernelArg(kernel, 3, sizeof(fw), &fw);
    clSetKernelArg(kernel, 4, sizeof(h), &h);
    clSetKernelArg(kernel, 5, sizeof(w), &w);

    const size_t local_size[2] = {32, 8};
    size_t global_size[2] = {
        ((size_t)image_width + 31) / 32 * 32,
        ((size_t)image_height + 7) / 8 * 8
    };

    clEnqueueWriteBuffer(queue, buf, CL_FALSE, 0, img_bytes, input_image, 0, NULL, NULL);
    clEnqueueNDRangeKernel(queue, kernel, 2, NULL, global_size, local_size, 0, NULL, NULL);
    clEnqueueReadBuffer(queue, buf, CL_TRUE, (size_t)out_offset * sizeof(float), img_bytes, output_image, 0, NULL, NULL);

    clReleaseMemObject(buf);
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
    const int n = image_height * image_width;
    const int half = filter_width / 2;

    if (half > 4)
    {
        host_fe_fallback(filter_width, filter, image_height, image_width,
                         input_image, output_image, device, context, program);
        return;
    }

    SparseFilterLocal sf = {0};
    for (int k = 0; k < filter_width; k++)
    {
        int dy = k - half;
        int row = k * filter_width;
        for (int l = 0; l < filter_width; l++)
        {
            float v = filter[row + l];
            if (v != 0.0f)
            {
                if (sf.count >= MAX_SPARSE_TAPS)
                {
                    host_fe_fallback(filter_width, filter, image_height, image_width,
                                     input_image, output_image, device, context, program);
                    return;
                }
                int dx = l - half;
                sf.local_off[sf.count] = dy * LOCAL_W + dx;
                sf.w[sf.count] = v;
                sf.count++;
            }
        }
    }

    if (sf.count == 0)
    {
        memset(output_image, 0, (size_t)n * sizeof(float));
        return;
    }

#ifdef HW6_PROFILE
    struct timespec t0, t1, t2;
    clock_gettime(CLOCK_MONOTONIC, &t0);
#endif

    cl_int status;
    const cl_int out_offset = (n + 3) & ~3;
    const size_t img_bytes = (size_t)n * sizeof(float);
    const cl_int h = image_height;
    const cl_int w = image_width;

    cl_command_queue queue = clCreateCommandQueueWithProperties(*context, *device, NULL, &status);
    cl_kernel kernel = clCreateKernel(*program, "conv_f32_tiled", &status);
    cl_mem buf = clCreateBuffer(*context, CL_MEM_READ_WRITE,
                                (size_t)(out_offset + n) * sizeof(float), NULL, &status);

    clSetKernelArg(kernel, 0, sizeof(buf), &buf);
    clSetKernelArg(kernel, 1, sizeof(sf), &sf);
    clSetKernelArg(kernel, 2, sizeof(out_offset), &out_offset);
    clSetKernelArg(kernel, 3, sizeof(h), &h);
    clSetKernelArg(kernel, 4, sizeof(w), &w);

    const size_t local_size[2] = {32, 8};
    size_t global_size[2] = {
        (((size_t)image_width + 3) / 4 + 31) / 32 * 32,
        ((size_t)image_height + 7) / 8 * 8
    };

    clEnqueueWriteBuffer(queue, buf, CL_FALSE, 0, img_bytes, input_image, 0, NULL, NULL);
    clEnqueueNDRangeKernel(queue, kernel, 2, NULL, global_size, local_size, 0, NULL, NULL);
    clEnqueueReadBuffer(queue, buf, CL_TRUE, (size_t)out_offset * sizeof(float), img_bytes, output_image, 0, NULL, NULL);

#ifdef HW6_PROFILE
    clock_gettime(CLOCK_MONOTONIC, &t1);
#endif

    clReleaseMemObject(buf);
    clReleaseKernel(kernel);
    clReleaseCommandQueue(queue);

#ifdef HW6_PROFILE
    clock_gettime(CLOCK_MONOTONIC, &t2);
    fprintf(stderr, "host_fe ms: run %.3f, release %.3f, total %.3f\n",
            elapsed_ms(t0, t1), elapsed_ms(t1, t2), elapsed_ms(t0, t2));
#endif
}
