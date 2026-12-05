#include "host_fe.h"
#include "helper.h"
#include <stdio.h>
#include <stdlib.h>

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
    cl_int status;
    size_t filter_size = (size_t)filter_width * filter_width;
    cl_mem Input = NULL, Filter = NULL, Output = NULL;
    cl_command_queue queue = clCreateCommandQueueWithProperties(*context, *device, NULL, &status);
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

    status = clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &img_size, NULL,0, NULL, NULL);
    status = clEnqueueReadBuffer(queue, Output, CL_TRUE, 0, (img_size * sizeof(float)), output_image, 0, NULL, NULL);

    clReleaseMemObject(Input);
    clReleaseMemObject(Output);
    clReleaseMemObject(Filter);
    clReleaseKernel(kernel);
    clReleaseCommandQueue(queue);
}
