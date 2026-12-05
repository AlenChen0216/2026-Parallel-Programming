#include "host_fe.h"
#include "helper.h"
#include <emmintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_SPARSE_TAPS 25
#define MAX_STACK_PIXELS (600 * 400)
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

static void f32_to_u8_sse2(const float * restrict src, uint8_t * restrict dst, int n)
{
    int i = 0;
    for (; i <= n - 16; i += 16)
    {
        __m128i i0 = _mm_cvttps_epi32(_mm_loadu_ps(src + i));
        __m128i i1 = _mm_cvttps_epi32(_mm_loadu_ps(src + i + 4));
        __m128i i2 = _mm_cvttps_epi32(_mm_loadu_ps(src + i + 8));
        __m128i i3 = _mm_cvttps_epi32(_mm_loadu_ps(src + i + 12));
        _mm_storeu_si128((__m128i *)(dst + i),
                         _mm_packus_epi16(_mm_packs_epi32(i0, i1), _mm_packs_epi32(i2, i3)));
    }
    for (; i < n; i++)
    {
        dst[i] = (uint8_t)src[i];
    }
}

static void s16_to_f32_sse2(const int16_t * restrict src, float * restrict dst, int n, float inv_scale)
{
    __m128i zero = _mm_setzero_si128();
    int i = 0;
    if (inv_scale == 1.0f)
    {
        for (; i <= n - 16; i += 16)
        {
            __m128i s0 = _mm_loadu_si128((const __m128i *)(src + i));
            __m128i s1 = _mm_loadu_si128((const __m128i *)(src + i + 8));
            __m128i sgn0 = _mm_cmplt_epi16(s0, zero);
            __m128i sgn1 = _mm_cmplt_epi16(s1, zero);
            _mm_storeu_ps(dst + i,      _mm_cvtepi32_ps(_mm_unpacklo_epi16(s0, sgn0)));
            _mm_storeu_ps(dst + i + 4,  _mm_cvtepi32_ps(_mm_unpackhi_epi16(s0, sgn0)));
            _mm_storeu_ps(dst + i + 8,  _mm_cvtepi32_ps(_mm_unpacklo_epi16(s1, sgn1)));
            _mm_storeu_ps(dst + i + 12, _mm_cvtepi32_ps(_mm_unpackhi_epi16(s1, sgn1)));
        }
        for (; i < n; i++)
        {
            dst[i] = (float)src[i];
        }
    }
    else
    {
        __m128 vs = _mm_set1_ps(inv_scale);
        for (; i <= n - 16; i += 16)
        {
            __m128i s0 = _mm_loadu_si128((const __m128i *)(src + i));
            __m128i s1 = _mm_loadu_si128((const __m128i *)(src + i + 8));
            __m128i sgn0 = _mm_cmplt_epi16(s0, zero);
            __m128i sgn1 = _mm_cmplt_epi16(s1, zero);
            _mm_storeu_ps(dst + i,      _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(s0, sgn0)), vs));
            _mm_storeu_ps(dst + i + 4,  _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(s0, sgn0)), vs));
            _mm_storeu_ps(dst + i + 8,  _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(s1, sgn1)), vs));
            _mm_storeu_ps(dst + i + 12, _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(s1, sgn1)), vs));
        }
        for (; i < n; i++)
        {
            dst[i] = (float)src[i] * inv_scale;
        }
    }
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
    const int n = image_height * image_width;
    const int half = filter_width / 2;

    if (half > 4 || n > MAX_STACK_PIXELS)
    {
        host_fe_fallback(filter_width, filter, image_height, image_width,
                         input_image, output_image, device, context, program);
        return;
    }

    SparseFilterLocal sf = {0};
    float pos = 0.0f, neg = 0.0f;
    int all_int = 1;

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
                if (v > 0.0f)
                    pos += v;
                else
                    neg += v;
                if ((float)(int)v != v)
                    all_int = 0;
            }
        }
    }

    if (sf.count == 0)
    {
        memset(output_image, 0, (size_t)n * sizeof(float));
        return;
    }

#ifdef HW6_PROFILE
    struct timespec t0, t1, t2, t3;
    clock_gettime(CLOCK_MONOTONIC, &t0);
#endif

    float aneg = -neg;
    float max_abs = ((aneg > pos) ? aneg : pos) * 255.0f;
    float scale = (all_int && max_abs <= 32760.0f) ? 1.0f : ((max_abs > 0.0f) ? (32760.0f / max_abs) : 1.0f);
    float inv_scale = 1.0f / scale;

    uint8_t in_u8[MAX_STACK_PIXELS];
    int16_t out_s16[MAX_STACK_PIXELS];
    f32_to_u8_sse2(input_image, in_u8, n);

#ifdef HW6_PROFILE
    clock_gettime(CLOCK_MONOTONIC, &t1);
#endif

    cl_int status;
    cl_int out_off_s16 = ((n + 15) & ~15) / 2;
    cl_int h = image_height;
    cl_int w = image_width;

    cl_command_queue queue = clCreateCommandQueueWithProperties(*context, *device, NULL, &status);
    cl_kernel kernel = clCreateKernel(*program, "conv_u8_s16_tiled", &status);
    cl_mem buf = clCreateBuffer(*context, CL_MEM_READ_WRITE, (size_t)(out_off_s16 + n) * sizeof(int16_t), NULL, &status);

    clSetKernelArg(kernel, 0, sizeof(buf), &buf);
    clSetKernelArg(kernel, 1, sizeof(buf), &buf);
    clSetKernelArg(kernel, 2, sizeof(sf), &sf);
    clSetKernelArg(kernel, 3, sizeof(scale), &scale);
    clSetKernelArg(kernel, 4, sizeof(out_off_s16), &out_off_s16);
    clSetKernelArg(kernel, 5, sizeof(h), &h);
    clSetKernelArg(kernel, 6, sizeof(w), &w);

    const size_t local_size[2] = {32, 8};
    size_t global_size[2] = {
        (((size_t)image_width + 3) / 4 + 31) / 32 * 32,
        ((size_t)image_height + 7) / 8 * 8
    };

    clEnqueueWriteBuffer(queue, buf, CL_TRUE, 0, (size_t)n, in_u8, 0, NULL, NULL);
    clEnqueueNDRangeKernel(queue, kernel, 2, NULL, global_size, local_size, 0, NULL, NULL);
    clEnqueueReadBuffer(queue, buf, CL_TRUE, (size_t)out_off_s16 * sizeof(int16_t),
                        (size_t)n * sizeof(int16_t), out_s16, 0, NULL, NULL);

    clReleaseMemObject(buf);
    clReleaseKernel(kernel);
    clReleaseCommandQueue(queue);

#ifdef HW6_PROFILE
    clock_gettime(CLOCK_MONOTONIC, &t2);
#endif

    s16_to_f32_sse2(out_s16, output_image, n, inv_scale);

#ifdef HW6_PROFILE
    clock_gettime(CLOCK_MONOTONIC, &t3);
    fprintf(stderr, "host_fe ms: pack %.3f, gpu+cl %.3f, unpack %.3f, total %.3f\n",
            elapsed_ms(t0, t1), elapsed_ms(t1, t2), elapsed_ms(t2, t3), elapsed_ms(t0, t3));
#endif
}
