#define MAX_SPARSE_TAPS 25
#define WG_W 32
#define WG_H 8
#define PIX_PER_WI 4
#define TILE_OUT_W (WG_W * PIX_PER_WI)   // 128
#define PAD_X 4                          // 4-byte aligned, supports up to 9x9 filter (half_w <= 4)
#define PAD_Y 4
#define LOCAL_W (TILE_OUT_W + 2 * PAD_X) // 136 = 34 uints
#define LOCAL_H (WG_H + 2 * PAD_Y)       // 16 rows -> 544 uints (2176 bytes)

typedef struct {
    int count;
    int local_off[MAX_SPARSE_TAPS];
    float w[MAX_SPARSE_TAPS];
} SparseFilterLocal;

__kernel __attribute__((reqd_work_group_size(WG_W, WG_H, 1)))
void conv_u8_s16_tiled(__global const uchar * restrict in_buf,
                       __global short * restrict out_buf,
                       const SparseFilterLocal sf,
                       const float scale,
                       const int out_offset_s16,
                       const int image_height,
                       const int image_width)
{
    __local uint tile_u32[(LOCAL_H * LOCAL_W) / 4];
    __local const uchar *tile = (__local const uchar *)tile_u32;

    const int tx = get_local_id(0);
    const int ty = get_local_id(1);
    const int tid = ty * WG_W + tx;

    const int group_x0 = get_group_id(0) * TILE_OUT_W;
    const int group_y0 = get_group_id(1) * WG_H;
    const bool width_aligned4 = ((image_width & 3) == 0);

    #pragma unroll
    for (int pass = 0; pass < 3; pass++) {
        int idx4 = tid + pass * 256;
        if (idx4 < (LOCAL_H * LOCAL_W) / 4) {
            int ly = idx4 / (LOCAL_W / 4);
            int lx = (idx4 % (LOCAL_W / 4)) * 4;
            int gy = group_y0 + ly - PAD_Y;
            int gx = group_x0 + lx - PAD_X;

            uint pack = 0u;
            if ((uint)gy < (uint)image_height) {
                int row_off = gy * image_width + gx;
                if (width_aligned4 && gx >= 0 && gx + 4 <= image_width) {
                    pack = *(__global const uint *)(in_buf + row_off);
                } else {
                    uchar4 b = (uchar4)(0);
                    if ((uint)(gx + 0) < (uint)image_width) b.s0 = in_buf[row_off + 0];
                    if ((uint)(gx + 1) < (uint)image_width) b.s1 = in_buf[row_off + 1];
                    if ((uint)(gx + 2) < (uint)image_width) b.s2 = in_buf[row_off + 2];
                    if ((uint)(gx + 3) < (uint)image_width) b.s3 = in_buf[row_off + 3];
                    pack = as_uint(b);
                }
            }
            tile_u32[idx4] = pack;
        }
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    const int out_x = group_x0 + tx * PIX_PER_WI;
    const int out_y = group_y0 + ty;
    if (out_y >= image_height || out_x >= image_width) return;

    const int base = (ty + PAD_Y) * LOCAL_W + (tx * PIX_PER_WI + PAD_X);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

    if (sf.count <= 4) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const float weight = sf.w[i];
            const int p = base + sf.local_off[i];
            s0 = fma((float)tile[p + 0], weight, s0);
            s1 = fma((float)tile[p + 1], weight, s1);
            s2 = fma((float)tile[p + 2], weight, s2);
            s3 = fma((float)tile[p + 3], weight, s3);
        }
    } else if (sf.count <= 8) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const float weight = sf.w[i];
            const int p = base + sf.local_off[i];
            s0 = fma((float)tile[p + 0], weight, s0);
            s1 = fma((float)tile[p + 1], weight, s1);
            s2 = fma((float)tile[p + 2], weight, s2);
            s3 = fma((float)tile[p + 3], weight, s3);
        }
    } else {
        for (int i = 0; i < sf.count; i++) {
            const float weight = sf.w[i];
            const int p = base + sf.local_off[i];
            s0 = fma((float)tile[p + 0], weight, s0);
            s1 = fma((float)tile[p + 1], weight, s1);
            s2 = fma((float)tile[p + 2], weight, s2);
            s3 = fma((float)tile[p + 3], weight, s3);
        }
    }

    __global short *dst = out_buf + out_offset_s16 + out_y * image_width + out_x;
    const short r0 = (short)rint(s0 * scale);
    const short r1 = (short)rint(s1 * scale);
    const short r2 = (short)rint(s2 * scale);
    const short r3 = (short)rint(s3 * scale);

    if (width_aligned4 && out_x + 4 <= image_width) {
        *(__global short4 *)dst = (short4)(r0, r1, r2, r3);
    } else {
        dst[0] = r0;
        if (out_x + 1 < image_width) dst[1] = r1;
        if (out_x + 2 < image_width) dst[2] = r2;
        if (out_x + 3 < image_width) dst[3] = r3;
    }
}

__kernel __attribute__((reqd_work_group_size(32, 8, 1)))
void convolution(__global const float * restrict input_image,
                 __constant const float * restrict filter,
                 __global float * restrict output_image,
                 const int filter_width,
                 const int image_height,
                 const int image_width)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= image_width || y >= image_height) return;

    const int half_w = filter_width / 2;
    const int k_start = max(-half_w, -y);
    const int k_end = min(half_w, image_height - 1 - y);
    const int l_start = max(-half_w, -x);
    const int l_end = min(half_w, image_width - 1 - x);

    float sum = 0.0f;
    for (int k = k_start; k <= k_end; k++) {
        const int in_row = (y + k) * image_width + x;
        const int f_row = (k + half_w) * filter_width + half_w;
        for (int l = l_start; l <= l_end; l++) {
            sum = fma(input_image[in_row + l], filter[f_row + l], sum);
        }
    }
    output_image[y * image_width + x] = sum;
}
