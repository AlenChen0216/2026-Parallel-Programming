#define MAX_SPARSE_TAPS 25
#define WG_W 32
#define WG_H 8
#define MAX_HALO 4
#define LOCAL_W (WG_W + 2 * MAX_HALO) // 40
#define LOCAL_H (WG_H + 2 * MAX_HALO) // 16

typedef struct {
    int count;
    int dy[MAX_SPARSE_TAPS];
    int dx[MAX_SPARSE_TAPS];
    float w[MAX_SPARSE_TAPS];
} SparseFilter;

__kernel void conv_u8_s16(__global const uchar *input_image,
                          __global short *output_image,
                          const SparseFilter filter,
                          const float scale,
                          const int image_height,
                          const int image_width)
{
    __local uchar tile[LOCAL_H][LOCAL_W];

    const int tx = get_local_id(0);
    const int ty = get_local_id(1);
    const int tid = ty * WG_W + tx;

    const int group_x0 = get_group_id(0) * WG_W;
    const int group_y0 = get_group_id(1) * WG_H;

    // Cooperatively load tile + halo into local memory (zero-padded out of bounds)
    const int tile_elems = LOCAL_H * LOCAL_W;
    for (int idx = tid; idx < tile_elems; idx += WG_W * WG_H) {
        int ly = idx / LOCAL_W;
        int lx = idx % LOCAL_W;
        int gy = group_y0 + ly - MAX_HALO;
        int gx = group_x0 + lx - MAX_HALO;

        if (gy >= 0 && gy < image_height && gx >= 0 && gx < image_width) {
            tile[ly][lx] = input_image[gy * image_width + gx];
        } else {
            tile[ly][lx] = 0;
        }
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    const int x = group_x0 + tx;
    const int y = group_y0 + ty;
    if (x >= image_width || y >= image_height) return;

    const int cy = ty + MAX_HALO;
    const int cx = tx + MAX_HALO;
    float sum = 0.0f;

    for (int i = 0; i < filter.count; i++) {
        sum = fma((float)tile[cy + filter.dy[i]][cx + filter.dx[i]], filter.w[i], sum);
    }

    output_image[y * image_width + x] = (short)rint(sum * scale);
}

__kernel void convolution(__global const float *input_image,
                          __constant const float *filter,
                          __global float *output_image,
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
