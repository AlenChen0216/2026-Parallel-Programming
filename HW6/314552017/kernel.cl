#define MAX_SPARSE_TAPS 64

typedef struct {
    int count;
    int half_w;
    int dy[MAX_SPARSE_TAPS];
    int dx[MAX_SPARSE_TAPS];
    int off[MAX_SPARSE_TAPS];
    float w[MAX_SPARSE_TAPS];
} SparseFilter;

__kernel __attribute__((reqd_work_group_size(32, 8, 1)))
void convolution_sparse(__global float *buf,
                        const SparseFilter sf,
                        const int in_offset,
                        const int out_offset,
                        const int in_y0,
                        const int y_start,
                        const int y_end,
                        const int image_height,
                        const int image_width)
{
    const int x = get_global_id(0);
    const int ly = get_global_id(1);
    const int y = y_start + ly;
    if (x >= image_width || y >= y_end) return;

    __global const float *in = buf + in_offset;
    __global float *out = buf + out_offset;
    const int half_w = sf.half_w;
    float sum = 0.0f;

    if (x >= half_w && x < image_width - half_w && y >= half_w && y < image_height - half_w) {
        const int base = (y - in_y0) * image_width + x;
        for (int i = 0; i < sf.count; i++) {
            sum = fma(in[base + sf.off[i]], sf.w[i], sum);
        }
    } else {
        for (int i = 0; i < sf.count; i++) {
            const int yy = y + sf.dy[i];
            const int xx = x + sf.dx[i];
            if (yy >= 0 && yy < image_height && xx >= 0 && xx < image_width) {
                sum = fma(in[(yy - in_y0) * image_width + xx], sf.w[i], sum);
            }
        }
    }
    out[ly * image_width + x] = sum;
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
