__kernel void convolution(__global const float* input_image,
                          __constant const float* filter,
                          __global float* output_image,
                          const uint filter_width, const uint image_height, const uint image_width,
                          const uint row_offset, const uint row_end)
{
   size_t global_x = get_global_id(0);
   size_t global_y = get_global_id(1) + row_offset;
   if (global_x >= image_width || global_y >= row_end) return;
   int x = (int)global_x, y = (int)global_y;
   size_t id = global_y * image_width + global_x;
   int half_width = filter_width / 2;
   float sum = 0.0f;
   int k, l;
   for(k = -half_width; k <= half_width; k++){
        for(l = -half_width; l <= half_width; l++){
            if(y + k >= 0 && y + k < image_height && x + l >= 0 && x + l < image_width){
                sum += input_image[((size_t)(y + k) * image_width) + x + l] *
                        filter[((k + half_width) * filter_width) + l + half_width];
            }
        }
   }
   output_image[id] = sum;
}
