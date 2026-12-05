__kernel void convolution(const __global float* input_image,
                          __const __global float* filter,
                          __global float* output_image,
                          const uint filter_width, const uint image_height, const uint image_width,
                          const uint input_row, const uint output_row)
{
   size_t id = get_global_id(0);
   int x = id % image_width, y = output_row + id / image_width, half_width = filter_width / 2;
   float sum = 0.0;
   int k,l;
   for(k = -half_width; k <= half_width; k++){
        for(l = -half_width; l <= half_width; l++){
            if(y + k >= 0 && y + k < image_height && x + l >= 0 && x + l < image_width){
                // Coordinates are global; input storage starts at input_row.
                sum += input_image[(size_t)(y + k - (int)input_row) * image_width + x + l] *
                        filter[((k + half_width) * filter_width) + l + half_width];
            }
        }
   }
   output_image[id] = sum;
}
