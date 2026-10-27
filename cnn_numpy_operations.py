
# CNN Operations Using NumPy
# Deep Learning Lab - Convolution and Max-Pooling

import numpy as np

# --------------------------------------------------
# STEP 1: Create a small input image (grayscale)
# --------------------------------------------------

image = np.array([
    [1, 2, 3, 4, 5],
    [6, 7, 8, 9, 10],
    [11, 12, 13, 14, 15],
    [16, 17, 18, 19, 20],
    [21, 22, 23, 24, 25]
], dtype=float)

print("Original Image:")
print(image)
print("Image shape:", image.shape)


# --------------------------------------------------
# STEP 2: Implement convolution using NumPy
# --------------------------------------------------

def convolution(image, kernel, stride=1, padding=0):

    # Add zero padding around the image
    padded_image = np.pad(
        image,
        ((padding, padding), (padding, padding)),
        mode="constant"
    )

    image_height, image_width = padded_image.shape
    kernel_height, kernel_width = kernel.shape

    # Calculate output dimensions
    output_height = (
        (image_height - kernel_height) // stride
    ) + 1

    output_width = (
        (image_width - kernel_width) // stride
    ) + 1

    output = np.zeros((output_height, output_width))

    # Slide the kernel over the image
    for i in range(output_height):
        for j in range(output_width):

            start_i = i * stride
            start_j = j * stride

            region = padded_image[
                start_i:start_i + kernel_height,
                start_j:start_j + kernel_width
            ]

            # Element-wise multiplication and sum
            output[i, j] = np.sum(region * kernel)

    return output


# Define a 3x3 kernel
kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
], dtype=float)

print("\nKernel:")
print(kernel)

# Perform convolution
conv_output = convolution(image, kernel)

print("\nConvolution Output (3x3 kernel, stride=1, padding=0):")
print(conv_output)
print("Output shape:", conv_output.shape)


# --------------------------------------------------
# STEP 3: Implement max-pooling using NumPy
# --------------------------------------------------

def max_pooling(image, pool_size=2, stride=2):

    image_height, image_width = image.shape

    output_height = (
        (image_height - pool_size) // stride
    ) + 1

    output_width = (
        (image_width - pool_size) // stride
    ) + 1

    output = np.zeros((output_height, output_width))

    for i in range(output_height):
        for j in range(output_width):

            start_i = i * stride
            start_j = j * stride

            region = image[
                start_i:start_i + pool_size,
                start_j:start_j + pool_size
            ]

            # Select the maximum value in each region
            output[i, j] = np.max(region)

    return output


pool_output = max_pooling(image, pool_size=2, stride=2)

print("\nMax-Pooling Output (2x2 pool, stride=2):")
print(pool_output)
print("Output shape:", pool_output.shape)


# --------------------------------------------------
# STEP 4: Experiment with kernel size, stride, padding
# --------------------------------------------------

print("\n--- Parameter Experiments ---")

# Experiment 1: 3x3 kernel, stride=1, padding=0
result1 = convolution(image, kernel, stride=1, padding=0)
print("\n3x3 kernel, stride=1, padding=0")
print("Output shape:", result1.shape)

# Experiment 2: 3x3 kernel, stride=2, padding=0
result2 = convolution(image, kernel, stride=2, padding=0)
print("\n3x3 kernel, stride=2, padding=0")
print("Output shape:", result2.shape)

# Experiment 3: 3x3 kernel, stride=1, padding=1
result3 = convolution(image, kernel, stride=1, padding=1)
print("\n3x3 kernel, stride=1, padding=1")
print("Output shape:", result3.shape)

# Experiment 4: 2x2 kernel, stride=1, padding=0
small_kernel = np.ones((2, 2))
result4 = convolution(
    image, small_kernel, stride=1, padding=0
)
print("\n2x2 kernel, stride=1, padding=0")
print("Output shape:", result4.shape)


# --------------------------------------------------
# STEP 5: Verify the output dimensions
# --------------------------------------------------

assert result1.shape == (3, 3)
assert result2.shape == (2, 2)
assert result3.shape == (5, 5)
assert result4.shape == (4, 4)
assert pool_output.shape == (2, 2)

print("\nAll dimension checks passed successfully!")
