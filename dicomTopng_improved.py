import pydicom
import numpy as np
from PIL import Image
import argparse
import os

def apply_window_level(image_data, window_center, window_width):
    """Apply window/level (contrast/brightness) to DICOM image data"""
    if window_center is None or window_width is None:
        return image_data
    
    # Calculate window bounds
    window_min = window_center - window_width / 2
    window_max = window_center + window_width / 2
    
    # Apply windowing
    image_data = np.clip(image_data, window_min, window_max)
    
    # Normalize to 0-255 range
    if window_max != window_min:
        image_data = (image_data - window_min) / (window_max - window_min) * 255
    else:
        image_data = np.zeros_like(image_data)
    
    return image_data.astype(np.uint8)

def yuv_to_grayscale(yuv_data):
    """Convert YUV data to grayscale using luminance channel"""
    if len(yuv_data.shape) == 3 and yuv_data.shape[2] >= 3:
        # Extract Y (luminance) channel from YUV
        return yuv_data[:, :, 0]
    return yuv_data

def dicom_to_png(dicom_file, output_dir):
    """Convert DICOM file to PNG with proper grayscale handling"""
    try:
        # Read DICOM file
        dicom_data = pydicom.dcmread(dicom_file)

        # Check if DICOM file contains image data
        if 'PixelData' not in dicom_data:
            raise ValueError("DICOM file does not contain image data.")

        # Get pixel array
        image_data = dicom_data.pixel_array

        # Handle different photometric interpretations
        photometric = getattr(dicom_data, 'PhotometricInterpretation', 'MONOCHROME2')

        # Handle YUV color spaces (common in ultrasound DICOM)
        if photometric in ['YBR_FULL', 'YBR_FULL_422', 'YBR_PARTIAL_422', 'YBR_PARTIAL_420']:
            print(f"  - Converting from {photometric} to grayscale")
            image_data = yuv_to_grayscale(image_data)

        # Convert to float for processing
        image_data = image_data.astype(np.float64)

        # Apply rescale slope and intercept if available
        rescale_slope = getattr(dicom_data, 'RescaleSlope', 1)
        rescale_intercept = getattr(dicom_data, 'RescaleIntercept', 0)
        if rescale_slope != 1 or rescale_intercept != 0:
            image_data = image_data * rescale_slope + rescale_intercept

        # Get window center and width for proper contrast
        window_center = getattr(dicom_data, 'WindowCenter', None)
        window_width = getattr(dicom_data, 'WindowWidth', None)

        # Handle multiple window values (take first if array)
        if isinstance(window_center, (list, tuple)):
            window_center = window_center[0]
        if isinstance(window_width, (list, tuple)):
            window_width = window_width[0]

        # Apply windowing if available, otherwise use min-max normalization
        if window_center is not None and window_width is not None:
            image_data = apply_window_level(image_data, window_center, window_width)
        else:
            # Normalize to 0-255 range using percentile clipping to avoid outliers
            p1, p99 = np.percentile(image_data, (1, 99))
            image_data = np.clip(image_data, p1, p99)
            if p99 != p1:
                image_data = (image_data - p1) / (p99 - p1) * 255
            else:
                image_data = np.zeros_like(image_data)
            image_data = image_data.astype(np.uint8)

        # Handle MONOCHROME1 (inverted grayscale)
        if photometric == 'MONOCHROME1':
            image_data = 255 - image_data

        # Ensure we have proper 2D grayscale data
        if len(image_data.shape) > 2:
            # If still multi-channel, convert to grayscale
            if image_data.shape[2] == 3:  # RGB
                image_data = np.dot(image_data[...,:3], [0.2989, 0.5870, 0.1140])
            elif image_data.shape[2] == 4:  # RGBA
                image_data = np.dot(image_data[...,:3], [0.2989, 0.5870, 0.1140])
            image_data = image_data.astype(np.uint8)

        # Ensure uint8 format
        image_data = np.clip(image_data, 0, 255).astype(np.uint8)

        # Create PIL Image in grayscale mode explicitly
        img = Image.fromarray(image_data, mode='L')

        # Generate output filename
        base_name = os.path.splitext(os.path.basename(dicom_file))[0]
        png_filename = os.path.join(output_dir, f"{base_name}.png")

        # Save as PNG with explicit grayscale mode
        img.save(png_filename, 'PNG')
        print(f"✓ Converted: {os.path.basename(dicom_file)} -> {os.path.basename(png_filename)}")

        # Print DICOM metadata for debugging
        print(f"  - Photometric: {photometric}")
        print(f"  - Window C/W: {window_center}/{window_width}")
        print(f"  - Image size: {image_data.shape}")
        print(f"  - Pixel range: {np.min(image_data)} - {np.max(image_data)}")

    except Exception as e:
        print(f"✗ Error processing {dicom_file}: {str(e)}")

def main():
    parser = argparse.ArgumentParser(description="Convert DICOM to PNG with proper grayscale handling.")
    parser.add_argument('--input', required=True, help="Input DICOM file or directory containing DICOM files.")
    parser.add_argument('--output', required=True, help="Output directory to save PNG files.")
    
    args = parser.parse_args()
    
    input_path = args.input
    output_dir = args.output
    
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
    
    # Process files
    if os.path.isfile(input_path):
        print(f"Processing single file: {input_path}")
        dicom_to_png(input_path, output_dir)
    elif os.path.isdir(input_path):
        dicom_files = [f for f in os.listdir(input_path) if f.lower().endswith('.dcm')]
        print(f"Processing {len(dicom_files)} DICOM files from directory: {input_path}")
        
        for file in dicom_files:
            dicom_file = os.path.join(input_path, file)
            dicom_to_png(dicom_file, output_dir)
    else:
        print("✗ Invalid input path")

if __name__ == '__main__':
    main()
