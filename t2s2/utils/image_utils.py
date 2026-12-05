import math
import os

from PIL import Image


def save_image_grid(
    images: list[Image.Image],
    nrow: int,
    save_path: str,
    resize_to: tuple[int, int] | None = None,
):
    """
    Arranges a list of PIL images into a grid and saves the result.

    Args:
        images (list[Image.Image]): List of PIL Image objects.
        nrow (int): Number of images per row.
        save_path (str): File path to save the resulting image.
        resize_to (tuple[int, int] | None): Optional target resolution (width, height)
                                            for each grid cell.
    """
    if not images:
        print("Warning: No images provided, list is empty.")
        return

    # Determine the cell dimensions
    if resize_to is not None:
        cell_w, cell_h = resize_to
    else:
        # If no resolution is specified, use the size of the first image
        cell_w, cell_h = images[0].size

    # Calculate total number of rows needed
    # N_rows = ceil( N_images / N_cols )
    n_images = len(images)
    n_rows = math.ceil(n_images / nrow)

    # Calculate dimensions of the final grid image
    grid_w = nrow * cell_w
    grid_h = n_rows * cell_h

    # Create a new blank RGB image (white background)
    grid_image = Image.new("RGB", (grid_w, grid_h), color=(255, 255, 255))

    # Iterate through images and paste them into the grid
    for idx, img in enumerate(images):
        # Calculate current column and row index
        col = idx % nrow
        row = idx // nrow

        # Calculate x and y coordinates for pasting
        x = col * cell_w
        y = row * cell_h

        # Resize image if a target resolution is specified
        if resize_to is not None:
            # Using LANCZOS for high-quality downsampling/upsampling
            img_to_paste = img.resize(
                (cell_w, cell_h), resample=Image.Resampling.LANCZOS
            )
        else:
            img_to_paste = img

        # Paste the current image onto the canvas
        grid_image.paste(img_to_paste, (x, y))

    # Save the final combined image
    if not os.path.exists(os.path.dirname(save_path)):
        os.makedirs(os.path.dirname(save_path))
    grid_image.save(save_path)
    print(f"Saved grid image to: {save_path}")
