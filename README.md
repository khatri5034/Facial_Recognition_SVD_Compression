# Facial Recognition & SVD Image Compression

Machine learning project exploring **Singular Value Decomposition (SVD)** for facial recognition (eigenfaces) and low-rank image compression, including a **randomized SVD (rSVD)** variant for faster approximations.

## Project Structure

```
SVDCompression/
├── FacRec_module.py   # Core facial recognition logic (eigenfaces, rSVD, face detection)
├── FacRec.py          # Demo: mean faces, eigenfaces, reconstruction, face matching
├── image_compression.py  # SVD / rSVD image compression (grayscale & color)
├── test_img_comp.py   # Demo: compress and compare images
└── faces94/           # Faces94 dataset (one image per person subdirectory)

RegressionTest/
└── FacRec.py          # Regression test for facial recognition pipeline
```

## Features

- **Facial recognition** — Build an eigenface basis from a face database, reconstruct faces at varying ranks, and match unknown faces via nearest-neighbor search in a low-dimensional subspace.
- **Image compression** — Compress grayscale and color images using truncated SVD.
- **Randomized SVD** — Approximate SVD with oversampling and power iterations for faster compression on large matrices.

## Requirements

- Python 3
- numpy
- matplotlib
- scikit-image

```bash
pip install numpy matplotlib scikit-image
```

## Usage

### Facial Recognition

From the `SVDCompression/` directory:

```bash
cd SVDCompression
python FacRec.py
```

This loads the Faces94 dataset, displays mean/eigen faces, shows reconstructions at different ranks, and runs face detection on sample test images.

### Image Compression

```bash
cd SVDCompression
python test_img_comp.py
```

Provide an input image (e.g. `stellar_jewel_box.jpeg`) and adjust rank `r`, oversampling `p`, and power iterations `q` in the script.

## Dataset

The [Faces94](http://cswww.essex.ac.uk/mv/allfaces/faces94.html) dataset is included under `SVDCompression/faces94/`. Each subdirectory contains JPG images of one person; the pipeline uses one image per person for training.

## License

For academic / personal use. See the Faces94 dataset page for dataset licensing terms.
