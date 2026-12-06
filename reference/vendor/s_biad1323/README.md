# S-BIAD1323 vendored real-data crop

One small `.npy` array: a 384 x 384 crop of a real DAPI field.

- `dapi_level1_crop.npy`: uint16 raw camera counts (min 149, max 8323), the
  crop `[256:640, 256:640]` of pyramid level 1 of the field's `.ome.zarr`.
  Level 1 has 0.688 micrometers per pixel (level 0 is 0.344). About 140
  nuclei, each about 20 pixels (14 micrometers) across.

## Source and license

- Dataset: S-BIAD1323, "Preexisting cell state rather than stochastic noise
  confers high or low infection susceptibility of human lung epithelial cells
  to adenovirus", BioImage Archive, DOI 10.6019/S-BIAD1323.
- License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The
  pixels are unchanged; they are only cropped.
- Image: `S-BIAD1323/aeb729a4-c035-4e4b-a882-5cf06c36b5b6/a36acfa9-c46d-4b2c-89ec-7d7e5365a72c.ome.zarr`
  on `https://livingobjects.ebi.ac.uk/bioimaging-integrator-data/`, image
  group `0`, array `1`. The file is in `bioformats2raw` layout, Zarr v2.

## Why it is here

Raw counts are far above 1, so the default threshold range clamps. DAPI
nuclei have texture, so a declump without a size cuts each one into many
pieces (2,855 objects on this crop, against about 140 nuclei). The tests in
`tests/segmentation/test_real_s_biad1323.py` use it to check that:

- raw counts raise a warning instead of failing silently,
- a size read from the image gives about the same count as StarDist, an
  independent method,
- the same field at half the resolution gives the same size in micrometers.

The StarDist count (138) was measured once with the `stardist-model` build.
It is not ground truth: nobody counted these nuclei by hand.
