# SAM-Med3D model provenance

cp-anywhere's `sam3d` feature family runs the pinned SAM-Med3D checkpoint to
extract per-object token embeddings from 3D crops. Nothing is downloaded at
runtime unless you ask for it: see `cp_anywhere.fetch_sammed3d_model` and the
conversion pipeline below.

## Upstream model

- Repository: https://github.com/uni-medical/SAM-Med3D (Apache License 2.0)
- Checkpoint: `sam_med3d_turbo.pth`, hosted at
  https://huggingface.co/blueyo0/SAM-Med3D, revision
  `fc482a040ea69cdc9ae576a1d6bd9db02ab1994c`
- Checkpoint SHA-256:
  `899a46d04d3b70f723282ceb489149373558bf0aaba389a346f5ab57da5cdd3c`
- Architecture: SAM-Med3D `vit_b_ori` (embedding dim 768, depth 12, 8×8×8
  tokens of a 128 cube, window 14 with global attention at blocks 2/5/8/11,
  384-dim decoder space)
- The exported graph follows the upstream `Sam3D` forward, the pinned
  `segment_anything` Python files hash-pinned in
  `scripts/sammed3d/convert.py`, and upstream's own preprocessing
  (`(x - 123.675) / 58.395`, zero padding to the 128 cube).

## Exported graph

- Produced by `scripts/sammed3d/convert.py` (opset 18, dynamic batch axis)
  from the pinned checkpoint. Re-run it to regenerate or to re-verify an
  existing export; the script refuses to overwrite existing artifacts.
- Inputs: the pre-normalized padded volume, integer point coordinates (the
  0.5 pixel-center shift is inside the graph), and point labels.
- Outputs: the five output-token embeddings (`[N, 5, 384]`, IoU token first)
  and the decoder's four IoU logits (`[N, 4]`).

graph sha256: 1cfbbcddf776e8e7c7b36f0cefa2d3aeca72253e1f87f3a434ad1ad178d0a3ce

## Upstream model files

The following upstream files are pinned by SHA-256 inside
`scripts/sammed3d/convert.py` and verified on every export:

- `sam_med3d_turbo.pth`
- `segment_anything/build_sam3D.py`
- `segment_anything/modeling/common.py`
- `segment_anything/modeling/image_encoder3D.py`
- `segment_anything/modeling/mask_decoder3D.py`
- `segment_anything/modeling/prompt_encoder3D.py`
- `segment_anything/modeling/sam3D.py`

SAM-Med3D is trained medical-volumetric segmentation work by the uni-medical
team; thanks to them and to the original Segment Anything authors at Meta AI
whose code the repository adapts.
