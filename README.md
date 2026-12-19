# codec-dreams

A video decoder draws a 256×256 cat from random noise. The seven layers of a GAN are compiled into ordinary H.264 streams. Python puts the noise into a lossless I_PCM frame, feeds the streams to FFmpeg, then rearranges the decoded luma bytes for the next layer. The hardware decoder does the neural network math.

![Cats generated from seeds 2026 through 2033](cats.png)

## Run locally

Put `cat.tar.xz` in `weights/` beside `cat.py`. Leave it compressed. The weights are not tracked in Git.

Use Python 3.10+ and a recent FFmpeg with VideoToolbox on Apple silicon (`brew install ffmpeg`) or CUDA/NVDEC on Linux with an NVIDIA driver. The [BtbN Linux GPL build](https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz) works with NVDEC.

```sh
python -m pip install numpy pillow
python cat.py 2026 -o cat.png
```

The default is `--hw videotoolbox` on macOS and `--hw cuda` elsewhere. Pass `--ffmpeg /path/to/ffmpeg` to choose a build. The filter downloads hardware frames, so a software fallback won't silently produce a cat.

## Run on fal from a Mac

```sh
python -m pip install fal
fal auth login
python fal_cat.py 2026 -o nvdec.png
```

The launcher sends `cat.py` and the compressed program to an RTX PRO 6000 worker. The worker downloads FFmpeg and returns a PNG. No local FFmpeg, NumPy or Pillow needed.

For seed `2026`, Apple VideoToolbox and fal NVDEC give byte-identical images (`np.array_equal` on the RGB arrays).

## Compare with PyTorch

Put `cat_student.pt` in `weights/`, install `torch` alongside NumPy and Pillow, then run `python reference.py 2026 -o reference.png`. This runs the float model from the same noise. Quantization changes the image.
