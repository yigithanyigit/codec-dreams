# codec-dreams

A video decoder draws a 256×256 cat from random noise. The seven layers of a GAN are compiled into ordinary H.264 streams. Python puts the noise into a lossless I_PCM frame, feeds the streams to FFmpeg, then rearranges the decoded luma bytes for the next layer. The hardware decoder does the neural network math.

![Cats generated from seeds 2026 through 2033](cats.png)

## Download the model

The [MIT license](LICENSE) covers the code. The [model terms](WEIGHTS-LICENSE.txt) limit both weight files to **research or evaluation only**.

Run this from the repository root for local or fal inference. Leave the archive compressed.

```sh
mkdir -p weights
curl -fL https://github.com/yigithanyigit/codec-dreams/releases/download/v1.0.0/cat.tar.xz -o weights/cat.tar.xz
```

For a private checkout, use the authenticated GitHub CLI instead of `curl`:

```sh
gh release download v1.0.0 -R yigithanyigit/codec-dreams -p cat.tar.xz -D weights
```

## Run locally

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

Only the floating-point reference needs `cat_student.pt`. For a private checkout, substitute `cat_student.pt` in the GitHub CLI command above.

```sh
mkdir -p weights
curl -fL https://github.com/yigithanyigit/codec-dreams/releases/download/v1.0.0/cat_student.pt -o weights/cat_student.pt
python -m pip install torch numpy pillow
python reference.py 2026 -o reference.png
```

The reference uses the same noise. Quantization changes the image.

## Model provenance

We trained a separate generator on images from NVIDIA’s [StyleGAN2-ADA AFHQ Cat model](https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/). `cat_student.pt` contains the student weights. `cat.tar.xz` contains the same generator compiled into H.264 streams.

Neither file includes the teacher checkpoint or the [AFHQ dataset](https://github.com/clovaai/stargan-v2#license). Include [WEIGHTS-LICENSE.txt](WEIGHTS-LICENSE.txt) if you redistribute either file.
