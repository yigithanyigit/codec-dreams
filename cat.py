import argparse
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

PROGRAM = Path(__file__).with_name('weights') / 'cat.tar.xz'


def noise(seed):
    return np.random.default_rng(seed).standard_normal((512, 1, 1)).astype('f')


def aligned(bits):
    return int(bits.ljust((len(bits) + 7) // 8 * 8, '0'), 2).to_bytes((len(bits) + 7) // 8, 'big')


def idr(blocks):
    # Fixed I-slice: frame_num (8) and POC (10) zero, deblocking off.
    header = '1' '0001000' '1' '00000000' '1' '0000000000' '00' '1' '010'
    pcm = '000011010'  # ue(25)
    data = bytearray(aligned(header + pcm))
    separator = b'\x80' * 128 + aligned(pcm)
    data.extend(separator.join(block.tobytes() for block in blocks))
    data.extend(b'\x80' * 129)  # Neutral chroma and RBSP stop bit.
    escaped = re.sub(rb'\x00\x00(?=[\x00-\x03])', b'\x00\x00\x03', data)
    return b'\x00\x00\x00\x01\x65' + escaped


def inputs(x, groups, rows):
    channels, side, _ = x.shape
    if side == 1:
        tiles = np.zeros((1, rows, 16, 16), np.uint8)
        tiles[0, :channels, 0, 0] = x[:, 0, 0]
    elif side == 4:
        tiles = np.zeros((1, rows, 16, 16), np.uint8)
        tiles[0, :channels, 1:5, 1:5] = x
    else:
        # Each 8x8 patch needs a one-pixel halo in a 16x16 macroblock.
        padded = np.pad(x, ((0, 0), (1, 7), (1, 7)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, (16, 16), axis=(1, 2))
        patches = windows[:, ::8, ::8].transpose(1, 2, 0, 3, 4)
        patches = patches.reshape(-1, groups * channels, 16, 16)
        extra = groups * max(0, rows - channels)
        tiles = np.pad(patches, ((0, 0), (0, extra), (0, 0), (0, 0))) if extra else patches
    return [idr(frame) for frame in tiles]


def decode(frames, prefix, body, count, hw, ffmpeg):
    stream = b''.join([prefix] + [part for frame in frames for part in (frame, body)])
    fmt = 'videotoolbox_vld' if hw == 'videotoolbox' else 'cuda'
    select = f"select='eq(mod(n+1,{count}),0)',hwdownload,format=nv12"
    raw = subprocess.check_output([
        ffmpeg, '-v', 'error', '-hwaccel', hw, '-hwaccel_output_format', fmt,
        '-f', 'h264', '-i', '-', '-vf', select, '-fps_mode', 'passthrough',
        '-f', 'rawvideo', '-'], input=stream)
    nv12 = np.frombuffer(raw, np.uint8).reshape(len(frames), 3, -1)
    luma = nv12[:, :2].reshape(len(frames), -1, 16, 32, 16)
    return luma.transpose(0, 1, 3, 2, 4).reshape(len(frames), -1, 16, 16)


def route(y, side, channels, phases):
    if side == 1:
        return y.reshape(4, 4, channels, 256)[:, :, :, 0].transpose(2, 0, 1)
    # Interleave the subpixel phases as we stitch patches back together.
    grid, patch = max(1, side // 8), min(8, side)
    scale = 2 if phases == 4 else 1
    y = y.reshape(grid, grid, scale, scale, channels, 16, 16)
    y = y[..., 1:1 + patch, 1:1 + patch]
    return y.transpose(4, 0, 5, 2, 1, 6, 3).reshape(channels, side * scale, side * scale)


def generate(seed, hw, ffmpeg='ffmpeg'):
    x = np.rint(128 + 34 * noise(seed)).clip(0, 255).astype('uint8')
    with tarfile.open(PROGRAM) as archive:
        files = {m.name: archive.extractfile(m).read() for m in archive if m.isfile()}
    for i, (side, channels, phases, groups, counts) in enumerate(json.loads(files['layout.json'])):
        rows = min(1024, channels * phases)
        frames = inputs(x, groups, rows)
        passes = []
        for j, count in enumerate(counts):
            name = f'{i}-{j}'
            y = decode(frames, files[name + '.sps'], files[name + '.bin'], count, hw, ffmpeg)
            passes.append(y[:, :groups * rows].reshape(-1, groups, rows, 16, 16))
        outputs = passes[0] if len(passes) == 1 else np.concatenate(passes, axis=2)
        x = route(outputs, side, channels, phases)
    return Image.fromarray(x.transpose(1, 2, 0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('seed', type=int)
    parser.add_argument('-o', default='cat.png')
    parser.add_argument('--hw', choices=['videotoolbox', 'cuda'],
                        default='videotoolbox' if sys.platform == 'darwin' else 'cuda')
    parser.add_argument('--ffmpeg', default='ffmpeg')
    args = parser.parse_args()
    generate(args.seed, args.hw, args.ffmpeg).save(args.o, 'PNG')
