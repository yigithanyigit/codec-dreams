import argparse

import torch
from PIL import Image
from torch import nn

from cat import PROGRAM, noise


def reference(seed):
    layers = []
    channels = 512
    for i, out in enumerate([512, 512, 256, 128, 64, 32]):
        stride, padding = (1, 0) if i == 0 else (2, 1)
        layers.extend([nn.ConvTranspose2d(channels, out, 4, stride, padding, bias=False),
                       nn.BatchNorm2d(out), nn.ReLU()])
        channels = out
    layers.extend([nn.ConvTranspose2d(channels, 3, 4, 2, 1, bias=False), nn.Hardtanh()])
    model = nn.Sequential(*layers).eval()
    model.load_state_dict(torch.load(PROGRAM.with_name('cat_student.pt'), weights_only=True))
    with torch.inference_mode():
        rgb = model(torch.from_numpy(noise(seed))[None])[0]
    return Image.fromarray(((rgb + 1) * 127.5).round().byte().permute(1, 2, 0).numpy())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('seed', type=int)
    parser.add_argument('-o', default='reference.png')
    args = parser.parse_args()
    reference(args.seed).save(args.o, 'PNG')
