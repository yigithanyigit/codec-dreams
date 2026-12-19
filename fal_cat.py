import argparse
from pathlib import Path

import fal


@fal.function(machine_type='GPU-RTXPRO6000', num_gpus=1, keep_alive=0,
              requirements=['numpy', 'pillow'])
def render(seed, source, program):
    import subprocess
    import sys
    from pathlib import Path
    from tempfile import TemporaryDirectory

    build = 'ffmpeg-master-latest-linux64-gpl'
    url = f'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/{build}.tar.xz'
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / 'cat.py').write_bytes(source)
        (root / 'weights').mkdir()
        (root / 'weights/cat.tar.xz').write_bytes(program)
        subprocess.run(f'curl -fsSL {url} | tar xJ {build}/bin/ffmpeg',
                       shell=True, cwd=root, check=True)
        subprocess.run([sys.executable, 'cat.py', str(seed), '--hw', 'cuda',
                        '--ffmpeg', f'{build}/bin/ffmpeg'], cwd=root, check=True)
        return (root / 'cat.png').read_bytes()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('seed', type=int)
    parser.add_argument('-o', type=Path, default=Path('cat.png'))
    args = parser.parse_args()
    root = Path(__file__).parent
    args.o.write_bytes(render(args.seed, (root / 'cat.py').read_bytes(),
                              (root / 'weights/cat.tar.xz').read_bytes()))
