#!/usr/bin/env python3
"""Join PPM frames (frame_*.ppm) into an animated PNG (standard library only).

Usage: python3 make_apng.py [frames_dir] [output.png] [fps]
Open the result in VS Code or a browser to play it.
"""
import glob
import struct
import sys
import zlib


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def read_ppm(path):
    data = open(path, "rb").read()
    magic, size, maxval, pixels = data.split(b"\n", 3)
    if magic != b"P6" or maxval != b"255":
        raise ValueError(f"{path}: not a binary 8-bit PPM")
    width, height = map(int, size.split())
    return width, height, pixels


def main():
    frames_dir = sys.argv[1] if len(sys.argv) > 1 else "frames"
    output = sys.argv[2] if len(sys.argv) > 2 else "water.png"
    fps = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    paths = sorted(glob.glob(f"{frames_dir}/frame_*.ppm"))
    if not paths:
        sys.exit(f"No frame_*.ppm files in {frames_dir}")

    width, height, _ = read_ppm(paths[0])
    out = [b"\x89PNG\r\n\x1a\n",
           chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)),
           chunk(b"acTL", struct.pack(">II", len(paths), 0))]
    sequence = 0
    for n, path in enumerate(paths):
        w, h, pixels = read_ppm(path)
        if (w, h) != (width, height):
            raise ValueError(f"{path}: size {w}x{h} different from {width}x{height}")
        stride = width * 3
        rows = b"".join(b"\0" + pixels[y * stride:(y + 1) * stride] for y in range(height))
        data = zlib.compress(rows)
        out.append(chunk(b"fcTL", struct.pack(">IIIIIHHBB", sequence, width, height, 0, 0, 1, fps, 0, 0)))
        sequence += 1
        if n == 0:
            out.append(chunk(b"IDAT", data))
        else:
            out.append(chunk(b"fdAT", struct.pack(">I", sequence) + data))
            sequence += 1
    out.append(chunk(b"IEND", b""))
    with open(output, "wb") as file:
        file.write(b"".join(out))
    print(f"Wrote {output}: {len(paths)} frames at {fps} fps")


if __name__ == "__main__":
    main()
