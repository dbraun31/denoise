import OpenEXR
import numpy as np
from denoise.frame import Frame
from pathlib import Path
import matplotlib.pyplot as plt


def load_frame(fpath):

    # Read frame from disk
    channels = OpenEXR.File(fpath).channels()

    # Get index from fpath
    idx = int(Path(fpath).stem.split('_')[-1])

    # Sum directs & indirects
    layers = ['Diffuse', 'Glossy', 'Transmission', 'Volume']

    colors = {}
    lights = {}
    for layer in layers:
        direct = channels[f'ViewLayer.{layer} Direct'].pixels
        indirect = channels[f'ViewLayer.{layer} Indirect'].pixels
        lights[layer.lower()] = (direct + indirect).astype(np.float32)

        if layer != 'Volume':
            colors[layer.lower()] = channels[f'ViewLayer.{layer} Color'].pixels.astype(np.float32)

    # Stack normals
    normals = []
    for dim in ['X', 'Y', 'Z']:
        normals.append(channels[f'ViewLayer.Denoising Normal.{dim}'].pixels.astype(np.float32))
    normals = np.stack(normals, axis=2)

    # Compile env and emission
    others = {}
    other_names = ['Environment', 'Emission']
    for other_name in other_names:
        others[other_name.lower()] = channels[f'ViewLayer.{other_name}'].pixels.astype(np.float32)

    # Stack vectors
    vectors = None
    if 'ViewLayer.Vector.W' in channels.keys():
        vectors = []
        for dim in ['X', 'Y', 'Z', 'W']:
            vectors.append(channels[f'ViewLayer.Vector.{dim}'].pixels.astype(np.float32))
        vectors = np.stack(vectors, axis=2)

    # Compile into Frame object
    frame = Frame(
        index = idx,
        light = lights,
        color = colors,
        other = others,
        combined = channels['ViewLayer.Combined'].pixels[..., :3].astype(np.float32),
        depth = channels['ViewLayer.Depth.Z'].pixels.astype(np.float32),
        albedo = channels['ViewLayer.Denoising Albedo'].pixels.astype(np.float32),
        normal = normals,
        vector = vectors
    )

    return frame

import os
from pyprojroot import here
os.chdir(here())
fpath = 'data/0000.exr'
frame = load_frame(fpath)
beauty = frame.combined

summed = np.zeros_like(beauty)

# Sum light and color
for layer in frame.light:
    if layer != 'volume':
        summed += frame.light[layer] * frame.color[layer]
    else:
        summed += frame.light[layer]

for layer in frame.other:
    summed += frame.other[layer]

np.allclose(beauty, summed, rtol=1e-3, atol=1e-4)   # True or False

diff = np.abs(summed - beauty)
print(diff.mean(), diff.max(), (diff > 1e-2).mean())
print(beauty.mean())
plt.imshow(np.clip(diff.max(axis=2) * 20, 0, 1)); plt.colorbar()
