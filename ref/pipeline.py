import OpenEXR
from PIL import Image
from IPython.display import display
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
from pyoidn import denoise
import vapoursynth as vs
core = vs.core


# === SPATIAL DENOISING === #

def get_normal_albedo(channels):
    albedo = channels['ViewLayer.Denoising Albedo'].pixels

    dims = []
    for dim in ['X', 'Y', 'Z']:
        dims.append(channels[f'ViewLayer.Denoising Normal.{dim}'].pixels)
    normal = np.stack(dims, axis=2)

    return (normal, albedo)

def process_color(color, direct, indirect, normal, albedo):
    direct_dn = denoise(direct, normal=normal, albedo=albedo, hdr=True)
    indirect_dn = denoise(indirect, normal=normal, albedo=albedo, hdr=True)
    lights = direct_dn + indirect_dn
    return lights * color


def mdenoise(channels):
    '''
    Multilayer denosie
    '''
    normal, albedo = get_normal_albedo(channels)
    color_pass_channels = ['Diffuse', 'Glossy', 'Transmission']
    other_pass_channels = ['Volume', 'Environment', 'Emission']
    out = np.zeros_like(channels['ViewLayer.Combined'].pixels[:, :, :3])

    for color_pass in color_pass_channels:
        color = channels[f'ViewLayer.{color_pass} Color'].pixels
        direct = channels[f'ViewLayer.{color_pass} Direct'].pixels
        indirect = channels[f'ViewLayer.{color_pass} Indirect'].pixels
        out += process_color(color, direct, indirect, normal, albedo)

    for other_pass in other_pass_channels:
        names = [x for x in channels.keys() if other_pass in x]
        for name in names:
            arr = channels[name].pixels
            assert arr.shape == (1350, 2400, 3)
            out += denoise(arr, normal=normal, albedo=albedo, hdr=True)

    return out


# === TEMPORAL DENOISING === #

E = 2**-10
def encode(x): return (np.log2(np.maximum(x, 0) + E) + 10) / 20
def decode(y): return np.exp2(y * 20 - 10) - E

# Convert np array to vapoursynth clip
def to_clip(stack):
    n_frames, h, w = stack.shape
    blank = core.std.BlankClip(height=h, width=w, format=vs.GRAYS, length=n_frames)

    def fill(n, f):
        out = f.copy()
        np.copyto(
            np.asarray(out[0]),
            stack[n]
        )
        return out

    return core.std.ModifyFrame(
        blank,
        blank,
        fill
    )



def temporal(frames, radius=1, thsad=300):
    '''
    frames is (N_frames, H, W, 3)
    radius is how many neighboring frames to pull from (ahead & behind)
    thsad is idk
    '''

    # Log encode frames
    enc = encode(frames).astype(np.float32)

    # Luma weighting and log encode
    # (N_frames, H, W, 1)
    luma = encode(
        frames @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    ).astype(np.float32)

    # Get vector data from luma average
    args = {'blksize': 16, 'overlap': 8}
    guide = core.mvu.Super(to_clip(luma), **args)
    vectors = core.mvu.AnalyseMany(guide, radius=radius)

    # Use vector to denoise frames
    out = np.empty_like(frames)

    for c in range(3):
        clip = to_clip(enc[..., c])
        sup = core.mvu.Super(clip, onelevel=True, **args)
        result = core.mvu.Degrain(
            clip, sup, vectors,
            thsad = [thsad, thsad]
        )

        # Store each frame
        for n in range(len(enc)):
            out[n, ..., c] = np.asarray(result.get_frame(n)[0])

    return decode(out)





# === DISPLAY TRANSFORM === #

def read_exrs(files, spatial_denoise=False):

    if type(files) is str:
        files = [files]

    out = []
    for f in files:
        channels = OpenEXR.File(f).channels()

        if spatial_denoise:
            print('Running multilayer spatial denoising...')
            rgb = mdenoise(channels)

        else:
            rgb = channels['ViewLayer.Combined'].pixels[..., :3]

        out.append(rgb.astype(np.float32))

    out = np.stack(out)
    if out.shape[0] == 1:
        out = out[0, ...]

    return out


# Tone mapping
def tone_map(c, stops=0):
    ce = c * (2**stops)
    out = (ce) / (1 + ce)
    return out

# Display encoding
def srgb(c):
    out = np.where(
            c > 0.0031308,
            (1.055 * np.maximum(c, 0.0)**(1/2.4)) - 0.055,
            c * 12.92)
    return out

# Display map and save
def dm(rgb, stops=0, fname='preview.png'):
    img = Image.fromarray(
        (np.clip(srgb(tone_map(rgb, stops)), 0, 1) * 255).astype(np.uint8)
    )
    img.save(fname)




# === IMPLEMENT == #

# Import EXRs and optionally spatial denoise
spatial_denoise = False
exr_path = 'exrs/'
exr_files = sorted(glob(exr_path + '*.exr'))
frames = read_exrs(exr_files, spatial_denoise)

# Single frame
frame = read_exrs('0000.exr', spatial_denoise=True)
dm(frame, stops=1, fname='denoised.png')

# Temporal denoise
result = temporal(frames)

# Save result
for i in range(len(files)):
    dm(frames[i], stops=1, fname=f'pngs/before_{i:04d}.png')
    dm(result[i], stops=1, fname=f'pngs/after_{i:04d}.png')
