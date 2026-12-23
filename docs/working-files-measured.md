# How ARP writes its working files, measured

Every step of the restoration writes a whole film, and for a feature film in Full HD the writing takes longer than most
repairs. So the settings of the encoder were compared: 24 pictures of 1920x1080, 10 bit, on four cores.

- **PSNR** of the brightness against what was given to the encoder: mean / worst picture. Higher is closer.
- **Smooth**: how far the mean of a place of 16x16 pixels is off, in levels of 255: usual / one in a thousand. Lower is
  closer. This is what shows as blocks or unrest in a sky or a fade, and PSNR hardly notices it.

| `libvpx-vp9`, CRF 18 | fade | clean film | dark film | grainy film |
|---|---|---|---|---|
| `good`, speed 2 | 5.7 pictures/s, 50.7 / 49.2 dB, smooth 0.18 / 0.74 | 5.1, 50.5 / 49.0, 0.17 / 0.66 | 4.4, 50.1 / 49.3, 0.11 / 0.65 | 1.1, 39.0 / 36.1, 0.18 / 0.69 |
| `good`, speed 4 | 7.2, 50.6 / 49.2, 0.19 / 0.74 | 6.3, 50.3 / 48.8, 0.18 / 0.72 | 5.4, 49.9 / 49.1, 0.13 / 0.72 | 1.9, 39.1 / 36.1, 0.23 / 1.35 |
| **`realtime`, speed 4** (in use) | 10.6, 50.7 / 49.3, 0.17 / 0.60 | 10.1, 50.3 / 48.8, 0.16 / 0.62 | 8.9, 49.9 / 49.3, 0.11 / 0.58 | 2.7, 39.0 / 37.1, 0.19 / 0.86 |

The files are 12 to 30 % larger than with `good`. The same holds for CRF 27 (Medium) and 36 (Low).

**From speed 5 on the realtime mode is no choice.** It is twice as fast again and has nearly the same PSNR at speed 8 and
CRF 16, but in the fade the smooth places are off by 0.50 / 3.06 levels, and the brightness of the whole picture jumps by
0.4. FFV1 without loss needs some 500 GB for 90 minutes, and that for every step.
