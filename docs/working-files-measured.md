# How ARP writes its working files, measured

Every step of the restoration writes a whole film, and for a feature film in Full HD the writing takes longer than most
repairs. So the settings of the encoder were compared: 24 pictures of 1920x1080, 10 bit, on four cores.

- **PSNR** of the brightness against what was given to the encoder: mean / worst picture. Higher is closer.
- **Smooth**: how far the mean of a place of 16x16 pixels is off, in levels of 255: usual / one in a thousand. Lower is
  closer. This is what shows as blocks or unrest in a sky or a fade, and PSNR hardly notices it.

| `libvpx-vp9`, CRF 18 | fade | clean film | dark film | grainy film |
|---|---|---|---|---|
| `good`, speed 2 | 5.7 pictures/s, 50.7 / 49.2 dB, smooth 0.18 / 0.74 | 5.1, 50.5 / 49.0, 0.17 / 0.66 | 4.4, 50.1 / 49.3, 0.11 / 0.65 | 1.1, 39.0 / 36.1, 0.18 / 0.69 |
| **`good`, speed 4** (in use) | 7.2, 50.6 / 49.2, 0.19 / 0.74 | 6.3, 50.3 / 48.8, 0.18 / 0.72 | 5.4, 49.9 / 49.1, 0.13 / 0.72 | 1.9, 39.1 / 36.1, 0.23 / 1.35 |
| `realtime`, speed 4, libvpx 1.14 | 10.6, 50.7 / 49.3, 0.17 / 0.60 | 10.1, 50.3 / 48.8, 0.16 / 0.62 | 8.9, 49.9 / 49.3, 0.11 / 0.58 | 2.7, 39.0 / 37.1, 0.19 / 0.86 |

The same holds for CRF 27 (Medium) and 36 (Low).

**The realtime mode is no choice, whatever this table says.** It was measured with libvpx 1.14, which comes with FFmpeg 6.1
on Linux. ARP installs the current FFmpeg on Windows (9.1, with libvpx 1.17), and there the same settings search in the
coarse way that used to begin at speed 5:

| 40 pictures, CRF 18 | libvpx 1.14 | libvpx 1.17 |
|---|---|---|
| `realtime`, speed 4 | 41.7 to 42.9 dB, smooth 0.12 / 0.74 | 36.5 to 37.7 dB, smooth 0.49 / 5.73 |
| `good`, speed 4 | 41.8 to 43.0 dB, smooth 0.12 / 0.91 | the same to the last digit |

So settings are compared with both versions now, and `tests/test_working_files.py` fails if a working file loses more than
it should. Only pieces that are stored without loss use the realtime mode, because every one of them is compared with the
film afterwards.

**A keyframe every 48 pictures** instead of libvpx's 128 (240 pictures each of three scenes, 768x432 and 1440x810): the same
quality to 0.1 dB, the same speed, files 3 to 4 % larger. In return a single picture is found sooner, and where scenes are
exchanged in a film, less than half as many pictures have to be written anew.

FFV1 without loss needs some 500 GB for 90 minutes, and that for every step.
