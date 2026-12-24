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

## The working copy, in parts

Before anything else happens, ARP makes a copy of the chosen part of a film, or of a film whose pictures have to be put together
first. For a film of 19 minutes in Full HD that took two hours. Where the time went, for ten seconds of it (240 pictures of
an H.264 file, of which 200 are kept):

| | seconds of computing | cores in use |
|---|---|---|
| finding the pictures that are stored twice | 6 | 1.1 |
| reading the film again and dropping those pictures | 3 | 1.4 |
| **writing 200 pictures with libvpx** | **100 to 130** | **2.5 of 4** |

More than nine tenths go into the encoder, half a second of computing for each picture. No setting makes that less at the same quality:
speed 5 takes as long and is 0.4 dB worse, and `enable-tpl`, `auto-alt-ref`, `arnr-maxframes`, `aq-mode` and `lag-in-frames`
change neither the size nor the PSNR, because libvpx makes no use of them when it goes through a film only once. But one encoder leaves
cores idle.

**Now several encoders write one part of the film each** (`scripts/encode_parts.py`): one for each core, but at most 8, and 3 in
4K. All of them read the film from the beginning, put it through the same filters and keep only their share of what comes
out. With four parts that is 4 % more to compute, but the pictures are those of a single run whatever the filters do, and
nothing depends on whether a jump into a film lands on the right picture. The parts begin where a keyframe is due anyway.
They are joined without encoding anything again. Each part goes from the disk as soon as it is read, so that four parts need a quarter more
room than the finished copy, and not twice as much. With `lag-in-frames 0` an encoder gives the same pictures with 0.22 GB of
memory less; 0.35 GB for each part are left in Full HD.

The rhythm of the repeated pictures is found from the same numbers as before, to the last digit. OpenCV works them out now instead of FFmpeg's
`signalstats`, with half the computing and in half the time.

The whole working copy of those ten seconds, sound included, on four cores that others used too:

| cores that others took | one run, as before | in four parts |
|---|---|---|
| 0.7 | 50 s | |
| 1.4 | | 44 s |
| 1.7 to 2.5 | 61, 69, 72, 72, 72, 86, 87 s | 52, 53, 56, 58, 59, 65 s |

There was never a moment in which nobody else worked. The parts take 107 to 123 s of computing, which would be about 31 s
on four free cores: 1.6 times as fast as before. More cores should gain more, since a single encoder has no use for them; that was not measured.

Twenty seconds (480 pictures, 400 kept), compared with the pictures that went into the encoder:

| | one run | four parts |
|---|---|---|
| PSNR, mean / worst picture | 45.83 / 42.64 dB | 45.80 / 42.61 dB |
| SSIM | 0.98875 | 0.98868 |
| size | 40.95 MB | 41.10 MB |
| number, order and times of the pictures, keyframes, sound | | the same |

Copies that were made before stay valid: neither their names nor the settings of the encoder have changed.

**AV1 would be far faster still, but is not in use.** The same ten seconds, picture only for AV1, while others took half the machine:

| | time | computing | size | PSNR, mean / worst picture | SSIM |
|---|---|---|---|---|---|
| `libvpx-vp9`, CRF 18, in four parts | 52 to 65 s | 107 to 123 s | 17.1 MB | 46.6 / 43.0 dB | 0.98949 |
| `libsvtav1` 1.7 (FFmpeg 6.1), preset 8, CRF 14 | 15 s | 52 s | 16.9 MB | 46.7 / 43.8 dB | 0.98957 |
| the `libsvtav1` of FFmpeg 9.1, the same settings | 8 s | 23 s | 19.6 MB | 46.4 / 40.1 dB | 0.98934 |

It is free to use, has 10 bit, and OpenCV 5.1 on Linux reads it. But every step would have to write it, or parts that are only
copied now would be encoded anew: `scripts/scene_insert.py` exchanges scenes in VP9 and FFV1 only, and needs a way to store a few
pictures without loss. The same settings do not give the same quality in both versions. And whether OpenCV on Windows and the
nodes of ComfyUI read it has not been tried.
