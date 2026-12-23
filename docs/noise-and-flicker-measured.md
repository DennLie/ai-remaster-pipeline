# Noise and flicker: what the methods really do

Clean film was damaged on purpose, repaired, and compared with the original. The answer is known, so this measures
the repair and not a taste. Source: uncut passages of *Tears of Steel* (CC BY, Blender Foundation) in black and white
at 768×432: a conversation, people crossing, a pan and a dark scene; for the noise also one in bright light.

## Noise

Film-like grain: soft, stronger in the middle tones. Values are PSNR in dB against the clean original; higher is closer.

| Method | grain 4 | grain 7 | grain 11 | grain 16 |
|---|---|---|---|---|
| damaged film | 38.7 | 33.9 | 30.0 | 26.7 |
| **Along the motion**, gentle | 41.4 | 36.8 | 33.0 | 29.8 |
| **Along the motion**, balanced | 43.7 | **40.1** | 37.0 | 34.3 |
| **Along the motion**, strong | 43.7 | 40.3 | 37.5 | 35.2 |

At grain 7 the older methods gain: `hqdn3d` 0 to 0.6 dB, `nlmeans` 1.4 / 3.5 / 3.4 dB, `bm3d` as set up here about
nothing at any strength. Along the motion gains 2.9 / 6.2 / 6.4 dB. It measures the noise by itself (5.2 is seen as 5.4,
8.1 as 8.3, 11.8 as 12.0), and a clean film stays at 56 to 62 dB, which is not visible.

`bm3d` is therefore no longer offered. A project that uses it keeps it.

## Flicker

Values are what is left of the brightness changes from picture to picture, in percent.

| Damage | before | `arp` as set up | `ffmpeg_am`, 9 pictures | **Along the motion** |
|---|---|---|---|---|
| none | 0 | 0.3 to 2.7 | 0.3 to 2.7 | **0.1 to 0.2** |
| even, 8 % | 8.2 | about 4 | about 2 | **0.4 to 0.6** |
| slow pumping | 4.7 | – | – | **0.5 to 0.8** |
| uneven, in places | 5.2 | – | – | **1.0 to 1.5** |
| during a fade, 5 % | 5.1 | – | – | **0.4 to 0.8** |

`ffmpeg_median` left as much flicker as it removed, and is no longer offered. Fades and lamps that are switched on are
kept: the light of a scene is sought as a calm curve on the light itself, on which a fade is a straight line.

## Limits

- Very fast movement: where no neighbour shows the same spot, noise is only smoothed inside the picture.
- The end of a fade that also flickers can be off by a few percent on its last pictures.
- An explosion or a flash is recognised by being much stronger than the usual flicker and is mostly left alone. In a film
  full of such effects, 1.7 % of the pictures were still changed by more than 3 % in brightness, at most by 15 %.
- Measured on added damage. A real, badly worn film has more kinds of it at once.

Code: `scripts/motion_clean.py`; the same idea in small is checked by `tests/test_motion_clean.py`.
Speed: on four cores in Full HD as fast as `hqdn3d`, because writing the file takes most of the time.
