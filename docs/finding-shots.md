# How the cuts of a film are found

`detect_shots` in `scripts/generate_references.py` serves **Find scenes**, Shot Detection, stabilization and Outpainting. A jump
between two pictures makes a place suspicious; whether it is a cut is decided by the outlines.

- **Outlines, not brightness.** A flash, flicker, a dirty picture or someone who runs jumps as far as a cut, but the place stays
  where it is. Two pictures of different shots have almost no outlines in common (below 0.35 at 279 of the 280 places found in *Neighbors*;
  the other one is not a cut).
- **Black bars are left out.** They make any two pictures alike. With them, 17 short shots of *Neighbors* were joined to the shot
  before, each shorter than a second.
- **Mixed pictures.** Many copies have a picture or two mixed from both shots at a cut. The pictures before and after them are
  compared instead.
- **One bad picture** is no cut when the film goes on after it as before.
- **Dissolves and fades** change the picture steadily one way. Movement does not.
- **Dim titles** flicker around the darkness of a fade. A cut beside such a place wins over it.

## Measured

The cuts of *Neighbors* were looked at one by one. For the other films, the places where old and new differ by a large jump were.

| Film | Pictures | Scenes before | Scenes now |
|---|---|---|---|
| Farmer Miller goes into High Gear, strong flicker | 20,990 | 415 | 72 |
| Robinson Crusoe | 22,710 | 220 | 105 |
| Newsreel of stunts, 1918 to 1924 | 20,257 | 225 | 119 |
| Tribune, 1924 | 13,324 | 79 | 60 |
| Neighbors | 22,531 | 266 (17 cuts missed) | 281 |
| Tears of Steel, modern | 17,620 | 174 | 156 |

The repair steps look for cuts on their own while they read the film (`same_shot` in `scripts/film_motion_repair.py`), so that
nothing is taken over from another shot. With the outlines they now see 275 instead of 250 of the 280 cuts of *Neighbors*.

## Limits

- A shot shorter than a quarter of a second is not told from a flash. A shot shorter than a second is found only if its cuts are
  clean, without mixed pictures.
- In very wild movement, waves that fill the picture for example, a few extra cuts remain.
- Shot Detection takes the scenes of the page **Single Scenes** over if they were found in this film; it searches only without them.
- A film that already has a list of scenes or shots keeps it. Press **Find scenes again** to have it made anew.
