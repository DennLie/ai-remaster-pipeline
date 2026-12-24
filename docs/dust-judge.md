# How dust is found: the judge and the plain rule

`scripts/film_motion_repair.py` looks for damage that is in one picture only. The hard part is not to see that something
differs from the neighbours, but to tell dust from a hand that moved. Until December 2026 fixed limits decided that. They
were safe on clean film but blind on worn film: on a digitised film of the 1920s most of the small and faint damage stayed.

Two ways now find it side by side:

- **The judge**, `scripts/dust_judge.onnx`: a small network (380 KB) that sees a picture, its two motion-aligned
  neighbours and how well the motion could be followed, and answers for each point how likely it is damage. It runs on the
  processor through OpenCV and needs nothing else.
- **The plain rule** for large blotches, which are larger than what the judge sees at once. A blotch that stands out from the
  neighbours very clearly counts even if it has upset the measuring of the motion around it.

What either of them finds is dropped again when it

- is in a neighbouring picture as well, further along its way or a little beside its place (a bird, a swinging rope, a
  shoulder that turns),
- is large and lies where things move too fast to be followed (a waving hand, a kicking leg),
- is large and lies beside a cut, where only one side is known, and something moves there,
- has no edge: a large find beyond whose border the picture goes on differing is a piece of something, half a hand for example,
- is in both neighbours as well somewhere near, as bright or with as much contrast and about as large, while such things are rare
  in these pictures. That is a ball or a hat that is thrown: it gets too far for its motion to be measured, and it bounces and turns,
- is one of many that move, such as rain, snow or leaves.

The letters of a title tremble in the gate by a fraction of a pixel. At their steep edges that looks like damage, so the plain rule
only is sure of what goes beyond such a trembling. What all three pictures show at a place is never filled from its surroundings.

A running scratch is found separately. There are two ways to be certain of it:

- In its own shot it lasts for many pictures and moves against the scene. That needs a scene that moves: where nothing moves but the
  line, it can as well be the fold of a dress or the edge of a door that opens, and it stays uncertain.
- In fog, darkness, wild water or on a title one shot alone does not tell. But the film runs on past the cut, and so does its scratch.
  A line is certain if the six shots before and after it show one at the same place more often than chance explains (less than 1 in 100,
  for all lines of a shot together). A room that the film returns to counts only once, and the view around the line itself not at all,
  because there the same door is in its place again. What is proven for one shot holds for the shots around it as well. A line of fewer
  than eight pictures does not count: it can be the spoke of a wheel that turns.

Before a neighbour fills a damaged place, ARP checks that it shows the same scene around that place. Where it does not, the
surroundings in the same picture fill it.

A thin scratch hides nothing for good: a dark one lets a share of the light through, a bright one a share of the darkness. ARP
measures that share along the scratch and gives back what is under it, so that a face or a hand behind the scratch is not patched together
from other pictures. Only where less than about a third is left does a neighbour or the surroundings fill it. The share is measured where
the picture is as bright on the left of the scratch as on its right. Along the edge of a door post, or in foam and leaves, there are too few
such rows; there only little is taken away, so that the post stays a post.

## Training data and rights

The network was trained for ARP from nothing. The only film it learned from is **Tears of Steel, (CC) Blender Foundation,
[mango.blender.org](https://mango.blender.org), licensed under
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)**. The practice material makes that clean film look old: grain,
weave, flicker, fades, compression, passing posts, rain, and damage whose place is known. No pictures of real old films and
no other network's answers went in. CC BY allows commercial use with this credit; keep it when you pass the file on.

`scripts/train_dust_judge.py` makes the practice material and trains; its first lines show the commands. The shipped file had
three rounds of about an hour each on four processor cores, the second and third on what the one before got wrong.

## Measured

Sixteen scenes of Tears of Steel that were kept out of the training, 16 pictures each, with grain and imitated damage; search
and repair together. "Removed" is the share of the damage's energy that is gone. "Changed" counts undamaged points that
differ by more than 25 of 255 levels after the repair. The first and last picture of each piece are left out of "removed":
there only one side is known, and a real shot has far fewer of them.

| Spots in a picture | Removed before | Removed now | Worst scene before | Worst scene now | Changed before | Changed now |
|---|---|---|---|---|---|---|
| 0 | | | | | 0.13 of 10,000 | 0.12 of 10,000 |
| 3 | 84 % | 94 % | 14 % | 86 % | 0.12 | 0.12 |
| 8 | 80 % | 91 % | 9 % | 66 % | 0.12 | 0.15 |
| 60 | 73 % | 84 % | 3 % | 55 % | 0.15 | 0.33 |

Twelve pieces of real films of the 1920s (six of *Robinson Crusoe*, six of *Neighbors*) were looked at by eye, place by
place, for the largest changes. In most of them several times as many places are repaired as before. The old finder also took
a door frame and a tie in *Neighbors* for running scratches; the new one does not.

Letters and running scratches were measured on two minutes of *Robinson Crusoe* (2398 pictures). Of 2.2 million bright points of its titles
479 were lost before and 33 are now, with nearly the same dirt left (31 % against 29 %). Certain scratches went from 466 to 2000 lines
in pictures; in *Neighbors* (22278 pictures) not one came in addition, and 20 of the 22 that were certain before, nearly all of them
folds and door posts, are not any more. Scratches drawn into real pictures of both films (mean error in grey levels, thin dark, deep dark, bright):

| scene | before | now |
| --- | --- | --- |
| storm, people on deck | 11.6 / 20.2 / 11.2 | 6.7 / 8.7 / 6.3 |
| storm, sea and sky | 6.2 / 7.0 / 4.4 | 4.6 / 7.0 / 4.1 |
| cabin | 7.8 / 8.2 / 5.3 | 7.6 / 9.3 / 5.9 |
| man at a window | 24.4 / 51.9 / 22.1 | 22.4 / 33.3 / 18.2 |
| surf | 9.8 / 16.2 / 8.4 | 7.2 / 9.2 / 7.1 |

## Limits

- In a fast scene a small part of something that moves can still be taken for dust in a single picture: a strand of hair, a
  crease in a pair of trousers, a corner of a collar. Among the sixty largest changes in 600 pictures of *Neighbors* about
  seven were such places. Asking whether both neighbours show a like thing a little farther away is not enough: on worn film
  that is so for about half of the true blotches too, because the next picture has blotches of its own. So it also has to be
  unlikely that they do by chance. On six pieces of *Robinson Crusoe* (966 pictures) that leaves 25 more places unrepaired, and in
  the table above it costs one to two points; five of about 670 blotches had a like one on both sides by chance. In return the ball in
  the baseball scene of *Neighbors*, which was damaged in ten pictures before, now is in two: where it comes into view and where
  it hits the ground. A hand, a sheet of paper and a stick that vanished for a picture stay as well.
- A thrown thing that has a like one in only one of the neighbours, as it comes into view or flies out, is still taken for dust.
- Large blotches right beside a fast movement are left alone on purpose, because a missing hand is worse than a spot.
- Faint, fine, short streaks in a bright sky partly remain.
- A scratch that wanders sideways by more than about four pixels of 640 from shot to shot is not recognised by its place, and a scratch in a
  scene where nothing moves is left alone unless the shots around it show it.
- Where a scratch crosses spray, a shirt collar or the edge of a sail, a few pixels can come out too bright or too dark for a picture.
- Badly rubbed film keeps many of its torn scratches. Two more rounds of training on such film found three and a half times as many
  damaged points there, but in *Neighbors* that network also filled the light between walking legs and wiped away a hand and an arm.
  The benches above did not show it. It was shipped for an hour and taken back: a missing hand is worse than a scratch.
- Full HD takes about half a second for a picture on four cores, about 2.3 times as long as before.
