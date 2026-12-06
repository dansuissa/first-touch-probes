# Predicting first touch from an incomplete view

Two small experiments ask what can be measured before learning to choose a reach. One measures how image evidence affects a hand-landmark estimate. The other generates a first-contact label for two possible movements from the same starting state.

## What happens when the centre of a hand disappears?

A frozen hand-landmark model saw the same 60 crops from one short HOT3D recording in three conditions. A square over the palm changed the median six-point error from 10.95 to 6.73 pixels. A square in a corner gave 10.97. Most of the apparent gain came from the ring and little fingertips. Wrist error increased on one hand and decreased on the other. The reference comes from projected hand fits, and all 15 instants belong to one person over 0.47 seconds.

The [image experiment](pixels/README.md) gives the crop and mask definitions, pinned inputs, inference commands and a per-landmark table. The [uncertainty analysis](pixels/bootstrap_landmarks.py) resamples timestamps with both hands, both cameras and all three conditions kept together. The [crop-level measurements](pixels/results/landmark_errors.csv) can be used to recompute it without downloading images or loading the model.

![Median changes by landmark with paired intervals](pixels/results/pixel_probe_figure.png)

## Can two paths to one palm touch different regions first?

In a rigid-body simulation, a force-controlled spherical tip follows two curves towards one commanded endpoint. In the stationary scene shown below, one curve reaches the forearm at 0.529 seconds and the other reaches the palm at 0.914 seconds. Mirroring the forearm reverses the two labels. Eight constructed cases retain their labels over nine time-step and threshold combinations each.

The [physics experiment](physics/README.md) explains the controller, contact rule and [72 numerical checks](physics/first_contacts.csv). Running `node reach.js` from the `physics` directory regenerates the trajectories. The cameras render the known geometry and the paths stop at first contact. The experiment supplies paired outcome labels. Predicting these outcomes from images on unseen arms remains an open question.

![Two camera views and the first-contact paths](physics/contact_figure.png)
