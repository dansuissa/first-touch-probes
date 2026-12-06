# A paired reach with two visible human regions

This preparatory simulation tests whether an experiment can assign the first touched region to alternative paths from the same state. It also tests whether a second camera can expose a palm partly hidden by the robot. The eight reaches are constructed examples. The experiment includes no recorded person, learned predictor, action-selection policy or hardware.

## Reproduce

From the extracted directory, run the following commands. Node.js is sufficient for the contact simulation. Python with NumPy, Matplotlib and Pillow produces the camera images, figure and CSV. The bundled engine makes the simulation runnable offline.

```sh
node reach.js
python render.py
```

Tested with Node.js 24.13.1, Python 3.14, NumPy 2.4.2, Matplotlib 3.11.0 and Pillow 12.2.0. The simulations and renderer are deterministic. The original Cannon.js 0.6.2 browser build is sourced at https://github.com/schteppe/cannon.js/blob/v0.6.2/build/cannon.js and included under its original MIT licence in LICENSE.cannon.txt. The engine’s Git blob identifier is 331ecc5fec8adc4f964e314d467932bb51d730de.

## Physics

A dynamic, rotation-locked spherical tool of radius 14 mm and mass 0.12 kg tracks a planar position/velocity command in zero gravity. The simulated moving body represents the tool tip of a Cartesian stage. The visual casing and stem are rigidly attached decorations in the camera render. Only the tip can collide. The target consists of rigid connected boxes for an upright palm, four fingers and a forearm, all attached to one kinematic body. These primitives do not represent soft tissue, individual anatomy, balance, frictional sliding or a humanoid controller.

The x command goes from 0.04 m to 0.375 m in 1.2 s at a fixed height of 0.065 m. Let u be time divided by 1.2 s, clamped to [0, 1], and s = u²(3 − 2u). The y command is b sin(πs) for b = ±0.09 m. Both reaches have the same start and commanded endpoint. Each run constructs a new simulation with identical initial conditions except for the declared intervention. The four conditions combine two mirrored forearm arrangements with a stationary partner or a scripted translation of 12 mm peak amplitude over the reach. The translation is prescribed mathematically and independent of the robot.

The Cartesian proportional-derivative controller applies F = 220(x_ref − x) + 10(v_ref − v) in the working plane. The simulation uses zero passive body damping and zero gravity. The net collision reaction is estimated from m(v_after − v_before)/dt − F. A first touch requires an enabled contact equation and a net planar reaction at or above threshold during the same step. The touched shape supplies the region label. If contact equations from multiple regions are present when the total reaction crosses threshold, the code marks that step ambiguous. It does not attribute separate forces to individual regions. For palm-first reaches the engine reports contact on the broad front face of the palm box. The curves in the figure are the measured tool-centre positions through the first qualifying contact.

## Camera and figure

The pinhole renderer in render.py uses the experiment's exact 3D box poses, the tool and visual casing, with ray/box and ray/sphere intersection, depth testing, flat materials and one light. Both cameras render the same stationary scene before motion at 440 × 300 px and 37° vertical field of view. Camera extrinsics and focal lengths are stored in visibility.json. Palm visibility is counted per camera as the number of pixels assigned to the palm divided by the number assigned to it in that same camera's control render without the robot. The denominator excludes pixels naturally occluded by the partner's own other regions. These are synthetic visibility measurements and do not imply that a learned model benefits from the extra camera.

The third figure panel shows a top view of the recorded tool-centre tracks. Small filled dots are the engine’s contact locations, outlined circles the tip radius at the first touch, and the cross the shared commanded goal. Fingers extend vertically and are omitted from the plan view for clarity. The illustrations use teal for the tool, ochre for the palm, and blue for the forearm.

## Verified outcomes

For the negative-y forearm arrangement with a stationary partner, the negative bend meets the forearm at 0.529 s, while the positive bend meets the palm at 0.914 s. Mirroring the forearm reverses the labels. The 12 mm replay preserves the identity of the first region for both approaches on each side. All eight labels persist across all nine combinations of time step (0.5, 1 and 2 ms) and reaction threshold (0.05, 0.10 and 0.50 N). At the default 1 ms step, the reaction on the first qualifying step ranges from 33.9 to 43.1 N, well above the largest tested threshold. Changing the threshold gave the same onset at each fixed time step. These repetitions check numerical stability in the constructed scenes. They do not validate soft contact or physiological force levels.

With the partner removed, both trajectories reach within 0.32 mm of the common endpoint 50 ms after the commanded reach duration. The maximum force residual over free motion is below 10⁻⁶ N. These checks distinguish a real engine contact from ordinary tracking error. Contact-force magnitudes depend on the rigid contact model and should not be interpreted as physiological measurements.

The frontal camera retains 1,912 of 4,397 palm pixels, or 43.5%, before motion. The oblique camera retains all 4,278 reference palm pixels. Camera masks use the renderer's region identifiers. The scene and curves were selected to yield the contrasting events. No accuracy, frequency of real-world occlusion or generalisation estimate follows from these counts.

## Files

- `reach.js` and `render.py` are the two experiment scripts. `cannon.js` and `LICENSE.cannon.txt` are the unmodified upstream engine and licence.
- `first_contacts.csv`, `visibility.json` and `contact_figure.png` are the checked-in outputs. The CSV contains all 72 time-step and threshold combinations across the eight constructed reaches.
- Running the scripts additionally creates `runs.json` with full trajectories and free-space controls, `front.png` and `oblique.png` with the two camera renders, and `contact_figure.pdf` with vector figure labels.
