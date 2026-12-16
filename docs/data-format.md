# Data format for real recordings

A recording is **one data file plus one JSON file** with the same name (`run1.fits` + `run1.json`).
Loader: `shwfs_lab/io.py`.

## Data file
`.npy`, `.npz` (array named `data`) or `.fits` (primary HDU).

| kind | shape | content |
|---|---|---|
| `frames` | `(T, n_subaps*pix_per_subap, n_subaps*pix_per_subap)` | detector images in counts, lenslet windows tiled, row = y, column = x |
| `slopes` | `(T, 2*n_valid)` | all valid x slopes, then all valid y slopes, in rad/m |

Valid lenslets are those at least half inside a circular pupil of diameter `D`
(`wfs.make_geometry`), taken row by row. Crop a camera image so that the lenslet grid fills it.

## Metadata (SI units)
| key | required | meaning |
|---|---|---|
| `kind` | yes | `"frames"` or `"slopes"` |
| `D` | yes | pupil diameter projected on the lenslet array, referred to the sky [m] |
| `n_subaps` | yes | lenslets across the pupil |
| `wavelength` | yes | sensing wavelength [m] |
| `frame_rate` | yes | [Hz] |
| `pix_per_subap` | frames | detector pixels per lenslet side (default 16) |
| `focal_length`, `pixel_size` | real optics | lenslet focal length and pixel size [m], both measured in the same pupil plane as `D` |
| `oversample` | otherwise | pixels per lambda/d used by the simulator (default 2) |
| `centroid_gain` | recommended | measured response of the centroider (reading / true shift) |

With a relay telescope between pupil and lenslets, `D/n_subaps` must be the lenslet pitch
**projected to the pupil**, and the focal length must be scaled by the same magnification.

## Use
```python
from shwfs_lab import io
rec = io.load("data/run1.fits")
out = io.reduce(rec, reference=io.read_array("data/flat.fits"))  # flat frame is optional
print(out["r0"], out["L0"], out["wind_speed"], out["tau0"])
```
To create a test recording from the simulator: `io.export_simulation("data/demo.npz", cfg, 500)`.

## Cautions
- Without a reference (flat) frame, the mean spot position is used as zero, so static
  aberrations disappear.
- `L0` from a short record is unreliable.
- `r0` is scaled by the centroid gain to the power -6/5: a 10% gain error is a 12% `r0` error.
- A deep Windows folder can stop astropy's FITS module from loading ("filename or extension is
  too long"). Use `.npz`, or move the project to a shorter path.
