/* Questions for the guide. Answers are HTML; src links into the annotated source. */
window.LAB_QUESTIONS = [
 {
  "cat": "This project",
  "q": "Describe the project in thirty seconds.",
  "a": "<p>A Python lab that simulates turbulent air and a Shack-Hartmann sensor, rebuilds the wavefront, measures how strong and fast the turbulence is, and drives a simulated deformable mirror in a closed loop. It is all simulation.</p>"
 },
 {
  "cat": "Basics",
  "q": "What is adaptive optics, in one breath?",
  "a": "<p>Air wrinkles the incoming light wave. A sensor measures the wrinkle and a deformable mirror takes the opposite shape, hundreds or thousands of times a second, so the image becomes sharp again.</p>"
 },
 {
  "cat": "Basics",
  "q": "What is r0?",
  "a": "<p>The diameter over which the wavefront stays flat to about one radian. It sets the blur of a long exposure (0.98 wavelength / r0) and how many mirror actuators are worth having.</p>",
  "src": "shwfs_lab/turbulence.py@def phase_screen"
 },
 {
  "cat": "Sensor",
  "q": "How does a Shack-Hartmann sensor measure phase with an ordinary camera?",
  "a": "<p>It does not measure phase directly. Each lenslet turns the local tilt of the wave into a spot displacement. The camera measures positions, and the phase is rebuilt from the tilts.</p>",
  "src": "shwfs_lab/wfs.py@def spot_images"
 },
 {
  "cat": "Sensor",
  "q": "Why not always use the plain centre of gravity?",
  "a": "<p>Noise in pixels far from the spot has a long lever arm, so in dim light it dominates. Thresholding or weighting removes those pixels, at the price of a gain that must be calibrated.</p>",
  "src": "shwfs_lab/centroid.py@def thresholded_cog"
 },
 {
  "cat": "Wavefront",
  "q": "Why describe a wavefront with Zernike modes?",
  "a": "<p>They turn a picture with thousands of pixels into a few dozen independent numbers, they match familiar aberrations, and turbulence theory predicts how big each should be.</p>",
  "src": "shwfs_lab/zernike.py@def zernike(j"
 },
 {
  "cat": "Wavefront",
  "q": "Zonal or modal reconstruction?",
  "a": "<p>Zonal solves for heights on a grid and keeps fine detail. Modal solves for Zernike amounts, is compact and gives physical numbers, but misses whatever lies beyond the modes kept. Here the zonal ones were slightly more accurate.</p>",
  "src": "shwfs_lab/reconstruct.py@def modal_reconstructor"
 },
 {
  "cat": "Measuring",
  "q": "How can one sensor give the wind speed without an anemometer?",
  "a": "<p>Frozen flow: the slope pattern at one moment reappears shifted a moment later. The cross-correlation peak of slope maps moves at the wind velocity.</p>",
  "src": "shwfs_lab/temporal.py@def wind_from_slopes"
 },
 {
  "cat": "Control",
  "q": "What limits how well an AO loop can do?",
  "a": "<p>Fitting error (too few actuators for the fine wrinkles), delay (the air moves before the mirror does), sensor noise, and aliasing. More gain reduces delay error and lets in more noise.</p>",
  "src": "shwfs_lab/ao_loop.py@def run_loop"
 },
 {
  "cat": "Machine learning",
  "q": "Why compare against ridge regression and not only the classical method?",
  "a": "<p>The classical pseudo-inverse knows nothing about noise or turbulence, so it is easy to beat. Ridge regression does know both, linearly. Only a win over it shows the network is doing something a matrix cannot.</p>",
  "src": "shwfs_lab/ml/baselines.py@class RidgeBank"
 },
 {
  "cat": "This project",
  "q": "How do you know the physics is right?",
  "a": "<p>Each claim is tested against a formula from the literature: structure function, Zernike variances, loop convergence rate and so on. That shows the code matches theory. It does not show theory and code match a real sensor.</p>"
 },
 {
  "cat": "This project",
  "q": "What is the biggest weakness of this project?",
  "a": "<p>It has never seen real data. The simulator produces the measurements and also defines the right answer, so agreement shows internal consistency only.</p>"
 },
 {
  "cat": "Measuring",
  "q": "What is the Greenwood frequency?",
  "a": "<p>How fast turbulence changes, expressed as a frequency: 0.427 v / r0. A loop whose bandwidth is well below it cannot keep up.</p>"
 },
 {
  "cat": "Control",
  "q": "What is the Strehl ratio, and how is it computed here?",
  "a": "<p>Image peak divided by a perfect telescope's peak. Here it is the brightest point of each single snapshot, averaged over snapshots, so uncorrected values are higher than a long exposure would give.</p>",
  "src": "shwfs_lab/metrics.py@def strehl_psf"
 },
 {
  "cat": "Control",
  "q": "Why is there a leak in the integrator?",
  "a": "<p>Some mirror shapes are invisible to the sensor. A slight forgetting (0.99 per step) stops them building up.</p>",
  "src": "shwfs_lab/ao_loop.py@class LoopConfig"
 },
 {
  "cat": "Wavefront",
  "q": "Why can the sensor not measure piston?",
  "a": "<p>Piston is a uniform delay. It tilts nothing, so no spot moves. It also does not blur the image.</p>"
 },
 {
  "cat": "Machine learning",
  "q": "When did the network lose?",
  "a": "<p>Above about 150 photons per lenslet, where ridge regression was better, and at 30 m/s, outside its training winds, where a linear filter made for that wind scored 0.80 to its 0.65.</p>"
 }
];
