B-Human 3: camera calibration
=============================

.. container:: credit

   Thanks to B-Human for the code [#bhcode]_ and docs [#bhdocs]_.

   This page explains how B-Human finds the small angle errors between the
   camera and the body of a robot. It is the third of three pages. The first
   is about :doc:`perception <../bhuman-1-perception/index>` and the second
   about :doc:`self-localisation <../bhuman-2-localisation/index>`. Both of
   them depend on the result of this page.

   **What did I read?** The source code of the B-Human code release 2026
   (`repository <https://github.com/bhuman/BHumanCodeRelease>`__, tag
   ``coderelease2026``) and the page *Calibration* of the team's documentation
   (`docs.b-human.de <https://docs.b-human.de/coderelease2026/calibration/>`__).
   The release is for the Booster K1 and T1 robots. Each step names the file
   that it comes from. All figures are my own drawings. I computed them with a
   small Python port of the steps
   (:download:`bhuman_toy.py <../bhuman_toy.py>`), not with the B-Human code.
   The camera in the port is an ideal pinhole camera with dimensions that I
   chose, so the numbers in the figures are examples and not measurements of a
   real robot.

   **What are the code blocks?** Each step shows the piece of the B-Human
   source that does the work, and then reads it part by part. The excerpts are
   copied from the release (Copyright (c) 2026 B-Human, see ``License.md`` in the
   repository). Lines that I left out are marked with ``// ...``. The caption
   gives the file and the first line.

   .. [#bhcode] B-Human code release 2026, tag ``coderelease2026``:
      https://github.com/bhuman/BHumanCodeRelease

   .. [#bhdocs] B-Human documentation of the code release 2026:
      https://docs.b-human.de/coderelease2026/

In short
--------

The robot computes where a pixel is on the ground from its joint angles and
from the known sizes of its body. A real robot is never built exactly as
the model says: the camera sits a few degrees wrong, and the body leans a
little. So B-Human stores four correction angles for each robot, two for
the camera and two for the body.

To find them, a person puts the robot in front of a goal area and clicks on
four field lines in the camera image. The lines form a rectangle of known
size, 950 mm by 3950 mm. The robot does this for three head directions.
Then an optimiser changes the four angles until the clicked lines, drawn on
the ground, have right angles, are parallel and have the right distances.

**It is not fully automatic.** The module is named
``AutomaticCameraCalibrator`` and the documentation calls the section
*Autonomous Calibration*, but in this release a person marks the lines and
turns the robot. Only the optimisation is automatic. The source does not say why
the lines are clicked and not detected.

.. figure:: figures/residuals.png
   :name: bhcal-fig-residuals
   :alt: Two rows of three top views of a goal area, with the field lines in thick white. In the top row, a thin red four-sided outline is drawn in each view. It should lie on the white goal area rectangle, but it is shifted towards the middle of the field by up to a metre, it is slanted, and its two long sides are not parallel. The outline differs from view to view. In the bottom row, a thin yellow outline lies exactly on the white rectangle in all three views.
   :width: 100%

   The whole method in one picture, computed with the toy port. Each
   outline is the four clicked lines of one head direction, drawn on the
   ground. Top: with all corrections at zero. The true errors in this
   example are 2°, −3°, −1.5° and 2°. Bottom: with the angles that the
   optimiser found. The white lines are the true field; the optimiser never
   sees them. It only knows that the outline must be a rectangle of 950 mm
   by 3950 mm.

Why a small angle matters
-------------------------

The camera of the robot is about one metre above the ground. A point on the
ground that is far away is seen under a flat angle. If the robot believes
that its camera looks 2° higher than it really does, a point that is 2 m
away moves by some centimetres. A point that is 5 m away moves by a metre.

.. figure:: figures/tilt_error.png
   :name: bhcal-fig-tilt
   :alt: Left, a side view of a stick robot on a strip of grass with two viewing rays from its camera to the ground. A blue ray ends at a blue ring 2 metres away; a dashed blue ray, turned up by 2 degrees, ends at a blue cross 18 centimetres farther. A red ray ends at a red ring 5 metres away; its dashed partner ends at a red cross 103 centimetres farther. Right, a plot of the error on the ground against the true distance for errors of 1, 2 and 3 degrees. All three curves bend upwards; at 6 metres they reach about 0.7, 1.5 and 2.6 metres.
   :width: 100%

   Left: the same angle error of 2° at two distances, for a camera 1.06 m
   above the ground. The ring is the true point, and the cross is where the
   robot believes that the point is. Right: the error on the ground for
   three angle errors.

The localisation page matches each seen line to a field line that is at
most 400 mm away. With an error like this, far lines are not matched or,
which is worse, are matched to the wrong field line. This is why the
calibration comes first on a real robot, even though it is the last page
here.

The four numbers
----------------

*Files:* ``Src/Representations/Configuration/CameraCalibration.h``,
``Src/Representations/Perception/ImagePreprocessing/CameraMatrix.cpp``.

The pose of the camera relative to the ground is a chain of rotations and
translations. From the ground to the camera, the code multiplies them in
this order:

.. math::

   T_\text{camera} =
   \underbrace{T_\text{torso}}_{\text{IMU and legs}}
   \cdot \underbrace{R_y(b_y)\, R_x(b_x)}_{\text{body correction}}
   \cdot\, t_\text{neck}
   \cdot \underbrace{R_z(\text{yaw})\, R_y(\text{pitch})}_{\text{head joints}}
   \cdot\, t_\text{cam}
   \cdot \underbrace{R_y(c_y)\, R_x(c_x)\, R_z(c_z)}_{\text{camera correction}} .

:math:`R_x`, :math:`R_y` and :math:`R_z` are rotations about the axis that
points forward, to the left and up [#axes]_. :math:`t_\text{neck}` is the
translation from the torso to the neck joint and :math:`t_\text{cam}` the
one from the neck to the camera; both come from the robot's dimensions
file. The stored corrections are ``bodyRotationCorrection``
:math:`(b_x, b_y)` and ``cameraRotationCorrection``
:math:`(c_x, c_y, c_z)`.

The optimiser changes four of these five numbers: :math:`c_x` (camera
roll), :math:`c_y` (camera tilt), :math:`b_x` (body roll) and :math:`b_y`
(body tilt). The camera pan :math:`c_z` is not optimised (the list of
parameters in ``AutomaticCameraCalibrator.h`` does not contain it).

**The code.** The chain is two short functions.

.. code-block:: cpp
   :caption: Src/Representations/Perception/ImagePreprocessing/CameraMatrix.cpp, lines 282 and 300

   void RobotCameraMatrix::computeRobotCameraMatrix(const RobotDimensions& robotDimensions, float headYaw, float headPitch, const CameraCalibration& cameraCalibration)
   {
     *this = RobotCameraMatrix();

     translate(robotDimensions.hipToNeckOffset);
     rotateZ(headYaw);
     rotateY(headPitch);
     translate(robotDimensions.offsetNeckToCamera);
     rotateY(cameraCalibration.cameraRotationCorrection.y());
     rotateX(cameraCalibration.cameraRotationCorrection.x());
     rotateZ(cameraCalibration.cameraRotationCorrection.z());
   }

   void CameraMatrix::computeCameraMatrix(const Pose3f& torsoMatrix, const Pose3f& robotCameraMatrix, const CameraCalibration& cameraCalibration)
   {
     static_cast<Pose3f&>(*this) = torsoMatrix;
     rotateY(cameraCalibration.bodyRotationCorrection.y());
     rotateX(cameraCalibration.bodyRotationCorrection.x());
     conc(robotCameraMatrix);
     onRead();
   }

- The first function builds the part from the torso to the camera. Each call multiplies one more matrix on the right, so the order of the lines is the order of the factors in the formula: neck offset, head yaw, head pitch, camera offset, then the three camera corrections.
- The second function starts with the torso matrix, puts the two body corrections behind it and then appends (``conc``) the first part.
- So the body correction sits *before* the head joints and the camera correction *after* them. This is the whole difference between the two.
- ``onRead()`` stores the inverse of the result, which the projection from the ground to the image needs.

.. figure:: figures/chain.png
   :name: bhcal-fig-chain
   :alt: Two stick drawings of a robot. Left, from the side: a pale robot stands straight, and a dark robot leans forward about a blue dot at its hip. An orange camera box on the dark head is turned down a little more. Three viewing rays go to the ground: a pale one from the straight robot that leaves the picture, a dark one that lands far away, and an orange one that lands much nearer. A blue wedge fills the angle between the pale and the dark direction, and an orange wedge the angle between the dark and the orange direction. Right, from the front: the dark robot leans to one side about the blue dot, and three lines through the head show the horizon of the image: pale and level for the straight robot, dark and slanted for the leaning body, orange and more slanted for the camera.
   :width: 90%

   Where the four corrections act, with angles made about five times
   larger than real ones. Blue: the body correction turns everything above
   the hip. Orange: the camera correction turns only the camera in the
   head. From the side, each tilt moves the point where a viewing ray meets
   the ground. From the front, each roll turns the horizon of the image.

**Why two corrections, if both turn the camera?** They sit at different
places in the chain. The head joints are between them. When the head looks
straight ahead, a body tilt and a camera tilt do almost the same thing, and
one image cannot tell them apart. When the head turns 52° to the side, the
body tilt is still a tilt about the body's left axis, but the camera tilt
now acts about the head's left axis, which points somewhere else. So the
two have different effects in the image. This is the reason for more than
one head direction, in my reading; the code does not give the reason.

**Why not also correct the pan?** The source does not say. A pan error of
the camera turns all ground points about the robot by the same angle. That
keeps all angles and distances between the lines, so the four checks of
this method cannot see it. This is my reasoning.

.. [#axes] B-Human uses :math:`x` forward, :math:`y` to the left and
   :math:`z` up, for the robot and also for the camera. So "roll" is a
   rotation about :math:`x`, "tilt" about :math:`y` and "pan" about
   :math:`z`.

Step 1: put the robot down and start the mode
---------------------------------------------

*Files:* ``Config/Scenes/Includes/ManualCameraCalibration.con``,
``Src/Modules/BehaviorControl/SkillBehaviorControl/Skills/Calibration/ManualCameraCalibration.cpp``.

The documentation says to put the robot where it sees the full goal area,
"ideally centered in the camera image", and shows a photo of the place. It
gives no distances. Then the user connects to the robot with SimRobot, the
team's debugging program, and types

.. code-block:: text

   call Includes/ManualCameraCalibration

The script replaces the normal line detector by
``CustomCalibrationLinesProvider`` in the thread ``Color``, puts the robot
into the game state *calibration* and sets up the mouse and the keys of
Step 2. The robot stands and moves its head to the first direction.

Step 2: mark four lines
-----------------------

*File:* ``Src/Modules/Perception/FieldPerceptors/CustomCalibrationLinesProvider.cpp``.

The user clicks two points on a line in the camera image, one with
Ctrl and the left mouse button and one with Shift and the left mouse
button. Then the user presses Ctrl+Shift and a letter to say which line it
was. The documentation says that the points "should be at the center of the
edges", so in the middle of the white line, near its two ends.

.. figure:: figures/clicks.png
   :name: bhcal-fig-clicks
   :alt: Left, a synthetic camera image of a green field with white lines. Four coloured segments are drawn on the lines of the goal area, each with a dot at both ends and a letter: a short orange segment I at the near end, a long light blue segment J on the front line of the goal area, a long pink segment K on the goal line behind it, and a short yellow segment L at the far end. Right, a top view of the same corner of the field with the same four coloured lines. They form a narrow rectangle, 950 millimetres wide and 3950 millimetres long. An orange robot marker stands outside the penalty area and looks towards the rectangle.
   :width: 100%

   The four lines. I is the short line of the goal area that is nearest to
   the robot, J is the front line of the goal area, K is the goal line, and
   L is the far short line. The image on the left is rendered by the toy
   camera, with the calibration errors of the example in it.

The names in the code are longer:

- **I**: ``closeGoalAreaConnectingLine``
- **J**: ``innerGoalAreaParallelLine``
- **K**: ``goalLineGoalAreaParallelLine``
- **L**: ``farGoalAreaConnectingLine``

The module only stores the two image points of each line. It does not look
at the image at all.

**Why the goal area?** Its four lines form a small rectangle with known
side lengths, and the whole rectangle fits into one image. A rectangle
gives right angles, parallel sides and two distances, and all of these can
be checked on the ground *without knowing where the robot stands*. That is
the important point: the robot is not localised during calibration, because
localisation needs the calibration.

Step 3: record, turn the head, repeat
-------------------------------------

*Files:* ``Config/Scenarios/Default/optionManualCameraCalibration.cfg``,
``AutomaticCameraCalibrator.cpp`` (function ``recordSamples``).

Ctrl+Shift+V starts the recording. The calibrator stores, for the current
head direction, the clicked points together with everything else that the
camera chain needs: the torso matrix [#torso]_, the measured head yaw and
head pitch, and the camera intrinsics. It stores them as four *samples*,
one for each of the four checks of Step 4.

Then the head moves to the next direction. The configuration has three
directions:

- pan 0 rad, tilt 0.34 rad
- pan −0.9 rad (52° to the right), tilt 0.26 rad
- pan +0.9 rad (52° to the left), tilt 0.26 rad

The head moves with at most 50° per second. After the head turned, the goal
area is no longer in the image. The documentation says that the user now
turns the robot, by hand or with a joystick, until the goal area is in the
middle of the image again, and then marks the four lines again.

.. figure:: figures/three_views.png
   :name: bhcal-fig-views
   :alt: Three columns. The top row shows three synthetic camera images of the same goal area with the four coloured segments on its lines; the images look alike, but the horizon is slanted differently in each. The bottom row shows three top views of the field corner with the robot at the same place. A yellow arrow for the head and a yellow wedge for the camera's view point to the goal area in all three. An orange arrow for the body points the same way as the head in the first view, far to the left of the head in the second, and far to the right of the head in the third.
   :width: 100%

   The three views of the toy run. Bottom: the orange arrow is the
   direction of the body and the yellow arrow the direction of the head.
   The head always looks at the goal area, and the body is turned under it.
   Top: the images look almost the same, but the body roll and the body
   tilt now act in a different direction in each image. The horizon shows
   it.

Three head directions with four samples each give 12 numbers to fit 4
angles.

.. [#torso] The torso matrix is the pose of the torso relative to the
   ground between the feet. It comes from the orientation that the
   inertial sensor measures and from the leg joints. The perception page
   explains it.

Step 4: turn the clicks into four errors
----------------------------------------

*File:* ``AutomaticCameraCalibrator.cpp`` (the four ``computeError``
functions of the samples).

For a candidate set of angles :math:`p = (c_x, c_y, b_x, b_y)`, each sample
builds the camera chain again from its stored joint angles and from
:math:`p`. With this chain it projects its clicked image points to the
ground. (The perception page explains the projection.) Now the four lines
are four segments on the ground, in millimetres, and the sample returns one
number that says how wrong they are [#res]_.

.. math::

   r_\text{corner} &= \frac{\lvert 90° - \angle(I, S) \rvert}{6°}, \qquad
   S = \text{the shorter of } J \text{ and } K \\
   r_\text{parallel} &= \frac{\min(a,\, 180° - a)}{6°}, \qquad a = \angle(J, K) \\
   r_\text{long} &= \frac{\max\big( \lvert d(J, m_K) - 950 \rvert,\;
                                    \lvert d(K, m_J) - 950 \rvert \big)}{100\ \text{mm}} \\
   r_\text{short} &= \frac{\tfrac12 \big( \lvert d(I, m_L) - 3950 \rvert
                                    + \lvert d(L, m_I) - 3950 \rvert \big)}{100\ \text{mm}}

In words:

- ``cornerAngle``: the short line I must be at a right angle to the long
  lines.
- ``parallelAngle``: the goal line and the front line of the goal area must
  be parallel.
- ``parallelLinesDistance``: these two lines must be 950 mm apart
  (:math:`6975 - 6025`, from the field dimensions).
- ``parallelLinesDistanceShort``: the two short lines must be 3950 mm apart
  (:math:`2 \cdot 1975`).

**The code.** One function builds the camera for a candidate, and each kind of sample has its own error function. This is the one for the two long lines.

.. code-block:: cpp
   :caption: Src/Modules/Configuration/CameraCalibrator/AutomaticCameraCalibrator.cpp, lines 383 and 410

   float AutomaticCameraCalibrator::Sample::computeError(const CameraCalibration& cameraCalibration) const
   {
     const RobotCameraMatrix robotCameraMatrix(calibrator.theRobotDimensions, headYaw, headPitch, cameraCalibration);
     const CameraMatrix cameraMatrix(torsoMatrix, robotCameraMatrix, cameraCalibration);
     return computeError(cameraMatrix);
   }

   float AutomaticCameraCalibrator::ParallelLinesDistanceSample::computeError(const CameraMatrix& cameraMatrix) const
   {
     CHECK_PROJECTION_2_LINES("ParallelLinesDistanceSample", cLine1, cLine2)

     const Geometry::Line line1(cLine1.aOnField, (cLine1.bOnField - cLine1.aOnField).normalized());
     const Geometry::Line line2(cLine2.aOnField, (cLine2.bOnField - cLine2.aOnField).normalized());
     const float distance1 = Geometry::getDistanceToLineSigned(line1, 0.5f * (cLine2.aOnField + cLine2.bOnField));
     const float distance2 = Geometry::getDistanceToLineSigned(line2, 0.5f * (cLine1.aOnField + cLine1.bOnField));

     const float combinedOffset = distance1 > 0 ? cLine1.offset - cLine2.offset : cLine2.offset - cLine1.offset;
     const float optimalDistance = calibrator.theFieldDimensions.xPosOpponentGoalLine - calibrator.theFieldDimensions.xPosOpponentGoalArea + combinedOffset;

     const float lineDistanceError = std::max(std::abs(std::abs(distance1) - optimalDistance), std::abs(std::abs(distance2) - optimalDistance));
     OUTPUT_TEXT("LineDistanceError: " << lineDistanceError);
     return lineDistanceError / calibrator.distanceErrorDivisor;
   }

- The first function is the same for all four kinds of sample. ``headYaw``, ``headPitch`` and ``torsoMatrix`` are the values that the sample stored when it was recorded. ``cameraCalibration`` is the candidate. The two constructors are the chain of the last section. So each call builds the camera pose again, as it *would have been* with the candidate angles.
- ``CHECK_PROJECTION_2_LINES`` is a macro. It projects the four clicked points of the two lines to the ground (``aOnField``, ``bOnField``) and returns the invalid error if one of them fails.
- ``line1`` and ``line2`` are the endless lines through the two segments, on the ground.
- ``distance1`` is the distance of the middle of line 2 from line 1, and ``distance2`` the other way round. If the two lines were exactly parallel, the two numbers would be equal.
- ``optimalDistance`` is 6975 − 6025 = 950 mm from the field dimensions. ``combinedOffset`` is zero here, because the clicked lines have no offset.
- The error is the larger of the two differences, divided by 100. This is :math:`r_\text{long}`.
- ``std::abs`` appears twice in one expression. This is the absolute value that makes the kinks of Step 5.

**Why divide by 6° and by 100 mm?** The optimiser adds up squared errors,
so angles and lengths need a common scale. With these two divisors an angle
error of 6° counts as much as a distance error of 100 mm. The numbers are
the parameters ``angleErrorDivisor`` and ``distanceErrorDivisor`` of the
module; the source does not say how they were chosen.

**What if a point cannot be projected?** With a bad candidate a clicked
point can be above the horizon. Then the sample returns the error 10000
(``notValidError``), and the optimiser starts again from a slightly
different point (see Step 5).

In the toy run of :numref:`bhcal-fig-residuals`, the 12 errors at
:math:`p = 0` are between 0.14 and 8.6. The largest one is a
``parallelLinesDistanceShort``: the short lines are 860 mm too far apart
in view 2.

.. [#res] :math:`\angle(A, B)` is the angle between two segments on the
   ground. :math:`d(A, q)` is the distance of the point :math:`q` from the
   endless line through the segment :math:`A`. :math:`m_A` is the middle
   point of segment :math:`A`. I, J, K, L are the four clicked lines after
   they were projected to the ground with the candidate angles.

Step 5: Gauss-Newton
--------------------

*Files:* ``Src/Libs/MathBase/GaussNewtonOptimizer.h``,
``AutomaticCameraCalibrator.cpp`` (function ``optimize``).

After the third head direction the calibrator has the vector
:math:`r(p)` of 12 errors and looks for the :math:`p` that makes
:math:`\sum_i r_i(p)^2` small. It uses the Gauss-Newton method. One step is

.. math::
   :label: bhcal-gn

   J_{ij} = \frac{r_i(p + \varepsilon e_j) - r_i(p - \varepsilon e_j)}{2 \varepsilon},
   \qquad
   s = (J^\top J)^{-1} J^\top r(p),
   \qquad
   p \leftarrow p - s .

:math:`J` is the :math:`12 \times 4` matrix that says how each error
changes when each angle changes [#gn]_. The code does not derive it by
hand. It computes each column by moving one angle by
:math:`\varepsilon = 0.0001` rad up and down and looking at the difference.
So one step costs 9 evaluations of all 12 errors.

**The code.** The optimiser is a template that knows nothing about cameras.

.. code-block:: cpp
   :caption: Src/Libs/MathBase/GaussNewtonOptimizer.h, iterate (line 38)

   // build jacobi matrix
   Jacobian J(numOfMeasurements, N);
   for(size_t j = 0; j < N; ++j)
   {
     Vector epsilonJ = Vector::Zero();
     epsilonJ(j) = epsilon(j);
     const Vector paramsAbove = params + epsilonJ;
     const Vector paramsBelow = params - epsilonJ;
     for(size_t i = 0; i < numOfMeasurements; ++i)
       J(i, j) = (functor(paramsAbove, i) - functor(paramsBelow, i)) / (2 * epsilon(j));
   }

   VectorXf r = VectorXf(numOfMeasurements);
   for(size_t i = 0; i < numOfMeasurements; ++i)
     r(i) = functor(params, i);

   const JacobianTransposed Jt = J.transpose();
   const Eigen::LDLT<Eigen::Matrix<float, N, N>> JtJDecomposed(Jt * J);
   const Vector s = JtJDecomposed.solve(Jt * r);

   params -= s;

   float sum = 0.f;
   for(size_t i = 0; i < N; ++i)
     sum += std::abs(s(i));

- ``N`` is 4, the number of angles, and ``numOfMeasurements`` is 12.
- ``functor(params, i)`` is error number ``i`` for the angles ``params``: it calls ``computeError`` of sample ``i``.
- The first loop fills :math:`J` column by column. ``epsilonJ`` is zero except at place ``j``, so ``paramsAbove`` and ``paramsBelow`` differ from ``params`` in one angle only.
- ``r`` is the vector of the 12 errors at the current angles.
- ``JtJDecomposed.solve(Jt * r)`` solves :math:`(J^\top J)\, s = J^\top r` for :math:`s`.
- ``params -= s`` is the step. ``sum`` is the :math:`\delta` that the function returns.

**What does the step mean?** Near :math:`p`, the errors change almost
linearly: :math:`r(p - s) \approx r(p) - J s`. The step :math:`s` is the
least-squares solution of :math:`J s = r(p)`, so it is the change of the
angles that would set this linear copy of the errors to zero as well as 4
numbers can. The true errors are not linear, so the step is repeated.

**One step per camera frame.** ``optimize`` calls the optimiser once in
each frame and writes the current angles to the robot's calibration at
once. So a person who watches the image sees the drawn lines move into
place.

**When does it stop?** Each step returns :math:`\delta = \sum_j |s_j|`,
the size of the change. A step counts as converged when
:math:`\delta < 0.00005`. After 500 steps the limit becomes 50 times
larger, after 1000 steps 100 times, and so on (the code multiplies by
``max(1, steps / 500 * 50)`` with a whole-number division). When 3 steps
in a row have converged (``minSuccessiveConvergences``), the optimisation
ends.
During these last steps the code remembers the angles with the lowest mean
error and uses those, not the last ones. If a step gives a value that is
not finite, or any sample returns the invalid error, the optimisation
starts again from random angles between −0.5° and 0.5°.

**The code of the stopping rule.**

.. code-block:: cpp
   :caption: AutomaticCameraCalibrator.cpp, optimize (line 243)

   const float delta = optimizer->iterate(optimizationParameters, Parameters::Constant(0.0001f));
   if(!std::isfinite(delta))
   {
     resetOptimization(false);
     return;
   }
   // ... (the same reset if a sample returns notValidError)
   ++optimizationSteps;
   if(std::abs(delta) < (terminationCriterion * std::max(1u, optimizationSteps / 500 * 50)))
     ++successiveConvergences;
   else
     successiveConvergences = 0;
   if(successiveConvergences > 0)
   {
     float error = 0;
     for(size_t i = 0; i < samples.size(); i++)
       error += functor(optimizationParameters, i);
     error /= static_cast<float>(samples.size());
     if(successiveConvergences == 1 || error < lowestError)
     {
       lowestError = error;
       lowestErrorParameters = optimizationParameters;
     }
   }
   if(successiveConvergences >= minSuccessiveConvergences)
   {
     OUTPUT_TEXT("AutomaticCameraCalibrator: converged!");
     unpack(lowestErrorParameters, nextCameraCalibration);
     resetOptimization(true);
   }
   else
     unpack(optimizationParameters, nextCameraCalibration);

- ``Parameters::Constant(0.0001f)`` is the :math:`\varepsilon` for all four angles.
- ``optimizationSteps / 500 * 50`` is a division of whole numbers. It is 0 for the steps 0 to 499, 50 for 500 to 999, 100 for 1000 to 1499. ``std::max(1u, ...)`` makes the first factor 1.
- ``successiveConvergences`` counts converged steps in a row. One step that is not converged sets it back to 0.
- The middle block remembers the angles with the lowest mean error among the converged steps.
- ``unpack(..., nextCameraCalibration)`` writes four numbers back into the calibration of the robot. The last ``else`` does this after *every* step, which is why the lines in the image move while the optimiser runs.
- ``resetOptimization(true)`` ends the calibration. With ``false`` (at the top) it starts again from random angles.

.. figure:: figures/convergence.png
   :name: bhcal-fig-conv
   :alt: Left, a plot of the four correction angles in degrees against the Gauss-Newton step, from 0 to 16. All four start at zero. After one step they overshoot their dashed target lines, and from step 2 on they stay near the targets: camera roll near 2.1, body tilt near 1.9, body roll near minus 1.5 and camera tilt near minus 2.9 degrees. The curves keep a small zigzag. Right, a plot with a logarithmic axis. A dark curve, the mean residual, falls from 2 to about 0.045 in two steps and then zigzags a little. A grey curve, the size of the step, falls from 0.18 to about 0.0023 and stays there, well above a dotted line at 0.00005.
   :width: 100%

   The toy run. Left: the four angles; the dashed lines are the true
   errors that I put into the toy camera. Right: the mean error (dark) and
   the size of the step (grey). The dotted line is the first stopping
   limit.

**What the toy run shows.** The angles are found after two steps: 2.12°,
−2.91°, −1.50° and 1.94° for true values of 2°, −3°, −1.5° and 2°. The
rest of the difference comes from the clicks, to which I added noise of
half a pixel. But the step size does not go to zero. It stays near 0.0023.
The errors of Step 4 are *absolute values*, so each has a kink at zero,
like the letter V. Near the solution the optimiser jumps from one side of
a kink to the other and back. In the toy, the run would only end after
step 500, when the limit grows to 0.0025. I did not run the B-Human code,
so I do not know how many steps a real calibration takes. But the growing
limit and the rule "keep the angles with the lowest error" are what makes
this kind of run end with a good result.

.. [#gn] :math:`e_j` is the vector that is 1 at place :math:`j` and 0
   elsewhere. :math:`J^\top` is the transpose of :math:`J`. The code solves
   the :math:`4 \times 4` system with an LDLT decomposition and does not
   form the inverse.

Step 6: save and test
---------------------

When the optimisation has ended, the behaviour writes the result to
``Config/Robots/<robot name>/cameraCalibration.cfg`` *on the robot*, and the
robot says "calibration finished". The documentation warns that the file
must be copied to the computer, or it is lost with the next deploy. There
are two ways: the entry *download calibration* in the Deploy Dialog, or
the script ``Make/Common/downloadCalibration <robot-ip>``.

**How do I know that it worked?** The documentation gives a test. Put the
robot at a touchline as if it came back from a penalty, let it stand in the
playing state, and open the camera image and the world state view in
SimRobot. Then move the head by hand to the left, to the right, up and
down. The field lines of the model are drawn into the image. With a good
calibration they stay on the white lines in the image also when the robot
"looks over its shoulder". The second and third views of
:numref:`bhcal-fig-views` are this case: a calibration that is only right
for a straight head fails there.

What is not calibrated here
---------------------------

- **Camera intrinsics.** The documentation says that for the Booster
  robots "only the camera extrinsics" are calibrated in this way. The focal
  length and the optical centre come from the camera or from the
  configuration.
- **Joint offsets.** There is no automatic process; they are set by hand in
  ``jointCalibration.cfg``.
- **Odometry and field size.** The same documentation page describes them:
  one scale factor for the walk, and the field dimensions file.

Where to read in the code
-------------------------

- ``Src/Modules/Configuration/CameraCalibrator/AutomaticCameraCalibrator.{h,cpp}``:
  samples, errors, optimisation.
- ``Src/Libs/MathBase/GaussNewtonOptimizer.h``: the step of
  :eq:`bhcal-gn`.
- ``Src/Modules/Perception/FieldPerceptors/CustomCalibrationLinesProvider.{h,cpp}``:
  the clicked lines.
- ``Src/Modules/BehaviorControl/SkillBehaviorControl/Skills/Calibration/ManualCameraCalibration.cpp``:
  the sequence of head directions and the saving.
- ``Src/Representations/Perception/ImagePreprocessing/CameraMatrix.cpp``:
  the camera chain.
