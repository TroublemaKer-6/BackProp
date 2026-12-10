B-Human 2: self-localisation
============================

.. container:: credit

   Thanks to B-Human for the code [#bhcode]_ and docs [#bhdocs]_.

   This page explains how a B-Human robot finds its pose on the field from the
   things that the :doc:`perception page <../bhuman-1-perception/index>`
   detects. It is the second of three pages. The third is about
   :doc:`camera calibration <../bhuman-3-calibration/index>`.

   **What did I read?** The source code of the B-Human code release 2026
   (`repository <https://github.com/bhuman/BHumanCodeRelease>`__, tag
   ``coderelease2026``) and the page *Self-Localization* of the team's
   documentation (`docs.b-human.de
   <https://docs.b-human.de/coderelease2026/modeling/self-localization/>`__).
   The release is for the Booster K1 and T1 robots. Each step names the file
   that it comes from. All numbers are from the code or from the configuration
   files in ``Config/Scenarios/Default``. All figures are my own drawings. I
   computed them with a small Python port of the steps
   (:download:`bhuman_toy.py <../bhuman_toy.py>`), not with the B-Human code,
   and the port uses line measurements only.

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

The robot keeps 12 guesses of its pose. Each guess is a small Kalman filter
with a mean :math:`(x, y, \theta)` and a :math:`3 \times 3` covariance. In
each camera frame, each guess is moved by the odometry. Then each guess
looks at the lines, the intersections, the penalty mark and the centre
circle that perception found, and tries to match each of them to the map of
the field *as seen from its own pose*. The matches correct the guess. The
fraction of things that matched, averaged over about one second, is the
*validity* of the guess. Guesses with a low validity are replaced by copies
of guesses with a high validity. The guess with the highest validity is the
robot pose.

The field looks the same from two opposite poses. The filter cannot see the
difference, so the robot uses the rules of the game: after the kick-off or a
penalty it is in its own half, and it cannot jump to the other half.

.. figure:: figures/cycle.png
   :name: bhloc-fig-cycle
   :alt: Five small top views of the same corner of the field in a row, joined by arrows. In the first, twelve blue robot markers with circles around them sit near a black outline that marks the true pose; three of them are far from it. In the second, each marker has moved along a short white trail and its circle is larger. In the third, the lines that the robot sees are drawn from one good marker in yellow, on top of the field lines, and from one bad marker in dashed red, far from any field line. In the fourth, the markers near the truth have smaller circles. In the fifth, the markers are coloured from yellow to green, the green ones are larger, and one orange marker sits on the true pose.
   :width: 100%

   One frame of the self-locator, computed with the toy port. The black
   outline is the true pose. Each marker is one guess, and the ring around
   it is its position uncertainty (two standard deviations). Step 3 shows
   the seen lines as two of the guesses place them: yellow where a line
   lands on a field line, dashed red where it does not. In step 5 the colour
   and the size show the validity, and the orange marker is the guess that
   becomes the robot pose. This is the picture of the whole method; the
   drawing is mine.

What goes in and what comes out
-------------------------------

Perception runs in the thread ``Color`` and gives everything in *robot
coordinates*: the origin is on the ground between the feet, :math:`x`
points forward and :math:`y` to the left, in millimetres. The self-locator
runs in the thread ``Cognition`` and uses these inputs.

- ``FieldLines``: straight line segments, the longest first, each with a
  :math:`2 \times 2` covariance.
- ``FieldLineIntersections``: points where two lines meet, with a type
  (L, T or X), a direction and a covariance.
- ``PenaltyMarkPercept`` and ``CirclePercept``: one point each.
- ``CenterCircleWithLine``: the centre circle together with the halfway
  line that goes through it.
- ``Odometer``: how far the robot moved since the last frame, from the
  motion thread.

The output is ``RobotPose``: a pose :math:`(x, y, \theta)` in *field
coordinates*, its covariance, and a quality (``superb``, ``okay`` or
``poor``). The origin of the field is the centre mark, :math:`x` points to
the opponent goal and :math:`y` to the left. The field of the release is
14 m by 9 m between the lines (``Config/Locations/Default/fieldDimensions.cfg``).

Why this is hard
----------------

**Why is one line not enough?** A line that the robot sees gives two
numbers: how far the line is, and at which angle it runs. It does not say
which of the field lines it is, and it does not say where along that line
the robot stands. :numref:`bhloc-fig-line` shows how many poses agree with
one seen line.

.. figure:: figures/line_tells.png
   :name: bhloc-fig-line
   :alt: Left, a robot marker seen from above with a white line that passes in front of it at a slant; a dashed yellow segment from the robot meets the line at a right angle and is named distance, and a yellow wedge between the forward direction and that segment is named angle. Right, a top view of the whole field with about fifty faint robot markers placed along every long line, on both sides of it, all at the same distance from their line and all turned the same way relative to it.
   :width: 100%

   Left: one seen line gives a distance and an angle. Right: some of the
   poses on the field that would give exactly this view. There is one row of
   them on each side of each long field line.

So the method must do two things. It must decide *which* field element each
seen thing is. This is called data association. And it must combine many
weak measurements over time. B-Human solves the first with the guesses
themselves: a guess already says where the robot is, so from that guess the
nearest field line is the natural partner. A wrong guess finds few partners
and is removed.

**Why not one Kalman filter?** One filter has one mean. After a penalty the
robot is put back on one of the two touchlines and does not know which. A
set of filters can hold both answers until the camera decides. The
documentation says that the number of filters is small, "currently 12".

**Why not a normal particle filter?** A normal particle filter needs
hundreds of particles, because a particle is only a point and the cloud of
points must cover the uncertainty. Here each sample carries its own
covariance, so a few samples are enough: one for each *possibility*, not
one for each *position*.

Step 1: move each sample with the odometry
------------------------------------------

*File:* ``Src/Modules/Modeling/SelfLocator/SelfLocator.cpp``, function
``motionUpdate``; ``Src/Tools/Modeling/UKFPose2D.cpp``.

The motion thread adds up the steps of the walk into a pose called
``OdometryData``. The module ``OdometerProvider`` gives the difference
between this frame and the last one, :math:`o = (o_x, o_y, o_\theta)`
[#o]_, in robot coordinates.

**Each sample gets a different odometry.** Before a sample is moved, the
code adds a random error to :math:`o`. The error is uniform in a band whose
size depends on the motion:

.. math::

   e_x = \max(2 |o_x|, |o_y|), \qquad
   e_y = \max(2 |o_y|, |o_x|), \qquad
   e_\theta = \max(0.0003 \cdot \lVert (o_x, o_y) \rVert,\; 0.25 \cdot |o_\theta|).

Sample :math:`i` then moves by :math:`(o_x + u_x, o_y + u_y, o_\theta +
u_\theta)` with :math:`u_x` uniform in :math:`[-e_x, e_x]`, and the same for
the other two.

**The code.**

.. code-block:: cpp
   :caption: Src/Modules/Modeling/SelfLocator/SelfLocator.cpp, motionUpdate (line 269)

   const float& odometryRotation = theOdometer.odometryOffset.rotation;
   const float transX = theOdometer.odometryOffset.translation.x();
   const float transY = theOdometer.odometryOffset.translation.y();
   const float dist = theOdometer.odometryOffset.translation.norm();
   const float angle = std::abs(odometryRotation);
   const float angleWeightNoise = theMotionInfo.executedPhase == MotionPhase::walk ? movedAngleWeightRotationNoise : movedAngleWeightRotationNoiseNotWalking;

   // Precalculate rotational error that has to be adapted to all samples
   const float rotError = std::max(dist * movedDistWeightRotationNoise, angle * angleWeightNoise);

   // pre-calculate translational error that has to be adapted to all samples
   const float transXError = std::max(std::abs(transX * majorDirTransWeight), std::abs(transY * minorDirTransWeight));
   const float transYError = std::max(std::abs(transY * majorDirTransWeight), std::abs(transX * minorDirTransWeight));

   // update samples
   for(int i = 0; i < numberOfSamples; ++i)
   {
     const Vector2f transOffset((transX - transXError) + (2 * transXError) * Random::uniform(),
                                (transY - transYError) + (2 * transYError) * Random::uniform());
     const float rotationOffset = odometryRotation + Random::uniform(-rotError, rotError);

     samples->at(i).motionUpdate(Pose2f(rotationOffset, transOffset), filterProcessDeviation, odometryDeviation, odometryRotationDeviation);
   }

- ``transX``, ``transY`` and ``odometryRotation`` are the three parts of the odometry offset of this frame.
- ``rotError``, ``transXError`` and ``transYError`` are the three band sizes of the formula above. ``majorDirTransWeight`` is 2 and ``minorDirTransWeight`` is 1: a step forward makes a large error forward and a smaller one sideways.
- ``angleWeightNoise`` is the factor for the turn. There is one value for walking and one for other motions.
- ``(transX - transXError) + (2 * transXError) * Random::uniform()`` is a random number between ``transX - transXError`` and ``transX + transXError``, because ``Random::uniform()`` is between 0 and 1.
- The band sizes are computed once, before the loop. The random numbers are drawn inside the loop, so each sample gets its own.
- The last line gives the noisy offset to the Kalman filter of the sample. The three ``...Deviation`` parameters are the process noise that is added to its covariance.

**Why add noise when the samples already have a covariance?** The noise
makes the samples different from each other. After resampling (Step 5) many
samples are exact copies. Without this noise the copies would stay equal
for ever, and 12 samples would be worth one. This is my reading of the
code; the source does not give the reason.

**The Kalman part of the motion update.** The mean and the covariance of a
sample are moved with *sigma points* (they are explained in Step 3). Each
of the 7 sigma points :math:`X_k` is a pose, and each is moved by the
odometry in its own direction:

.. math::

   X_k \leftarrow X_k + \begin{pmatrix} R(X_{k,\theta}) \, (o_x, o_y)^\top \\ o_\theta \end{pmatrix},

where :math:`R(\cdot)` [#rot]_ is a rotation in the plane. The new mean is
the average of the 7 points, and the new covariance comes from their
spread. Then the code adds noise to the diagonal of the covariance
:math:`\Sigma` [#sigma]_:

.. math::

   \Sigma_{xx} &\mathrel{+}= 2^2 + (0.2\, \tilde{o}_x)^2, \qquad
   \Sigma_{yy} \mathrel{+}= 2^2 + (0.2\, \tilde{o}_y)^2, \\
   \Sigma_{\theta\theta} &\mathrel{+}= 0.002^2 + (0.3\, o_\theta)^2 + (0.00157\, \tilde{o}_x)^2 + (0.00157\, \tilde{o}_y)^2 .

Here :math:`(\tilde{o}_x, \tilde{o}_y)` is the step turned into field
coordinates. In words: a fixed 2 mm per frame, 20 % of the distance
walked, 30 % of the angle turned, and 0.09° of heading for each millimetre
walked. The values are ``filterProcessDeviation``, ``odometryDeviation``
and ``odometryRotationDeviation`` in ``selfLocator.cfg``.

.. [#o] :math:`o`: the odometry offset of one frame, ``Odometer::odometryOffset``.
   The translation is in mm, the rotation in rad.
.. [#rot] :math:`R(\alpha)`: the :math:`2 \times 2` matrix that turns a vector by
   the angle :math:`\alpha`.
.. [#sigma] :math:`\Sigma`: the :math:`3 \times 3` covariance of one sample, over
   :math:`(x, y, \theta)`. Its diagonal holds the squares of the standard
   deviations.

Step 2: match what is seen to the map
-------------------------------------

*File:* ``Src/Modules/Modeling/PerceptRegistrationProvider/PerceptRegistrationProvider.cpp``.

This module does not return data. It returns three *functions*. The
self-locator calls them once for each sample, with the pose of that sample.
Each function places the percepts on the field with that pose and looks for
partners in the map. :numref:`bhloc-fig-assoc` shows the result for a good
sample and for a bad one.

.. figure:: figures/association.png
   :name: bhloc-fig-assoc
   :alt: Two top views of the area in front of a goal. Pale bands lie along all field lines. In the left view a robot marker stands in front of the penalty area and six thick yellow segments lie almost exactly on field lines, inside the bands. The text says 6 of 6 lines find a partner. In the right view the marker stands further back and is turned, and the same six segments, now dashed red, lie across the penalty area at a slant, outside the bands. The text says 0 of 6 lines find a partner.
   :width: 100%

   The same six seen lines, placed on the field by two samples. The pale
   bands are the corridors of 400 mm around the field lines. Left: the
   sample is 20 cm and 4° from the truth, and each line falls into a
   corridor. Right: the sample is 1.9 m and 24° wrong, and no line does.
   Computed with the toy port.

**Lines.** A seen line with the end points :math:`s` and :math:`e` (robot
coordinates) is moved to the field with the pose :math:`p` [#p]_ of the
sample. It is matched to the first field line for which all of these hold
(``getPointerToCorrespondingLineInWorldModel``):

1. Both run in the same main direction. The map is split into lines along
   the field's :math:`x` axis and lines along its :math:`y` axis, and only
   one list is searched. There are no diagonal lines on a football field.
2. The seen line is not longer than 1.25 times the field line.
3. *Both* end points are less than 400 mm from the field line
   (``lineAssociationCorridor``).
4. The directions differ by less than 15° (``lineMaxAngularDeviation``).

Only lines of at least 400 mm are used (``minimumLineLength``). Three cases
are taken out before the search.

- A short line near a corner of the field can be a piece of the corner arc.
  It is ignored.
- A short line at about one circle radius from the field centre can be a
  piece of the centre circle. In the default configuration it is ignored
  (``registerLinesOnCenterCircle = false``).
- A short line that matches the halfway line but is far from the robot is
  refused. It could be a piece of the circle too.

Ignored lines do not count against the sample in Step 4.

**The code.** This is the search loop of ``getPointerToCorrespondingLineInWorldModel``.

.. code-block:: cpp
   :caption: Src/Modules/Modeling/PerceptRegistrationProvider/PerceptRegistrationProvider.cpp, line 498

   const std::vector<WorldModelFieldLine>& worldModelLines = isVertical ? verticalLinesWorldModel : horizontalLinesWorldModel;
   for(unsigned int i = 0; i < worldModelLines.size(); ++i)
   {
     const WorldModelFieldLine& worldModelLine = worldModelLines[i];
     // A perceived line cannot be longer than the original line:
     if(lineLength > 1.25f * worldModelLine.length)
       continue;

     const float sqrDistStart = getSqrDistanceToLineSegment(worldModelLine.start, worldModelLine.dir, worldModelLine.length, startOnField);
     const float sqrDistEnd = getSqrDistanceToLineSegment(worldModelLine.start, worldModelLine.dir, worldModelLine.length, endOnField);
     const Angle angularDeviation = std::acos(dirOnField.dot(worldModelLine.dir));
     // There are two possible configurations for accepting a line:
     // 1. The start as well as the end of the perceived line are both close to model:
     const bool bothCloseToModel = sqrDistStart < sqrLineAssociationCorridor && sqrDistEnd < sqrLineAssociationCorridor;
     // 2. At least one point is close enough to the line and the directions of the perceived and the original line are similar:
     const bool oneClose = sqrDistStart < sqrLineAssociationCorridor || sqrDistEnd < sqrLineAssociationCorridor;
     const bool directionSimilar = angularDeviation < lineMaxAngularDeviation || angularDeviation > 180_deg - lineMaxAngularDeviation;
     if(!bothCloseToModel || !(oneClose && directionSimilar))
       continue;
     // ... (the halfway line rule)
     return &(worldModelLines[i]);
   }

- ``startOnField`` and ``endOnField`` are the two ends of the seen line after ``pose * start``: the seen line as *this sample* places it on the field.
- ``isVertical`` is point 1. It picks one of the two lists of field lines.
- The first ``continue`` is point 2.
- ``getSqrDistanceToLineSegment`` gives a squared distance, so it is compared with the squared corridor. This saves two square roots for each pair.
- ``directionSimilar`` has two halves because a line has no front and back: 3° and 177° are the same direction.
- **Read the last ``if`` with care.** The comments speak of two configurations, either of which would accept the line. But the code skips the field line if ``bothCloseToModel`` is false *or* if the direction is not similar. So a line is accepted only if both ends are close *and* the direction fits. Points 3 and 4 of the list describe what the code does.
- ``return`` at the first field line that fits: the search does not look for the best partner, only for the first one.

**Why must both ends be in the corridor?** A rotation error of the sample
moves the far end of a long line a lot. With a 6 m line, 4° of error move
the far end by 420 mm. So this test is a test of the heading too, and it is
strict. The effect is that a sample is corrected only by lines that already
nearly fit it.

**Intersections.** A seen intersection has a type and a direction. The map
has one list of corners for each type and each of four directions (0°, 90°,
180°, 270°), written by hand in ``fieldDimensions.cfg``. The direction of
the seen intersection is turned by the heading of the sample and rounded to
one of the four. Then the nearest corner *in that list* is the partner, if
it is nearer than 500 mm. The type and the direction remove most wrong
partners before the distance is used.

**Penalty mark.** The partner is the own mark if the seen mark falls into
the own half, and the opponent mark if not. It is used if it is nearer than
750 mm.

**Centre circle.** The centre of a seen circle is matched to the point
:math:`(0, 0)` if the sample puts it less than 2.67 m from there. The limit
is 0.8 times the distance to the nearest place where a wrong circle could
be, and the code computes it from the field size.

**Centre circle with halfway line.** This percept is different. It is not a
point but a full pose, as :numref:`bhloc-fig-circle` shows. The centre of
the circle gives the position of the robot relative to the field centre,
and the line gives the direction. One thing stays open: which way along the
line the opponent goal is. So the percept gives *two* poses, and each is
the other turned by 180° about the centre. A sample takes the pose that is
nearer to it in position *and* in heading, if it is nearer than 2.5 m and
40°. If one is nearer in position and the other in heading, the sample
takes none.

.. figure:: figures/circle_pose.png
   :name: bhloc-fig-circle
   :alt: Left, a robot marker seen from above, a white circle in front of it and a white line through the centre of the circle. A yellow dot marks the centre and two arrows point from it along the line, one yellow and one red. Right, a top view of the whole field with a yellow robot marker in the left half and a red one in the right half, at opposite places, joined by a dashed line through the centre. A small blue marker near the yellow one has an arrow to the yellow one.
   :width: 100%

   Left: what the robot sees. The line through the circle has two
   directions, and the robot cannot tell which one points to the opponent
   goal. Right: the two poses that follow. A sample (blue) takes the one
   that is nearer to itself.

.. [#p] :math:`p`: the pose of a sample, :math:`(x, y, \theta)`. A point :math:`q`
   in robot coordinates is at :math:`R(\theta)\, q + (x, y)^\top` on the field.

Step 3: correct each sample
---------------------------

*Files:* ``Src/Tools/Modeling/UKFPose2D.cpp`` and
``Src/Modules/Modeling/SelfLocator/UKFRobotPoseHypothesis.cpp``.

Each partner found in Step 2 is one measurement. A Kalman filter asks: what
would I measure if my pose were right, how different is the real
measurement, and how much do I trust each of the two?

**What are sigma points?** The relation between a pose and a measurement
has sines and cosines in it, so it is not linear. The *unscented* Kalman
filter does not make it linear with derivatives. It takes a few poses
around the mean, computes the expected measurement for each, and reads the
mean and the spread of the results. These poses are the sigma points. For a
state with 3 numbers there are 7:

.. math::

   X_0 = \mu, \qquad X_{2i-1} = \mu + L_i, \qquad X_{2i} = \mu - L_i \qquad (i = 1, 2, 3),

where :math:`\mu` [#mu]_ is the mean of the sample and :math:`L_i` is
column :math:`i` of the Cholesky factor :math:`L` [#chol]_ of the
covariance. The blue markers in :numref:`bhloc-fig-ukf` are these points.

**The update.** Let :math:`h(X)` be the measurement that the pose :math:`X`
expects, :math:`z` [#z]_ the real measurement and :math:`R_z` [#rz]_ its
covariance. The code computes

.. math::
   :label: bhloc-ukf

   \bar{z} &= \tfrac{1}{7} \sum_{k=0}^{6} h(X_k), \qquad
   P_{zz} = \tfrac{1}{2} \sum_{k=0}^{6} \big(h(X_k) - \bar{z}\big)\big(h(X_k) - \bar{z}\big)^\top, \\
   P_{zx} &= \tfrac{1}{2} \sum_{i=1}^{3} \Big[\big(h(X_{2i-1}) - \bar{z}\big) - \big(h(X_{2i}) - \bar{z}\big)\Big] L_i^\top, \\
   K &= P_{zx}^\top \,(P_{zz} + R_z)^{-1}, \qquad
   \mu \leftarrow \mu + K (z - \bar{z}), \qquad
   \Sigma \leftarrow \Sigma - K P_{zx} .

:math:`P_{zz}` says how much the expected measurement changes inside the
uncertainty of the sample. :math:`P_{zx}` says which change of the pose
makes which change of the measurement. :math:`K` is the Kalman gain. If the
measurement noise :math:`R_z` is large, :math:`K` is small and the sample
moves little. The three kinds of measurement differ only in :math:`h`.

.. figure:: figures/ukf_update.png
   :name: bhloc-fig-ukf
   :alt: Three top views of the corner of a penalty area. In each, an orange robot marker sits near a black outline of the true pose, with four blue markers around it, a white ellipse and an orange wedge. In the first view the ellipse is a large circle and the wedge is wide. In the second, a yellow segment lies beside the vertical line of the penalty area, which is highlighted, and the ellipse is narrow from left to right and still tall. In the third, a yellow segment lies beside the horizontal line of the penalty area, which is highlighted, and the ellipse is a small circle and the wedge is narrow. Numbers at the top give the standard deviations: 500, 500 millimetres and 17 degrees, then 228, 500 and 12.2, then 228, 214 and 9.5.
   :width: 100%

   One sample and two line measurements, computed with the toy port. Orange
   is the mean, blue are four of the sigma points (the other two differ
   only in heading), the white ellipse is the position uncertainty and the
   wedge is the heading uncertainty. The black outline is the true pose. A
   line that runs along :math:`y` corrects :math:`x` and the heading. A line
   that runs along :math:`x` corrects :math:`y` and the heading.

**The code.** The update for a point shows every part of :eq:`bhloc-ukf`. The updates for a line and for a pose have the same structure.

.. code-block:: cpp
   :caption: Src/Tools/Modeling/UKFPose2D.cpp, landmarkSensorUpdate (line 98)

   generateSigmaPoints();

   // computeLandmarkReadings
   Vector2f landmarkReadings[7];
   for(int i = 0; i < 7; ++i)
   {
     Pose2f pose(sigmaPoints[i].z(), sigmaPoints[i].head<2>());
     Vector2f landmarkPosRel = pose.invert() * landmarkPosition; // TODO: optimize this
     landmarkReadings[i] = Vector2f(landmarkPosRel.x(), landmarkPosRel.y());
   }

   // computeMeanOfLandmarkReadings
   Vector2f landmarkReadingMean = landmarkReadings[0];
   for(int i = 1; i < 7; ++i)
     landmarkReadingMean += landmarkReadings[i];
   landmarkReadingMean *= 1.f / 7.f;

   // computeCovOfLandmarkReadingsAndSigmaPoints
   Matrix2x3f landmarkReadingAndMeanCov = Matrix2x3f::Zero();
   for(int i = 0; i < 3; ++i)
   {
     const Vector2f d1 = landmarkReadings[i * 2 + 1] - landmarkReadingMean;
     landmarkReadingAndMeanCov += (Matrix2x3f() << d1 * l(0, i), d1 * l(1, i), d1 * l(2, i)).finished();
     const Vector2f d2 = landmarkReadings[i * 2 + 2] - landmarkReadingMean;
     landmarkReadingAndMeanCov += (Matrix2x3f() << d2 * -l(0, i), d2 * -l(1, i), d2 * -l(2, i)).finished();
   }
   landmarkReadingAndMeanCov *= 0.5f;

   // ... (landmarkReadingCov: the sum of d * d^T over all 7 readings, times 0.5)

   const Matrix3x2f kalmanGain = landmarkReadingAndMeanCov.transpose() * (landmarkReadingCov + readingCov).inverse();
   Vector2f innovation = reading - landmarkReadingMean;
   const Vector3f correction = kalmanGain * innovation;
   mean += correction;
   mean.z() = Angle::normalize(mean.z());
   cov -= kalmanGain * landmarkReadingAndMeanCov;
   Covariance::fixCovariance<3>(cov);

- ``landmarkPosition`` is the place of the landmark on the map, and ``reading`` is where the robot saw it.
- The first loop is :math:`h(X_k)`: each sigma point is used as a pose, and ``pose.invert() * landmarkPosition`` asks "where would the robot see the landmark from here?".
- ``landmarkReadingMean`` is :math:`\bar z`.
- ``landmarkReadingAndMeanCov`` is :math:`P_{zx}`. ``l(·, i)`` is column :math:`i` of the matrix :math:`L`. Sigma point :math:`2i+1` is the mean *plus* this column and sigma point :math:`2i+2` the mean *minus* it, so the second line has the minus sign.
- ``kalmanGain`` is :math:`K`. ``readingCov`` is :math:`R_z`, the covariance that perception gave to the measurement.
- ``innovation`` is :math:`z - \bar z`: what was seen minus what was expected.
- ``Angle::normalize`` brings the heading back into the range −180° to 180° after the correction.
- The last two lines are the new covariance. ``fixCovariance`` makes it symmetric again.

**A line.** A line gives two numbers, and the code makes them into a direct
measurement of one coordinate and of the heading
(``UKFRobotPoseHypothesis::updateByLine``). Let :math:`v` [#v]_ be the
point of the seen line that is nearest to the robot. Suppose the partner is
a field line along the :math:`x` axis at :math:`y = y_m`. On the field,
:math:`v` must point straight at that line, so along :math:`\pm y`. This
fixes the heading:

.. math::

   \theta_z = \tfrac{\pi}{2} - \operatorname{atan2}(v_y, v_x) \quad \text{or} \quad \theta_z - \pi .

The two values are for the robot on one side of the line or on the other.
The code takes the one that is nearer to the heading of the sample. With
this heading, the robot is at

.. math::

   y_z = y_m - \big(R(\theta_z)\, v\big)_y .

So :math:`z = (y_z, \theta_z)` and the expected measurement is simply
:math:`h(X) = (X_y, X_\theta)`. For a field line along :math:`y` the same
holds with :math:`x` in the place of :math:`y` and without the
:math:`\pi/2`. The coordinate *along* the line is not touched. This is why
the ellipse in :numref:`bhloc-fig-ukf` shrinks in one direction at a time.

The noise of this measurement comes from the covariance :math:`C` of the
seen line, which perception gives in robot coordinates:

.. math::

   \sigma_y^2 = \big(R(\theta_z)\, C\, R(\theta_z)^\top\big)_{yy}, \qquad
   \sigma_\theta = \arctan \frac{2 \sigma_y}{\lVert s - e \rVert} .

**The code for a line.**

.. code-block:: cpp
   :caption: Src/Modules/Modeling/SelfLocator/UKFRobotPoseHypothesis.cpp, updateByLine (line 88)

   const float measuredAngle = std::abs(Angle::normalize(line.measuredAngleAlternative - getPose().rotation)) < std::abs(Angle::normalize(line.measuredAngle - getPose().rotation)) ? line.measuredAngleAlternative : line.measuredAngle;
   const float c = std::cos(measuredAngle);
   const float s = std::sin(measuredAngle);
   const Matrix2f angleRotationMatrix = (Matrix2f() << c, -s, s, c).finished();
   const Vector2f orthogonalProjection = angleRotationMatrix * Vector2f(line.orthogonalProjection.x(), line.orthogonalProjection.y());

   Matrix2f cov = line.covPerceptCenter;
   cov = angleRotationMatrix * cov * angleRotationMatrix.transpose();
   Covariance::fixCovariance<2>(cov);
   if(line.parallelToWorldModelXAxis)
   {
     const float measuredY = line.modelStart.y() - orthogonalProjection.y();
     const float yVariance = cov(1, 1);
     const float angleVariance = sqr(std::atan(std::sqrt(4.f * yVariance / (line.perceptStart - line.perceptEnd).squaredNorm())));
     Matrix2f cov;
     cov << yVariance, 0.f, 0.f, angleVariance;
     lineSensorUpdate(true, Vector2f(measuredY, measuredAngle), cov);
   }
   else
   {
     // ... (the same with x in the place of y)
   }

- A seen line fits two headings that differ by 180°. The first line takes the one that is nearer to the heading of the sample.
- ``angleRotationMatrix`` turns robot coordinates into field coordinates, using the *measured* heading.
- ``line.orthogonalProjection`` is the point of the seen line that is nearest to the robot. After the rotation it is a vector in field directions.
- ``line.modelStart.y() - orthogonalProjection.y()``: the field line is at a known :math:`y`. The robot is this far from it. The difference is the robot's :math:`y` on the field. This is the direct measurement.
- ``cov(1, 1)`` is the variance of the seen line across its own direction, after the covariance was turned into field coordinates.
- ``angleVariance`` uses the squared length of the seen line, ``(perceptStart - perceptEnd).squaredNorm()``.
- ``lineSensorUpdate`` then runs :eq:`bhloc-ukf` with the measurement ``(measuredY, measuredAngle)``.

**Why does the length of the line appear?** If each end of the line is
wrong by :math:`\sigma_y` in opposite directions, the line turns by about
:math:`2 \sigma_y` over its length. So a long line gives a good heading and
a short line gives a bad one, at the same distance.

**A point** (intersection, penalty mark, circle centre). The measurement is
the position of the point in robot coordinates, and

.. math::

   h(X) = R(-X_\theta) \big(m - (X_x, X_y)^\top\big)

for the map point :math:`m`. One point corrects all three numbers of the
pose a little, but the three corrections are tied together: a point 3 m
ahead cannot tell a step to the left from a small turn to the right.

**A pose** (centre circle with halfway line). The measurement is the pose
itself, so :math:`h(X) = X`, with a :math:`3 \times 3` covariance from
perception. This one percept fixes all three numbers at once. The
documentation says that it lowers the error "in both dimensions" and in
rotation, and this is the reason why B-Human builds this combined feature.

.. [#mu] :math:`\mu`: the mean of one sample, the pose :math:`(x, y, \theta)`.
.. [#chol] :math:`L`: the lower triangular matrix with :math:`L L^\top = \Sigma`.
   Its columns are three directions that together have the spread of
   :math:`\Sigma`.
.. [#z] :math:`z`: one measurement. It has 2 numbers for a line or a point and
   3 for a pose.
.. [#rz] :math:`R_z`: the covariance of the measurement noise. It comes from
   perception (see the :ref:`perception page <bhper-covariance>`).
.. [#v] :math:`v`: the orthogonal projection of the robot's origin onto the seen
   line, in robot coordinates. ``RegisteredLine::orthogonalProjection``.

Step 4: how good is each sample?
--------------------------------

*File:* ``SelfLocator.cpp``, function ``sensorUpdate``.

For each sample the code counts how many percepts found a partner. The
three kinds of percept have different weights:

.. math::

   v_\text{now} = \frac{5 \cdot \dfrac{\text{poses matched}}{\text{poses seen}}
                      + 3 \cdot \dfrac{\text{points matched}}{\text{points seen}}
                      + 1 \cdot \dfrac{\text{lines matched}}{\text{lines seen} - \text{lines ignored}}}
                     {5 + 3 + 1} .

A term is left out, above and below, if nothing of that kind was seen. The
*validity* :math:`v` [#v2]_ of the sample is a running average over 60
frames:

.. math::

   v \leftarrow \frac{59\, v + v_\text{now}}{60} .

At 60 frames per second this is about one second. A sample is set to
:math:`v = 0` at once if it is outside the carpet, or further towards the
opponent goal than the robot can be (see :ref:`bhloc-side`).

**The code.** Matching, correcting and counting are in one loop. This is the part for lines.

.. code-block:: cpp
   :caption: SelfLocator.cpp, sensorUpdate (line 340) and UKFRobotPoseHypothesis.cpp (line 36)

   if(useLines && thePerceptRegistration.totalNumberOfAvailableLines > 0)
   {
     thePerceptRegistration.registerLines(samplePose, lines);
     usedLines += static_cast<unsigned int>(lines.size());
     for(const auto& line : lines)
     {
       if(line.partOfCenterCircle) // This is not a classic line and is thus treated as a different kind of measurement
         samples->at(i).updateByLineOnCenterCircle(line, theFieldDimensions.centerCircleRadius);
       else // Normal line
         samples->at(i).updateByLine(line);
     }
     if(considerLinesForValidityComputation)
     {
       int numberOfLinesForValidityComputation = thePerceptRegistration.totalNumberOfAvailableLines - thePerceptRegistration.totalNumberOfIgnoredLines;
       if(numberOfLinesForValidityComputation > 0)
       {
         numerator += validityFactorLineMeasurement * static_cast<float>(lines.size()) / numberOfLinesForValidityComputation;
         denominator += validityFactorLineMeasurement;
       }
     }
   }
   // Update validities, if any features have been observed (no matter, if they have actually been used):
   if(denominator != 0.f)
   {
     const float currentValidity = numerator / denominator;
     samples->at(i).updateValidity(numberOfConsideredFramesForValidity, currentValidity);
     validitiesHaveBeenUpdated = true;
   }

   void UKFRobotPoseHypothesis::updateValidity(int frames, float currentValidity)
   {
     validity = (validity * (frames - 1) + currentValidity) / frames;
   }

- This is inside the loop over the samples; ``i`` is the sample. The blocks for poses and for points come before it and look the same.
- ``registerLines(samplePose, lines)`` runs the matching of Step 2 for this sample and fills ``lines`` with the matches only.
- The inner loop is Step 3: each match corrects the sample.
- ``lines.size() / numberOfLinesForValidityComputation`` is "lines matched / (lines seen − lines ignored)". ``validityFactorLineMeasurement`` is the weight 1.
- ``numerator`` and ``denominator`` grow together. A kind of percept that was not seen adds to neither, which is the rule "left out above and below".
- ``updateValidity`` is the running average, with ``frames`` = 60.
- ``validitiesHaveBeenUpdated`` is the flag that allows the resampling of Step 5.

**Why is the validity a count and not a likelihood?** A normal particle
filter weighs a particle by how *well* the measurements fit. Here the fit
is already used: the Kalman update pulls the sample to the measurement. The
question that is left is how *often* the world agrees with the sample at
all. A count answers it, and one bad frame changes the average by only
1/60.

.. figure:: figures/validity.png
   :name: bhloc-fig-validity
   :alt: A line chart of validity against time from 0 to 8.7 seconds. Six green curves rise together from 0.5 to above 0.9 in two seconds. Six red curves fall together from 0.5 to about 0.3. A dashed vertical line at 4 seconds is named resampling starts. After it only green curves near 1 remain.
   :width: 70%

   The validity of the 12 samples after a penalty, from the simulation of
   :numref:`bhloc-fig-converge`. Six samples start on each touchline. The
   lines that the robot sees fit only one side.

.. [#v2] :math:`v`: the validity of a sample, between 0 and 1.
   ``UKFRobotPoseHypothesis::validity``.

Step 5: copy the good samples
-----------------------------

*File:* ``SelfLocator.cpp``, function ``resampling``.

Each sample gets the weight :math:`w = 0.1 + 0.9\, v`. The 0.1 keeps a
sample with no matches alive for a while. Then 12 new samples are drawn.
:numref:`bhloc-fig-resample` shows how.

.. figure:: figures/resampling.png
   :name: bhloc-fig-resample
   :alt: A row of twelve boxes, numbered 1 to 12, whose widths are their weights. Most are wide and green. Boxes 5 and 9 are narrower and orange, boxes 7 and 11 are very narrow and red. Above the row, twelve arrows point down at equal spacing, and a small double arrow shows that the spacing is the average weight. The numbers above the arrows say which box each arrow hits: 1, 2, 3, 3, 4, 6, 6, 8, 9, 10, 12, 12.
   :width: 100%

   The old samples are put side by side, each as wide as its weight. Twelve
   pointers at equal distances choose the new samples. The first pointer
   has a random place. Wide samples are hit, some twice. Narrow samples (5,
   7, 11) fall between two pointers and are gone.

The distance between two pointers is the average weight. So a sample with
an average weight is copied once, and a sample with half the average weight
survives with a chance of one half. A copy gets a new identity number, but
the same mean and covariance. The noise of Step 1 then moves the copies
apart.

**The code.**

.. code-block:: cpp
   :caption: SelfLocator.cpp, resampling (line 487)

   UKFRobotPoseHypothesis* oldSet = samples->swap();
   const float weightingBetweenTwoDrawnSamples = averageWeighting;
   float nextPos(Random::uniform() * weightingBetweenTwoDrawnSamples);
   float currentSum(0);

   // resample:
   int replacements(0);
   int j(0);
   for(int i = 0; i < numberOfSamples; ++i)
   {
     currentSum += oldSet[i].weighting;
     int replicationCount(0);
     while(currentSum > nextPos && j < numberOfSamples)
     {
       samples->at(j) = oldSet[i];
       if(replicationCount) // An old sample becomes copied multiple times: we need new identifier for the new instances
       {
         samples->at(j).id = nextSampleNumber++;
         replacements++;
       }
       replicationCount++;
       j++;
       nextPos += weightingBetweenTwoDrawnSamples;
     }
   }

- ``oldSet`` is the row of boxes in :numref:`bhloc-fig-resample`. ``samples->swap()`` gives the old set and makes room for the new one.
- ``nextPos`` is the place of the next pointer. The first one is random, between 0 and the average weight.
- ``currentSum`` is the right edge of box ``i``.
- ``while(currentSum > nextPos ...)``: as long as the next pointer is inside box ``i``, copy sample ``i`` to the new slot ``j`` and move the pointer on by the average weight. A wide box is hit more than once. A narrow box may not be hit at all; then the ``while`` body does not run and the sample is gone.
- ``replicationCount`` is 0 for the first copy, which keeps the identity number. Each further copy gets a new one.
- After this loop the code fills slots that are still empty, which can happen through rounding.

Resampling does not run in every frame. It runs only if some validity
changed in this frame, not in a penalty shoot-out, and not in the first
4 seconds after a penalty. The last rule lets both touchline hypotheses
live until the camera has seen enough.

.. figure:: figures/convergence.png
   :name: bhloc-fig-converge
   :alt: Four top views of the left half of the field at 0, 1.8, 4 and 8.3 seconds. In the first, a group of pale yellow robot markers sits on the upper touchline and another on the lower touchline, each with an ellipse; a black outline marks the true pose at the upper group. In the second, the upper group is dark green and has moved into the field, and the lower group is orange. In the third, the upper group has turned and the lower group has moved into the field too. In the fourth, only one green group is left, on the true pose, after a curved dotted path.
   :width: 90%

   A robot comes back from a penalty and walks into the field, in the toy
   port. The colour of a marker is its validity (red is low, green is
   high). The dotted line is the true path. The six samples on the wrong
   touchline walk the mirrored path, lose validity, and are removed when
   resampling starts.

Step 6: which sample is the robot pose?
---------------------------------------

*File:* ``SelfLocator.cpp``, functions ``getMostValidSample`` and
``setLocalizationQuality``.

The pose is the mean of the sample with the highest validity. Two samples
with equal validity are ordered by a variance,
:math:`\max(\Sigma_{xx}, \Sigma_{yy}) \cdot \Sigma_{\theta\theta}`, and the
smaller one wins. The pose is *not* an average over the samples, because
the average of two different answers is a third, wrong answer.

**Why does the best sample of the last frame get a bonus?** A new best
sample replaces it only if its validity is more than 10 % higher. Without
this, two samples of nearly equal validity would take turns, and the robot
pose would jump back and forth between them in each frame.

The quality of the pose is

- ``poor`` if the samples are not all together: some sample is more than
  2019 mm or 84° away from the pose,
- ``superb`` if they are together, the validity is at least 0.8, the
  position deviation is under 100 mm and the heading deviation under 10°,
- ``okay`` in all other cases.

The behaviour uses the quality, for example to look around more when the
pose is poor.

A new start when the samples are all wrong
------------------------------------------

*Files:* ``Src/Modules/Modeling/AlternativeRobotPoseProvider/`` and
``SelfLocator.cpp``, function ``sensorResetting``.

Resampling can only copy samples that exist. If all 12 are wrong, for
example after a fall with a turn, no copy helps. A second, independent
estimate is needed. It comes from the one percept that gives a full pose
without a prior: the centre circle with its line.

Each time this percept is seen, its pose is put into a buffer of 32
entries. Entries are moved with the odometry in each frame and are removed
after 20 seconds. If the robot does not know that it is in its own half,
both mirror poses go in. Then the poses in the buffer are grouped: poses
that differ by less than 800 mm in :math:`x` and in :math:`y` and by less
than 0.5 rad belong together. The largest group is the *alternative pose*.

.. figure:: figures/resetting.png
   :name: bhloc-fig-reset
   :alt: Two top views of the whole field. In the first, a group of eight yellow robot markers sits in the upper left, a group of eight faint red markers sits at the opposite place in the lower right, and a group of twelve blue markers sits below the centre circle, away from both. In the second, eleven blue markers are still below the centre circle and a white arrow leads from them to one large yellow marker with a ring at the place of the yellow group.
   :width: 100%

   Left: the samples (blue) are in the wrong place, and eight sightings of
   the centre circle in the buffer agree on another place (yellow) and on
   its mirror twin (red). Right: the sample with the lowest validity is
   started again at the centre of the group.

The self-locator uses the alternative pose if

- its group has at least 6 entries (``minNumberOfObservationsForResetting``),
- it is newer than the last one that was used, and
- it differs from the robot pose by more than 1.5 m in :math:`x` or in
  :math:`y`, or by more than 0.5 rad. If the half is not known, it must
  differ from the mirrored robot pose too.

Then the sample with the lowest validity is replaced. The new sample starts
at the alternative pose with standard deviations of 500 mm and 17° and
with a validity of at least 0.5. Only *one* sample is replaced. If the new
sample is right, its validity grows, resampling copies it, and in a second
or two it is the best. If it is wrong, it dies like any other sample. The
buffer cannot take over the filter by force.

This does not happen in the 7 seconds after a penalty, during a penalty
shoot-out, or while the robot is not upright.

.. _bhloc-side:

Which of the two halves?
------------------------

A football field looks the same after a turn of 180° about its centre. No
line, corner or circle can tell the two poses apart. B-Human uses three
things that are not vision.

**The rules of the game.** At some moments the pose is known, and the
samples are simply set (``handleGameStateChanges``).

- When the game goes from *initial* to *ready*, each robot stands at its
  walk-in position at the side of the field. All samples start there, with
  deviations of 200 mm, 100 mm and 17°.
- When a penalty ends, the robot stands on a touchline in its own half, at
  the height of the own penalty mark, and looks into the field. Six
  samples start on each touchline, with deviations of 700 mm, 200 mm and
  17°.

**A limit that grows with the distance walked.** The module
``SideInformationProvider`` keeps one number: the largest :math:`x` that
the robot can have. At a moment with a known position it is set, and then

.. math::

   x_\text{max} = x_\text{known} + 300\ \text{mm} + 1.3 \cdot (\text{distance walked since then}) .

A sample beyond :math:`x_\text{max}` gets the validity 0. While
:math:`x_\text{max} < 0` the robot *must* be in its own half, and a new
sample from the centre circle is put into the own half without a question.
:numref:`bhloc-fig-side` shows the limit after a penalty.

.. figure:: figures/side_information.png
   :name: bhloc-fig-side
   :alt: A top view of the field with a robot marker on the upper touchline in the left half. Three yellow vertical lines cross the field: one just right of the robot named walked 0.0 m, one further right named walked 1.5 m, and one on the halfway line named walked 3.1 m. Everything to the right of each line is shaded, darker where the shades overlap.
   :width: 60%

   The limit :math:`x_\text{max}` after a penalty. It starts 1 m in front
   of the robot's row (700 mm in the code, plus the fixed 300 mm) and moves
   by 1.3 m for each metre walked. After 3.1 m of walking it reaches the
   halfway line, and from then on the robot may be in either half.

**The robot does not teleport.** When the half is open and a new sample
must be made from the centre circle, the code compares the two candidate
poses with the last robot pose (``isMirrorCloser``). It takes the mirrored
candidate if that one is nearer. "Nearer" adds the distance of the
positions and a distance of the headings. The heading is not compared
directly but as the direction to the opponent goal, and it counts more near
the halfway line, where the position says little about the half:

.. math::

   w = \max\big(1.1 \cdot y_\text{touchline} - \min(|x_\text{new}|, |x_\text{last}|),\, 0\big) .

.. figure:: figures/mirror_map.png
   :name: bhloc-fig-mirror
   :alt: Two top views of the field covered with a grid of small crosses of four arrows, one arrow for each of the headings 0, 90, 180 and 270 degrees. Each arrow is white or red. In the first view an orange robot marker is in the left half and looks to the right; the arrows in the left half are mostly white and those in the right half mostly red, and near the halfway line the colour depends on the direction of the arrow. In the second view the marker is at the halfway line near the lower touchline and looks up; the colour depends mostly on the direction of the arrows, in both halves.
   :width: 100%

   The function ``isMirrorCloser``, drawn like the debug drawing of the
   same name in the code. The orange marker is the last robot pose. Each
   small arrow is a candidate pose. Red: the mirrored candidate is taken.
   White: the candidate is taken as it is. Left: far from the halfway line
   the position decides. Right: at the halfway line the heading decides.

The documentation states the idea in one sentence: of the two poses, "the
alternative that is more compatible to the previous robot pose is more
likely", because "no teleportation happens in real games".

**The code.**

.. code-block:: cpp
   :caption: SelfLocator.cpp, isMirrorCloser (line 816)

   const Vector2f& translation = currentPose.translation;
   Vector2f rotationWeight(std::max(theFieldDimensions.yPosLeftTouchline * 1.1f - std::min(std::abs(translation.x()), std::abs(lastPose.translation.x())), 0.f), 0);
   Vector2f opponentGoal(theFieldDimensions.xPosOpponentGoalPost, 0.f);
   const Vector2f rotation = Pose2f(Geometry::angleTo(currentPose, opponentGoal)) * rotationWeight;
   const Vector2f lastRotation = Pose2f(Geometry::angleTo(lastPose, opponentGoal)) * rotationWeight;
   bool result = (lastPose.translation - translation).norm() + (lastRotation - rotation).norm() >
                 (lastPose.translation + translation).norm() + (lastRotation + rotation).norm();
   return result;

- ``rotationWeight`` is the vector :math:`(w, 0)` with the :math:`w` of the formula above. It is a length in millimetres.
- ``Geometry::angleTo(pose, opponentGoal)`` is the angle under which a robot at ``pose`` sees the opponent goal. ``Pose2f(angle) * rotationWeight`` turns the vector :math:`(w, 0)` by that angle. So ``rotation`` is an arrow of length :math:`w` that shows where the goal is, as seen by the robot.
- The mirrored pose has the position ``-translation``, and it sees the goal in the opposite direction, ``-rotation``. So ``lastPose.translation + translation`` is the distance from the last pose to the *mirrored* new pose.
- The comparison is "distance to the pose as it is" against "distance to its mirror". Each side adds millimetres of position and millimetres of arrow, and this is how an angle and a position can be added.

**What was removed.** Earlier releases had a second defence. A robot
compared the ball that it saw with the ball that its teammates reported,
and flipped its pose if the two fitted better after a mirror. The
documentation says that this was deleted for RoboCup 2023: a false ball
could flip a robot that was right, and no real flip had been seen in the
2019 competition.

When the filter does not listen
-------------------------------

The whole of Step 2 to Step 4 is skipped in a frame if the robot does
something other than walk or stand, or if it turns faster than 50° per
second about its vertical axis (``currentMotionIsUnsafe``). In these
moments the camera pose from the joint angles is not good enough, and bad
measurements are worse than none. Step 1 still runs, so the samples follow
the odometry and their covariance grows.

The camera pose can also be wrong all the time, if the camera is not
mounted as the model says. Then all lines are a little too near or too far,
and no filter can repair this. That is the subject of the
:doc:`third page <../bhuman-3-calibration/index>`.

Where to read in the code
-------------------------

.. code-block:: text

   Src/Modules/Modeling/
     SelfLocator/SelfLocator.cpp               the loop of this page
     SelfLocator/UKFRobotPoseHypothesis.cpp    one sample: line, point and pose updates
     PerceptRegistrationProvider/              Step 2, matching to the map
     AlternativeRobotPoseProvider/             the buffer of centre circle poses
     SideInformationProvider/                  the limit x_max
     OdometerProvider/                         odometry of one frame
   Src/Tools/Modeling/UKFPose2D.cpp            sigma points and the three updates
   Config/Scenarios/Default/
     selfLocator.cfg                           all numbers of Steps 1, 4, 5, 6
     perceptRegistrationProvider.cfg           all numbers of Step 2
     sideInformationProvider.cfg               300 mm and 1.3
