B-Human 1: perception
=====================

.. container:: credit

   Thanks to B-Human for the code [#bhcode]_ and docs [#bhdocs]_.

   This page explains how a B-Human robot turns one camera image into a short
   list of things on the field: lines, the centre circle, line crossings, the
   penalty mark, the ball and other robots. It is the first of three pages.
   The second explains how these things give the robot's pose
   (:doc:`self-localisation <../bhuman-2-localisation/index>`), and the third
   how the camera is calibrated
   (:doc:`camera calibration <../bhuman-3-calibration/index>`).

   **What did I read?** The source code of the B-Human code release 2026
   (`repository <https://github.com/bhuman/BHumanCodeRelease>`__, tag
   ``coderelease2026``) and the perception pages of the team's documentation
   (`docs.b-human.de <https://docs.b-human.de/coderelease2026/>`__). Each step
   names the file that it comes from. All numbers are from the code or from
   the configuration files. Where the documentation and the code do not agree,
   I describe the code and say so; there is a list near the end of the page.

   **What are the figures?** All figures are my own drawings. They are
   computed by a small Python port (:download:`bhuman_toy.py <../bhuman_toy.py>`)
   on images that a toy camera renders: an ideal pinhole camera over a flat
   field with mown stripes, uneven light and a little noise. The port follows
   the order of the B-Human modules, but each part is much shorter than the
   module that it stands for, and it contains no neural network. Each step
   says what the toy leaves out. So the figures show how the method works.
   They do not show how well it works on a real robot.

   **What are the code blocks?** Each step shows the piece of the B-Human
   source that does the work, and then reads it part by part. The excerpts are
   copied from the release (Copyright (c) 2026 B-Human, see ``License.md`` in the
   repository). Lines that I left out are marked with ``// ...``; these are
   mostly debug drawings. The caption gives the file and the first line.

   .. [#bhcode] B-Human code release 2026, tag ``coderelease2026``:
      https://github.com/bhuman/BHumanCodeRelease

   .. [#bhdocs] B-Human documentation of the code release 2026:
      https://docs.b-human.de/coderelease2026/

In short
--------

The software uses one camera image and looks at the field from about one
metre above the ground. Most of the image is green carpet. The things that matter are
white and thin. So B-Human does not look at every pixel. It lays a grid of
*scan lines* over the image, cuts each scan line into pieces of one colour,
and keeps the white pieces that have green on both sides. The middle of
such a piece is a *line spot*.

Then the important step: each spot is moved from the image to the ground.
The robot knows where its camera is, so each pixel below the horizon is one
point on the floor, in millimetres. On the ground a field line is straight
and 50 mm wide, and the centre circle is a circle with a radius of 1475 mm,
no matter from where the robot looks. So the spots are grouped into
straight lines and into one circle *on the ground*.

Two neural networks look at small image patches, to name line crossings
and to confirm the penalty mark. A third, larger network finds the ball
and the other robots in the whole image. Each result gets a covariance
that says how sure the robot is about its position.

.. figure:: figures/pipeline.png
   :name: bhper-fig-pipeline
   :alt: Six numbered panels. Panel 1 is a synthetic camera image of a green field with a white centre circle, the halfway line through it and more lines far away, under a grey wall. Panel 2 is the same image with a cream line where the green ends, a dark area above it, about fifty cream vertical lines below it and thin light blue horizontal lines. Panel 3 is the image made dark, with the scan lines drawn in bright green where they cross the field and in white where they cross a field line, so the circle appears as a ring of white dashes. Panel 4 shows a dark blue or light blue dot on each white piece; the dots trace the circle and the halfway line. Panel 5 is a top view of the ground in front of a dark blue robot marker: the same dots now form a round circle and a straight row, coloured by group. Panel 6 is the same top view with a thick white circle with a cross at its centre and one thick light blue line through it.
   :width: 100%

   The whole method on one toy image. 2: cream is where the field ends.
   3: green is field, white is line. 4: dark blue spots come from vertical
   scan lines, light blue from horizontal ones. 5: the ground from above,
   robot at the bottom. My drawing.

The robot and its camera
------------------------

The release is for two humanoid robots of the company Booster, the K1 and
the T1. Earlier releases were for the NAO robot, which has much less
computing power; many things on this page are simpler or use larger
networks than in the NAO releases. The NAO has an upper and a lower camera
that look at different areas, and B-Human used both. On the Booster robots
the code uses one image stream.

- **T1:** 640 × 480 pixels, 60 images per second. The configured opening
  angle is 79.2° × 63.6°, which gives a focal length of about 387 pixels
  [#f]_. The camera is a RealSense depth camera, but only its colour image
  is used. ``RealSenseProvider.cpp`` also starts the depth stream; the
  comment in the code says that this is only to stop the camera from
  restarting.
- **K1:** 544 × 448 pixels, 60 images per second. The intrinsics in the
  configuration are replaced at run time by values from the camera
  service, so I cannot give the real focal length. The K1 has two cameras,
  a left and a right one, and the camera service sends both images.
  B-Human takes only the left one (``channel = 0`` in
  ``x5CameraProvider.cfg``) and drops the other.

**Why is the second camera of the K1 not used?** The method on this page
does not need it. Two cameras give depth by comparing the two images. Here
the distance comes from one image and the known pose of the camera
(Step 2), because everything of interest lies on the ground or at a known
height above it. No code in
the release compares the left and the right image.

The software runs in threads. ``Color`` does everything on this page, once
for each camera image. ``Cognition`` does the modelling, for example the
self-localisation. ``Motion`` runs at 500 Hz and gives the joint angles
and the orientation of the body.

Everything that perception gives to the rest of the system is in *robot
coordinates*: the origin is on the ground between the feet, :math:`x`
points forward, :math:`y` to the left and :math:`z` up, in millimetres.

.. [#f] For a pinhole camera, :math:`f = \frac{w / 2}{\tan(\alpha / 2)}`
   with the image width :math:`w` in pixels and the horizontal opening
   angle :math:`\alpha`. Here :math:`320 / \tan(39.6°) = 386.8`.

Step 1: three images from one
-----------------------------

*Files:* ``Src/Modules/Perception/ImagePreprocessors/ECImageProvider.cpp``,
``RelativeFieldColorsProvider.cpp``.

The camera gives a YUV image: one brightness value :math:`Y` and two colour
difference values :math:`U` and :math:`V` [#yuv]_. From it the module
``ECImageProvider`` makes three images of the full size, one byte per
pixel:

- **Y**, the luminance, unchanged.
- **S**, the saturation: how strong the colour is, compared with the
  brightness. In the code :math:`S = 256 \cdot \sqrt{2 (u^2 + v^2)} / Y`,
  cut off at 255, where :math:`u` and :math:`v` are :math:`U` and
  :math:`V` minus 128.
- **H**, the hue: the angle of the vector :math:`(u, v)`, scaled so that a
  full turn is 256. The code uses a fast approximation of the arc tangent.

The whole conversion is written with processor vector instructions and
works on 16 pixels at a time.

.. figure:: figures/yhs.png
   :name: bhper-fig-yhs
   :alt: Four versions of the same synthetic camera image side by side. The first is the colour image of a green field with white lines. The second, luminance, is a grey image in which the lines are bright and the field is medium grey with lighter and darker stripes. The third, hue, is drawn with a scale from dark blue for low values to cream for high values: the whole field is one flat light blue, the lines differ only a little, and the wall above is a noisy pale colour. The fourth, saturation, uses the same scale: the field is mid blue, and the lines and the wall are dark blue.
   :width: 100%

   The three planes for the toy image; the colours of the H and S panels
   are only a scale. The hue does not see the mown stripes or the uneven
   light. The saturation is high on the carpet and near zero on white
   lines.

**Why these three?** Each answers one question cheaply. Edges are found in
Y, because a white line on a green carpet is first of all a jump in
brightness. Green is decided with H, because the hue of the carpet stays
the same in light and in shadow. White is decided with S, because white
and grey have almost no colour.

**No fixed colour table.** Older RoboCup systems had a hand-made table
that gave a class to each colour value. Here the thresholds are loose, and
most decisions compare a pixel with *its neighbours*.
``RelativeFieldColorsProvider`` computes the average luminance and the
average saturation of the image from every 8th pixel of three rows. The
configuration (``relativeFieldColorsParameters.cfg``) holds the loose
limits: the field hue is between 120 and 200, a field pixel has a
saturation of at least 35 and a luminance of at most 200, a white pixel
has a saturation of at most 100 and a luminance of at least 90. The test
that the line detector uses later is relative:

.. math::
   :label: bhper-white

   \text{white near field} \iff
   Y \ge \max\!\big(Y_\text{ref} + 15,\; \max(\bar Y, 90)\big)
   \;\text{ and }\;
   S \le \min\!\big(S_\text{ref} - 15,\; \min(\bar S, 100)\big).

:math:`Y_\text{ref}` and :math:`S_\text{ref}` are the values of a
reference pixel that should be carpet, a little beside the tested pixel.
:math:`\bar Y` and :math:`\bar S` are the image averages. In words: a
pixel is white if it is clearly brighter and clearly less colourful than
the carpet next to it.

**The code.** Equation :eq:`bhper-white` is one ``return`` statement.

.. code-block:: cpp
   :caption: Src/Representations/Perception/ImagePreprocessing/RelativeFieldColors.h, line 57

   bool isWhiteNearField(unsigned char luminance, unsigned char saturation, unsigned char luminanceReference, unsigned char saturationReference) const
   {
    return luminance >= std::max<int>(luminanceReference + rfcParameters.minWhiteToFieldLuminanceDifference,
                                      std::max(averageLuminance, rfcParameters.minWhiteLuminance)) &&
           saturation <= std::min<int>(saturationReference - rfcParameters.minWhiteToFieldSaturationDifference,
                                       std::min(averageSaturation, rfcParameters.maxWhiteSaturation));
   },

- ``luminance`` and ``saturation`` are the Y and S values of the pixel that is tested.
- ``luminanceReference + ...Difference`` is "brighter than the carpet beside it by 15".
- The inner ``std::max(averageLuminance, minWhiteLuminance)`` is the absolute floor: at least as bright as the image average and at least 90. The outer ``max`` takes the stricter of the two limits.
- The second half is the same idea for the saturation, with ``min`` because white must be *less* saturated.

.. [#yuv] The T1 camera gives the format YUYV directly. The K1 camera
   gives NV12, which is converted to YUYV first. In both formats two
   neighbouring pixels share one :math:`U` and one :math:`V` value.

Step 2: from a pixel to a point on the ground
---------------------------------------------

*Files:* ``Src/Tools/Math/Transformation.cpp``,
``Src/Modules/Perception/ImagePreprocessors/CameraMatrixProvider.cpp``,
``Src/Modules/Sensing/TorsoMatrixProvider/``.

This step is used by almost every later step, so it comes early.

**The camera matrix.** The robot knows the pose of its camera relative to
the ground point between its feet. The pose is a chain of four links:

.. math::
   :label: bhper-chain

   T_\text{camera} =
   \underbrace{T_\text{torso}}_{\text{ground to torso}}
   \cdot\, t_\text{neck}
   \cdot \underbrace{R_z(\text{yaw})\, R_y(\text{pitch})}_{\text{head joints}}
   \cdot\, t_\text{cam} .

The rotation part of the product is :math:`R` and the translation part is
:math:`t` [#cm]_. A point :math:`q` in camera coordinates is the point
:math:`R\,q + t` in robot coordinates. The chain also has five small
correction angles, which are left out here; the
:doc:`calibration page <../bhuman-3-calibration/index>` explains them and
shows the code of the product.

.. figure:: figures/camera_chain.png
   :name: bhper-fig-chain
   :alt: Three drawings of a pale grey stick robot. Left, from the side: the robot stands on grass, leans forward a little and looks down. A small pair of axes sits on the ground at its foot, named ground. A dark blue arrow named T torso goes from there up to a point at the hip, named torso, which has a pair of axes that lean with the body. A small dark blue arc named IMU marks the lean between a vertical dashed line and the body. A paler blue arrow named t neck goes along the body from the hip to a point named neck. A dark arc named pitch marks the angle between the line of the body and the head. A short dark blue arrow named t cam goes from the neck to a cream point named camera, whose pair of axes is turned down further and is named R. A blue viewing ray leaves the camera along its forward axis towards the ground. A dashed curved arrow named t goes directly from the ground point to the camera. Top right, from above: the shoulders as an ellipse and the head as a lighter ellipse turned to the left. A dark arc named yaw marks the angle between the forward direction of the body and that of the head. A short dark blue arrow goes from the neck point to the camera, and a blue arrow shows the viewing direction. Bottom right, from the side: the legs during a step, one foot on the grass and the other lifted. A long dark blue double arrow shows the height of the hip above the foot on the ground, and a shorter grey double arrow the height above the lifted foot. A dark blue arrow named T torso goes to the hip from a pair of axes on the grass, at the middle between the two feet.
   :width: 100%

   Left: the four links of :eq:`bhper-chain`, with T1 lengths and
   made-up angles; the dashed arrow and the camera axes are the result,
   :math:`t` and :math:`R`. Top right: the head yaw turns the camera
   about the neck. Bottom right: where the first link comes from.

**From the ground to the torso.** The first link is the *torso matrix*.
Its tilt comes from the inertial sensor and its height from the legs.

.. code-block:: cpp
   :caption: Src/Modules/Sensing/TorsoMatrixProvider/TorsoMatrixProvider.cpp, line 12

   void TorsoMatrixProvider::update(TorsoMatrix& torsoMatrix)
   {
     const Vector3f axis(theInertialData.angle.x(), theInertialData.angle.y(), 0.0f);
     const RotationMatrix torsoRotation = Rotation::AngleAxis::unpack(axis);

     // calculate "center of hip" position from left foot
     const Vector3f fromLeftFoot = -torsoRotation * theRobotModel.soleLeft.translation;

     // calculate "center of hip" position from right foot
     const Vector3f fromRightFoot = -torsoRotation * theRobotModel.soleRight.translation;

     // and construct the matrix
     torsoMatrix.translation << 0.5f * (fromLeftFoot.head<2>() + fromRightFoot.head<2>()), std::max(fromLeftFoot.z(), fromRightFoot.z());
     torsoMatrix.rotation = torsoRotation;

     // valid?
     torsoMatrix.isValid = true;
   }

- ``angle.x()`` and ``angle.y()`` are the roll and the tilt of the torso from the inertial sensor. The third number is 0, so the rotation has no turn about the vertical axis. "Forward" on the ground is therefore always the direction in which the torso looks.
- ``soleLeft`` is the pose of the left sole relative to the torso. It is computed from the measured leg joint angles and the lengths of the leg parts. ``-torsoRotation * ...translation`` turns this around: it is the place of the torso as seen from that sole, with level axes.
- The height is the larger of the two values. The foot that gives the larger height is the lower foot. In my reading this is the foot that stands on the ground; the code only takes the maximum.
- The position forward and sideways is the mean of the two values. So the origin of the robot coordinates lies on the ground in the middle between the two feet.

**From the torso to the camera.** The other three links depend only on the
head. ``RobotCameraMatrixProvider`` takes the measured angles of the two
head joints and two fixed offsets from the dimensions file of the robot
(``robotDimensions.cfg``):

- :math:`t_\text{neck}`, from the torso origin to the head yaw joint: 420 mm up for the T1, and 325 mm up and 6 mm forward for the K1.
- :math:`t_\text{cam}`, from the head pitch joint to the camera: 43 mm forward, 14 mm to the right and 121 mm up for the T1; 60 mm forward, 35 mm to the left and 93 mm up for the K1.

**Why yaw first and pitch second?** The order in the product is the order
of the joints in the body. The yaw joint is fixed to the torso. The pitch
joint sits on the part that the yaw joint turns, so its axis turns with
the yaw.

**Does the height of the camera change?** Yes, and :math:`t` follows it in
every image. A squat or a step changes :math:`T_\text{torso}`. A head
pitch moves the camera on a small circle about the neck, because
:math:`t_\text{cam}` is not zero.

**What is the focal length?** In a pinhole camera, all rays pass through
one point, and the image lies at the distance :math:`f` from it [#fpic]_.
The code counts :math:`f` in pixels, so that it can be compared with
positions in the image.

.. figure:: figures/focal.png
   :name: bhper-fig-focal
   :alt: Two top views of a camera. Left, a dark dot, the pinhole, and to its right a dark blue bar with tick marks, the image, 640 pixels wide. An arrow under the drawing shows the distance from the dot to the bar, named f = 387 pixels. Two thin lines from the dot to the two ends of the bar enclose a pale triangle; the angle between them at the dot is named alpha. A dashed line from the dot meets the bar in its middle. A blue ray goes from the dot to a cream point on the upper half of the bar, and a light blue arrow along the bar from its middle to that point is named c x minus x. Right, the same dot with two bars of the same length. The dark blue bar at f = 387 is seen under a wide angle of 79 degrees. A lighter blue bar at f = 879, more than twice as far away, is seen under a narrow angle of 40 degrees.
   :width: 100%

   Left: the toy camera from above, to scale. The ray to a pixel leaves
   the forward direction by an angle with the tangent :math:`(c_x - x) /
   f`. Right: with a larger :math:`f`, the same 640 pixels cover a
   narrower view, so each pixel is a smaller angle.

**Image to ground.** A pixel :math:`(x, y)` is a direction. Its sideways
part is the tangent of :numref:`bhper-fig-focal`, which is why the
equation divides by :math:`f`. In the camera frame, with the optical
centre :math:`(c_x, c_y)` and the focal length :math:`f`:

.. math::
   :label: bhper-ray

   d_\text{cam} = \begin{pmatrix} 1 \\ (c_x - x) / f \\ (c_y - y) / f \end{pmatrix},
   \qquad
   d = R\, d_\text{cam},
   \qquad
   p = t - \frac{t_z}{d_z}\, d .

.. figure:: figures/ray.png
   :name: bhper-fig-ray
   :alt: Three drawings. First, a synthetic camera image of a green field with a white centre circle. Small white arrows in the top left corner show that x grows to the right and y grows downwards. A white cross marks the image centre and a cream dot marks a pixel that is left of and above the centre. A dark blue arrow with a white edge from the centre to the left is named c x minus x, and a second one from its end up to the pixel is named c y minus y. Second, an oblique view of the camera as a dark dot with three thin grey axes named forward, left and up. A dark blue rectangle named image stands across the forward axis. A dark arrow of length 1 goes from the camera along the forward axis to the rectangle, a dark blue arrow named c x minus x over f continues to the left and a second dark blue arrow named c y minus y over f continues up to the cream dot. A thick lighter blue arrow named d cam goes from the camera directly to the cream dot. Third, a side view of a stick robot on grass with its camera at the point t. A dashed level line starts at the camera. A grey line, the camera axis, points down from it, with an arc named R between the two and a short dark blue bar named image across its end. The thick lighter blue arrow, now named d, leaves the camera through the bar, less steeply than the camera axis. A short dark blue bar named d z shows how far the arrow goes down. A long dark blue arrow named t z shows the height of the camera. A dashed line of the same blue continues the arrow to a cream point named p on the grass.
   :width: 100%

   Equation :eq:`bhper-ray` in three drawings, for one pixel of a toy
   image. In the last one, the arrow :math:`d` goes down by
   :math:`d_z`, and the camera is :math:`t_z` above the ground, so the
   ray needs :math:`-t_z / d_z` arrows to reach the ground.

**Why** :math:`c_x - x` **and not** :math:`x - c_x`\ **?** The image
:math:`x` grows to the right and :math:`y` grows downwards, as in almost
all image software. B-Human chose camera axes like its robot axes:
forward, left and up. Both are conventions. Many vision libraries, for
example OpenCV, use the camera axes right, down and forward instead, and
there the same ray is :math:`\big((x - c_x)/f,\ (y - c_y)/f,\ 1\big)`
with no change of sign.

**The code.**

.. code-block:: cpp
   :caption: Src/Tools/Math/Transformation.cpp, imageToRobot

   const float xFactor = cameraInfo.focalLengthInv;
   const float yFactor = cameraInfo.focalLengthHeightInv;
   const Vector3f vectorToCenter(1.f, (cameraInfo.opticalCenter.x() - x) * xFactor,
                                 (cameraInfo.opticalCenter.y() - y) * yFactor);
   const Vector3f vectorToCenterWorld = cameraMatrix.rotation * vectorToCenter;
   //Is the point above the horizon ? - return
   if(vectorToCenterWorld.z() > -5 * yFactor)
     return false;
   const float a1 = cameraMatrix.translation.x();
   const float a2 = cameraMatrix.translation.y();
   const float a3 = cameraMatrix.translation.z();
   const float b1 = vectorToCenterWorld.x();
   const float b2 = vectorToCenterWorld.y();
   const float b3 = vectorToCenterWorld.z();
   const float f = a3 / b3;
   relativePosition.x() = a1 - f * b1;
   relativePosition.y() = a2 - f * b2;
   return std::abs(relativePosition.x()) < MAX_DIST_ON_FIELD && std::abs(relativePosition.y()) < MAX_DIST_ON_FIELD;

- ``xFactor`` and ``yFactor`` are :math:`1/f`. There are two because the focal length in pixels may differ a little for the width and the height.
- ``vectorToCenter`` is :math:`d_\text{cam}` of :eq:`bhper-ray`, and ``vectorToCenterWorld`` is :math:`d`.
- ``a1, a2, a3`` is the camera position :math:`t` and ``b1, b2, b3`` is the direction :math:`d`.
- ``f = a3 / b3`` is the camera height divided by the downward part of the direction. It is negative, because ``b3`` is negative for a ray that goes down. So ``a1 - f * b1`` walks *forward* along the ray, by exactly the length at which the height is zero.
- The last line refuses points that are absurdly far away.

**The horizon.** If the ray does not go down (:math:`d_z > -5/f` in the
code), there is no point on the ground and the function returns false.
Many later steps say "if the projection fails"; this is what they mean.

**Ground to image** is the other direction: subtract :math:`t`, rotate
with :math:`R^\top`, divide by the forward component and multiply by
:math:`f`.

.. figure:: figures/projection.png
   :name: bhper-fig-projection
   :alt: Left, a side view of a stick robot on a strip of grass. A short dark blue bar in front of its head is the image. Two blue rays start at the camera and pass through the bar: one through a low point of the bar that meets the ground near the robot, at a cream point named 1.5 m, and one through a higher point that meets the ground much farther away, at a cream point named 3.5 m. A dashed grey line from the camera, level with the ground, is named horizon, and an arrow named h shows the height of the camera. Right, the synthetic camera image with pale curves drawn on the field, named 1 m, 1.5 m, 2.5 m, 3.5 m, 5 m and 8 m. The curves for near distances are far apart at the bottom of the image, and the curves for far distances are crowded together just below a dashed white horizon line.
   :width: 100%

   Left: each pixel is one ray, and the ray meets the ground at one
   point. Right: the distance on the ground for each pixel of the toy
   image. The lower half covers the first 2.5 m; the rest of the field
   is a narrow band below the horizon.

**Why does this work at all?** A pixel gives only a ray. Every point on
the ray looks the same in the image, so the image alone cannot say how far
away the thing is. The robot needs one more fact to pick a point on the
ray, and here the fact is the height: a field line lies *on the floor*, so
the point is where the ray meets the floor. This is why lines are the main
source for localisation.

**What about things that are not on the floor?** The same idea works with
any known height :math:`z`. The code follows the ray until its height is
:math:`z` (``Transformation::imageToRobotHorizontalPlane``):

.. math::

   p = t - \frac{t_z - z}{d_z}\, d .

For the centre of the ball, :math:`z` is the radius of the ball. For a
thing of unknown height, one image is not enough. Step 12 shows the ball
and the robots.

**When the matrix is not valid.** ``CameraMatrixProvider`` sets
``isValid`` to false when the torso matrix is not valid, when the motion
is not stable, when the robot is not upright (it may also stagger or
squat), when the joint angles are older than 500 ms, or when the robot is
penalised. Detectors that need the ground then give nothing.

.. [#cm] The columns of :math:`R` are the camera's forward, left and up
   directions in robot coordinates. :math:`t = (t_x, t_y, t_z)` is the
   camera position; :math:`t_z` is its height above the ground.
   :math:`d_z` is the third component of the direction :math:`d`.

.. [#fpic] In a real camera the image lies behind the pinhole and is
   upside down. The drawings put it in front of the pinhole, at the same
   distance. The angles are the same.

.. _bhper-covariance:

How far off can a ground point be?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*File:* ``Src/Modules/Perception/MeasurementCovarianceProviders/MeasurementCovarianceProvider.cpp``.

Step 2 gives exactly one point on the ground for a pixel. That point is
right only if the camera matrix is right. It never is exactly: the robot
shakes when it walks, and the joint angles have small errors. A small
error in the direction of the camera moves the point on the ground, and
:numref:`bhper-fig-projection` shows that it moves a far point much more
than a near one.

**If the computed point is** :math:`p`\ **, how far from** :math:`p`
**can the real point be, and in which direction?** The self-localisation
needs the answer, because it must trust a near point more than a far one.

**The answer is an ellipse.** B-Human assumes that the direction of the
camera is wrong by a small angle: about :math:`\sigma_1` up or down and
about :math:`\sigma_2` to the left or right [#sd]_. Each of the two moves
the point in a different direction, and by a different length. For a
point at the distance :math:`d` from the foot point of the camera, with
the camera at height :math:`h`:

.. math::
   :label: bhper-cov

   a = \frac{h}{\tan\!\big(\arctan(h/d) - \sigma_1\big)} - d ,
   \qquad
   b = d \tan \sigma_2 .

:math:`a` is the error along the ray and :math:`b` the error across it.
They are the two half axes of an ellipse around the point.

.. figure:: figures/cov_angles.png
   :name: bhper-fig-cov-angles
   :alt: Three drawings, one above the other, that share the same horizontal scale. First, a side view: a stick robot stands on grass, an arrow named h shows the height of its camera and a dashed line from the camera is the horizon. A blue ray goes from the camera down to a cream point on the ground, at the distance d from the robot. The angle between the horizon and this ray is named alpha. A dark blue ray leaves the camera a small angle sigma 1 higher and meets the ground at a dark blue point farther away. The piece of ground between the two points is a thick dark blue bar, named h over tan of alpha minus sigma 1, minus d. Second, a top view of the grass with a dark blue robot marker on the left that looks to the right. A cream ray goes straight to the cream point. A light blue ray leaves the robot turned by a small angle sigma 2 and ends at a light blue point beside the cream one; the thick light blue bar between them is named d tan sigma 2. The dark blue bar of the side view lies behind the cream point. A white ellipse around the cream point passes through the dark blue point and the light blue point. Third, the same top view for a point that lies to the left of the robot's forward direction. The ellipse of the second drawing is repeated with a dashed outline straight ahead of the robot and is named Sigma local. A curved arrow named Q leads from it to a solid ellipse named Sigma around the real point. Thin white marks show the distance x of the real point forward, its distance y to the left, its distance d from the robot and the angle phi between the forward direction and the ray. The solid ellipse has the same size, and it is turned so that its dark blue bar continues the cream ray from the robot to the point.
   :width: 90%

   Top and middle: :math:`a` (dark blue) and :math:`b` (light blue) of
   :eq:`bhper-cov`, with :math:`\alpha = \arctan(h/d)`. Bottom: the
   same ellipse for a point that is not straight ahead. Both angles are
   drawn 3 times larger than the configured values.

**What is** :math:`\Sigma_\text{local}`\ **?** A program stores an
ellipse as a 2 × 2 matrix, the *covariance*:

.. math::

   \Sigma_\text{local} = \begin{pmatrix} a^2 & 0 \\ 0 & b^2 \end{pmatrix}.

The two numbers on the diagonal are the squares of the half axes. The two
zeros say that the ellipse is not tilted against the axes in which it is
written. "Local" names these axes: the first one points along the ray and
the second one across it. They belong to this one point.

**Why is that not the result?** The robot stores every point in its own
axes, forward and left. The two pairs of axes are the same only for a
point straight ahead. For every other point the same ellipse must be
written again in the robot's axes. That matrix is :math:`\Sigma`.

**What is** :math:`Q`\ **?** The rotation from the axes of the point to
the axes of the robot. The ray to a point at :math:`(x, y)` leaves the
forward direction by an angle :math:`\varphi`, and a rotation by
:math:`\varphi` is

.. math::

   Q = \begin{pmatrix} \cos\varphi & -\sin\varphi \\ \sin\varphi & \cos\varphi \end{pmatrix}
     = \frac{1}{d} \begin{pmatrix} x & -y \\ y & x \end{pmatrix} .

In the triangle of the bottom drawing, :math:`\cos\varphi = x/d` and
:math:`\sin\varphi = y/d`, with :math:`d = \sqrt{x^2 + y^2}`. This gives
the second form, so the code never computes :math:`\varphi`.

**Why** :math:`Q` **on both sides?** An error is a small arrow
:math:`e` from the computed point to the real one. In the axes of the
point its two numbers are (along, across). In the robot's axes the same
arrow is :math:`Q\,e`: one :math:`Q` for one arrow. A covariance is
made of products of two such numbers (it is the mean of
:math:`e\,e^\top`), so it gets one :math:`Q` for each of the two:

.. math::

   \Sigma = Q\, \Sigma_\text{local}\, Q^\top .

A check with a point exactly to the left, :math:`(x, y) = (0, d)`:

.. math::

   Q = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix},
   \qquad
   \Sigma = \begin{pmatrix} b^2 & 0 \\ 0 & a^2 \end{pmatrix}.

The long axis :math:`a` has moved from the first place to the second: it
now lies on the robot's left axis, which is the direction of the ray.

**The code.**

.. code-block:: cpp
   :caption: MeasurementCovarianceProvider.cpp, computeCovariance (line 47)

   const float pointZInWorld = 0.f; // For allowing positions that are not on the floor, make this a parameter.
   const Vector3f unscaledVectorToPoint = inverseCameraMatrix * Vector3f(p.x(), p.y(), pointZInWorld);
   const Vector3f unscaledWorld = theCameraMatrix.rotation * unscaledVectorToPoint;
   const float h = theCameraMatrix.translation.z() - pointZInWorld;
   const float scale = h / -unscaledWorld.z();
   const Vector2f pointInWorld(unscaledWorld.x() * scale, unscaledWorld.y() * scale);
   const float distance = pointInWorld.norm();
   Matrix2f rot;
   // ... (rot is the identity if distance is 0)
     const Vector2f cossin = pointInWorld * (1.f / distance);
     rot << cossin.x(), -cossin.y(),
            cossin.y(), cossin.x();
   Matrix2f cov;
   cov << sqr(h / std::tan((distance == 0.f ? pi_2 : std::atan(h / distance)) - rotationDeviation.x()) - distance), 0.f,
          0.f, sqr(std::tan(rotationDeviation.y()) * distance);
   cov = rot * cov * rot.transpose();
   Covariance::fixCovariance<2>(cov);
   return cov;

- The first two lines go from the point to the camera frame and back to robot axes. What is left is the vector *from the camera to the point*, ``unscaledWorld``.
- ``pointInWorld`` is its part along the ground, and ``distance`` is :math:`d`: the distance from the point below the camera, not from the robot's origin.
- ``cossin`` is this vector with length 1, so ``rot`` is the rotation :math:`Q` without any call of sine or cosine.
- The two ``sqr(...)`` entries are :math:`a^2` and :math:`b^2` of :eq:`bhper-cov`. ``rotationDeviation.x()`` is :math:`\sigma_1` and ``.y()`` is :math:`\sigma_2`.
- ``fixCovariance`` makes the matrix exactly symmetric again after the rounding errors of the multiplication.
- The comment in the first line matters for Step 13: the covariance is always computed as if the point were on the floor.

The configuration (``measurementCovarianceProvider.cfg``) gives
:math:`(\sigma_1, \sigma_2) = (0.02, 0.06)` rad, and :math:`(0.02, 0.04)`
rad while the robot stands.

.. figure:: figures/covariance.png
   :name: bhper-fig-cov
   :alt: Two top views of the ground in front of a dark blue robot marker, with faint dotted circles at 2, 4 and 6 metres. In each view, cream ellipses sit at five directions and at six distances from 1 to 6 metres. Near the robot the ellipses are small dots. With the distance they grow, and beyond about 3 metres they become long and point away from the robot. In the right view, for a standing robot, the ellipses are clearly narrower from side to side than in the left view, for a walking robot, and equally long.
   :width: 90%

   Equation :eq:`bhper-cov` as a picture, for a camera 1.06 m above the
   ground. Each ellipse is one standard deviation. Its length grows
   about with the square of the distance, its width only with the
   distance.

In :numref:`bhper-fig-cov` the ellipse is 38 mm by 55 mm at 1 m, about
200 mm by 175 mm at 3 m, and about 790 mm by 360 mm at 6 m.

Each line, circle, crossing, mark, ball and robot of the later steps gets
its covariance from this one function. The self-localisation uses it to
decide how much to trust each measurement.

.. [#sd] :math:`\sigma_1` and :math:`\sigma_2` are standard deviations:
   the usual size of a random error. About two of three errors are
   smaller than one standard deviation.

Step 3: where the field ends
----------------------------

*File:* ``Src/Modules/Perception/ImagePreprocessors/FieldBoundaryProvider.cpp``.

Outside the carpet there are people, banners and other fields with their
own white lines. So the first thing is to find where the own field ends in
the image.

This is done by a small neural network
(``Config/NeuralNets/FieldBoundary/net.h5``).

.. figure:: figures/boundary_net.png
   :name: bhper-fig-boundary-net
   :alt: Two parts. The left part shows six blocks one below the other, joined by arrows that point down. All blocks are equally wide: 40 columns. The first block is the camera image made very small, with 30 rows and 3 channels. The next four blocks have 15, 8, 4 and 2 rows and 48 channels, so each is about half as high as the one above. The arrows between them are named stage 1 to stage 4. The last block is a single row of 40 small squares in shades of blue, named 40 numbers; the arrow to it is named last convolution. One column is marked in cream in every block, from the full height of the image down to one square. The right part is a large frame, joined by a line to a small frame around the arrow of stage 3. It shows the inside of stage 3. A block with 8 rows and 48 channels is at the top. Below it the path splits into three. The first path goes through a 1 by 1 convolution to a thin block with 4 channels, a 3 by 3 convolution to a block with 8 channels, and a 3 by 3 convolution on every second row to a block with 16 channels that is half as high. The second path goes through a 1 by 1 convolution to a block with 8 channels and a 3 by 3 convolution on every second row to a block with 16 channels that is half as high. The third path takes the largest of 3 by 3 values on every second row, which gives a block with 48 channels that is half as high, and then a 1 by 1 convolution to a block with 16 channels. The three blocks with 16 channels join at the bottom into one block with 4 rows, drawn as three blocks one behind the other: 16 + 16 + 16 = 48.
   :width: 100%

   The network in ``net.h5``. Left: four stages halve the rows of the
   small YUV image and keep its 40 columns, until each column has one
   number (cream: one column). Right: the three paths of stage 3.

The network is small: about 15 000 weights. Each convolution is followed
by a batch normalisation and a ReLU, except the last one.

**What does one stage do?** The right part of
:numref:`bhper-fig-boundary-net` shows stage 3. Its input has 8 rows, 40
columns and 48 channels. Three paths read this same input:

1. A 1 × 1 convolution makes 4 channels out of the 48. It looks at one
   pixel at a time. Two 3 × 3 convolutions follow, to 8 and to 16
   channels. Each looks at a pixel and its 8 neighbours.
2. A 1 × 1 convolution makes 8 channels, and one 3 × 3 convolution makes
   16 channels out of them.
3. For each channel, the largest value among a pixel and its 8
   neighbours is taken. A 1 × 1 convolution then makes 16 channels out
   of the 48.

A step marked *every 2nd row* computes its result for every second row
only, but for every column. This is why 8 rows become 4 and the 40
columns stay. The three results are put one behind the other:
16 + 16 + 16 = 48 channels.

The other stages do the same with other numbers of rows. Stage 1 gets
the 3 channels of the image, and an odd number of rows is rounded up: 15
rows become 8. The last convolution joins the 2 rows that are left into
one number for each column.

**What do the 40 numbers mean?** The small image has 40 columns, and the
network gives one number for each column. The number says how far down
the field begins in that column: 0 is the top edge of the image and 1 is
the bottom edge. For example, 0.25 means that the field begins a quarter
of the way down.

**How do they become a line?** Each number becomes one point in the full
image. On the T1 that is one point every 16 columns, because
640 / 40 = 16. The points are joined with straight lines, and this line
is the field boundary [#fit]_. If fewer than 10 points are left, the
boundary is marked as not valid.

**The code.**

.. code-block:: cpp
   :caption: FieldBoundaryProvider.cpp, line 134

   network.apply();
   const float* output = network.output(0).data();

   const unsigned int xScale = theCameraInfo.width / patchSize(0);
   const unsigned int xBase = (theCameraInfo.width % patchSize(0) + xScale) / 2;
   const unsigned int yBase = theCameraInfo.height % patchSize(1) / 2;
   const unsigned int ySize = theCameraInfo.height - theCameraInfo.height % patchSize(1);
   const unsigned int stepSize = network.output(0).rank() == 2 ? 2 : 1;
   for(int x = 0, idx = 0; x < patchSize(0); ++x, idx += static_cast<int>(stepSize))
   {
     const Vector2f spotInImage(x * xScale + xBase, static_cast<float>(yBase) + std::max(0.f, std::min(output[idx], 1.f)) * static_cast<float>(ySize - 1));
     float uncertainty = 0;
     // ... (an uncertainty is read here if the network has a second output column)
     Vector2f spotOnField;
     if(Transformation::imageToRobot(spotInImage, theCameraMatrix, theCameraInfo, spotOnField) && spotOnField.squaredNorm() >= sqr(minDistance))
       spots.emplace_back(spotInImage.cast<int>(), spotOnField, uncertainty);
   }

- ``patchSize`` is (40, 30), the size of the network input.
- ``xScale`` is how many image columns one output stands for: 640 / 40 = 16 on the T1. ``xBase`` puts the point in the middle of its 16 columns.
- ``std::max(0.f, std::min(output[idx], 1.f))`` cuts the output of the network to the range 0 to 1. Times ``ySize - 1`` it is an image row.
- ``stepSize`` is 2 if the network gives two numbers per column. The code can read such a network; the model file of the release gives one number.
- Each point is also projected to the ground (Step 2). A point that cannot be projected, or that is nearer than ``minDistance``, is dropped. This is why there are *up to* 40 points.

.. figure:: figures/boundary.png
   :name: bhper-fig-boundary
   :alt: Three panels. Left, the synthetic camera image reduced to 40 by 30 large square pixels; the field is a green area, the wall a grey area and the lines are a few scattered light pixels. Middle, a bar chart of 40 blue bars that hang down from the top; they are a little longer on the left than in the middle. Right, the full image with a cream chain of 40 dots along the edge between the green field and the grey wall, and everything above the chain made dark.
   :width: 100%

   The field boundary in the toy. Left: the network input, only 1200
   pixels. Middle: the 40 outputs. Right: the same numbers as a line in
   the full image. The toy computes them from the known pose of the
   robot, not with a network.

.. figure:: figures/boundary_real.png
   :name: bhper-fig-boundary-real
   :alt: The same three panels for a real camera image. Left, the image reduced to 40 by 30 large square pixels: green turf with pale pixels along the field lines, a dark shape at the bottom left that is the robot's own body, a ball, a pale strip of floor at the left edge and a row of mixed dark and bright pixels at the top. Middle, 40 blue bars that hang down from the top; they reach to about 0.16 on the left, get shorter to about 0.05 in the middle and are about 0.08 on the right. Right, the full image with a cream chain of 40 dots along the far end of the turf, near the top of the image. On the left the chain stays near the top and does not follow the edge between the turf and the pale floor. The part of the image above the turf is blurred.
   :width: 100%

   The network of the release on a real camera image, with the real 40
   outputs. The part above the field is blurred on purpose.

On the real image the network of the release was really run
(``Config/NeuralNets/FieldBoundary/net.onnx``). The input is one pixel out
of every 13 × 14, as Y, U and V, taken as ``PatchUtilities::extractInput``
takes it. In 34 of the 40 columns the boundary is at most about 15
pixels away from the place where the turf begins (compared with a simple
green threshold). In the 6 columns at the left edge it is wrong, by 30 to
137 pixels: it counts the pale floor beside the field as field. The
image is from another camera and another hall than the ones the network
was trained for, so this is not a fair test of it. The 40 points are
drawn as they come out; the line fit and the test on the ground need a
calibration, which this image does not have.

**Why a network for something this simple?** "The green ends here" is
easy in a clean image. It is hard when another green field is behind the
own one or when a robot stands at the edge. A network that sees the whole
small image can learn these cases. This is my reading; the documentation
only says that the boundary is predicted by a network.

**A difference to the documentation.** The documentation describes a
network that also gives an uncertainty for each column. The model in this
release has only the 40 position values.

A second mask is the *body contour*: the parts of the image where the
robot sees its own body. For the T1 the configuration of the body contour
is empty, so nothing is cut away there.

.. [#fit] The setting ``fittingMethod`` is ``noFitting``, so no curve is
   fitted through the points.

Step 4: the scan grid
---------------------

*File:* ``Src/Modules/Perception/Scanlines/ScanGridProvider.cpp``.

The image has 307 200 pixels, and almost all of them are green carpet.
The things that matter are thin: a field line is a narrow white band. To
find a band, the robot does not need every pixel. It is enough to cross
the band somewhere. So the robot reads the image only along a set of thin
lines, the *scan lines*. Some run from top to bottom and some from left to
right. Together they are the *scan grid*.

**Why two directions?** A vertical scan line is one column of the image,
and a horizontal scan line is one row. Both are cut in the same way
(Step 5); only the direction differs. A scan line finds a field line only
if it crosses it. In :numref:`bhper-fig-two-directions` the halfway line
runs up the image. The vertical scan lines run beside it, so they miss
almost all of it, and the horizontal scan lines cross it in every row.
For the flat near and far side of the circle it is the other way round.
So the robot needs both directions, and the later steps use the spots of
both.

.. figure:: figures/two_directions.png
   :name: bhper-fig-two-directions
   :alt: The same toy camera image twice. The robot looks along the halfway line, which runs from the bottom of the image up to the horizon, and the centre circle lies across it as a flat ellipse. Left, with cream vertical scan lines: dark blue dots lie all around the flat top and bottom of the ellipse, and only a handful on the halfway line. A label at the ellipse says found, the scan lines cross it, and a label at the halfway line says missed, it runs along the scan lines. Right, with light blue horizontal scan lines: light blue dots lie densely along the whole halfway line and on the left and right ends of the ellipse, and none on its flat bottom. The labels are swapped: found at the halfway line, missed at the flat bottom of the ellipse.
   :width: 100%

   One toy image, scanned in the two directions. The dots are the line
   spots that each direction finds (Step 6). Each direction misses the
   lines that run along its scan lines.

This step only decides *where* the scan lines are. Step 5 then walks
along each one and notes where the colour changes. With the grid below it
reads about 53 columns and 44 rows, not 307 200 pixels.

.. figure:: figures/scan_grid.png
   :name: bhper-fig-grid
   :alt: The synthetic camera image with 53 thin cream vertical lines from the field boundary downwards; every second one ends at about three quarters of the image height and the others go to the bottom. Thin light blue horizontal lines cross the image; they are evenly spaced in the lower part and continue above the field boundary.
   :width: 75%
   :align: center

   The scan grid of the toy camera: 53 vertical lines (cream) with two
   lengths and 44 horizontal lines (light blue).

**How dense must the grid be?** Dense enough that no field line can pass
between two scan lines, and not denser. A field line is 50 mm wide *on the
ground*. Near the robot this is 20 pixels, far away it is one pixel. So
the spacing between scan lines is chosen as a distance on the ground, not
as a number of pixels.

.. figure:: figures/grid_density.png
   :name: bhper-fig-density
   :alt: Three top views of green carpet. Each shows the same white bar, a piece of a field line that is 50 millimetres wide, and thin light blue scan lines that run parallel to it. Left, the scan lines are 90 millimetres apart, and the white bar lies between two of them, so none touches it. Middle, the scan lines are 45 millimetres apart, and one of them, drawn thick and dark blue, runs through the bar. Right, the scan lines are 15 millimetres apart, and three dark blue ones run through the bar.
   :width: 100%

   A field line from above, with scan lines at three distances on the
   ground. A field line that lies parallel to the scan lines is the worst
   case. Dark blue: a scan line that meets the field line.

**Horizontal lines.** The provider starts at the bottom row of the image
and takes the point on the ground that this row shows. Then it takes a
point 45 mm farther away from the robot, then one 45 mm farther again,
and so on. For each point it notes the image row in which the point
lies. The 45 mm are 0.9 times the 50 mm width of a field line: a little
less than the width, so that no field line fits between two neighbouring
points (:numref:`bhper-fig-density`).

Near the robot, two points that are 45 mm apart lie many rows apart in
the image. Far away they lie in the same row, because 45 mm is then less
than one pixel. From that distance on the provider takes every row. The
result is a list of rows, called ``fullResY`` in the code: few rows at
the bottom of the image, and every row higher up. For the toy camera the
rows are 15 pixels apart at the bottom, and from about 3.1 m on the list
has every row (:numref:`bhper-fig-fullrows`).

.. figure:: figures/full_rows.png
   :name: bhper-fig-fullrows
   :alt: Left, a side view of a stick robot on grass. Eleven cream points lie on the ground in front of it, all the same distance apart, and a thin blue ray goes from the camera to each of them. A slanted dark blue bar in front of the camera is the image. Each ray crosses the bar at a small cream dot. The first two dots, for the two nearest ground points, are far apart, and the piece of the bar between them is drawn thick and light blue. The dots for the far ground points are so close together that they touch. White double arrows on the ground mark the first and the last step, which have the same length. Right, the synthetic camera image with one thin white line for every row of the list. At the bottom of the image the white lines are about 15 rows apart. Going up they come closer and closer together, and in the upper part of the field they join to a solid pale band. A cream arrow beside the lower part is named one row per 45 mm, and a light blue arrow beside the solid band is named every row.
   :width: 100%

   Left: equal steps on the ground, seen from the side (drawn much
   larger than 45 mm). The rays cross the image far apart near the robot
   and almost in one place far away. Right: the list for the toy camera,
   one white line for each row.

The list is used twice. Step 5 uses it for the vertical scan lines: these
are the rows at which it looks along each of them. The horizontal scan
lines are fewer. The provider goes up through the list and takes a row
only if it is at least 8 pixels above the row it took before (5 pixels
on the K1). Higher up, where the list has every row, this gives one
horizontal scan line every 8 rows.

The grid does not go up to the top of the image. It stops at the row that
shows the ground one field diagonal away, about 19.4 m. No point of the
field can be farther from the robot, so the rows above show nothing of
the field.

**The code.**

.. code-block:: cpp
   :caption: ScanGridProvider.cpp, setFullResY (line 70)

   Vector2f verticalViewCenterPointOnField = (lowerImageCornersOnField.leftOnField + lowerImageCornersOnField.rightOnField) / 2.f;
   scanGrid.fullResY.reserve(theCameraInfo.height);
   const float fieldStep = theFieldDimensions.fieldLinesWidth * lineWidthRatio;
   bool singleSteps = false;
   int y;
   for(y = theCameraInfo.height - 1; y > scanGrid.fieldLimit;)
   {
     scanGrid.fullResY.emplace_back(y);
     if(singleSteps)
       --y;
     else
     {
       verticalViewCenterPointOnField.x() += fieldStep;
       Vector2f verticalViewCenterPointInImage;
       if(!Transformation::robotWithCameraRotationToImage(verticalViewCenterPointOnField, theCameraMatrix, theCameraInfo, verticalViewCenterPointInImage))
         break;
       const int y2 = y;
       y = std::min(y2 - 1, static_cast<int>(std::lround(verticalViewCenterPointInImage.y())));
       singleSteps = y2 - 1 == y;
     }
   }

- ``verticalViewCenterPointOnField`` starts as the ground point in the middle of the bottom image row.
- ``fieldStep`` is 50 mm × 0.9 = 45 mm.
- In each turn of the loop the ground point moves 45 mm forward (``.x() += fieldStep``) and is projected back into the image. Its row is the next ``y``.
- ``std::min(y2 - 1, ...)`` makes sure that the row goes up by at least one pixel.
- ``singleSteps`` becomes true the first time 45 mm is less than one pixel. From then on the loop does not project any more; it takes every row (``--y``).
- ``WithCameraRotation`` in the function name means that "forward" is the direction in which the camera looks, not the direction of the body. So the grid stays right when the head is turned.

**Vertical lines.** They are at least 12 pixels apart on the T1 (7 on the
K1). They do not all have the same length. A thing of a given size needs
fewer scan lines when it is near and large in the image, so only every
second line runs down to the bottom of the image, and the others stop
higher. The code can build more levels than two, but with the shipped
configuration there are two.

Step 5: cut each scan line into regions
---------------------------------------

*File:* ``Src/Modules/Perception/Scanlines/ScanLineRegionizer.cpp``.

A scan line is a row of pixels. The regionizer cuts it into *regions*,
each with one class: **field**, **white** or **none**. It does this in
three stages.

**Stage 1: find the edges.** The code looks only at the luminance, in
three steps (:numref:`bhper-fig-regions`).

1. *Average at the grid points.* The grid points of a vertical scan line
   are the rows of the list from Step 4, at least 2 pixels apart. On a
   horizontal scan line they are the columns of the vertical scan lines.
   At each grid point the code takes the 3 × 3 pixels around it and
   averages them. Noise in a single pixel then counts less.
2. *Compare neighbours.* If the averages of two neighbouring grid points
   differ by 13 or more (``edgeThreshold``), there is an edge between
   them.
3. *The exact place.* Between these two grid points the code computes,
   for every pixel, how much the luminance changes there. The edge is put
   at the pixel where it changes most.

**What do the weights mean?** A weight says how much one pixel counts.
Each pixel is multiplied by its weight, the products are added, and the
sum is divided by the sum of the weights. The numbers below are from
:numref:`bhper-fig-regions`.

- *The average* has the weights 4 for the pixel in the middle, 2 for the
  four pixels beside it and 1 for the corners, 16 in total. The block on
  the field line has nine pixels between 223 and 229, and the average is
  226. The block before it lies mostly on the carpet, with pixels near 97
  and two brighter ones at the border, and its average is 101. The
  difference is :math:`101 - 226 = -125`, far more than 13.
- *The change* has the weights 1, 2, 1 for the three pixels before the
  place, the same with a minus sign for the three pixels after it, and 0
  for the place itself. At the last carpet pixel before the field line,
  the pixels before are 98, 95, 96 and the pixels after are 223, 223,
  227. The change is
  :math:`\bigl((98 + 2 \cdot 95 + 96) - (223 + 2 \cdot 223 + 227)\bigr) / 4 = -128`.
  No pixel between the two grid points has a larger change, so the edge
  is put here.

The code does not divide. It keeps the sums and compares them with
16 × 13 instead of 13. It also does not visit nine pixels at once: it
first uses the weights 1, 2, 1 across the scan line and then again along
it, which gives the same 3 × 3 block.

Closer than 1.5 m on the ground, the code smooths more. It does the same
three steps with 5 × 5 pixels: weights 1, 2, 4, 2, 1 in both directions
for the average, and 1, 2, 0, −2, −1 along the scan line for the change.
There it also saves time: step 3 is only run between two grid points that
differ.

.. figure:: figures/region_stage1.png
   :name: bhper-fig-regions
   :alt: Two groups of drawings. The upper group shows one whole scan line. A narrow strip of the camera image, turned on its side, is green with lighter and darker bands and five thin white stripes; a cream frame surrounds the first white stripe. Under the strip are three curves: a dark luminance curve that is flat between 80 and 100 with five sharp peaks up to about 220, a blue saturation curve near 120 that drops almost to zero at the same five places, and a grey hue curve that stays flat near 170. Thin dark blue vertical lines mark an edge on each side of every peak. The lower group shows the part in the cream frame in three steps. Step 1 is a block of pixels, three pixels high and 39 long, green with four pale columns in the middle. Eleven black frames, each three pixels wide and three high, mark the grid points; one of them has the weights 1, 2, 1, then 2, 4, 2, then 1, 2, 1 written in its nine pixels. Under each frame is its average: 97, 97, 96, 97, 101, 226, 108, 97, 97, 97, 99. Step 2 repeats these averages in a row with the difference between each two neighbours under it. The differences are small and grey, between minus 3 and plus 12, except for two in bold dark blue, minus 125 and plus 117, on both sides of the 226. Step 3 is a bar chart of the change from pixel to pixel. It is almost zero everywhere except between the three grid points around the pale pixels, where one tall bar down and one tall bar up are dark blue. A small block shows the weights of the change: 1, 0, minus 1, then 2, 0, minus 2, then 1, 0, minus 1. Two dark blue vertical lines mark the two edges, one on each side of the pale pixels.
   :width: 100%

   Top: one vertical scan line of the toy image with its edges (dark blue).
   Bottom: the three steps on the part in the cream frame, 2 to 2.5 m away.

At the mown stripes of the carpet the luminance changes by about 20 and
the hue not at all. In the release this can also be an edge, when the 20
fall between two grid points. That does no harm, because stage 3 gives
both sides the class field. The toy has a simpler rule and makes no edge
there, so the top drawing shows none.

**Stage 2: give each region a colour.** Between two edges, the code takes
some pixels (all of them in a short region, every second or fourth in a
long one) and stores a representative Y, H and S. Regions that touch and
have similar colours, on the same and on neighbouring scan lines, are
joined into groups with a union-find structure [#uf]_. The limits for
"similar" are 20 for the luminance, 20 for the hue and 26 for the
saturation.

.. figure:: figures/region_stage2.png
   :name: bhper-fig-stage2
   :alt: Two pictures of five scan lines, drawn as five bars side by side. In the left picture each bar is cut into pieces, and each piece has one flat colour: long green pieces with three short pale pieces between them. In the right picture the same pieces have thick coloured outlines. The green pieces that lie beside each other on neighbouring bars have the same outline colour and are joined by short lines, so there are four groups, each in its own blue. The pale pieces have a dark outline and belong to no group.
   :width: 100%

   Five neighbouring scan lines, turned on their side. Left: one colour
   for each region. Right: one outline colour for each group.

**Stage 3: decide which groups are field and which are white.**

- *Field, first pass.* A group is field if it is large (a size of more
  than 520, ``minRegionSize``), not too bright (:math:`Y \le 200`),
  colourful enough (:math:`S \ge 35`) and green (hue 120 to 200).
- *The field colour of this image.* The first pass uses fixed limits, so
  it only finds the carpet that is easy to recognise. The next two steps
  need to know what the carpet looks like under the light of this hall.
  So the code measures it: it takes the range of Y, H and S over the
  field groups it has just found.
- *Field, second pass.* Smaller regions are field if they fit into this
  measured range, with a tolerance that depends on the height in the
  image.
- *White.* A region is white if it is brighter than the field and less
  saturated than the field. Both limits come from the field colour that
  was just measured, so the test adapts to the hall.
- Short gaps of at most 12 pixels inside a field run are closed.

.. figure:: figures/stage3_steps.png
   :name: bhper-fig-stage3-steps
   :alt: Six rows, each with a short name on the left and the same scan line as a long bar on the right. In the first row, named after stage 2, the bar is cut into eleven regions in their own colours: long dark and light green pieces, three narrow pale pieces, one short green piece between two of the pale ones, one very short dark green piece and one black piece. In the second row, step 1, the six long green pieces are bright green with a dark blue frame, and all other pieces are hatched. In the third row, step 2, grey arrows go from these six pieces to a small box that fades from dark to light green, between the words darkest carpet and brightest carpet. In the fourth row, step 3, the short green piece is now bright green with a dark blue frame. In the fifth row, step 4, the three pale pieces are white with dark blue frames. In the sixth row, step 5, the very short dark green piece is bright green with a dark blue frame. The black piece is still hatched and is named no class.
   :width: 100%

   The five steps on a made-up scan line. A dark blue frame marks what gets
   its class in that step; hatched regions have no class yet.

.. figure:: figures/region_stage3.png
   :name: bhper-fig-stage3
   :alt: Two pictures. Left, a chart with the saturation on the horizontal and the luminance on the vertical axis, with one dot for each region. The large green dots lie close together at a saturation near 115 and a luminance near 90, in a small green box named field colour of this image. The small pale dots lie at a saturation below 35 and a luminance above 165, inside a large grey area named white, brighter and less colourful than the field. Right, the camera image made darker, with all scan lines drawn on it in green where they are field and white where they are line, so the centre circle and the field lines show as rows of short white pieces.
   :width: 100%

   Left: each region of five scan lines as a dot. Right: what Step 5
   hands on, the classes along every scan line of the toy image.

**The code.** Three short pieces carry the decisions of stage 2 and stage 3.

.. code-block:: cpp
   :caption: ScanLineRegionizer.cpp, lines 695, 843 and 851

   bool ScanLineRegionizer::areSimilar(InternalRegion& a, InternalRegion& b) const
   {
     const InternalRegion* const aParent = a.findSet();
     const InternalRegion* const bParent = b.findSet();
     // test for white because of white prelabeling -> pre-labeled regions should not be changed
     if(std::abs(static_cast<short>(aParent->y) - static_cast<short>(bParent->y)) < luminanceSimilarityThreshold &&
        std::abs(static_cast<short>(aParent->h) - static_cast<short>(bParent->h)) < hueSimilarityThreshold &&
        std::abs(static_cast<short>(aParent->s) - static_cast<short>(bParent->s)) < saturationSimilarityThreshold &&
        aParent->color != ScanLineRegion::white && bParent->color != ScanLineRegion::white)
       return true;
     return false;
   }

   bool ScanLineRegionizer::regionIsField(const InternalRegion* const region) const
   {
     return region->regionSize > minRegionSize &&
            region->y <= theRelativeFieldColorsParameters.maxFieldLuminance &&
            region->s >= theRelativeFieldColorsParameters.minFieldSaturation &&
            theRelativeFieldColorsParameters.fieldHue.isInside(region->h);
   }

   // in classifyWhiteRegionsWithThreshold:
   unsigned char minWhiteLuminance = static_cast<unsigned char>(
                                       std::min(std::min(static_cast<int>(estimatedFieldColor.maxLuminance), static_cast<int>(theRelativeFieldColorsParameters.maxFieldLuminance)),
                                                static_cast<int>(baseLuminance) + luminanceSimilarityThreshold));
   // ... (maxWhiteSaturation is computed in the same manner)
   for(auto& line : regions)
   {
     for(auto& region : line)
     {
       if(region.color != ScanLineRegion::field && region.y > minWhiteLuminance && region.s < maxWhiteSaturation)
         region.color = ScanLineRegion::white;
     }
   }

- ``areSimilar`` is the question of stage 2. ``findSet()`` returns the root of the group of a region, so two regions are compared through the colours of their *groups*, not their own. The three differences are the limits 20, 20 and 26.
- A region that already has the class white is never joined. Thin white regions get this class early ("prelabeling"), so a thin line is not swallowed by a group of carpet.
- ``regionIsField`` is the first pass of stage 3, word for word: large, not too bright, colourful, green. ``regionSize`` is the size of the whole group.
- ``minWhiteLuminance`` is the smallest of three numbers: the brightest carpet that was found in this image, the fixed limit 200, and a base luminance of the image plus 20. A white region must be brighter than this.
- The last loop is the whole white classification: not field, bright enough, and not colourful.

**What the toy leaves out.** The toy uses a 1-D filter and makes an edge
wherever the change from pixel to pixel is above 13, without grid points.
It has no union-find and no second pass. It gives each region a class directly from the loose
limits of Step 1. The groups in :numref:`bhper-fig-stage2` and the two
limits in :numref:`bhper-fig-stage3` are computed only for the drawings,
with the limits of the release.

.. [#uf] Union-find is a data structure for groups. Each element points
   to another element of its group, and the last one in the chain is the
   *root* that stands for the group. Two groups are joined by letting one
   root point to the other.

Step 6: line spots
------------------

*File:* ``Src/Modules/Perception/FieldPerceptors/LinePerceptor.cpp``,
functions ``scanHorizontalScanLines`` and ``scanVerticalScanLines``.

Step 5 gives white regions, but a white region is not a field line yet.
It is a few white pixels on one scan line. Robots, the ball and things
outside the field are white as well. And the robot never has a whole line
in its data: the scan grid only crosses a line here and there.

So this step does two things. It throws away the white regions that
cannot be a field line, with six cheap tests. And it turns each region
that is left into one point: the middle of the crossing, with its place
on the ground. This point is a *line spot*. Step 7 then joins the spots
that lie in a row into lines, like joining dots
(:numref:`bhper-fig-spots` shows the dots).

**What is tested?** A field line that crosses a scan line makes the
pattern *field, white, field*. The line perceptor looks for exactly this.

For each white region that is not the first or the last of its scan line:

1. Look at the region before it and the region after it. Very short
   regions between them (at most 2 pixels, at most 2 regions) are jumped
   over, because a line often has a dirty edge.

2. Both must be field.

3. The white region must not be inside the box of a detected robot or on
   the detected ball. Robots are white, too.

4. Project the middle of the region to the ground. Compute how many pixels
   a 50 mm line *should* have at that place: go 50 mm further on the
   ground, project that point back to the image and measure the distance
   in pixels. This is the expected width :math:`w` [#w]_.

   :math:`w` is large for a near line and small for a far one. This is not
   something the projection adds. Every camera, and the eye, works like
   this: a thing that is twice as far away is half as large in the image,

   .. math::

      w \approx f \cdot \frac{50\ \text{mm}}{\text{distance}} .

   With the toy camera (:math:`f = 387` pixels), 50 mm are about 19 pixels
   at 1 m and about 4 pixels at 5 m. The projection is only the way to
   compute this number for the place of the region.

   .. image:: figures/spot_test4.png
      :alt: Two bars. In the first the white region is wide, and an arrow under it says 1 m away, w is 19 pixels. In the second the white region is narrow, and the arrow says 5 m away, w is 4 pixels.
      :width: 62%

5. The green regions on both sides must each be at least :math:`4 w` long.
   A real line lies on the carpet with a lot of green around it. One
   exception: if the green on one side runs into the border of the image,
   its length is not tested on that side
   (:numref:`bhper-fig-green-around` shows this test on a real image).

6. Only for horizontal scan lines: the white region must not differ from
   :math:`w` by more than 20 pixels.

   .. image:: figures/spot_test6.png
      :alt: Two bars. In the first the white region is 30 pixels wide, a short arrow under it says w is 14 pixels, and there is a tick. In the second the white region is 64 pixels wide, with the same arrow, and there is a cross.
      :width: 62%

The drawings for points 4 and 6 use made-up scan lines. A tick is a
region that passes the test, a cross one that fails.

.. figure:: figures/green_around.png
   :name: bhper-fig-green-around
   :alt: Left, a real camera image of a robot looking down at green artificial turf with white field lines, a ball and part of the robot's own dark body. Three thin cream horizontal scan lines, A, B and C, are drawn on it. A crosses three field lines well apart. B lies just above the place where two of the lines meet. C crosses a field line, the top of the ball right next to it, and a second field line farther right. Right, the one row of pixels of each scan line, drawn taller as three strips. Every white region has a dark frame, a name above it, and an arrow of length 4 w on each side, solid dark blue where the grass is at least that long and dashed lighter blue where it is shorter. In strip A all three regions are named field line, kept, in dark blue; a pale region at the left end has a dashed grey frame and is named first region, never tested, and a dark blue note under the right end says only 30 pixels, but cut off by the image border, accepted. In strip B the left region is field line, kept; the two regions close together on the right are field line, thrown away, in lighter blue, with dashed arrows between them. In strip C the first region is field line, thrown away, the region beside it is ball, thrown away, both in lighter blue, and the region on the right is field line, kept, in dark blue.
   :width: 100%

   Test 5 on a real camera image. *Kept*: the white region becomes a line
   spot. *Thrown away*: the code has seen it but makes no line spot from it.

Test 5 does not ask "is this a field line?". It only asks "is there enough
green on both sides?". So it also throws away some real crossings, as in
B and C of :numref:`bhper-fig-green-around`. That costs little: every
field line is crossed by many scan lines, and the lines that are thrown
away in B and C are kept on another of the three scan lines.

The image is not from the toy and has no calibration here. So the regions
come from a simple colour threshold, and :math:`w` is the width of the
left line, which is seen almost straight on.

If all tests pass, the middle of the white region is a spot. It has an
image position and a ground position.

**The code.** This is the body of the loop over one horizontal scan line.
Comments that start with ``//>`` are added here; the rest is the code of
the release.

.. code-block:: cpp
   :caption: LinePerceptor.cpp, scanHorizontalScanLines (line 132)

   //> The first and the last region are left out, so they can never be a spot.
   for(auto region = scanLine.regions.cbegin() + 1; region != scanLine.regions.cend() - 1; ++region)
   {
     if(region->color == ScanLineRegion::white)
     {
       auto before = region - 1;
       auto after = region + 1;
       //> Point 1: jump over at most maxSkipNumber (2) regions of at most maxSkipWidth (2) pixels.
       for(int i = 0; i < maxSkipNumber
                      && before->range.right - before->range.left <= maxSkipWidth
                      && before != scanLine.regions.cbegin(); ++i, --before);
       // ... (the same loop moves `after` to the right)
       float regionXMidPos = static_cast<float>((region->range.left + region->range.right)) / 2.f;
       //> Points 2 and 3: field on both sides, not in a robot box, not on the ball.
       if(before->color == ScanLineRegion::field &&
          after->color == ScanLineRegion::field &&
          !isSpotInsideObstacle(region->range.left, region->range.right, scanLine.y, scanLine.y) &&
          !isSpotInsideBall(regionXMidPos, static_cast<float>(scanLine.y))
          )
       {
         //> Above the field boundary: stop the whole horizontal scan, not only this spot.
         if(theFieldBoundary.getBoundaryY((region->range.left + region->range.right) / 2) > static_cast<int>(scanLine.y))
         {
           goto hEndScan;
         }
         spotsH[scanLineId].emplace_back(regionXMidPos, scanLine.y);
         Spot& thisSpot = spotsH[scanLineId].back();
         Vector2f otherImage;
         //> Point 4: to the ground, 50 mm sideways (rotateLeft), back to the image. The pixel distance is w.
         if(Transformation::imageToRobot(thisSpot.image, theCameraMatrix, theCameraInfo, thisSpot.field) &&
            Transformation::robotToImage(Vector2f(thisSpot.field + thisSpot.field.normalized(theFieldDimensions.fieldLinesWidth).rotateLeft()), theCameraMatrix, theCameraInfo, otherImage))
         {
           float expectedWidth = (otherImage - thisSpot.image).norm();
           //> Point 6: the width is at most maxLineWidthDeviationPx (20) pixels away from w.
           if(getAbsoluteDeviation(static_cast<int>(expectedWidth), region->range.right - region->range.left) <= maxLineWidthDeviationPx &&
               //> Point 5: the field before is at least 4 w long (1.5 w during the calibration) ...
               (before->range.right - before->range.left >= static_cast<int>(expectedWidth * GREEN_AROUND_LINE_RATIO) ||
                   //> ... or it starts at column 0, the left border of the image.
                   (relaxedGreenCheckAtImageBorder && before->range.left == 0)) &&
               //> The same for the field after, with the last column as the border.
               (after->range.right - after->range.left >= static_cast<int>(expectedWidth * GREEN_AROUND_LINE_RATIO) ||
                   (relaxedGreenCheckAtImageBorder && after->range.right == theCameraInfo.width)))
             goto keepHSpot;
         }
         // ... (otherwise the spot is removed again)

A scan line can start later than column 0, because the scan grid cuts it
off at the robot's own body and at the field boundary. Its first region
then does not start at 0, and the border exception does not apply.

**What do the spots look like?** :numref:`bhper-fig-spots` shows them on a
part of the toy image. A vertical scan line crosses the lines that run
across the image, so the dark blue spots follow the halfway line and the flat
parts of the circle. A horizontal scan line crosses the lines that run up
and down, so the light blue spots follow the steep left side of the circle.

The chart on the right is test 6 for the light blue spots. Each dot is one white
region: its width in pixels, and the image row it is in. The line is
:math:`w`, the width that a 50 mm line should have in that row. The chart
shows only the regions that passed, so every dot is inside the band of 20
pixels around :math:`w`. Most dots are to the right of the line, because a
scan line that crosses a field line at a slant sees it wider.

.. figure:: figures/spots.png
   :name: bhper-fig-spots
   :alt: Left, a magnified part of the camera image with the left half of the centre circle and the halfway line. Thin green vertical scan lines cross it. Where a scan line crosses a white line there is a dark blue dot in the middle of the crossing. Short white horizontal bars mark the white pieces of the horizontal scan lines, each with a light blue dot in its middle. The dark blue dots follow the flat parts of the circle and the light blue dots its steep left side. Right, a chart with the image row on the vertical axis and the width of the white region in pixels on the horizontal axis. A blue line shows the expected width, from about 1 pixel near the horizon to 18 pixels at the bottom of the image, inside a pale band of plus and minus 20 pixels. About 35 light blue dots, the measured widths, lie between 3 and 18 pixels, most of them to the right of the line and all inside the band.
   :width: 100%

   Left: the line spots on a part of the toy image. Right: test 6 for
   the light blue spots. Each dot is one white region that passed, so it lies
   inside the pale band around :math:`w`.

**Why is the tolerance so wide?** The source does not say. The figure
suggests one reason: the measured width depends on the angle between the
scan line and the field line, and that is not known yet.

**Two details from the code.** The vertical scan has no width test, and
its border rule is only for the lower neighbour. And if a spot of a
horizontal scan line is above the field boundary, the code stops the whole
horizontal scan, not only this spot. The scan lines go from the bottom of
the image upwards, so everything after that is higher still.

.. [#w] For a horizontal scan line the 50 mm step goes *sideways*, at a
   right angle to the direction from the robot to the spot. For a vertical
   scan line it goes *away from the robot*. So :math:`w` is a width in the
   first case and a height in the second.

Step 7: from spots to lines
---------------------------

*Files:* ``LinePerceptor.cpp``; ``Src/Libs/MathBase/LeastSquares.cpp``.

Now there are some tens of spots. The perceptor must say which spots are
one line. It does this while it walks through the scan lines, one spot
after the other. It keeps a list of *line candidates* and a list of
*circle candidates*. Each new spot goes through four questions, on the
ground (:numref:`bhper-fig-spot-flow`).

.. figure:: figures/spot_flow.png
   :name: bhper-fig-spot-flow
   :alt: Left, a flow chart. It starts at a new spot. Decision 1: at most 150 mm from a circle candidate? Yes: it joins the circle and the circle is fitted again; then, like the no branch, it goes on to decision 2. Decision 2: at most 50 mm from a line candidate with 2 or more spots, and white in between? Yes: it joins the line and the line is fitted again, followed by a small decision, did it join a circle in 1? If yes the spot is finished. If no, a new circle is tried through the spots of this line and kept if its mean error is at most 150 mm, and then the spot is finished. No at decision 2 leads to decision 3: a single spot on the scan line before, in the right direction, and white in between? Yes: the two spots are a line candidate now. No: box 4, it is a new line candidate with one spot. All ends lead to the next spot. Right, five small drawings of white lines on green ground, four of them numbered like the chart. Drawing 1: light blue spots on a white arc, a pale band of 150 mm on each side of the fitted circle, and the cream new spot inside the band. Drawing 2: three dark blue spots on a straight white line with a narrow pale band of 50 mm, the cream new spot further along the line, and an arrow that asks whether it is white in between. An unnumbered drawing beside the new-circle box: four dark blue spots on a gently curved white line with a dashed circle through them. Drawing 3: a mid blue spot on the lower of two scan lines and the cream new spot on the upper one, on the same white line. Drawing 4: the cream new spot alone on a white line.
   :width: 100%

   Left: what the code does with each new spot. Right: the same tests as
   drawings. Cream is the new spot and the allowed distance, light blue a
   circle candidate, dark blue a line candidate, mid blue a candidate
   with one spot.

A spot that joins a circle in question 1 still goes on to question 2, so
it also ends up in a line candidate.

**Where does it start?** With two empty lists. So for the first spots the
answer to question 1 is always no: there is no circle candidate to be near.
The horizontal scan lines are taken from the bottom of the image upwards,
and :numref:`bhper-fig-spot-start` shows the first four. On scan line 1 the
questions are skipped, and each spot becomes a new line candidate with one
spot (box 4). When scan line 2 begins, each candidate has one spot, so
questions 1 and 2 say no and question 3 can make a pair. On scan line 3 a
spot can join such a pair in question 2, and there the first circle
candidate is made. From scan line 4 on, question 1 has something to test.

.. figure:: figures/spot_start.png
   :name: bhper-fig-spot-start
   :alt: Four drawings of the same white curved line on green ground, crossed by four horizontal scan lines that are numbered from the bottom. Drawing 1, scan line 1: the cream new spot, a new candidate with one spot. Drawing 2, scan line 2: a mid blue spot on scan line 1 and the cream new spot on scan line 2, with a dashed dark blue line through both. Drawing 3, scan line 3: two dark blue spots and the cream new spot, a dashed dark blue line fitted to the three, and a dashed mid blue circle through them that follows the white line. Drawing 4, scan line 4: three light blue spots on the dashed circle, a pale band around the circle, and the cream new spot inside the band.
   :width: 100%

   The first four scan lines of one image. The thick light blue line is the
   scan line of the new spot (cream). The lists fill up in the order box 4,
   question 3, question 2, question 1.

The vertical scan lines come after the horizontal ones, from left to right.
They start again with an empty list of line candidates, but they keep the
circle candidates of the horizontal scan.

**Where do circle candidates come from?** For each image both lists start
empty. A circle candidate is made in one place only, the box "try a
new circle" in :numref:`bhper-fig-spot-flow`. When a spot joins a line
candidate and no circle took it in question 1, the code fits a circle
through the spots of that line and the new spot. If the spots are at most
150 mm from this circle on average, the circle is a new circle candidate.
So each circle candidate begins as a copy of the spots of one line
candidate, at least three. Later spots join it through question 1.

**How does the code know whether the spots are a circle or a line?** In
this step it does not know yet. A spot can be in a line candidate and in a
circle candidate at the same time. And the test for a new circle is weak:
a very large circle also fits spots that lie almost on a straight line.
The decision comes in Step 8. There the robot uses what it knows about the
real centre circle: its radius is 1475 mm. A candidate with another
radius, with fewer than 10 spots, or with spots on only a short piece of
the ring is thrown away. The best one that is left is then checked in the
image.

**The code.** The four questions are one block inside the loop over the spots. The vertical scan has the same block.

.. code-block:: cpp
   :caption: LinePerceptor.cpp, scanHorizontalScanLines (line 175)

   bool circleFitted = false, lineFitted = false;
   for(CircleCandidate& candidate : circleCandidates)
   {
     if(candidate.getDistance(thisSpot.field) <= maxCircleFittingError)
     {
       candidate.addSpot(thisSpot.field);
       circleFitted = true;
       break;
     }
   }
   for(Candidate& candidate : candidates)
   {
     if(candidate.spots.size() > 1 &&
        candidate.getDistance(thisSpot.field) <= maxLineFittingError &&
        isSegmentValid(thisSpot, *candidate.spots.back(), candidate))
     {
       if(!circleFitted)
       {
         circleCandidates.emplace_back(candidate, thisSpot.field);
         if(circleCandidates.back().calculateError() > maxCircleFittingError)
           circleCandidates.pop_back();
         else
         {
           // ...
           circleFitted = true;
         }
       }
       if(!lineFitted)
       {
         thisSpot.candidate = candidate.spots.front()->candidate;
         candidate.spots.emplace_back(&thisSpot);
         candidate.fitLine();
         // ...
         lineFitted = true;
       }
     }
   }
   // ...
   for(const Spot& spot : spotsH[scanLineId - 1])
   {
     Candidate& candidate = candidates[spot.candidate];
     if(candidate.spots.size() == 1 &&
        getAbsoluteDeviation(spot.image.x(), thisSpot.image.x()) < getAbsoluteDeviation(spot.image.y(), thisSpot.image.y()) &&
        isSegmentValid(thisSpot, spot, candidate))
     {
       thisSpot.candidate = candidate.spots.front()->candidate;
       candidate.spots.emplace_back(&thisSpot);
       candidate.fitLine();
       goto hEndAdjacentSearch;
     }
   }
   // ...
   thisSpot.candidate = static_cast<unsigned int>(candidates.size());
   candidates.emplace_back(&thisSpot);

- The first loop is question 1. ``getDistance`` of a circle candidate is :math:`\big|\,\lVert c - p \rVert - r\,\big|`, and ``addSpot`` fits the circle again. ``break``: a spot joins one circle at most.
- The second loop is question 2. ``getDistance`` of a line candidate is :math:`|n \cdot p - c|`. ``isSegmentValid`` is the white check between this spot and the last spot of the candidate.
- Inside it, ``circleCandidates.emplace_back(candidate, thisSpot.field)`` builds a new circle from the spots of the line and the new spot. ``pop_back()`` throws it away at once if the spots do not lie on it.
- The third loop is question 3. ``spotsH[scanLineId - 1]`` are the spots of the scan line below. The comparison of the two ``getAbsoluteDeviation`` calls says: the two spots must be more above each other than beside each other, because a horizontal scan looks for lines that run up the image.
- The last two lines are question 4.

.. figure:: figures/fitting.png
   :name: bhper-fig-fitting
   :alt: Four top views of the same piece of ground. In the first, after 25 spots, most spots are still pale. A few coloured spots at the left form two short groups, each with a short fitted line, and a large dashed white circle that is much too big passes through the picture. In the second, after 62 spots, a long dark blue group follows the halfway line, several short groups in other shades follow parts of a ring, and a dashed white circle with a cross at its centre fits the ring. In the third, after all 125 spots, the dark blue group runs through the whole picture and seven short coloured groups cover the ring all the way round. The fourth, named result, shows only a thick white circle with a cross at the centre and one thick light blue line through it.
   :width: 100%

   The clustering of the toy, on the ground, after 25, 62 and all 125
   spots of the vertical scan lines. Each colour is one line candidate
   with its fitted line. The dashed circle is the largest circle
   candidate.

The first circle in :numref:`bhper-fig-fitting` is a bad guess from a few
spots. Pieces of the circle are first found as short "lines". The result
panel shows what remains after Steps 8 and 9.

**How is a line stored, and why in this way?** Look at what the code does
with a line candidate. Again and again it asks one thing: how far is this
new spot from the line? This is question 2. So the line should be stored
in a form that makes this distance cheap. The form must also work for a
line in any direction, because the robot sees the lines from all sides.
:numref:`bhper-fig-line-ways` compares three forms for one line that lies
almost across in front of the robot.

- **Two points of the line.** This works for every direction. But the
  distance of a spot takes more steps, and the fit does not give two
  points.
- **The school form** :math:`y = ax + b`. For this line the two numbers
  are extreme: :math:`a = -14`, and :math:`b` says that the line meets the
  :math:`y` axis 37 m to the left of the robot. For a line that lies
  exactly across, :math:`a` would be infinite, so the line could not be
  stored at all.
- **A direction and a number**, :math:`n` and :math:`c`. :math:`n` is an
  arrow of length 1 that stands at a right angle to the line, and
  :math:`c` says how far the line is from the robot in the direction
  :math:`n`. This works the same for every direction, the distance of a
  spot is one product and one subtraction, and :math:`n` and :math:`c` are
  what the fit below gives directly.

.. figure:: figures/line_ways.png
   :name: bhper-fig-line-ways
   :alt: Three views of the ground from above, each with the robot at the bottom and the same white line that lies almost across in front of it. Left, two points: the points A and B are marked on the line, and a cream spot behind the line has a short mark down to the line; the text below says, distance: more steps. Middle, y = ax + b: the axes x (forward) and y (left) are drawn at the robot, and a light blue arrow along the line points out of the picture with the label b: 37 m to the left; the text below says a = minus 14, b = 37 m. Right, n and c: a short light blue arrow n at the robot points at a right angle to the line, a double arrow from the robot to the line is labelled c = 2600 mm, and the same cream spot is drawn; the text below says, distance: n times p minus c.
   :width: 100%

   Three forms for the same line. The cream spot is a new spot whose
   distance from the line is asked for. B-Human uses the form on the
   right.

In the code a line candidate holds ``n0``, ``d`` (our :math:`n` and
:math:`c`) and the list of its spots. The distance of a spot works like
this (:numref:`bhper-fig-line-store`). For a point :math:`p`, the product
:math:`n \cdot p` says how far :math:`p` is in the direction :math:`n`. All
points of the line give the same number, :math:`c`. For any other point,
:math:`|n \cdot p - c|` is its distance from the line, and this is what
question 2 compares with 50 mm.

.. figure:: figures/line_store.png
   :name: bhper-fig-line-store
   :alt: The ground from above, with the robot at the bottom and a white line across. A short light blue arrow n starts at the robot and points at a right angle towards the line. A point on the line is marked with n times p equal to c. A cream spot p lies behind the line. A double arrow from the robot along n up to the height of the spot is labelled n times p = 2520, a shorter one up to the line is labelled c = 2100, and the thick piece between the spot and the line is labelled n times p minus c = 420 mm.
   :width: 55%

   The distance of a spot :math:`p` from a stored line: the difference
   between :math:`n \cdot p` and :math:`c`.

**The line fit.** The fit must find :math:`n` and :math:`c` for the spots
:math:`p_1, \dots, p_k` of a candidate. The line goes through the mean
:math:`\bar p` of the spots, so only its direction is open.

**What is M, in plain words?** The spots of a line are a long, thin cloud.
The fitter wants to know in which direction the cloud is thin, because
this direction is :math:`n`. So it needs a way to measure how wide the
cloud is in a direction. :math:`M` is this measuring tool. It is a small
table of 2 by 2 numbers that is made once from the spots. Give it a
direction, and it gives back one number: large if the cloud is wide in
this direction, small if it is narrow.

Think of a ruler that lies in the direction you ask about
(:numref:`bhper-fig-width-ruler`). Each spot drops straight onto the
ruler. Along the cloud the marks on the ruler are far apart, and the number
is large. Across the cloud the marks are close together, and the number is
small. The fit looks for the direction with the smallest number, and this
direction is :math:`n`. The line itself runs at a right angle to
:math:`n`, through the mean. It is the light blue band in the figure, and it runs
along the cloud, like the ruler on the left.

.. figure:: figures/width_ruler.png
   :name: bhper-fig-width-ruler
   :alt: The same slanted cloud of nine cream spots three times, each time with a ruler in another direction and a blue arrow that shows this direction. A dashed line drops from each spot onto the ruler, and a thick blue bar marks the part of the ruler that the marks cover. A light blue band through the cloud, the same in all three views, is the fitted line. Left, the ruler lies along the cloud and along the line: the bar is long and M says 1.10. Middle, the ruler lies in between: the bar is shorter and M says 0.63. Right, the ruler lies across the cloud, at a right angle to the line: the bar is short and M says 0.05, the smallest number, so this direction is n.
   :width: 100%

   One toy cloud of spots and a ruler in three directions. The blue bar
   is the width of the cloud along the ruler, and the number is what
   :math:`M` gives for it, in square metres. The light blue band is the
   fitted line.

Now the same in formulas. :math:`M` is called the scatter matrix:

.. math::
   :label: bhper-tls

   M = \sum_i (p_i - \bar p)(p_i - \bar p)^\top,
   \qquad
   n = \text{eigenvector of } M \text{ with the smaller eigenvalue},
   \qquad
   c = n \cdot \bar p .

**Why can this formula do the measuring with the ruler?** Three small
steps show it.

*One spot.* Think of the ruler as a number line. It lies through the mean,
the mean is at 0, and the numbers grow in the direction
:math:`u = (u_x, u_y)`, an arrow of length 1. Dropping a point straight
onto the ruler turns its place on the ground into one number, the place of
its mark.

Dropping has one simple property: steps add up. Each step on the ground
moves the mark by a fixed amount, and it does not matter where the step
starts. So it is enough to know what one step of length 1 does
(:numref:`bhper-fig-ruler-steps`).

- One step in :math:`x` moves the mark by :math:`u_x`. Why? The step and
  :math:`u` both have length 1, so the picture is symmetric. Dropping the
  step onto :math:`u` gives the same length as dropping :math:`u` onto the
  :math:`x` axis, and that is just the :math:`x` part of :math:`u`.
- One step in :math:`y` moves the mark by :math:`u_y`, for the same
  reason.

The arrow from the mean to spot :math:`i` is :math:`\Delta x_i` steps in
:math:`x` and :math:`\Delta y_i` steps in :math:`y`:
:math:`p_i - \bar p = (\Delta x_i, \Delta y_i)`. So its mark is at

.. math::

   s_i = u_x \Delta x_i + u_y \Delta y_i .

In the figure :math:`u = (0.6, 0.8)` and the spot is 3 steps in :math:`x`
and 2 steps in :math:`y` away from the mean, so its mark is at
:math:`3 \cdot 0.6 + 2 \cdot 0.8 = 3.4`. This is the product
:math:`u \cdot (p_i - \bar p)`, the same kind of product as
:math:`n \cdot p` above [#dot]_.

.. figure:: figures/ruler_steps.png
   :name: bhper-fig-ruler-steps
   :alt: Three drawings on a black ground with a blue grid of steps of length 1; x points up and y to the left. A white number line runs slanted through the mean, with the numbers 0 at the mean and 1 at the tip of the yellow arrow u. Left: one green step of length 1 in x; a dashed line drops from its tip onto the number line at 0.6. A second dashed line drops from the tip of u onto the x axis, also at 0.6. Middle: the same for one red step in y, which lands at 0.8 on the number line, and u dropped onto the y axis also gives 0.8. Right: the number line with the numbers 0 to 4, a walk of three green steps in x and two red steps in y from the mean to a yellow spot, a dashed drop after each step, three green bars of length 0.6 and two red bars of length 0.8 along the number line, and the mark of the spot at 3.4 in yellow.
   :width: 100%

   The ruler as a number line with :math:`u = (0.6, 0.8)` (yellow). One
   step in :math:`x` (green) moves the mark by 0.6, one step in :math:`y`
   (red) by 0.8. A spot 3 steps in :math:`x` and 2 in :math:`y` from the
   mean has its mark at 3.4.

*All spots.* The number of the ruler is the sum of the squares
:math:`s_i^2` over all spots. The squares make every term positive, so
marks on the two sides of the mean do not cancel.

*Multiply out.* The square of :math:`s_i` has three terms, and the sum
over all spots is

.. math::

   \sum_i s_i^2 \;=\; u_x^2 \sum_i \Delta x_i^2 \;+\; 2\, u_x u_y \sum_i \Delta x_i \Delta y_i \;+\; u_y^2 \sum_i \Delta y_i^2 .

Look at the right side. The spots are only inside the three sums, and the
three sums do not depend on the ruler. The direction of the ruler is only
in the factors in front. So the fitter adds up the three sums once. After
that it gets the number for any ruler from them and does not need the
spots again. :math:`M` is the table that holds these three sums:

.. math::

   M = \begin{pmatrix} \sum \Delta x_i^2 & \sum \Delta x_i \Delta y_i \\ \sum \Delta x_i \Delta y_i & \sum \Delta y_i^2 \end{pmatrix},
   \qquad
   \sum_i s_i^2 = u^\top M u .

The two formulas with :math:`M` are only short ways to write this.
:math:`\sum_i (p_i - \bar p)(p_i - \bar p)^\top` in :eq:`bhper-tls` says
"make the three sums", and :math:`u^\top M u` says "put the direction in
front of them, as in the line above". In the code the three sums are
``var.x()``, ``covXY`` and ``var.y()``.

**A check with numbers.** For the cloud in :numref:`bhper-fig-width-ruler`
the three sums are 0.40, 0.49 and 0.76 square metres. The ruler on the left
has :math:`u = (0.57, 0.82)`. Then
:math:`0.57^2 \cdot 0.40 + 2 \cdot 0.57 \cdot 0.82 \cdot 0.49 + 0.82^2 \cdot 0.76 = 0.13 + 0.46 + 0.51 = 1.10`,
the number in the figure.

**What do the three sums say?** A ruler along :math:`x` has
:math:`u = (1, 0)`, so its number is :math:`\sum \Delta x^2` alone: the
width of the cloud in :math:`x`. In the same way :math:`\sum \Delta y^2` is
the width in :math:`y`. :math:`\sum \Delta x \Delta y` says whether the
cloud is slanted. It is positive when spots with a larger :math:`x` also
have a larger :math:`y`, negative when they have a smaller :math:`y`, and
zero when the cloud lies along an axis
(:numref:`bhper-fig-scatter-matrix`).

.. figure:: figures/scatter_matrix.png
   :name: bhper-fig-scatter-matrix
   :alt: Three clouds of cream spots with a cross at their mean; x points up and y to the left. Below each cloud its matrix M is written. First view, a cloud that is long in x: the top left entry is large, the bottom right entry is small, the other two are zero. Second view, a cloud that is long in y: the bottom right entry is large, the top left entry is small, the other two are zero. Third view, a slanted cloud: the top left and bottom right entries are equal and the other two are almost as large.
   :width: 90%

   Three toy clouds with their :math:`M`, in square metres. Dark blue is
   the sum for :math:`x`, lighter blue the sum for :math:`y`, black the
   mixed sum.

**And the eigenvectors?** Every table of this kind has two special
directions, at a right angle to each other: the one with the largest
number and the one with the smallest. These are its eigenvectors, and the
two numbers are its eigenvalues. For the spots they are the long and the
thin direction of the cloud, the rulers on the left and on the right in
:numref:`bhper-fig-width-ruler`, and 1.10 and 0.05 are the eigenvalues.
The fit takes the thin direction as :math:`n`. Then the sum of the squared
distances of the spots from the line is as small as it can be.

**Why not the usual fit?** The usual fit of :math:`y = a x + b` makes only
the :math:`y` distances small. This goes wrong for a line that runs along
the :math:`y` axis, and that is a line that lies across in front of the
robot, such as a goal line seen from the front. Then :math:`a` would have
to be infinite, and for a line that is close to this the fit turns away
from the spots (:numref:`bhper-fig-line-fit`). The fit of
:eq:`bhper-tls` measures at a right angle to the line, so it works the same
for every direction. Its name is *total* least squares.

.. figure:: figures/line_fit.png
   :name: bhper-fig-line-fit
   :alt: Two drawings with the same eight cream spots of a line that lies almost across in front of the robot; x points up and y to the left. Left: the dashed dark blue fitted line runs along the spots, and a short mark goes from each spot to the line at a right angle. Right: the dashed lighter blue line of the fit y = ax + b runs steeply through the cloud and not along it, and a long mark goes from each spot to that line in the y direction.
   :width: 80%

   The same toy spots, with a large scatter, fitted in two ways. Left: the
   fit of B-Human. Right: the usual fit, which makes only the :math:`y`
   distances small.

**The code of the fit.**

.. code-block:: cpp
   :caption: Src/Libs/MathBase/LeastSquares.cpp, LineFitter::fit (line 15)

   const auto sum = this->sum.col(0);   // (sum(x), sum(y))
   const auto sum2 = this->sum.col(1);  // (sum(x^2), sum(y^2))
   const float sumXY = this->sum(0, 2); // sum(xy)
   const float nInv = 1.f / static_cast<float>(count);

   // Calculate mean, variance and covariance
   const Vector2f mean(sum * nInv);
   const Vector2f var(sum2 - nInv * sum.cwiseProduct(sum)); // (var_x * count, var_y * count)
   const float covXY = sumXY - nInv * sum.x() * sum.y();    // cov_xy * count

   // Calculate the eigen decomposition of the covariance matrix
   const Eigen::SelfAdjointEigenSolver<Matrix2f> solver(Eigen::SelfAdjointEigenSolver<Matrix2f>().computeDirect((Matrix2f() << var.x(), covXY, covXY, var.y()).finished()));
   // ...
   const auto& eigenValues = solver.eigenvalues();

   // n0 is the eigenvector with the smaller eigenvalue
   n0 = solver.eigenvectors().col(eigenValues[0] < eigenValues[1] ? 0 : 1);
   d = n0.dot(mean);

- The fitter does not store the spots. It stores five sums: of :math:`x`, :math:`y`, :math:`x^2`, :math:`y^2` and :math:`xy`. Adding a spot only adds to these sums, so a fit costs the same for 4 spots and for 40.
- ``var`` and ``covXY`` are the entries of the scatter matrix :math:`M` of :eq:`bhper-tls`, built from the sums with the identity :math:`\sum (x - \bar x)^2 = \sum x^2 - \tfrac1k (\sum x)^2`.
- ``computeDirect`` solves the :math:`2 \times 2` eigenproblem with a closed formula.
- ``n0`` and ``d`` are the :math:`n` and :math:`c` of the text.

**The white check.** Two spots are joined only if the image between them
is white. The code walks along the straight image segment between them in
steps of at most 20 pixels. Each sampled pixel is projected to the ground,
two reference points are taken 100 mm to both sides of the line (up to 150
mm for far points) and projected back into the image, and the pixel is
tested with :eq:`bhper-white` against the mean of the two references. At
most a quarter of the samples may fail.

**Why this test?** Without it, two spots on two different lines could be
joined if they are close on the ground. And the reference "100 mm beside
the line, on the ground" is always carpet, at any distance and from any
view. A reference that is "5 pixels beside the line in the image" would be
carpet near the robot and another line far away.

**From a candidate to a line.** A candidate becomes a line if it has at
least 4 spots and its first and last spot are at least 150 mm apart. Then
two more functions work on its ends:

- ``extendLines`` walks from both ends outwards in steps of 2 pixels as
  long as the image is white, so the line also covers the piece between
  the last spot and the true end.
- ``trimLine`` walks from both ends inwards and measures the width of the
  white across the line. If it is wider than 100 mm on the ground (2 times
  the line width), this piece is cut off. The header says that this is for
  "lines extended by robots".

The line that is given out is the segment between the first and the last
point. The fitted line :math:`(n, c)` is only used to decide which spots
belong together.

**What the toy leaves out.** The toy has the incremental clustering, both
fits and a simple white check (a fixed brightness limit, not
:eq:`bhper-white`). It has no jumps over short regions, no robots or
balls, no ``extendLines`` and no ``trimLine``, and it does not merge the
lines of the two scan directions.

Step 8: the centre circle
-------------------------

*File:* ``LinePerceptor.cpp``, function ``update(CirclePercept&)``.

**The circle fit.** The fitter must find a centre and a radius for the
spots of a circle candidate. It uses a closed formula. With
:math:`u_i = p_i - \bar p`, the arrow from the mean to spot :math:`i`:

.. math::
   :label: bhper-circle

   m = \tfrac12\, M^{-1} \sum_i u_i \,\lVert u_i \rVert^2,
   \qquad
   \text{centre} = \bar p + m,
   \qquad
   r = \sqrt{\lVert m \rVert^2 + \tfrac{1}{k} \operatorname{tr} M } .

:math:`M` is the scatter matrix of :eq:`bhper-tls` and
:math:`\operatorname{tr} M` is the sum of its diagonal. :math:`m` is the
arrow from the mean to the centre.

**What is the idea?** Think of points that are exactly
on a circle. Take two of them and join them with a straight piece, a
chord. The centre is equally far from both points, so it lies on the line
that cuts the chord in the middle at a right angle, the bisector. The
bisectors of all chords meet in the centre
(:numref:`bhper-fig-circle-fit`, left). Real spots are not exactly on a
circle, so their bisectors do not meet in one point (middle). The formula
takes the centre that fits all spots best.

.. figure:: figures/circle_fit.png
   :name: bhper-fig-circle-fit
   :alt: Three drawings with cream spots on the lower part of a circle. Left: four spots exactly on a dashed circle, the three chords between neighbours, and the three blue bisectors of the chords, which all meet in the cross at the centre. Middle: nine scattered spots, four chords and their four bisectors, which cross each other in several points near the cross of the best centre. Right: the same nine spots with a thin line from the centre to each spot, the fitted dashed circle, and a thick blue line from the centre to the circle labelled r.
   :width: 100%

   Left: for points exactly on a circle, the bisectors of the chords meet
   in the centre. Middle: for scattered toy spots they do not, and the fit
   takes the best centre. Right: the radius is the mean distance to the
   spots.

**How does the formula find the best centre, step by step?** Take four
spots as an example (:numref:`bhper-fig-circle-steps`).

1. *Arrows from the mean.* Compute the mean of the spots, and for each spot
   the arrow :math:`u_i` from the mean to the spot. In the example the
   arrows are :math:`(-2, 3)`, :math:`(-2, -3)`, :math:`(2, 5)` and
   :math:`(2, -5)`. Arrows from a mean always add up to zero.

2. *Squared lengths.* Compute :math:`\lVert u_i \rVert^2` for each arrow:
   13, 13, 29, 29. For spots on a circle these numbers follow a rule. Each
   step in the direction of the centre raises the squared length by the
   same amount, twice the distance from the mean to the centre. A step
   sideways changes nothing. As a formula:
   :math:`\lVert u_i \rVert^2 = 2\, u_i \cdot m + \text{a constant}`.
   So the squared lengths tell where the centre is. Here the two spots at
   :math:`x = -2` have 13 and the two spots at :math:`x = 2` have 29. Four
   steps in :math:`x` raise the squared length by 16, that is 4 for each
   step. So the centre is 2 away from the mean, in the direction of
   :math:`x`.

3. *The weighted sum.* The formula reads this rise from all spots at once.
   It multiplies each arrow by its squared length and adds them up:
   :math:`13 \cdot (-2, 3) + 13 \cdot (-2, -3) + 29 \cdot (2, 5) +
   29 \cdot (2, -5) = (64, 0)`. Without the weights the sum is zero. With
   them the long arrows win, and the long arrows belong to the spots on the
   side of the centre. So the sum points towards the centre.

4. *Divide by the spread.* The sum is not a distance yet: it is larger
   when the spots lie farther apart. The matrix :math:`M` holds how far
   they lie apart. Here :math:`\sum \Delta x^2 = 16`,
   :math:`\sum \Delta y^2 = 68` and :math:`\sum \Delta x \Delta y = 0`.
   So :math:`M^{-1}` divides the :math:`x` part of the sum by 16 and the
   :math:`y` part by 68. This gives :math:`(4, 0)`, the rise for each step
   from step 2. Half of it is the arrow to the centre:
   :math:`m = (2, 0)`, and the centre is :math:`\bar p + m`.

.. figure:: figures/circle_steps.png
   :name: bhper-fig-circle-steps
   :alt: Four drawings on a grid; x points up and y to the left, and the mean of four spots is at the crossing of the axes. 1, arrows from the mean: four arrows to the spots, named (2, 5), (2, -5), (-2, 3) and (-2, -3). 2, squared lengths: the two long arrows that point up have the number 29, the two short arrows that point down have 13, and an arrow at the side that points up over four steps says plus 16. 3, weighted sum: the long arrows are marked times 29 and the short ones, drawn much shorter, times 13; a thick arrow from the mean points straight up, named sum (64, 0). 4, centre: a thick arrow m = (2, 0) from the mean two steps up to the centre, a dashed circle around the centre that goes through all four spots, and a line from the centre to one spot named r = 5.
   :width: 100%

   The circle fit for four spots. 1: arrows from the mean. 2: their squared
   lengths rise by 16 over four steps in :math:`x`. 3: each arrow times its
   squared length; the sum points to the centre. 4: the arrow :math:`m` to
   the centre.

**What changes for real spots?** Real spots are not exactly on a circle,
so the squared lengths do not rise by exactly the same amount for each
step. Steps 3 and 4 then give the even rise that fits all squared lengths
best, in the sense of least squares. Half of this rise is the best centre.

**And the radius?** :math:`\lVert m \rVert^2 + \tfrac1k \operatorname{tr} M`
is the mean of the squared distances from the centre to the spots. So
:math:`r` is an average of these distances
(:numref:`bhper-fig-circle-fit`, right). In the example it is
:math:`4 + (16 + 68) / 4 = 25`, so :math:`r = 5`.

**Why is this called an algebraic fit?** The true distance of a spot from
the circle is :math:`\lVert u_i - m \rVert - r`. The rule of step 2 is the
equation :math:`\lVert u_i - m \rVert^2 = r^2`, multiplied out, so the fit
works with
:math:`\lVert u_i - m \rVert^2 - r^2` instead [#alg]_. For a spot near the
circle this is about :math:`2r` times the true distance, so the result is
almost the same. But without the square root the equations are linear and
need no iteration. That matters because the circle is fitted again for
every new spot.

**The code of the fit.**

.. code-block:: cpp
   :caption: Src/Libs/MathBase/LeastSquares.cpp, CircleFitter::fit (line 43)

   const float divisor = 2.f * (var.x() * var.y() - sqr(covXY));
   if(Approx::isZero(divisor))
     return false;

   const float coeff1 = 2.f * nInv * sum.squaredNorm();
   const float coeff2 = -2.f * sumXY;
   const Matrix2f m1((Matrix2f() <<
                      (coeff1 - 3.f * sum2.x() - sum2.y()), coeff2,
                      coeff2, (coeff1 - 3.f * sum2.y() - sum2.x())
                     ).finished());

   const Matrix2f m2((Matrix2f() <<
                      var.y(), -covXY,
                      -covXY, var.x()
                     ).finished());

   const Vector2f c(m2 * ((sum3 + m1 * mean) / divisor));

   center = c + mean;
   radius = std::sqrt(c.squaredNorm() + nInv * var.sum());

- The lines before this excerpt are the same as in the line fitter, with two more sums: ``sum3`` holds :math:`\sum x (x^2 + y^2)` and :math:`\sum y (x^2 + y^2)`.
- ``divisor`` is twice the determinant of :math:`M`. If it is zero the spots are on one straight line, and there is no circle.
- ``m2 / divisor`` is :math:`\tfrac12 M^{-1}`, written out for a :math:`2 \times 2` matrix.
- ``sum3 + m1 * mean`` is the sum :math:`\sum_i u_i \lVert u_i \rVert^2` of :eq:`bhper-circle`. The code gets it from the sums of the uncentred points; ``m1`` holds the correction terms for moving the origin to the mean. I checked with numbers that the two are equal.
- The last two lines are the centre and the radius of :eq:`bhper-circle`.

**Which candidate is the circle?** After both scans the perceptor goes
through the circle candidates. A candidate can be the centre circle if

- it has at least 10 spots,
- the spots cover more than 45° of the circle, as seen from its centre,
- its radius is between 1325 mm and 1625 mm: the real circle has a radius
  of 1475 mm, and the fitted radius may differ from that by at most
  150 mm, and
- the mean distance of the spots from the circle is at most 150 mm.

Of these the one with the most spots is taken. Then it is checked in the
image, in three ways.

1. ``correctCircle``: 72 points are placed on the fitted circle, one every
   5°, and projected into the image. Near each of them the code searches
   for the white line, finds its inner and its outer edge, projects both
   to the ground and takes the middle. These better points replace the
   spots, and the circle is fitted once more. It must still pass the
   radius and error tests.
2. ``isCircleWhite``: of the 72 points that are in the image, at least
   60 % must be white.
3. ``isCircleNotALine``: the spots must bend. Their largest distance from
   the straight segment between the first and the last spot must be at
   least 150 mm, and a circle must fit them better than a straight line.

**The code.**

.. code-block:: cpp
   :caption: LinePerceptor.cpp, update(CirclePercept&) (line 55)

   for(CircleCandidate& candidate : circleCandidates)
   {
     candidate.removeSpotsCloseToCenter(minSquaredSpotToCircleCenterDistance);

     if(candidate.fieldSpots.size() >= minSpotsOnCircle &&
        candidate.circlePartInImage() > minCircleAngleBetweenSpots &&
        getAbsoluteDeviation(candidate.radius, theFieldDimensions.centerCircleRadius) <= maxCircleRadiusDeviation &&
        candidate.calculateError() <= maxCircleFittingError)
     {
       if(candidate.fieldSpots.size() > bestCandidateSpots)
       {
         checkCandidate = true;
         bestCandidateSpots = candidate.fieldSpots.size();
         bestCandidate = candidate;
       }
     }
   }

   // time intensive checks
   float lineError;
   if(checkCandidate && correctCircle(bestCandidate) &&
      isCircleWhite(bestCandidate.center, bestCandidate.radius))
   {
     const bool accept = isCircleNotALine(bestCandidate, lineError);
     // ...
     if(accept)
     {
       circlePercept.pos = bestCandidate.center;
       circlePercept.wasSeen = true;
       markLinesOnCircle(bestCandidate.center);
       const Vector2f virtualPosForCovariance(bestCandidate.getAverageDistanceToFieldSpots(), 0.f);
       circlePercept.cov = theMeasurementCovariance.computeForRelativePosition(virtualPosForCovariance);
       return;
     }

- The ``if`` with four conditions is the list of four tests: 10 spots, 45°, radius, error.
- ``removeSpotsCloseToCenter`` drops spots that are nearer than 200 mm to the centre of the candidate.
- The comment "time intensive checks" explains the order. The cheap tests on the ground run for every candidate. The tests that read the image run once, for the best one. ``&&`` stops at the first test that fails.
- ``virtualPosForCovariance`` is a point straight ahead, ``(distance, 0)``. The covariance of the circle is the covariance of that point.

.. figure:: figures/circle_check.png
   :name: bhper-fig-circlecheck
   :alt: Two synthetic camera images. In the left one, a ring of 72 cream dots lies exactly on the white centre circle; a text in the image says that 72 of 72 points are white. In the right one, the robot looks at a penalty area with only straight lines. A ring of dots is drawn on the grass next to a corner of the lines; most dots are dark blue and lie on green carpet, and a few are cream where the ring crosses a line. The text says that 11 of 53 points are white, 21 percent.
   :width: 100%

   The check in the image, in the toy. Left: the circle candidate of
   :numref:`bhper-fig-fitting`; every test point is on white. Right: a
   circle that the clustering fitted to spots of two straight lines at a
   corner; only 21 % of its points are white.

The candidate on the right has a radius of 1054 mm, so in B-Human the
radius test already removes it. The figure shows what the white test
would see.

When a circle is accepted, its centre is the ``CirclePercept``. Its
covariance is the one of a point straight ahead at the typical distance of
its spots (the root of their mean squared distance). In the toy run the
fitted centre is 25 mm from the true centre, and the radius is 1459 mm.

All lines whose spots all lie on this circle (within 150 mm of the nominal
radius) get the mark ``belongsToCircle``. They are the short "lines" of
:numref:`bhper-fig-fitting`.

**Why is the circle worth so much work?** There is only one on the field,
and it is at a known place. One sight of it gives the robot's distance and
direction to the centre of the field. No single line can do that.

.. [#dot] This way to see the product, as a number line with the two unit
   steps dropped onto it, is from the lesson "Dot products and duality"
   (chapter 9 of *Essence of linear algebra*) by 3Blue1Brown,
   https://www.3blue1brown.com/lessons/dot-products.

.. [#alg] A circle with centre :math:`a` and radius :math:`r` is
   :math:`\lVert p \rVert^2 - 2 a \cdot p + (\lVert a \rVert^2 - r^2) = 0`.
   This expression is linear in :math:`a` and in the last bracket. The fit
   makes the sum of its squares over all spots small.

Step 9: clean up the lines
--------------------------

*File:* ``Src/Modules/Perception/FieldPerceptors/FieldLinesProvider.cpp``.

``FieldLinesProvider`` makes the list of lines that the self-localisation
gets. It removes three kinds of lines (:numref:`bhper-fig-field-lines`):

1. lines with the mark ``belongsToCircle``,
2. lines that pass the centre of the circle at about one radius (the
   distance differs from 1475 mm by less than 200 mm). These are straight
   pieces on the circle that did not get the mark. The circle of the last
   frame is also used, moved by the odometry, if that frame is at most
   30 ms old,
3. very short lines, because the pattern of a ball can look like a piece
   of line. No ball has to be seen for this. The provider computes how big
   a ball would be in the image at the place of the line. A line that
   points away from the robot is removed if it is shorter in the image
   than 2.5 times the radius of that ball.

.. figure:: figures/field_lines.png
   :name: bhper-fig-field-lines
   :alt: Two crops of real camera images. Left: green turf with the white centre circle, seen flat from the side, the white halfway line through it and a ball on the centre. A thin dark blue line lies on the halfway line. Three cream-coloured straight pieces with the number 1 lie along the near part of the circle, and one more with the number 2 lies on the far part. Right: a ball with white, blue and red patches next to a field line. A short cream-coloured piece with the number 3 lies on a white patch of the ball. A white bar next to the ball, named limit, is clearly longer than that piece.
   :width: 100%

   The lines that are removed (cream), drawn on real camera images. 1 and
   2: straight pieces on the centre circle. 3: a short piece on the white
   of a ball; the bar is the limit. The halfway line (blue) stays.

**Does the direction of the line matter?** Yes. In the code the square of
the limit is multiplied by :math:`|\cos \theta|`, where :math:`\theta` is
the direction of the line on the ground. For a line that points away from
the robot this factor is 1. For a line that runs across it is 0, so such a
line is never removed by this test.

Each line that stays gets its length, its direction and a covariance.

**Where on the line is the covariance computed?** At a point between the
centre of the segment and the point of the segment that is nearest to the
robot (:numref:`bhper-fig-line-cov-point`):

.. math::

   \text{used} = 0.4 \cdot \text{centre} + 0.6 \cdot \text{nearest} .

The nearer part of a line is measured better than the far part: in the
view from above, the image gets coarse far away, because one pixel covers
more ground there. The weights of 0.4 and 0.6 say that the near part
counts more. The lines are sorted, the longest first.

.. figure:: figures/line_cov_point.png
   :name: bhper-fig-line-cov-point
   :alt: Left, a real camera image of green turf with two white field lines that meet at a right angle. A thin dark blue line lies on the line that runs across the image, with three dots on it: nearest, a larger light blue dot named used, and centre. Right, the same image seen from above, with the robot as a dark mark at the bottom. A dashed line goes from the robot to the dot nearest and meets the blue line at a right angle. The dot nearest has the weight 0.6, the dot centre, farther right, has the weight 0.4, and the larger dot used lies between them, closer to nearest. Far from the robot the picture is coarse.
   :width: 100%

   The point for the covariance on a real image, and the same image seen
   from above. *Nearest* is where the line is closest to the robot,
   *centre* is the middle of the segment, *used* is the mix of the two.

**The code.** These lines fill one line of the output.

.. code-block:: cpp
   :caption: FieldLinesProvider.cpp, line 120

   pLine.first = firstInField;
   pLine.last = lastInField;
   pLine.length = (firstInField - lastInField).norm();
   pLine.alpha = Vector2f(pLine.last - pLine.first).rotateLeft().angle();
   const Vector2f linePerceptCenter = (pLine.first + pLine.last) * 0.5f;
   const Vector2f linePerceptClosestPoint = Geometry::getOrthogonalProjectionOfPointOnEdge(pLine.first, pLine.last - pLine.first, Vector2f(0.f,0.f));
   float closestWeighting = 1.f - centerWeighting;
   pLine.cov = theMeasurementCovariance.computeForRelativePosition(linePerceptCenter*centerWeighting + linePerceptClosestPoint*closestWeighting);

- ``alpha`` is the direction of the *normal* of the line: the direction of the line, turned left by 90°.
- ``getOrthogonalProjectionOfPointOnEdge(..., Vector2f(0.f, 0.f))`` drops a perpendicular from the robot's origin onto the segment. If the foot is outside the segment, the nearer end is taken.
- ``centerWeighting`` is 0.4, so ``closestWeighting`` is 0.6. The last line asks the model of :eq:`bhper-cov` for the covariance at the mixed point.

Step 10: line crossings
-----------------------

*Files:* ``Src/Modules/Perception/FieldPerceptors/IntersectionsCandidatesProvider.cpp``,
``IntersectionsClassifier.cpp``.

Where two field lines meet, the robot learns more than from the two lines
alone: a crossing is a *point*, and a point fixes two coordinates. There
are three types. **L** is a corner, **T** is a line that ends on another
line, **X** is two lines that cross.

**Candidates from geometry.** For each pair of lines (not those on the
circle):

- compute the point where the two endless lines meet,
- the angle between them must be within 0.15 rad (8.6°) of a right angle,
- the point must be in the image, with a margin of 16 pixels,
- on each line, the point must be on the segment or at most 400 mm beyond
  one of its ends.

A first guess of the type comes from the ends: if both lines end at the
point, it is an L; if one ends and one goes through, a T; if both go
through, an X.

**Why is the guess not enough?** A line that the detector found is often
shorter than the real one, for example when a robot stands on it. Then a T
looks like an L and an X like a T. So a network looks at the image.

**The patch.** A grey patch of 32 × 32 pixels is cut out around the
crossing. Its size in the image depends on the distance: the factor is
:math:`\lceil 4500 / d \rceil`, limited to the range 2 to 8, with the
distance :math:`d` in mm. The patch covers :math:`32 \cdot \text{factor}`
pixels in width and half of that in height. So beyond 2.25 m it covers
64 × 32 pixels, and for a crossing at the robot's feet 256 × 128 pixels.
Parts outside the image are filled with the value 128.

**The code of the patch.**

.. code-block:: cpp
   :caption: IntersectionsCandidatesProvider.cpp, generatePatch (line 154)

   const float distanceToIntersection = interField.norm();
   const unsigned int stretchingFactor = 2; // Stretch the patch along the y-Axis by this factor
   const unsigned int maxCutoutFactor = 8; // max factor of patchSize for image cutout
   // take bigger image cutout around intersection for down sampling to patchSize
   ASSERT(maxCutoutFactor >= stretchingFactor);
   const unsigned int inputResize = std::clamp(static_cast<unsigned>(ceilf(normFactor / distanceToIntersection)), stretchingFactor, maxCutoutFactor);
   const unsigned int inputSize = patchSize * inputResize; // This is so that distant intersections do not appear too small in the patch
   const unsigned int tempOutputSize = patchSize * stretchingFactor; // Size of the patch that gets stretched
   const Vector2f center(interImg.x(), interImg.y());

   Image<PixelTypes::GrayscaledPixel> firstPatch(tempOutputSize, tempOutputSize);

   // extract patch
   PatchUtilities::extractPatch(center.cast<int>(), Vector2i(inputSize, inputSize), Vector2i(tempOutputSize, tempOutputSize), theECImage.grayscaled, firstPatch);

   // The patch height is 64p. But we need a 32x32 patch. So we cut off the first and last 16 pixels to get the center.

- ``normFactor`` is 4500 and ``patchSize`` is 32. ``inputResize`` is the factor of the text, between 2 and 8.
- ``extractPatch`` cuts a square of ``inputSize`` pixels from the Y image and scales it to 64 × 64.
- Then, as the last comment says, only the middle 32 rows are kept, and (in the lines after this excerpt) every second column. The result is 32 × 32 pixels that show an area twice as wide as high.

.. figure:: figures/patches.png
   :name: bhper-fig-patches
   :alt: Left, a synthetic camera image of a corner of the penalty area with four numbered cream rectangles, each twice as wide as high, around four places where lines meet. Number 1, at a near corner, is larger than the other three. Right, four square grey patches with the same numbers. The first two show an L shape, a white corner, at 1.8 and 3.3 metres. The other two show a T shape at 4.2 and 4.4 metres. In all four the white lines are a few patch pixels thick, although the crossings are at different distances.
   :width: 100%

   The inputs of the crossing network, cut from a toy image. The
   rectangle is the image area, and the square is the 32 × 32 patch made
   from it. In the toy the candidates are the true corners of the field
   model, and no network is run.

A near crossing gets a larger area, so the lines have a similar thickness
in all patches. The area is twice as wide as high, which stretches the
flat view of the ground.

**The network.** ``distanceUpdatedModel`` has three convolution layers
and two dense layers. It gets the patch and one extra number, the distance
divided by 4500. It gives four probabilities: L, none, T and X.

**The decision.** If *none* is at least 0.9, the candidate is thrown
away. Else if L is at least 0.8, it is an L. Else if T is at least 0.8,
a T. Else if X is at least 0.9, an X. And if no class is sure, the guess
from the geometry is kept. So the network can correct the geometry, but
it does not have to decide.

**The code of the decision.**

.. code-block:: cpp
   :caption: IntersectionsClassifier.cpp, line 105

   network.apply();
   float l = network.output(0)[0];
   float none = network.output(0)[1];
   float t = network.output(0)[2];
   float x = network.output(0)[3];

   if(none >= threshold + 0.1f)
     return false;
   if(l >= threshold)
   {
     intersection.type = IntersectionsPercept::Intersection::L;
     return true;
   }
   if(t >= threshold)
   {
     intersection.type = IntersectionsPercept::Intersection::T;
     return true;
   }
   // We want to be especially sure before we classify an intersection as x.
   if(x >= threshold + 0.1f)
   {
     intersection.type = IntersectionsPercept::Intersection::X;
     return true;
   }
   // ...
   // If no prediction passes the threshold, take the original prediction by the IntersectionsCandidatesProvider.
   return true;

- ``threshold`` is 0.8 (``intersectionsClassifier.cfg``).
- ``return false`` removes the candidate. It needs more certainty (0.9) than a change of the type, so a crossing is only removed when the network is very sure.
- An X also needs 0.9. The comment gives the reason in the authors' words.
- The last ``return true`` keeps the candidate with the type that the geometry gave it.

Each crossing also gets directions: for an L the two arms, for a T the
stem and the bar. The position and the covariance come from the
projection of the crossing point (Step 2).

Step 11: the centre circle with the halfway line
------------------------------------------------

*File:* ``Src/Modules/Perception/FieldFeatures/CenterCircleWithLinePerceptor.cpp``.

The circle gives a point. The halfway line through it gives a direction.
Together they are a whole pose: the robot knows where it is and how it is
turned, from one image, up to the symmetry of the field.

The perceptor keeps the last circle for 80 ms and moves it with the
odometry, so that the circle and the line need not be seen in exactly the
same image. Then it looks for the halfway line among the field lines, the
longest first: the line must be at least 450 mm long and must pass within
200 mm of the centre of the circle. The feature has the centre of the
circle as its position and the direction of the line as its rotation.

Seen from the robot, this feature fits two robot poses on the field, one
in each half. The perceptor takes the one that is nearer to the pose that
the robot expects (``WorldModelPrediction``), in position and in angle. If
neither is nearer in both, the feature is not used. The
:ref:`localisation page <bhloc-side>` explains how the robot knows its
half.

The covariance of the pose is put together from parts: the variance
across the line from the line, the variance along the line from the
circle, and the variance of the angle from the line, as
:math:`\arctan\!\big(\sqrt{4 \sigma^2 / \ell^2}\big)^2` with the length
:math:`\ell` of the line (at least one circle diameter) [#ang]_.

**The code.**

.. code-block:: cpp
   :caption: CenterCircleWithLinePerceptor.cpp, computeFeature (line 92)

   Vector2f lineDirection = halfwayLine.direction;
   lineDirection.rotateLeft();
   Pose2f perceivedPose(lineDirection.angle(), centerCirclePosition);
   centerCircleWithLine = perceivedPose;
   // Compute covariance:
   Pose2f computedRobotPose;
   centerCircleWithLine.isValid = true;
   if(centerCircleWithLine.pickMorePlausiblePose(theWorldModelPrediction.robotPose, computedRobotPose))
   {
     const float c = std::cos(computedRobotPose.rotation);
     const float s = std::sin(computedRobotPose.rotation);
     const Matrix2f angleRotationMatrix = (Matrix2f() << c, -s, s, c).finished();
     const Matrix2f covXR = angleRotationMatrix * halfwayLineCov * angleRotationMatrix.transpose();
     const Matrix2f covY = angleRotationMatrix * centerCircleCovariance * angleRotationMatrix.transpose();
     const float xVariance = covXR(0, 0); // Depends on line
     const float yVariance = covY(1, 1);  // Depends on circle center
     const float sqrLineLength = std::max(sqr(2 * theFieldDimensions.centerCircleRadius), halfwayLine.direction.squaredNorm());
     const float angleVariance = sqr(std::atan(std::sqrt (4.f * xVariance / sqrLineLength)));
     centerCircleWithLine.covOfAbsoluteRobotPose << xVariance, 0.f, 0.f, 0.f, yVariance, 0.f, 0.f, 0.f, angleVariance;
   }
   else
   {
     centerCircleWithLine.isValid = false;
   }

- ``perceivedPose`` is the feature as the robot sees it: at the centre of the circle, turned so that its :math:`x` axis is at a right angle to the halfway line. On the field this is the pose of the centre mark, which looks along the field.
- ``pickMorePlausiblePose`` computes the two robot poses that fit and writes the nearer one to ``computedRobotPose``.
- ``angleRotationMatrix`` turns the two covariances from robot coordinates into field coordinates. In field coordinates the halfway line runs along :math:`y`, so the line fixes :math:`x` (``covXR(0, 0)``) and the circle fixes :math:`y` (``covY(1, 1)``).
- The last matrix has only a diagonal: the three variances of :math:`x`, :math:`y` and the angle.

**A difference to the documentation.** The documentation also describes a
feature made of the penalty mark and a line of the penalty area. It does
not exist in this release. The centre circle with the halfway line is the
only field feature.

.. [#ang] :math:`\sigma^2` is the variance of the position across the
   line. If each end of a line of length :math:`\ell` is wrong by
   :math:`\sigma` in opposite directions, the line turns by
   :math:`\arctan(2 \sigma / \ell)`. The formula is the square of this.

Step 12: the penalty mark
-------------------------

*Files:* ``Src/Modules/Perception/FieldPerceptors/PenaltyMarkRegionsProvider.cpp``,
``Src/Modules/Perception/MultiPerceptors/BallAndPenaltyMarkPerceptor.cpp``.

The penalty mark is a white spot with a radius of 50 mm. It is too small
for the line detector, and far away it is only a few pixels. It is found
in two stages, and only up to 3 m in front of the robot.

**Stage 1: cheap candidates.** On the vertical scan lines the provider
takes all regions that are *not field*. Regions on neighbouring scan lines
that overlap in height are joined (union-find again). Each group gets a
bounding box. The box is compared with the size that the mark should have
at that place in the image: 100 mm in the viewing direction and 100 mm
across. The box may be at most 1.5 times as large and at least 0.5 times.
At least 90 % of its pixels must be white. At most 3 candidates go on,
the nearest first.

**Stage 2: a network.** Around the centre of each candidate a square
patch is cut out and scaled to 32 × 32 grey pixels. The side of the
square is 3.5 times the radius that a *ball* would have at that place in
the image. The brightness is stretched so that the brightest 2 % of the
pixels become 255. The network ``multihead`` gives three probabilities:
nothing, penalty mark, ball. With a probability of at least 0.90 the
candidate is the penalty mark.

**The code of Stage 2.**

.. code-block:: cpp
   :caption: BallAndPenaltyMarkPerceptor.cpp, line 243

   const float predNegatives = multihead.output(0)[0];
   const float predPenalty = multihead.output(0)[1];
   const float predBall = multihead.output(0)[2];

   // predict ball position if poss for ball is high enough
   if(predBall >= guessedThreshold && predBall - predNegatives >= 0)
   {
     ballPosition.x() = (multihead.output(0)[3] - patchSize / 2) * stepSize + ballSpot.x();
     ballPosition.y() = (multihead.output(0)[4] - patchSize / 2) * stepSize + ballSpot.y();
     predRadius = (multihead.output(0)[5] * stepSize);
     // ...
   }
   else if(predPenalty >= penaltyThreshold)
   {
     penaltyPosition.x() = static_cast<float>(ballSpot.x());
     penaltyPosition.y() = static_cast<float>(ballSpot.y());
     // ...
   }

- The network has six outputs: three probabilities, then a ball position and a ball radius in pixels of the patch.
- The first branch is the ball part. It turns the position in the patch back into image pixels (``stepSize`` is the number of image pixels per patch pixel).
- The second branch is the penalty mark. ``penaltyThreshold`` is 0.90. The position is simply ``ballSpot``, the centre of the candidate region: the network says *whether* this is a mark, and Stage 1 said *where*.
- The name ``ballSpot`` shows the history of the module. In this release the spots are only the candidates of Stage 1.

.. figure:: figures/penalty_mark.png
   :name: bhper-fig-mark
   :alt: Three panels. Left, a synthetic camera image with a small white spot on the grass, 2.4 metres in front of the robot, inside a light blue square. Middle, a magnified view of the spot: thin green vertical scan lines cross the picture, two of them have a short thick white piece where they cross the spot, and a cream rectangle about 15 pixels wide and 6 pixels high surrounds the spot. Right, a square grey patch of 32 by 32 large pixels with a bright flat blob in the middle and a lighter and a darker band of grass around it.
   :width: 100%

   The penalty mark in the toy, 2.4 m away (no network is run). Left:
   the area of the patch. Middle: the non-field regions on the scan
   lines and the expected size of the mark, 15 × 6 pixels. Right: the
   network input, brightness stretched.

**Why is the patch as large as a ball?** The same network was built for
balls, too; it also gives a ball position and a ball radius. In this
release these ball outputs are not used: the ball comes from the detector
of Step 13, and the list of ball candidates that this module would read
is always empty. Only the penalty mark output is used.

Step 13: the ball and the other robots
--------------------------------------

*File:* ``Src/Modules/Perception/MultiPerceptors/RobotBallPerceptor.cpp``.

The ball and the robots are found by one network that looks at the whole
image. The decoding in the code is that of the YOLOX family of object
detectors, and a comment in the header names it so.

**The input.** The network wants a square image with a side as long as
the camera image is wide, 640 × 640 for the T1 (file
``ball_robot_640.onnx``) and 544 × 544 for the K1. The camera image is
not scaled. It is copied to the top, and the rows below it are filled
with the value 114. The three channels are blue, green and red with
values from 0 to 255.

**The output.** The network gives 8400 rows with 7 numbers each (6069
rows on the K1). Each row belongs to one cell of one of three grids. The
grids have cells of 8, 16 and 32 pixels: :math:`80^2 + 40^2 + 20^2 =
8400`. For the cell in column :math:`k` and row :math:`j` of the grid
with the cell size :math:`s`, the 7 numbers
:math:`(o_0, \dots, o_6)` mean

.. math::
   :label: bhper-yolox

   x = (o_0 + k)\, s, \quad
   y = (o_1 + j)\, s, \quad
   w = e^{o_2} s, \quad
   h = e^{o_3} s, \quad
   \text{score} = o_4 \cdot \max(o_5, o_6).

:math:`(x, y)` is the centre of a box and :math:`w, h` its size, in
pixels. :math:`o_4` says how sure the cell is that it holds *any* object,
:math:`o_5` is the probability of the class *ball* and :math:`o_6` of the
class *robot*.

**The code.**

.. code-block:: cpp
   :caption: RobotBallPerceptor.cpp, line 159

   for(uint32_t i = 0; i < sizeCount; ++i)
   {
     const uint64_t hSize = nwImgHeight / sizes[i];
     const uint64_t wSize = nwImgWidth / sizes[i];
     for(uint32_t j = 0; j < hSize; ++j)
     {
       for(uint32_t k = 0; k < wSize; ++k)
       {
         allPairs.push_back(std::make_pair(k, j));
         sizeMap.push_back(sizes[i]);
       }
     }
   }

   // transform the output
   for(uint32_t i = 0; i < pairCount; ++i)
   {
     float* outputRow = outputData + (i * 7);
     outputRow[0] = ((outputRow[0] + allPairs[i].first) * sizeMap[i]); // X
     outputRow[1] = ((outputRow[1] + allPairs[i].second) * sizeMap[i]); // Y
     outputRow[2] = (std::exp(outputRow[2]) * sizeMap[i]); // height
     outputRow[3] = (std::exp(outputRow[3]) * sizeMap[i]); // width

     // The class probabilities start at index 5
     const uint8_t classOffset = 5;

     float prob = std::numeric_limits<float>::min();
     ObjectType object;
     Prediction currentPredicion(Vector2f(outputRow[0], outputRow[1]),
                                 outputRow[3], outputRow[2],
                                 ObjectType::ball, 0);

     for(uint8_t j = 0; j < classCount; ++j)
     {
       const float thisProb = outputRow[4] * outputRow[classOffset + j];
       if(thisProb > confidenceThresh && thisProb > prob)
       {
         prob = thisProb;
         object = static_cast<ObjectType>(j);
       }
     }

- ``sizes`` is {8, 16, 32}. The first three loops write down, for each output row, which cell it belongs to: ``allPairs`` holds the column and row :math:`(k, j)` and ``sizeMap`` the cell size :math:`s`. The order must be the order in which the network writes its rows: all cells of the fine grid first, row by row.
- The four assignments are the first four parts of :eq:`bhper-yolox`. They overwrite the output of the network in place.
- **A trap in the comments.** The comments call ``outputRow[2]`` the height and ``outputRow[3]`` the width. But the constructor is ``Prediction(center, height, width, ...)``, and it is called with ``outputRow[3]`` first. So ``outputRow[3]`` is used as the height and ``outputRow[2]`` as the width, as in :eq:`bhper-yolox`.
- The last loop is the score. ``outputRow[4]`` is "any object", ``outputRow[5 + j]`` is the class. The class with the larger product wins, if the product is above ``confidenceThresh`` (0.45).

**Reading the formula.** Each cell answers the question "is the centre of
an object in me?". If yes, :math:`o_0` and :math:`o_1` say where in the
cell the centre is, as a fraction of the cell, counted from its top left
corner. The size is given as an exponent, so it is always positive, and
small and large objects are equally easy to express. Large cells are for
large objects and small cells for small ones.

Boxes with a score above 0.45 are kept. Then boxes of the same class that
overlap by more than half (intersection over union above 0.5) are
reduced to the one with the highest score.

.. figure:: figures/detector.png
   :name: bhper-fig-detector
   :alt: Four panels. Left, a square picture: the upper three quarters are a synthetic camera image of the field with a drawn ball in a cream box and a drawn dark robot with a blue shirt in a light blue box; the lower quarter is plain grey with the words filled with 114. Middle, a magnified view of the ball with three grids on top: a fine white one, a medium light blue one and a coarse dark blue one. One medium cell at the centre of the ball is light blue, a dot marks its top left corner, an arrow goes from the dot to the centre of the ball, and a cream box surrounds the ball. Top right, a side view: a ray from the camera of a stick robot goes to the centre of a ball on the ground and stops there, on a dashed line at the height of the ball centre; a dotted continuation reaches the ground behind the ball at a dark blue cross. Bottom right, a side view: a ray from the camera to the feet of a second robot figure, and a short white arrow from that point to the middle of the figure.
   :width: 100%

   Left: the input. Middle: the three grids over the ball; the light blue
   cell reports the ball, and the arrow is :math:`(o_0, o_1)`. Right:
   how a box becomes a position on the ground. Ball and robot are
   painted on by hand; no network is run.

**The ball on the ground.** The centre of the ball is not on the floor.
It is one ball radius above it, 110 mm for the ball of the T1 and 95 mm
for the K1. So the ray through the centre of the box is not cut with the
floor, but with a level plane at that height. In the toy example of
:numref:`bhper-fig-detector`, with the ball 2.3 m away, the cut with the
floor would be 270 mm too far.

**The code.**

.. code-block:: cpp
   :caption: RobotBallPerceptor.cpp, line 524

   const float allowedOffs = ball.radius * ballPixelRadiusFactor + ballPixelRadiusBaseOffset;
   if(radiusPx > ball.radius + allowedOffs || radiusPx < ball.radius - allowedOffs || !(radiusPx > 0.f) || !std::isfinite(radiusPx))
   {
     // ...
     return;
   }

   // Fill image percept
   theBallPercept.status = BallPercept::seen;
   theBallPercept.positionInImage = center;
   theBallPercept.radiusInImage   = radiusPx;

   Vector2f posOnField;
   Matrix2f covOnField;
   if(theMeasurementCovariance.transformPointWithCov(center,
                                                     theBallSpecification.radius,
                                                     posOnField,
                                                     covOnField))
   {
     theBallPercept.positionOnField   = posOnField;
     theBallPercept.covarianceOnField = covOnField;
   }

- ``ball.radius`` is the radius in pixels that a ball at this place *should* have, and ``radiusPx`` is half the larger side of the box. ``allowedOffs`` is half of the expected radius plus 2 pixels.
- ``transformPointWithCov(center, theBallSpecification.radius, ...)``: the second argument is the height of the plane with which the ray is cut. Here it is the radius of the ball. For the feet of a robot the same function is called with 0.
- The same call gives the covariance. As noted at :eq:`bhper-cov`, it is computed for a point on the floor.

**Is the size of the box not used for the distance?** No, only as a test.
The code computes how large a ball at this place must be in the image, and
throws the box away if the two radii differ by more than half of the
expected radius plus 2 pixels. Only the box with the highest score is
tried.

**A robot on the ground.** The lowest point of a robot's box is where its
feet touch the floor, so this point *is* on the floor and can be
projected. The code first corrects the sideways position: it projects the
centre of the box onto a plane at half the height of a robot (the robots
are taken to be 1180 mm high for the T1 and 950 mm for the K1). Then the
point is moved 125 mm away from the observer, from the front of the feet
to the middle of the body. A box that is wider than high is a fallen
robot. A box whose bottom touches the last image row is not used, because
the feet are not in the image.

**Which team?** The jersey colour is read from the image. 42 points are
placed at random in a small volume at the height of the jersey (800 mm in
the T1 configuration), projected into the image, and each pixel is
compared with the two team colours of the game. A team wins if it has
more than 20 % of all points and more than 60 % of those that got any
team.

**Where does it run?** On the robot the network runs with ONNX Runtime
and the TensorRT provider, with 16-bit floating point numbers.

What goes to the other threads
------------------------------

These are the results that leave the thread ``Color``:

- ``FieldLines``: segments with a covariance, the longest first.
- ``FieldLineIntersections``: points with a type, two directions and a
  covariance.
- ``CirclePercept``: the centre of the centre circle.
- ``CenterCircleWithLine``: a whole pose, from the circle and the halfway
  line.
- ``PenaltyMarkPercept``: one point.
- ``BallPercept``: the position of the ball.
- ``RobotPercept``: the robots, each with a position, a team and a flag
  for "fallen".
- ``FieldBoundary``, ``CameraMatrix`` and some more for the bookkeeping.

The first five are the input of the
:doc:`self-localisation <../bhuman-2-localisation/index>`. The raw
``LinesPercept``, the scan line regions and the three colour images stay
in the thread.

Where the documentation and the code differ
-------------------------------------------

The documentation of the release is partly older than the code. These are
the points that I found.

- **One camera.** The documentation still names the threads ``Lower``
  and ``Upper`` of the two NAO cameras in places. This release has one
  camera and one perception thread, ``Color``.
- **Field boundary.** The documentation describes an uncertainty output
  of the network. The model of the release has none.
- **Circle.** The documentation describes a second way to find the circle
  (from the centres of circles through line spots). The code has only the
  way of Step 7 and Step 8.
- **Penalty mark feature.** The feature "penalty mark with penalty area
  line" is described but is not in the code.
- **Ball.** The older ball detector on small patches is still in the code
  as a part of ``BallAndPenaltyMarkPerceptor``, but it gets no candidates.

Things that I could not check
-----------------------------

- I did not build or run the B-Human code. Everything about its behaviour
  is from reading the source.
- I did not look inside the networks, only at the shapes of their inputs
  and outputs and at the code around them. How they were trained is not
  part of this page.
- The exact order in which the modules of the thread run is decided by
  the framework at start-up; the order of the steps on this page is the
  order of the data.
- For the K1 the true camera intrinsics are not in the repository.

Where to read in the code
-------------------------

All paths are below ``Src/Modules/Perception/``.

- ``ImagePreprocessors/``: ``ECImageProvider``,
  ``RelativeFieldColorsProvider``, ``CameraMatrixProvider``,
  ``FieldBoundaryProvider``, ``BodyContourProvider``.
- ``Scanlines/``: ``ScanGridProvider``, ``ScanLineRegionizer``.
- ``FieldPerceptors/``: ``LinePerceptor``, ``FieldLinesProvider``,
  ``IntersectionsCandidatesProvider``, ``IntersectionsClassifier``,
  ``PenaltyMarkRegionsProvider``.
- ``FieldFeatures/``: ``CenterCircleWithLinePerceptor``.
- ``MultiPerceptors/``: ``BallAndPenaltyMarkPerceptor``,
  ``RobotBallPerceptor``.
- ``MeasurementCovarianceProviders/``: ``MeasurementCovarianceProvider``.
- ``PlayersPerceptors/``: ``JerseyClassifierProvider``.

The projection functions are in ``Src/Tools/Math/Transformation.cpp`` and
the two fitters in ``Src/Libs/MathBase/LeastSquares.cpp``. The parameters
are in ``Config/Scenarios/Default/`` and ``Config/Locations/Default/``.
