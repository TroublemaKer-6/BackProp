Optical flow (First Principles of Computer Vision)
==================================================

:Authors: Shree K. Nayar
:Year: 2025
:Link: https://www.youtube.com/playlist?list=PL2zRqk16wsdoYzrWStffqBAoUY8XdvatV
:Read: 2026-12-10

This page is not about one paper. It follows the six optical flow lectures
of the series *First Principles of Computer Vision* (Columbia University).

**What did I read?** I could not get the transcripts of the videos. I read
the monograph that goes with the lectures, *Optical Flow*, FPCV-4-3, April
2025 (`PDF <https://cave.cs.columbia.edu/Statics/monographs/Optical%20Flow%20FPCV-4-3.pdf>`__).
It contains the slides of the six lectures and the text that explains
them. Each step below gives the link to its lecture. All figures on this
page are my own toy drawings. They are not the slides.

TL;DR
-----

When the camera or the scene moves, each point of the image moves. The
true motion of the image points is the *motion field*. We cannot measure
it. We can only measure how brightness patterns move in the image. That is
the *optical flow*. Usually the two are equal, but not always.

Two assumptions (the brightness of a point stays the same, and the motion
between two frames is small) give one linear equation for each pixel. It
has two unknowns, the flow :math:`(u, v)`. So one pixel gives only the
part of the flow along the brightness gradient. This is the *aperture
problem*. The Lucas-Kanade method assumes that all pixels of a small
window have the same flow, and solves the equations of the window by least
squares. The result is reliable only where the window has texture with
gradients in more than one direction. For large motions, the method starts
on a small copy of the images, where the motion is less than one pixel,
and then refines the flow on larger and larger copies.

Problem
-------

Two frames of a video are taken a short time apart. For each pixel of the
first frame, we want a vector that says where its brightness pattern is in
the second frame. :numref:`flow-toy` shows the input and the output on a
toy scene.

.. figure:: figures/flow_toy.png
   :name: flow-toy
   :alt: Two frames of a toy scene and the flow arrows
   :width: 100%

   A toy scene (mine, not from the lectures). The camera moves sideways. A
   dark "tree" is near the camera and a wall is far from it. Right: the
   optical flow we want, one arrow for each point. The tree moves 9
   pixels and the wall moves 3 pixels. The arrows here come from the known
   motion of the toy, not from an algorithm.

The lectures name two difficulties.

1. The flow at one pixel cannot be found from that pixel alone
   (Steps 3 and 4).
2. The equation that the method uses is correct only for small motions
   (Step 7).

Key idea
--------

Write down what stays the same when a point moves: its brightness. Make
this statement linear with a first-order approximation. The result is one
equation for each pixel. Then add the equations of the neighbour pixels to
get enough equations, and use a resolution pyramid to make all motions
small.

Method
------

Step 1: the motion field
~~~~~~~~~~~~~~~~~~~~~~~~

Lecture: `Motion Field and Optical Flow <https://www.youtube.com/watch?v=fLzhaY90ym4>`__.

.. sidebar:: Perspective projection

   The rule of a pinhole camera. A scene point at depth :math:`Z` appears
   in the image at its sideways position multiplied by :math:`f / Z`.
   Far points are pulled towards the centre of the image.

A scene point is at position :math:`\mathbf{r}_o` [#ro]_ and moves with
velocity :math:`\mathbf{v}_o = d\mathbf{r}_o / dt`. Its image is at
:math:`\mathbf{r}_i` and moves with velocity
:math:`\mathbf{v}_i = d\mathbf{r}_i / dt`. This image velocity is the
**motion field**. It is a pure geometry quantity: it does not depend on
light or on the surface material.

Perspective projection gives the image position:

.. math::
   :label: of-projection

   \frac{\mathbf{r}_i}{f} = \frac{\mathbf{r}_o}{\mathbf{r}_o \cdot \mathbf{z}}

Here :math:`\mathbf{r}_o \cdot \mathbf{z}` is the depth of the point. Take
the derivative of both sides with respect to time. The right side is a
quotient, so the quotient rule applies:

.. math::
   :label: of-motion-field

   \mathbf{v}_i
   = f \, \frac{(\mathbf{r}_o \cdot \mathbf{z}) \, \mathbf{v}_o - (\mathbf{v}_o \cdot \mathbf{z}) \, \mathbf{r}_o}{(\mathbf{r}_o \cdot \mathbf{z})^2}
   = f \, \frac{(\mathbf{r}_o \times \mathbf{v}_o) \times \mathbf{z}}{(\mathbf{r}_o \cdot \mathbf{z})^2}

**How do I read this equation?** Take a point that moves parallel to the
image plane. Then :math:`\mathbf{v}_o \cdot \mathbf{z} = 0`, the second
term is zero, and :math:`\mathbf{v}_i = f \, \mathbf{v}_o / Z` with
:math:`Z` the depth. So the image speed is the scene speed divided by the
depth. :numref:`motion-field` shows this: the same scene velocity gives a
long image arrow for the near point and a short one for the far point.
This is why the tree in :numref:`flow-toy` moves more than the wall. The
second term is for motion along the optical axis: a point that comes
towards the camera moves away from the centre of the image.

.. figure:: figures/motion_field.png
   :name: motion-field
   :alt: A pinhole camera with a near point and a far point that have the same velocity
   :width: 90%

   The motion field. Two scene points have the same velocity
   :math:`\mathbf{v}_o`. The far point is at two times the depth of the
   near point, so its image velocity :math:`\mathbf{v}_i` is half as
   long. I drew the image plane in front of the pinhole, which agrees
   with :eq:`of-projection` (see my notes at the end).

.. [#ro] :math:`\mathbf{r}_o`: vector from the pinhole to the scene point
   ("o" for object). :math:`\mathbf{r}_i`: vector from the pinhole to the
   image point. :math:`f`: effective focal length, the distance from the
   pinhole to the image plane. :math:`\mathbf{z}`: unit vector along the
   optical axis.

Step 2: optical flow, and when it is not the motion field
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Lecture: `Motion Field and Optical Flow <https://www.youtube.com/watch?v=fLzhaY90ym4>`__.

We have only images. So we can measure only the motion of brightness
patterns. This is the **optical flow**. The length of a flow vector is the
speed of the pattern and its direction is the direction of the motion.
"Ideally, optical flow is equal to the motion field." The lectures give
three cases where it is not (:numref:`not-equal`).

.. figure:: figures/not_equal.png
   :name: not-equal
   :alt: A turning sphere, a sphere with a moving light, and a barber pole
   :width: 100%

   Three cases from the lectures, redrawn. Left: a sphere of one material
   turns under a fixed light. The points move, but the two images are the
   same. Middle: the sphere does not move, but the light does. The shading
   moves across the image. Right: a barber pole turns about its vertical
   axis. The surface moves sideways, but the stripes appear to move up.

- **Motion field, but no optical flow.** A sphere of one material turns
  about its vertical axis. The light source does not move. Each point of
  the surface moves, but each new point that arrives at an image position
  has the same brightness as the point that was there before. Two
  consecutive images are identical.
- **Optical flow, but no motion field.** The sphere is stationary and the
  light source moves around it. The shading changes, so brightness
  patterns move in the image. No point of the sphere moves.
- **Both are there, but they are different.** For the barber pole, the
  motion field is horizontal and the pattern appears to move vertically.

**Does this occur for people also?** Yes. The lectures show two motion
illusions, the Donguri wave illusion and the Ouchi pattern. Each is a
static image, so there is no motion field. When the eye moves across the
image, parts of the pattern appear to move. The visual system reports an
optical flow that is not there.

For the remaining steps, we accept that optical flow is what we can get
and we look for a method to calculate it.

Step 3: the optical flow constraint equation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Lecture: `Optical Flow Constraint Equation <https://www.youtube.com/watch?v=IjPLZ3hjU1A>`__.

A point is at :math:`(x, y)` in the image at time :math:`t`. At time
:math:`t + \delta t` it is at :math:`(x + \delta x, y + \delta y)`. The
optical flow is the speed in each direction [#uv]_:

.. math::

   u = \frac{\delta x}{\delta t}, \qquad v = \frac{\delta y}{\delta t}

Two assumptions are necessary.

**Assumption 1: the brightness of an image point stays constant over
time.**

.. math::
   :label: of-constancy

   I(x + \delta x, \; y + \delta y, \; t + \delta t) = I(x, y, t)

The lectures say this is reasonable because :math:`\delta t` is small. The
moving light of Step 2 is a case where it is false.

.. sidebar:: Taylor series

   A function near a point, written as a sum of its derivatives at that
   point: :math:`f(x + \delta x) = f(x) + f'(x) \, \delta x + \dots` If
   :math:`\delta x` is small, the terms after the first derivative are
   almost zero. What remains is a straight line.

**Assumption 2: the displacement** :math:`(\delta x, \delta y)` **and the
time step** :math:`\delta t` **are small.** Then a first-order Taylor
approximation of the left side of :eq:`of-constancy` is good:

.. math::
   :label: of-taylor

   I(x + \delta x, \; y + \delta y, \; t + \delta t)
   \approx I(x, y, t) + I_x \, \delta x + I_y \, \delta y + I_t \, \delta t

:math:`I_x`, :math:`I_y` and :math:`I_t` are the partial derivatives of
the brightness with respect to :math:`x`, :math:`y` and :math:`t`.

Subtract :eq:`of-constancy` from :eq:`of-taylor`. The two brightness
values cancel:

.. math::

   I_x \, \delta x + I_y \, \delta y + I_t \, \delta t = 0

Divide by :math:`\delta t` and let :math:`\delta t` go to zero. The
result is the **optical flow constraint equation**:

.. math::
   :label: of-constraint

   I_x \, u + I_y \, v + I_t = 0

**What does the equation say, in a picture?** :numref:`brightness-1d`
shows one row of an image, so there is only :math:`u`. The pattern moves
to the right by :math:`u`. At a fixed pixel, the brightness changes by
:math:`I_t`. If the curve is a straight line near the pixel, a slope
:math:`I_x` and a shift :math:`u` give the change
:math:`I_t = -I_x \, u`. So :math:`u = -I_t / I_x`. On the left the
motion is small, the straight line is a good approximation, and the
estimate is 0.47 for a true value of 0.5. On the right the motion is
large, the curve bends away from the line, and the estimate is 1.14 for a
true value of 2.6. This is the reason for Assumption 2, and Step 7 comes
back to it.

.. figure:: figures/brightness_1d.png
   :name: brightness-1d
   :alt: One image row at two times, with a small shift and a large shift
   :width: 100%

   The constraint equation in one dimension (toy, mine). Grey: brightness
   along one row at time t. Blue: the same row after the pattern moved to
   the right by u. Red: the change of brightness :math:`I_t` at one pixel.
   Dashed: the tangent at the pixel, with slope :math:`I_x`.

**How are the three derivatives calculated?** From the two frames, with
finite differences. The lectures use a cube of 2 x 2 x 2 pixels: two
columns, two rows, two frames (:numref:`cube`). For :math:`I_x`, take the
mean of the four pixels at column :math:`k + 1` and subtract the mean of
the four pixels at column :math:`k`:

.. math::

   I_x(k, l, t) = \tfrac{1}{4} \big[ I(k{+}1, l, t) + I(k{+}1, l, t{+}1) + I(k{+}1, l{+}1, t) + I(k{+}1, l{+}1, t{+}1) \big]
                - \tfrac{1}{4} \big[ I(k, l, t) + I(k, l, t{+}1) + I(k, l{+}1, t) + I(k, l{+}1, t{+}1) \big]

:math:`I_y` and :math:`I_t` use the same cube, divided along the other two
directions.

.. figure:: figures/cube.png
   :name: cube
   :alt: Three cubes of eight pixels, each divided in a different direction
   :width: 90%

   The cube of 2 x 2 x 2 pixels, divided in three ways. Each derivative is
   the mean of the four orange pixels minus the mean of the four blue
   pixels.

.. [#uv] :math:`u`, :math:`v`: the flow in the x and the y direction. With
   one frame as the unit of time, the unit is pixels per frame.
   :math:`I(x, y, t)`: brightness of the image at position
   :math:`(x, y)` and time :math:`t`. :math:`k`, :math:`l`: column and row
   of a pixel.

Step 4: one equation, two unknowns
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Lecture: `Optical Flow Constraint Equation <https://www.youtube.com/watch?v=IjPLZ3hjU1A>`__.

At one pixel, :math:`I_x`, :math:`I_y` and :math:`I_t` are known numbers.
Then :eq:`of-constraint` is the equation of a straight line in the plane
of :math:`u` and :math:`v` (:numref:`constraint-line`). The true flow is a
point on this line. We do not know which point. The problem is
*under-constrained*.

.. figure:: figures/constraint_line.png
   :name: constraint-line
   :alt: The constraint line in the plane of u and v, with the normal flow and the parallel flow
   :width: 60%

   The constraint line of one pixel (toy numbers: :math:`I_x = 0.02`,
   :math:`I_y = 0.06`, :math:`I_t = -0.03`). The true flow
   :math:`(0.6, 0.3)` is on the line. The pixel gives only the normal flow
   :math:`\mathbf{u}_n = (0.15, 0.45)`.

Divide the flow into two parts at right angles,
:math:`\mathbf{u} = \mathbf{u}_n + \mathbf{u}_p` [#un]_.

- The **normal flow** :math:`\mathbf{u}_n` goes from the origin straight
  to the line. Its direction is the direction of the brightness gradient,
  and its length is the distance from the origin to the line:

  .. math::
     :label: of-normal

     \hat{\mathbf{u}}_n = \frac{(I_x, I_y)}{\sqrt{I_x^2 + I_y^2}}, \qquad
     |\mathbf{u}_n| = \frac{|I_t|}{\sqrt{I_x^2 + I_y^2}}

  The line is known, so the normal flow can always be calculated.
- The **parallel flow** :math:`\mathbf{u}_p` goes along the line. Nothing
  at this pixel tells us its length.

**The aperture problem.** People have the same limit
(:numref:`aperture`). When we see the whole object, its motion is clear.
When we see only a straight edge through a small hole, the edge appears to
move at a right angle to itself, for any true motion. A slide of the edge
along itself changes nothing in the hole. "Locally, we can only determine
normal flow."

.. figure:: figures/aperture.png
   :name: aperture
   :alt: A moving shape seen whole and seen through a small hole
   :width: 90%

   The aperture problem, redrawn from the lectures. Left: the shape moves
   down and to the right (orange). Right: through a small window, we see
   only a straight edge. The edge appears to move at a right angle to
   itself (green).

.. [#un] :math:`\mathbf{u} = (u, v)`: the flow as a vector.
   :math:`\mathbf{u}_n`: normal flow, at a right angle to the constraint
   line. :math:`\mathbf{u}_p`: parallel flow, along the constraint line.
   :math:`\hat{\mathbf{u}}_n`: the unit vector in the direction of the
   normal flow.

Step 5: the Lucas-Kanade method
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Lecture: `Lucas-Kanade Method <https://www.youtube.com/watch?v=6wMoHgpVUn8>`__.

We need more equations. The Lucas-Kanade method gets them with one more
assumption.

**Assumption 3: all pixels in a small window** :math:`W` **around a pixel
have the same flow.**

The window has :math:`n \times n` pixels [#w]_. Each pixel :math:`(k, l)`
of the window gives one constraint equation with the same two unknowns:

.. math::

   I_x(k, l) \, u + I_y(k, l) \, v + I_t(k, l) = 0

That is :math:`n^2` equations for 2 unknowns. In matrix form:

.. math::
   :label: of-system

   \underbrace{\begin{bmatrix}
   I_x(1, 1) & I_y(1, 1) \\
   \vdots & \vdots \\
   I_x(n, n) & I_y(n, n)
   \end{bmatrix}}_{A \; (n^2 \times 2)}
   \underbrace{\begin{bmatrix} u \\ v \end{bmatrix}}_{\mathbf{u}}
   =
   \underbrace{\begin{bmatrix}
   -I_t(1, 1) \\
   \vdots \\
   -I_t(n, n)
   \end{bmatrix}}_{B \; (n^2 \times 1)}

.. sidebar:: Least squares

   A system with more equations than unknowns has, in general, no exact
   solution. The least squares solution is the one that makes the sum of
   the squared errors of all equations as small as possible.

In the picture of Step 4, each pixel of the window gives one line. If the
pixels have gradients in different directions, the lines have different
directions and they cross near one point. That point is the flow
(:numref:`windows`, bottom right). With noise, the lines do not cross
exactly at one point, so we take the least squares solution. Multiply both
sides of :math:`A \mathbf{u} = B` by :math:`A^T`:

.. math::
   :label: of-normal-eq

   A^T A \, \mathbf{u} = A^T B
   \quad \text{which is} \quad
   \begin{bmatrix}
   \sum_W I_x I_x & \sum_W I_x I_y \\
   \sum_W I_x I_y & \sum_W I_y I_y
   \end{bmatrix}
   \begin{bmatrix} u \\ v \end{bmatrix}
   =
   \begin{bmatrix} -\sum_W I_x I_t \\ -\sum_W I_y I_t \end{bmatrix}

and then

.. math::
   :label: of-lk

   \mathbf{u} = (A^T A)^{-1} A^T B

**Why is this fast?** :math:`A^T A` is only a 2 x 2 matrix, for any size
of window. The spatial derivatives are in :math:`A^T A`. The time
derivative is only in :math:`A^T B`.

.. [#w] :math:`W`: the window, a square of :math:`n \times n` pixels
   around the pixel for which we want the flow. :math:`\sum_W`: sum over
   all pixels of the window. :math:`A^T`: the transpose of :math:`A`.

Step 6: when does it work?
~~~~~~~~~~~~~~~~~~~~~~~~~~

Lecture: `Lucas-Kanade Method <https://www.youtube.com/watch?v=6wMoHgpVUn8>`__.

.. sidebar:: Eigenvalues of :math:`A^T A`

   Two numbers, :math:`\lambda_1 \ge \lambda_2 \ge 0`. They say how strong
   the gradients of the window are, in the direction where they are
   strongest and in the direction at a right angle to it.

.. sidebar:: Well-conditioned

   A system for which a small error in the data gives only a small error
   in the solution. If a matrix is almost not invertible, the system is
   badly conditioned.

Equation :eq:`of-lk` needs the inverse of :math:`A^T A`. The lectures give
the conditions in terms of its two eigenvalues [#lam]_:

- :math:`A^T A` must be invertible: :math:`\det(A^T A) \ne 0`.
- :math:`A^T A` must be well-conditioned: :math:`\lambda_1 > \epsilon`
  and :math:`\lambda_2 > \epsilon`, and :math:`\lambda_1 \ge \lambda_2`
  but not :math:`\lambda_1 \ggg \lambda_2`.

To see what this means for an image, plot the gradient
:math:`(I_x, I_y)` of each pixel of a window as a point, and fit an
ellipse to the points. The long and the short axis of the ellipse
correspond to :math:`\lambda_1` and :math:`\lambda_2`. The lectures show
three types of window. :numref:`windows` shows the same three types on a
toy image.

.. figure:: figures/windows.png
   :name: windows
   :alt: Three windows of a toy image with their gradient plots and their constraint lines
   :width: 100%

   Three windows of 15 x 15 pixels in a toy image (mine) that moves by
   :math:`(0.6, 0.3)` pixels. Top row: the gradient of each pixel of the
   window, and the fitted ellipse. Bottom row: the constraint lines of the
   pixels of the window, one line for each third pixel. The star is the
   true flow. The red dot is the Lucas-Kanade solution, shown only where
   my code accepts the window. I drew the ellipse axes as the square
   roots of the eigenvalues divided by the number of pixels.

.. list-table:: The three types of window. The numbers are from my toy
   image in :numref:`windows`, not from the lectures.
   :header-rows: 1
   :widths: 16 24 30 30

   * - Window
     - Eigenvalues
     - What the equations look like
     - Result
   * - Smooth region (sky)
     - Both small. Toy: 0.00048 and 0.0004
     - All gradients are almost zero. The lines come from noise and go in
       all directions.
     - Not reliable. Toy: (0.08, 0.02), wrong
   * - Edge (roof)
     - :math:`\lambda_1 \ggg \lambda_2`. Toy: 0.90 and 0.0017
     - All gradients have the same direction. The lines are parallel.
     - Not reliable. This is the aperture problem. Toy: (0.43, 0.42),
       wrong
   * - Texture (ground)
     - Both large. Toy: 0.077 and 0.040
     - Gradients in many directions. The lines cross at one point.
     - Reliable. Toy: (0.59, 0.29), true value (0.6, 0.3)

**Why does the edge fail in this way?** Look at the toy result
:math:`(0.43, 0.42)`. It is not far from the constraint lines. It is a
point on the common line, near the place where the normal flow ends. The
window gives the normal flow correctly, and nothing about the flow along
the edge. "Moving the patch along the edge will not significantly change
its content."

.. [#lam] :math:`\lambda_1`, :math:`\lambda_2`: the larger and the smaller
   eigenvalue of :math:`A^T A`. :math:`\epsilon`: a small threshold. The
   lectures do not give a value for it.

Step 7: large motion, from coarse to fine
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Lecture: `Coarse-to-Fine Flow Estimation <https://www.youtube.com/watch?v=VSSyPskheaE>`__.

Assumption 2 said that the motion is small. For a point near the camera,
the motion between two frames can be tens of pixels. Then the Taylor
approximation :eq:`of-taylor` is not valid, and the constraint equation is
not valid (:numref:`brightness-1d`, right).

**The resolution pyramid.** Make smaller copies of the two frames. If the
frame has :math:`N \times N` pixels, the copies have
:math:`N/2 \times N/2`, :math:`N/4 \times N/4`, :math:`N/8 \times N/8`
pixels and so on. Each pixel of a copy is the mean of four pixels of the
next larger copy. A motion of 8 pixels in the original frame is a motion
of 1 pixel in the :math:`N/8` copy (:numref:`pyramid`). So we can make
the pyramid tall enough that the motion at the top is not more than 1
pixel for all points. There, the constraint equation is valid again.

.. figure:: figures/pyramid.png
   :name: pyramid
   :alt: Two frames at four sizes, with the motion of the tree at each size
   :width: 100%

   The resolution pyramid of the two frames of the toy scene. Here the
   tree moves 8 pixels and the wall moves 1 pixel at full size. Each time
   the size is divided by two, the motion is divided by two.

**The algorithm.** :numref:`coarse-to-fine` shows it.

1. At the lowest resolution, apply Lucas-Kanade to the two frames. This
   gives a first flow.
2. Go to the next higher resolution. Use the flow found so far to *warp*
   one frame towards the other: move each pixel by its flow. The flow came
   from a lower resolution, so the warped frame is not exactly the other
   frame. But it is near.
3. Apply Lucas-Kanade between the warped frame and the other frame. The
   motion that remains between them is small, because the warp removed
   the large motions. So this calculation works well.
4. Add the new flow to the flow found so far.
5. Do steps 2 to 4 again, up to the highest resolution. The result is the
   final flow at each pixel.

.. figure:: figures/coarse_to_fine.png
   :name: coarse-to-fine
   :alt: Three pyramid levels with Lucas-Kanade, warp and add operations
   :width: 100%

   Coarse-to-fine estimation, my redrawing of the lectures' diagram with
   the toy scene. Three levels are shown, the lowest resolution at the
   top. LK: Lucas-Kanade. The orange pictures show the horizontal flow
   found so far (dark red: the largest motion at that level). "x 2": when
   the flow goes to the next level, the picture becomes two times larger
   and each flow vector becomes two times longer. The pictures with the
   purple border are the warped frames. All pictures are outputs of the
   code below.

**One difference between the lectures and my code.** The lectures warp
the frame at time :math:`t` forwards: each pixel is pushed in the
direction of its flow. My code warps the frame at time
:math:`t + \delta t` backwards, because that is easier to write: for
each pixel of the first frame, it reads the second frame at the position
where the flow points. The idea is the same. :numref:`coarse-to-fine`
shows my version.

**Does it work?** On the toy scene, yes (:numref:`large-motion`). With one
level, Lucas-Kanade gives a mean flow of 1.04 pixels on the tree, where
the true value is 8. With a pyramid of four levels, it gives 7.98. These
are my numbers on a toy, not results from the lectures.

.. figure:: figures/large_motion.png
   :name: large-motion
   :alt: True horizontal flow, the result with one level and the result with a pyramid
   :width: 100%

   Horizontal flow :math:`u` for the toy scene (wall 1 pixel, tree 8
   pixels, frame of 256 x 256 pixels, window of 9 x 9 pixels). One level:
   the wall is correct, the tree is not. Pyramid of four levels: the tree
   is correct. Around the tree there is a border where the flow of the
   wall is wrong (see my notes at the end).

Step 8: the other approach, template matching
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Lecture: `Coarse-to-Fine Flow Estimation <https://www.youtube.com/watch?v=VSSyPskheaE>`__.

There is a brute-force approach with no derivatives. For each pixel of
the first frame, take a small window :math:`T` around it as a template.
Look for the window of the second frame that matches it best, inside a
search window :math:`S` [#ts]_. The difference between the two positions
is the flow vector.

The lectures give two problems.

- It is slow when the search window is large.
- Mismatches are possible. A patch of the first frame can match more than
  one patch of the second frame equally well.

:numref:`template` shows the second problem on the toy image. It is the
aperture problem again: a template on an edge matches equally well at all
positions along the edge.

.. figure:: figures/template.png
   :name: template
   :alt: Match error for all shifts of two templates, one on texture and one on an edge
   :width: 100%

   Template matching on the toy image (mine). The image moves by (5, 3)
   pixels (star). The colour is the match error for each possible shift
   of a 15 x 15 template (yellow: good match). I used the sum of squared
   differences as the error; the lectures do not name one here. Middle:
   the template on the ground has one clear best position. Right: the
   template on the roof edge has a long valley of good positions. "Near-best"
   is my count of the shifts with an error in the lowest 2% of the range.

.. [#ts] :math:`T`: template window, in the frame at time :math:`t`.
   :math:`S`: search window, the area of the frame at time
   :math:`t + \delta t` in which we look for the template.

A minimal implementation
~~~~~~~~~~~~~~~~~~~~~~~~

This is my code for Steps 3, 5, 6 and 7. It is not from the lectures. It
needs only numpy and scipy, and it made :numref:`coarse-to-fine` and
:numref:`large-motion`. The lectures give no value for the threshold on
:math:`\lambda_2`, so ``eps`` is my choice.

.. literalinclude:: lk_minimal.py
   :language: python
   :lines: 8-
   :end-before: if __name__

A test at the end of the file moves a random texture by a known distance.
For a true motion of 0.5 pixels, one level gives 0.48 and the pyramid
gives 0.50. For a true motion of 6 pixels, one level gives 0.81 and the
pyramid gives 5.99.

Results
-------

The lectures do not give tables of measured accuracy. The monograph says
that examples of computed flow "can be seen in the online video lecture";
I did not see them. The numbers on this page are from my toy scenes only.

Applications
~~~~~~~~~~~~

Lecture: `Applications of Optical Flow <https://www.youtube.com/watch?v=_6OJcLGuRQw>`__.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Application
     - How optical flow is used
   * - Optical mouse
     - The mouse contains a light source and a small camera that looks at
       the surface below it. The camera has a low resolution (for example
       64 x 64 pixels) and a high frame rate (for example 2000 frames
       each second). The flow between consecutive images is the motion of
       the mouse.
   * - Traffic monitoring
     - A stationary camera looks down at a highway. The plane of the
       highway is known in the coordinate frame of the camera. The flow
       of each vehicle is projected on this plane, which gives the speed
       of the vehicle.
   * - Video retiming
     - To make a video with a higher frame rate, calculate the flow
       between consecutive frames and use the flow vectors to
       interpolate the frames between them. Smartphones use this for
       slow-motion effects.
   * - Image stabilization
     - Calculate the flow between consecutive frames, then the *dominant
       flow*: how most points move. This is usually the motion of the
       background, caused by camera shake. Compensate for it.
   * - Face tracking
     - The flow of points on a face shows when a person blinks and how
       the lips move, and helps to recognize the expression.

Limitations and open questions
------------------------------

Stated in the lectures
~~~~~~~~~~~~~~~~~~~~~~

- Optical flow is not always the motion field (Step 2).
- One pixel gives only the normal flow (Step 4).
- Lucas-Kanade is not reliable in smooth regions and on edges (Step 6).
- The constraint equation is not valid for large motions. The pyramid is
  the answer to this (Step 7).
- Template matching is slow for a large search window and can give
  mismatches (Step 8).

My own notes from reading
~~~~~~~~~~~~~~~~~~~~~~~~~

- **Source.** I read the monograph, not the video transcripts. If a video
  says more than its slides and the monograph text, that part is not on
  this page.
- **Sign in the projection equation.** The slide draws the sensor behind
  the pinhole, where the image is upside down. Equation
  :eq:`of-projection` has no minus sign. I read it as the usual
  simplification with the image plane in front of the pinhole, and I drew
  :numref:`motion-field` in that way. This is my reading.
- **Sign of the normal flow.** The slide gives the normal flow vector as
  :math:`\frac{|I_t|}{I_x^2 + I_y^2} (I_x, I_y)`. From
  :eq:`of-constraint`, the point of the line nearest to the origin is
  :math:`\frac{-I_t}{I_x^2 + I_y^2} (I_x, I_y)` (my derivation). The two
  agree when :math:`I_t` is negative. When :math:`I_t` is positive, the
  normal flow points against the gradient. The length in :eq:`of-normal`
  is correct in both cases.
- **Ellipse and eigenvalues.** The monograph says that the two axes of
  the fitted ellipse "correspond to" the eigenvalues. :math:`A^T A`
  contains sums of squares, so for a usual ellipse fit the axis lengths
  go with the square roots of the eigenvalues (my calculation). The three
  cases stay the same.
- **Motion boundaries.** Assumption 3 is false for a window that contains
  both the tree and the wall. In :numref:`large-motion`, the pyramid
  result has a border around the tree where the wall gets a flow that is
  too large. On the wall, the mean error of :math:`u` is 0.85 pixels but
  the median is 0.12 pixels, so the error is in this border and not on
  all of the wall. Part of the border is also wall that the tree covers
  in the second frame; no method can find a match for it. The lectures do
  not discuss this case in the monograph text.
- **Flow at rejected windows.** The lectures say when a window is not
  reliable. They do not say what flow to give to such a pixel. My code
  gives zero.
- **How many levels?** The rule in the lectures is that the motion at the
  lowest resolution must be not more than 1 pixel. But the largest motion
  is not known before the flow is calculated, so the number of levels is
  a choice. Also, at the lowest resolution a small object can become
  smaller than the window; then its motion can be lost.
- **Other methods.** The reference list of the monograph has other
  methods (Horn and Schunck 1981, Black and Anandan 1993, Brox et al.
  2004). These six lectures explain only Lucas-Kanade and template
  matching.
