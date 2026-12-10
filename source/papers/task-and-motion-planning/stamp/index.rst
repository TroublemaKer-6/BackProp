STAMP: Differentiable Task and Motion Planning via Stein Variational Gradient Descent
=====================================================================================

:Authors: Yewon Lee, Andrew Z. Li, Philip Huang, Eric Heiden, Krishna Murthy Jatavallabhula, Fabian Damken, Kevin Smith, Derek Nowrouzezahrai, Fabio Ramos, Florian Shkurti
:Year: 2023
:Link: https://arxiv.org/abs/2310.01775
:Project page: https://rvl.cs.toronto.edu/stamp
:Read: 2026-11-26

TL;DR
-----

A robot plan has a discrete part (which action to take at each stage) and a
continuous part (how to move while taking it). Most planners search over the
discrete part and call a motion planner to check each candidate, which is slow
when candidates keep failing. STAMP turns the discrete choice into a vector of
real numbers, so the whole plan becomes one continuous vector. It then starts
about a thousand random plans on a GPU and improves all of them together,
using gradients from a differentiable physics simulator. The update rule,
Stein variational gradient descent, pulls each plan towards low cost and
pushes plans away from one another, so a single run ends with many different
working plans. On billiards and block pushing the paper reports that one run,
which returns hundreds of plans, takes about as long as a baseline takes to
return one.

Problem
-------

.. sidebar:: TAMP

   Task and motion planning. The task plan is a sequence of symbolic actions
   such as "pick cube 2" or "push the north side". The motion plan is the
   trajectory and the controls that carry those actions out.

.. sidebar:: Backtracking

   Returning to an earlier decision in a search tree after the branch below
   it failed, and trying a different branch.

A task and motion planning problem asks for two things at once: a sequence of
symbolic actions, and motions that make each action physically work. The
paper's pick-and-place example shows why the two cannot be solved separately.
Cube 1 must end up on target A or target B, but cubes 2 and 3 are sitting on
the targets. The task plan has to include moving one of them first, and
whether a given grasp or placement works depends on where everything is.

The usual approach is a tree search over task plans, with a motion planner
checking each candidate. The abstract names the weakness: the task plans come
out of the search without geometric information, so many of them fail at the
motion stage, and each failure costs a backtracking step. Tree search is also
hard to run in parallel, and most TAMP solvers return a single plan.

The authors want many different plans from one run. They give three reasons.
A set of plans lets you choose later by criteria you had not thought of.
Pushing for variety can turn up plans nobody expected. Finally, when TAMP
generates training data for imitation learning, varied demonstrations are
better for learning policies whose trajectories have several modes.

Key idea
--------

:numref:`stamp-fig-search` puts the two approaches side by side. STAMP
replaces the search with a population of candidate plans that are all
improved together by gradients.

.. figure:: figures/search_vs_stamp.png
   :name: stamp-fig-search
   :alt: Left, a search tree where four leaves are crossed out before a fifth is ticked. Right, seventy particle paths flowing from random starting points into three valleys of a landscape.
   :width: 100%

   Left: a search tries one task plan at a time and backs up when the motion
   planner fails. Right: paths of 70 particles under SVGD on a landscape with
   three valleys. Each valley stands for a different working plan, and every
   valley ends up with particles in it.

The method rests on three changes to the problem:

1. Planning is rewritten as sampling. Define a probability distribution over
   plans that is high where the cost is low, then draw samples from it.
2. Each discrete action is replaced by a real vector, with softmax as a
   smooth stand-in for "pick the largest entry". The plan is now a single
   continuous vector, and gradients exist for all of it.
3. The samples are drawn with SVGD, a method that moves a set of points
   (particles) with gradients and keeps them spread out. The gradients come
   from a differentiable simulator, and everything runs in parallel on a GPU.

Method
------

Each symbol has a footnote where it first appears, and the footnotes are
listed at the end of that step. Hover over a mark to read the note.

Step 1: planning as sampling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. sidebar:: Posterior, likelihood, prior

   Bayes' rule says posterior is proportional to likelihood times prior. The
   prior is what you believe about :math:`\theta` before any evidence. The
   likelihood says how well each :math:`\theta` explains the evidence. The
   posterior is the updated belief.

The paper asks for samples from

.. math::
   :label: stamp-posterior

   p(z_{1:K}, u_{0:KT-1} \mid O = 1).

Read it as: given that a plan is optimal, which plans is it likely to be?
A plan has :math:`K` [#k]_ phases of :math:`T` [#t]_ timesteps each. It is
the actions :math:`z_{1:K}` [#z]_ together with the controls
:math:`u_{0:KT-1}` [#u]_. The "evidence" here is the statement :math:`O = 1`
[#o]_. Writing the whole plan as :math:`\theta` [#theta]_ and applying Bayes'
rule,

.. math::
   :label: stamp-bayes

   p(\theta \mid O = 1) \;\propto\; p(O = 1 \mid \theta)\, p(\theta).

The likelihood is chosen so that cheaper plans are more likely to be optimal.
The cost :math:`C` [#c]_ is computed from the plan and from the simulated
states :math:`x_{0:KT}` [#x]_:

.. math::
   :label: stamp-likelihood

   p(O = 1 \mid \theta) \;\propto\; \exp\{-C(\theta, x_{0:KT})\}.

The prior :math:`p(\theta)` depends on the plan parameters alone, so the paper
uses it for constraints on those parameters, such as joint limits.

**Why is exp(-C) a sensible likelihood?** Three properties make it a
convenient choice. It is always positive, whatever the sign of the cost, so
it can be a probability once it is normalised. It reverses the order: a lower
cost gives a higher probability, and the plan with the lowest cost is the
most probable one. And differences in cost become ratios of probability. A
plan that costs 2 more than another is :math:`e^{-2} \approx 0.14` times as
probable. Multiplying the cost by a weight :math:`\beta` sharpens or flattens
the distribution, which is one way to read the :math:`\beta` coefficients in
the paper's cost functions. A fourth property, that its log is the cost with
a minus sign, is used next.

Taking logs of :eq:`stamp-bayes` and :eq:`stamp-likelihood` gives the
quantity the rest of the method works with:

.. math::
   :label: stamp-logpost

   \log p(\theta \mid O = 1) = -C(\theta, x_{0:KT}) + \log p(\theta) + \text{constant}.

.. figure:: figures/cost_to_probability.png
   :name: stamp-fig-cost
   :alt: Top, a cost curve with two valleys. Bottom, the curve exp of minus cost with two peaks at the same positions, and tick marks for samples clustered under the peaks.
   :width: 70%

   A made-up cost with two valleys, and the distribution it turns into. The
   ticks along the bottom are 90 samples: most fall near the deeper valley,
   and some land in the shallower one.

The unknown constant comes from the "proportional to" signs. It does not
matter, because the algorithm only ever uses the gradient with respect to
:math:`\theta`, and the gradient of a constant is zero. If the prior is flat,
that gradient is :math:`-\nabla_\theta C`, the ordinary downhill direction on
the cost. A plan that minimises the cost is a peak of this distribution, and
a problem with several good plans gives a distribution with several peaks.
Sampling from the distribution is how STAMP expects to find more than one.

.. [#k] :math:`K`: the number of action phases in a plan. It is fixed before
   planning.
.. [#t] :math:`T`: the number of simulation timesteps in each phase.
.. [#z] :math:`z_k`: the symbolic action in phase :math:`k`, written as a
   one-hot vector. :math:`z_{1:K}` is the whole task plan.
.. [#u] :math:`u_{0:KT-1}`: the controls at every timestep.
.. [#o] :math:`O`: a binary variable. :math:`O = 1` means "this plan is
   optimal".
.. [#theta] :math:`\theta`: one complete candidate plan. Later it is one
   particle: :math:`[a_{1:K}, u_{0:KT-1}]`, or :math:`[a_{1:K}, g_{1:K}]`
   with motion primitives.
.. [#c] :math:`C(\theta)`: the cost of a plan. Lower is better.
.. [#x] :math:`x_{0:KT}`: the simulated states. :math:`x_0` is given; the
   rest come from the simulator.

Step 2: SVGD, the sampler
~~~~~~~~~~~~~~~~~~~~~~~~~

.. sidebar:: Variational inference

   Approximating a distribution you cannot sample directly by adjusting a
   simpler object until it matches. In SVGD the simpler object is a set of
   particles.

.. sidebar:: Kernel

   A function :math:`k(\theta, \theta')` that is large when two particles are
   close and near zero when they are far apart. The common choice is the RBF
   kernel :math:`\exp(-\lVert\theta - \theta'\rVert^2 / h)`. The bandwidth
   :math:`h` sets what counts as close.

Stein variational gradient descent (Liu and Wang, 2016) takes :math:`n`
[#n]_ particles :math:`\theta_1, \dots, \theta_n` [#theta]_, started at
random, and moves them until they are spread out like samples from a target
distribution :math:`p`. One step updates every particle, using a kernel
:math:`k` [#kern]_ and a step size :math:`\epsilon` [#eps]_, by

.. math::
   :label: stamp-svgd

   \theta_i \leftarrow \theta_i + \frac{\epsilon}{n} \sum_{j=1}^{n}
   \Bigl[\,
   \underbrace{k(\theta_j, \theta_i)\, \nabla_{\theta_j} \log p(\theta_j)}_{\text{(A)}}
   \;+\;
   \underbrace{\nabla_{\theta_j} k(\theta_j, \theta_i)}_{\text{(B)}}
   \,\Bigr].

Term (A) collects the uphill direction :math:`\nabla \log p` measured at
every particle :math:`j`, weighted by how close :math:`j` is to :math:`i`.
Particle :math:`i` therefore moves towards higher probability, guided by its
own gradient and by its neighbours' gradients.

Term (B) is the slope of the kernel. The kernel is largest when :math:`j` and
:math:`i` coincide, so for an RBF kernel this slope points from :math:`j`
towards :math:`i`, and adding it to :math:`\theta_i` moves :math:`i` further
from :math:`j`. That is the repulsion. Without it, every particle would climb
to the nearest peak and sit there.

**Where does this update come from?** Liu and Wang (2016) ask the following
question. Suppose every particle is moved a small step, :math:`\theta
\leftarrow \theta + \epsilon\, \phi(\theta)`, by some smooth vector field
:math:`\phi`. Which :math:`\phi` makes the particles' distribution :math:`q`
approach the target :math:`p` fastest, measured by the KL divergence? If
:math:`\phi` is restricted to the unit ball of the function space defined by
a kernel :math:`k`, the answer has a closed form:

.. math::

   \phi^*(\theta) \;\propto\; \mathbb{E}_{\theta' \sim q}
   \bigl[\, k(\theta', \theta)\, \nabla_{\theta'} \log p(\theta')
   + \nabla_{\theta'} k(\theta', \theta) \,\bigr].

Replacing the expectation over :math:`q` by an average over the current
particles gives :eq:`stamp-svgd`. The two terms inside the bracket are terms
(A) and (B). The derivation is in their paper; STAMP uses the result as
given.

A two-particle example makes the two terms concrete. Take the target
:math:`p = \mathcal{N}(0, 1)`, so :math:`\nabla_\theta \log p(\theta) =
-\theta`. Put particles at :math:`\theta_1 = 1` and :math:`\theta_2 = 2`, and
use the kernel :math:`k(a, b) = \exp(-(a - b)^2 / 2)`, whose slope is
:math:`\nabla_a k(a, b) = -(a - b)\, k(a, b)`.

The kernel values are :math:`k_{11} = k_{22} = 1` and :math:`k_{12} = k_{21}
= e^{-1/2} \approx 0.607`.

For particle 1 (the sum over :math:`j = 1, 2`, then divided by :math:`n = 2`):

.. math::

   \text{(A)}:\quad & (-1)(1) + (-2)(0.607) = -2.213 \\
   \text{(B)}:\quad & 0 + \bigl(-(2 - 1)\bigr)(0.607) = -0.607 \\
   \text{update direction}:\quad & \tfrac{1}{2}(-2.213 - 0.607) = -1.410

For particle 2:

.. math::

   \text{(A)}:\quad & (-1)(0.607) + (-2)(1) = -2.607 \\
   \text{(B)}:\quad & \bigl(-(1 - 2)\bigr)(0.607) + 0 = +0.607 \\
   \text{update direction}:\quad & \tfrac{1}{2}(-2.607 + 0.607) = -1.000

Both particles move left, towards the peak at 0. Particle 1 moves faster
(1.41 against 1.00), so the gap between them grows. Term (B) is the reason:
it adds :math:`-0.303` to particle 1 and :math:`+0.303` to particle 2.
:numref:`stamp-fig-two-particles` draws these numbers as arrows.

.. figure:: figures/svgd_two_particles.png
   :name: stamp-fig-two-particles
   :alt: A bell curve with two particles at 1 and 2. Grey arrows pull both left, red arrows push them apart, black arrows show the sum.
   :width: 80%

   The worked example. Arrow lengths are the numbers computed above.

With many particles and a target that has several peaks, the same two terms
give :numref:`stamp-fig-mixture`. With term (A) alone the particles pile up
on the peaks. With both terms they settle into clouds that cover each peak.

.. figure:: figures/svgd_mixture.png
   :name: stamp-fig-mixture
   :alt: Three panels of 150 particles on a three-peak density: scattered at the start, collapsed onto the peaks without repulsion, and spread over the peaks with full SVGD.
   :width: 100%

   150 particles on a mixture of three Gaussians, run for these notes. The
   paper shows a similar experiment in which each particle also carries a
   discrete class.

The update :eq:`stamp-svgd` needs :math:`\nabla_\theta \log p`. By
:eq:`stamp-logpost` that is the gradient of the cost, and the cost depends on
simulated states, so the simulator has to be differentiable. It also needs
:math:`\theta` to be continuous, which a symbolic action is not. Step 3
deals with that.

.. [#n] :math:`n`: the number of particles. The experiments use 700 to 1300.
.. [#kern] :math:`k(\theta, \theta')`: the kernel, a similarity score
   between two particles.
.. [#eps] :math:`\epsilon`: the step size.

Step 3: making the discrete choice continuous
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. sidebar:: One-hot vector

   A vector with a single 1 and zeros elsewhere. With four actions,
   "the second action" is :math:`e_2 = (0, 1, 0, 0)`.

.. sidebar:: Softmax

   Turns any real vector into positive numbers that sum to 1:
   :math:`\operatorname{softmax}(a)_i = e^{a_i} / \sum_j e^{a_j}`. The largest
   entry gets the largest share.

The paper follows the discrete version of SVGD by Han et al. (2020). The
construction encodes the actions as vectors, relaxes them, checks that the
relaxation treats every action equally, and then builds the distribution to
sample.

To encode, each of the :math:`m` [#m]_ actions becomes a one-hot vector, so
:math:`\mathcal{Z} = \{e_1, \dots, e_m\}` [#zset]_, and a task plan
:math:`z_{1:K}` [#z]_ is a stack of :math:`K` [#k]_ one-hot vectors.

To relax, replace each :math:`z_k` by an unconstrained vector :math:`a_k \in
\mathbb{R}^m` [#a]_. Two maps connect :math:`a` back to actions, a hard one
that gives :math:`z` and a smooth one that gives :math:`\tilde{z}`
[#ztilde]_:

.. math::
   :label: stamp-gamma

   \Gamma(a_{1:K}) &= \bigl[\max\{a_1\}, \dots, \max\{a_K\}\bigr]^\top = z_{1:K} \\
   \tilde{\Gamma}(a_{1:K}) &= \bigl[\operatorname{softmax}\{a_1\}, \dots, \operatorname{softmax}\{a_K\}\bigr]^\top = \tilde{z}_{1:K}

Here :math:`\max\{a_k\}` means the one-hot vector that marks the largest
entry of :math:`a_k` (what code usually calls a one-hot argmax). For example,
with :math:`a_k = (2, 0.5, -1, 0)`:

.. math::

   \max\{a_k\} = (1, 0, 0, 0), \qquad
   \operatorname{softmax}\{a_k\} \approx (0.710,\ 0.158,\ 0.035,\ 0.096).

.. figure:: figures/soft_action.png
   :name: stamp-fig-soft
   :alt: Four panels. Bars for the four free numbers, bars for their softmax, a block pushed on all four sides with arrows of different thickness, and a block pushed on the north side only.
   :width: 100%

   The same example as a picture, for the block-pushing actions (push the
   north, east, south or west side). Arrow thickness is the softmax share.

:math:`\Gamma` is used once, at the very end, to read the task plan off a
particle. :math:`\tilde{\Gamma}` is used during optimisation. The hard map is
flat everywhere except at the boundaries where the largest entry changes, so
its gradient carries no information. Softmax changes smoothly, so the cost
can tell :math:`a_k` which way to move
(:numref:`stamp-fig-relaxation`).

.. figure:: figures/relaxation.png
   :name: stamp-fig-relaxation
   :alt: Left, a square split along its diagonal into two triangles of equal area. Middle, the same square with a smooth colour gradient across the diagonal. Right, a step function next to a sigmoid.
   :width: 100%

   The case :math:`m = 2`. Left: the hard map splits the square
   :math:`[-u, u]^2` into two halves of equal area. Middle and right: softmax
   makes the same split with a smooth transition.

Next comes the fairness check. Han et al.'s construction needs a base
distribution :math:`p_0` [#p0]_ over :math:`a` that :math:`\Gamma` divides into
parts of equal probability, one part per discrete value. The paper takes
:math:`p_0` uniform on the box :math:`[-u, u]^{mK}` and proves the split is
even in its Appendix A. For one phase (:math:`K = 1`) the claim is that, for
every action :math:`e_i`,

.. math::
   :label: stamp-even

   \int_{\mathbb{R}^m} p_0(a)\; \mathbb{I}\bigl[e_i = \max\{a\}\bigr]\, \mathrm{d}a = \frac{1}{m}.

In words: draw :math:`a` uniformly from the box, and entry :math:`i` is the
largest with probability :math:`1/m`. The proof, one step at a time:

1. Inside the box :math:`p_0 = 1/(2u)^m`, and outside it is zero. Pull the
   constant out and integrate over the box only:

   .. math::

      \frac{1}{(2u)^m} \int_{-u}^{u} \!\!\cdots\! \int_{-u}^{u}
      \mathbb{I}\bigl[e_i = \max\{a\}\bigr]\, \mathrm{d}a_1 \cdots \mathrm{d}a_m

2. "Entry :math:`i` is the largest" means :math:`a_i > a_j` for every other
   :math:`j`, so the indicator is a product of :math:`m - 1` simpler ones:

   .. math::

      \mathbb{I}\bigl[e_i = \max\{a\}\bigr] = \prod_{j \neq i} \mathbb{I}[a_i > a_j]

3. Hold :math:`a_i` fixed. Each other coordinate :math:`a_j` is then free to
   range over :math:`[-u, a_i)`, an interval of length :math:`a_i + u`, and
   the coordinates do not interact. The inner integrals multiply to
   :math:`(a_i + u)^{m-1}`.

4. Integrate over :math:`a_i`:

   .. math::

      \frac{1}{(2u)^m} \int_{-u}^{u} (a_i + u)^{m-1}\, \mathrm{d}a_i
      = \frac{1}{(2u)^m} \cdot \frac{(2u)^m}{m} = \frac{1}{m}.

For :math:`K` phases, the box is a product of :math:`K` smaller boxes and the
indicator is a product of :math:`K` per-phase indicators, so the integral
factorises into :math:`K` copies of the result above. Each copy contributes
:math:`(2u)^m / m`, and

.. math::

   \frac{1}{(2u)^{mK}} \Bigl(\frac{(2u)^m}{m}\Bigr)^{K} = \frac{1}{m^K},

which is one share for each of the :math:`m^K` possible task plans.

**A shorter argument.** Symmetry gives the same answer without integrating.
The uniform distribution on the box does not change if you swap two
coordinates. So "entry 1 is the largest" and "entry 2 is the largest" have
the same probability, and the same holds for every pair. Ties have
probability zero. Exactly one entry is the largest, so the :math:`m` equal
probabilities sum to 1, and each is :math:`1/m`.

The argument uses only the fact that the entries are exchangeable. It would
hold for any base distribution with that property, such as a standard
Gaussian. The paper's choice of a uniform distribution has a separate
advantage: its density is constant inside the box, so it contributes nothing
to the gradient and can be dropped.

A numerical check, drawing 400,000 samples uniformly from :math:`[-5, 5]^m`
and counting where the largest entry falls:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - :math:`m`
     - Share of samples with the largest entry at each position
   * - 2
     - 0.500, 0.500
   * - 3
     - 0.332, 0.334, 0.334
   * - 4
     - 0.250, 0.249, 0.250, 0.251

With the split confirmed, the surrogate distribution :math:`\rho` [#rho]_
that SVGD samples is

.. math::
   :label: stamp-surrogate

   \rho(a_{1:K}, u_{0:KT-1} \mid O = 1) \;\propto\;
   p_0(a_{1:K})\; p\bigl(\tilde{\Gamma}(a_{1:K}),\, u_{0:KT-1} \mid O = 1\bigr).

The second factor is the posterior from Step 1 with the soft action
:math:`\tilde{z}` put in where the hard action :math:`z` used to be. The
first factor is constant inside the box. The paper makes :math:`u` large
enough that particles never reach the boundary, and drops :math:`p_0`.
Combining with :eq:`stamp-logpost`,

.. math::
   :label: stamp-logrho

   \log \rho(\theta \mid O = 1) = -C(\theta, x_{0:KT}) + \log p(\theta) + \text{constant},
   \qquad \theta = [a_{1:K}, u_{0:KT-1}]^\top,

where the cost is now computed from :math:`\tilde{z}_{1:K} =
\tilde{\Gamma}(a_{1:K})`. Every quantity in :eq:`stamp-logrho` is a
differentiable function of :math:`\theta`.

The update rule for the discrete version of SVGD changes :eq:`stamp-svgd` in
one respect. Each particle :math:`j` gets a weight in the sum:

.. math::
   :label: stamp-dsvgd

   \Delta\theta_i = \sum_{j=1}^{n} \frac{w_j}{w}
   \Bigl[ k(\theta_j, \theta_i)\, \nabla_{\theta_j} \log \rho(\theta_j)
   + \nabla_{\theta_j} k(\theta_j, \theta_i) \Bigr],
   \qquad
   w_j = \frac{\tilde{p}\bigl(\tilde{\Gamma}(\theta_j)\bigr)}{p\bigl(\Gamma(\theta_j)\bigr)},
   \qquad w = \sum_j w_j,

followed by :math:`\theta_i \leftarrow \theta_i + \epsilon\, \Delta\theta_i`.
The weight compares two evaluations of the same particle: the density with
the soft action in the numerator, and the density with the hard action in the
denominator. When a particle's softmax output is already close to one-hot the
two agree and the weight is close to 1. The weights and their derivation come
from Han et al.; the STAMP paper quotes the formula without rederiving it.

**What do the weights do, with numbers?** For densities of the form
:math:`\exp(-C)` the weight is

.. math::

   w_j = \frac{\exp(-C_\text{soft})}{\exp(-C_\text{hard})} = \exp(C_\text{hard} - C_\text{soft}).

Take a cost of the form :math:`\tilde{z} \cdot \mathbf{L}`, where
:math:`\mathbf{L}` holds one loss per action (the pick-and-place cost in
Step 6 has this form). Let there be three actions with losses
:math:`\mathbf{L} = (0.5, 4, 6)` and a particle with :math:`\tilde{z} =
(0.71, 0.16, 0.13)`. The soft cost is :math:`0.355 + 0.64 + 0.78 = 1.775`.
The hard action is action 1, so the hard cost is 0.5. The weight is
:math:`\exp(0.5 - 1.775) = \exp(-1.275) \approx 0.28`. For a particle that
has nearly committed, :math:`\tilde{z} = (0.98, 0.01, 0.01)`, the soft cost
is :math:`0.49 + 0.04 + 0.06 = 0.59` and the weight is :math:`\exp(-0.09)
\approx 0.91`.

In this example, a particle whose soft blend still mixes in expensive actions
looks worse under the surrogate than its decoded plan really is, and its
weight is small. A committed particle has weight near 1. I have only checked
this on examples of this form. The general justification is in Han et al.
(2020), where the weights correct for the gap between the surrogate and the
true discrete distribution.

.. [#m] :math:`m`: the number of symbolic actions. For block pushing,
   :math:`m = 4` (north, east, south, west).
.. [#zset] :math:`\mathcal{Z}`: the set of symbolic actions.
.. [#a] :math:`a_k`: the relaxed action of phase :math:`k`: :math:`m`
   unconstrained real numbers that stand in for :math:`z_k`.
.. [#ztilde] :math:`\tilde{z}_k`: :math:`\operatorname{softmax}(a_k)`, the
   smooth version of :math:`z_k`.
.. [#p0] :math:`p_0`: the base distribution over the relaxed actions. The
   paper takes it uniform on the box :math:`[-u, u]^{mK}`.
.. [#rho] :math:`\rho`: the continuous surrogate distribution that SVGD
   actually samples.

Step 4: fewer numbers per plan with motion primitives
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. sidebar:: DMP

   Dynamic motion primitive. A spring-damper system pulled towards a goal,
   plus a learned extra force that shapes the path. Give it a start and a
   goal and it produces a whole trajectory in the style of the
   demonstrations it was trained on.

A particle :math:`[a_{1:K}, u_{0:KT-1}]` [#theta]_ holds one control for every
timestep, which is a lot of dimensions. The paper's alternative is to let the
particle hold a goal pose :math:`g_k` [#g]_ per phase, :math:`\theta =
[a_{1:K}, g_{1:K}]`, and
let a pretrained motion primitive fill in the trajectory from each goal. A
tracking controller turns the trajectory into controls. The primitives are
trained offline from demonstrations, one bank per action.

The primitive is the system (the paper's Appendix B)

.. math::
   :label: stamp-dmp

   \tau \dot{v} &= K(g - x) - Dv - K(g - x_0)\,s + K f(s) \\
   \tau \dot{x} &= v \\
   \tau \dot{s} &= -\alpha s
   \qquad\qquad f(s) = \frac{\sum_i w_i\, \psi_i(s)\, s}{\sum_i \psi_i(s)}

.. figure:: figures/dmp.png
   :name: stamp-fig-dmp
   :alt: Left, three trajectories with the same wiggle that settle at three different goal values, and a dashed plain spring response. Right, the phase variable decaying from one to zero.
   :width: 95%

   The equations above integrated for three goals, with made-up weights
   standing in for a learned shape. Changing the single number :math:`g`
   moves the whole trajectory.

Note that :math:`K` here is a spring constant, a different quantity from the
number of phases. Reading the first line term by term: :math:`K(g - x)` is a
spring pulling the position :math:`x` to the goal :math:`g`; :math:`-Dv` is
damping; :math:`f(s)` is the learned force, a weighted mix of basis functions
:math:`\psi_i`; and :math:`-K(g - x_0)s` offsets the spring's initial pull
while :math:`s` is large. The phase variable :math:`s` decays exponentially
to zero by the third line. Both the learned force and the offset are
multiplied by :math:`s`, so they fade out and leave a damped spring that
settles at :math:`g`. The goal :math:`g` enters these equations smoothly, so
gradients can pass from the cost back to :math:`g`.

.. [#g] :math:`g_k`: the goal pose at the end of phase :math:`k`. With motion
   primitives it replaces the controls of that phase in the particle.

Step 5: the algorithm
~~~~~~~~~~~~~~~~~~~~~

.. sidebar:: Differentiable simulator

   A physics simulator that can also report how its output states would
   change if its inputs changed slightly. The paper uses NVIDIA Warp with a
   semi-implicit Euler integrator.

.. code-block:: text

   initialise n particles theta_i = [a_1:K, u_0:KT-1]_i at random
   phase = SVGD
   while not converged:
       # all three lines run for every particle in parallel on the GPU
       x_i      = simulate(x_0, theta_i)
       log_rho_i = -C(theta_i, x_i) + log prior(theta_i)
       grad_i   = d log_rho_i / d theta_i        # backprop through the simulator

       if phase == SVGD:
           delta_i = (1/w) * sum_j w_j * [ grad_j * k(theta_j, theta_i)
                                           + d k(theta_j, theta_i) / d theta_j ]
           if inference converged: phase = SGD
       else:
           delta_i = grad_i

       theta_i = theta_i + eps * delta_i
   read the task plan off each particle: z = max(a)

The second phase exists because of the repulsion term. It keeps particles
spread around each optimum, which is what sampling should do, but it also
holds them slightly away from the optimum itself. Once SVGD has distributed
the particles over the good regions, the algorithm switches to plain gradient
steps on :math:`\log \rho` [#rho]_, with no interaction between particles, and each
particle climbs to its nearest optimum.

:numref:`stamp-fig-toy` runs this recipe on a small problem made up for these
notes. Each plan has one discrete choice (which of three targets to aim for)
and one continuous choice (a point in the plane). The cost is
:math:`\tilde{z} \cdot \mathbf{L}(x)`, where :math:`L_i(x)` is the scaled
squared distance from :math:`x` to target :math:`i`. Colour shows the action
decoded by :math:`\max\{a\}`.

.. figure:: figures/toy_hybrid.png
   :name: stamp-fig-toy
   :alt: Three scatter plots and a cost curve. Particles start with random positions and colours, form three single-colour clouds after SVGD, collapse onto the three targets after SGD. The cost curve plateaus during SVGD and drops sharply after the switch.
   :width: 100%

   A toy hybrid problem with 240 particles: 600 SVGD steps using
   :eq:`stamp-dsvgd`, then 300 SGD steps. After SVGD, 98% of particles carry
   the colour of the target they are nearest to. After SGD all of them do,
   and the mean cost falls from 1.25 to below 0.001.

The cost curve on the right has the same shape as the paper's loss curves: a
plateau while repulsion is active and a sharp drop after the switch.

**The toy problem in detail.** It is not from the paper. A plan has a
discrete choice :math:`z \in \{e_1, e_2, e_3\}` (which of three targets) and
a continuous choice :math:`x \in \mathbb{R}^2` (a point). The targets are at
:math:`\mu_1 = (-2, -1.2)`, :math:`\mu_2 = (2, -1.2)`, :math:`\mu_3 = (0, 2)`.
The cost of a plan is the scaled squared distance to the chosen target:

.. math::

   C(z, x) = \sum_{i=1}^{3} z_i\, L_i(x),
   \qquad L_i(x) = \frac{\lVert x - \mu_i \rVert^2}{2 \sigma^2},
   \qquad \sigma = 0.7 .

There are three optimal plans, one per target. A particle is :math:`\theta =
[a, x]` with :math:`a \in \mathbb{R}^3`, the relaxed cost uses
:math:`\tilde{z} = \operatorname{softmax}(a)`, and :math:`\log \rho =
-\tilde{z} \cdot \mathbf{L}(x)`.

Settings: 240 particles, :math:`a` uniform in :math:`[-1, 1]^3` and :math:`x`
uniform in :math:`[-3.5, 3.5]^2` at the start. The kernel is an RBF over the
features :math:`[2 \operatorname{softmax}(a),\, x]` with the bandwidth set by
the median heuristic, following the paper's choice of putting the softmax
output in the kernel. The SVGD phase runs 600 steps of the weighted update
with step size 0.1, then the SGD phase runs 300 steps with step size 0.02.

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Stage
     - Particles per decoded action
     - Decoded action matches nearest target
     - Mean cost of decoded plans
   * - Start
     - 74, 79, 87
     - 31%
     - 14.2
   * - After SVGD
     - 69, 73, 98
     - 98%
     - 1.25
   * - After SGD
     - 69, 72, 99
     - 100%
     - 0.0002

After SVGD the mean cost sits near 1.25 because repulsion keeps each cloud
spread around its target. The SGD phase removes that spread. The code is in
``figures/make_figures.py`` in this paper's folder; running it prints these
numbers.

Step 6: writing the cost for a real problem
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The algorithm is generic. The work in applying it is writing a cost
:math:`C(\theta)` [#c]_ that is differentiable and whose minima are valid plans.
The paper's three examples each handle the discrete part differently.

Billiards
^^^^^^^^^

.. sidebar:: Softmin, soft maximum

   A weighted average over a list of numbers where the weights favour the
   smallest (softmin) or the largest (soft maximum). It approximates min or
   max and stays differentiable.

.. figure:: figures/billiards_plans.png
   :name: stamp-fig-billiards
   :alt: A billiards table seen from above with a cue ball, a target ball and two pockets. Four coloured paths lead from the cue ball to the target ball: direct, off the top wall, off the bottom wall and off the left wall.
   :width: 85%

   Four task plans for the same shot. Each is a different set of walls, and
   each needs its own velocity. Geometry sketch only, with no physics
   simulated.

The continuous variable is the cue ball's initial velocity :math:`u_0 \in
\mathbb{R}^2`. The discrete plan is which of the four walls the cue ball hits
before reaching the target ball, :math:`z \in \{0, 1\}^4`. The cost is

.. math::

   C(\theta) = \beta_\text{aim} L_\text{aim} + \beta_\text{target} L_\text{target}.

:math:`L_\text{target}` is the squared distance from the target ball's final
position to the nearer pocket. :math:`L_\text{aim}` is a softmin over time of
the gap between the two balls' surfaces, so it is small when the cue ball
touches the target ball at some point.

Here the walls hit are a consequence of the velocity, so they need no
variables of their own. Appendix C defines a soft wall-hit value for each
wall :math:`i` in three steps. First, a per-timestep closeness score that is
large when the cue ball is at the wall:

.. math::

   d_t = -\alpha \cdot \text{SignedDistance}(x_t^\text{cue}, \text{wall}_i) + \beta .

Second, a soft maximum of that score over the timesteps before the balls
touch (:math:`t_c` is the contact time):

.. math::

   d_\text{weighted} = \sum_{t=1}^{t_c} \sigma_t\, d_t,
   \qquad \sigma_t = \frac{\exp(d_t)}{\sum_{k=1}^{t_c} \exp(d_k)} .

Third, a sigmoid to squash the result into :math:`(0, 1)`:

.. math::

   z_i = \frac{1}{1 + \exp(-d_\text{weighted})} .

The particle is just :math:`\theta = [u_0]`. The soft wall-hit vector enters
through the kernel, which measures distance in velocity and in wall hits,
each with its own bandwidth:

.. math::

   k(\theta, \theta') = \exp\Bigl\{
   -\frac{\lVert \theta - \theta' \rVert^2}{s_v^2}
   -\frac{\lVert z_{1:4}(\theta) - z_{1:4}(\theta') \rVert^2}{s_z^2}
   \Bigr\}.

Two shots with similar velocities and the same wall sequence repel strongly.
Two shots that use different walls already count as far apart. The repulsion
term therefore spreads particles across task plans as well as across
velocities.

Block pushing
^^^^^^^^^^^^^

The task plan is which side of the block to push in each of :math:`K` [#k]_
pushes. A particle is :math:`\theta = [a_1, \dots, a_K, g_1, \dots, g_K]`
[#theta]_ with :math:`a_k \in \mathbb{R}^4` [#a]_ and a goal pose [#g]_ :math:`g_k = (g_k^x, g_k^y,
g_k^\phi)` after each push. The cost is

.. math::

   C(\theta) = \beta_\text{target} L_\text{target}(x_{KT}) + \beta_\text{traj} L_\text{traj}(g_{1:K}^{x,y}).

:math:`L_\text{target}` penalises distance between the block and the goal
region at the final timestep. :math:`L_\text{traj}` penalises detours. With
:math:`D` the Manhattan distance and :math:`g_0` the block's start,

.. math::

   L_\text{traj} = \sum_{k=1}^{K} \Bigl[ D(g_{k-1}, g_k) + D(g_k, g_K) - D(g_{k-1}, g_K) \Bigr].

Each bracket compares the route from :math:`g_{k-1}` to the final goal via
:math:`g_k` with the direct route. By the triangle inequality the bracket is
never negative, and it is zero when :math:`g_k` adds no extra distance.

.. figure:: figures/detour_loss.png
   :name: stamp-fig-detour
   :alt: A grid with a start point and a goal star. A green waypoint inside the rectangle between them adds no distance. A red waypoint outside it adds two units.
   :width: 55%

   One bracket of the detour loss for two candidate waypoints.

This example also shows the split between likelihood and prior from Step 1.
The target loss depends on simulated states, so it is the likelihood,
:math:`\exp(-\beta_\text{target} L_\text{target})`. The trajectory loss
depends only on the particle's own goals, so it is the prior.

The kernel is a weighted sum over pushes of an RBF kernel on the goal
positions, an RBF kernel on :math:`\operatorname{softmax}(a_k)`, and a von
Mises kernel on the angle :math:`g_k^\phi`, which handles the wrap-around at
:math:`2\pi`.

Pick-and-place
^^^^^^^^^^^^^^

.. sidebar:: Precondition, postcondition

   What must be true before a symbolic action can start, and what it makes
   true when it ends. ``pick(cube)`` requires a free gripper and results in
   the gripper holding the cube.

The actions are ``pick(cube)`` and ``place(cube)`` for each of three cubes,
and they come with logical conditions:

.. list-table::
   :header-rows: 1
   :widths: 20 45 35

   * - Action
     - Preconditions
     - Postconditions
   * - ``pick(cube)``
     - ``eeFree``, ``canGrasp(cube, g)``
     - ``eeHolding(cube)``
   * - ``place(cube)``
     - ``eeHolding(cube)``, ``canPlace(cube, g)``
     - ``eeFree``

Each condition gets a differentiable loss that is zero or near zero when the
condition holds. For instance, :math:`L_\texttt{eeHolding(c)}` is the
distance from gripper to cube plus the distance between the gripper fingers,
which is small exactly when the fingers are closed on the cube. The loss for
an action :math:`z` adds up its conditions, with preconditions evaluated at
the start of the phase and postconditions at the end:

.. math::
   :label: stamp-prepost

   L_z = \sum_{i \in \text{pre}(z)} \gamma_i\, L_i(x_{t_0}, g)
   + \sum_{j \in \text{post}(z)} \gamma_j\, L_j(x_{t_T}).

Stack these into a vector :math:`\mathbf{L}_z` with one entry per action. The
total cost is

.. math::
   :label: stamp-cost-pp

   C(\theta) = \sum_{k=1}^{K} \Bigl( \tilde{z}_k \cdot \mathbf{L}_z(x_{(k-1)T+1:kT}) + L_\text{target}(x_{kT}) \Bigr).

The dot product :math:`\tilde{z}_k \cdot \mathbf{L}_z` [#ztilde]_ is where the relaxed
action meets the logic. If :math:`\tilde{z}_k` were one-hot, the dot product
would select the loss of the one chosen action. With softmax weights it is a
blend, and its gradient with respect to :math:`a_k` shifts weight towards the
actions whose conditions are currently cheapest to satisfy. The symbolic
choice is thereby steered by the simulated geometry, which is the information
that the tree search in the Problem section lacked.

**How does the gradient reach the relaxed action?** Write :math:`\bar{L} =
\tilde{z} \cdot \mathbf{L}` for the blended loss of one phase. The softmax
derivative is :math:`\partial \tilde{z}_j / \partial a_i = \tilde{z}_j
(\delta_{ij} - \tilde{z}_i)`, where :math:`\delta_{ij}` is 1 if :math:`i = j`
and 0 otherwise. Then

.. math::

   \frac{\partial \bar{L}}{\partial a_i}
   = \sum_j L_j\, \tilde{z}_j (\delta_{ij} - \tilde{z}_i)
   = \tilde{z}_i L_i - \tilde{z}_i \sum_j \tilde{z}_j L_j
   = \tilde{z}_i\, (L_i - \bar{L}).

The sign depends on whether action :math:`i` is better or worse than the
current blend. Moving against the gradient raises :math:`a_i` for actions
with below-average loss and lowers it for the others.

With the numbers of the weight example in Step 3: :math:`\tilde{z} = (0.71,
0.16, 0.13)`, :math:`\mathbf{L} = (0.5, 4, 6)` and :math:`\bar{L} = 1.775`.
The descent direction :math:`-\tilde{z}_i (L_i - \bar{L})` is

.. math::

   (\,+0.905,\ -0.356,\ -0.549\,).

Action 1, whose conditions are nearly satisfied, gains weight, and the other
two lose it. The three numbers sum to zero, which is always the case: softmax
ignores a constant added to every entry of :math:`a`, so the gradient has no
component in that direction.

The target loss is a sum over cubes, each weighted by a soft indicator of
whether the gripper is holding that cube, so the cube in hand dominates the
gradient.

Since :eq:`stamp-cost-pp` is a sum over phases, and each term depends only on
that phase's states, the paper optimises phase by phase. This avoids
backpropagating through the full trajectory, where gradients can explode.

Results
-------

The experiments are in simulation (Warp) for all three problems and on a
Franka Panda arm for block pushing. The baselines are built on PDDLStream and
Diverse LGP.

Runtime, from the paper's Table I (10 seeds, 1100 particles, at most 2
pushes):

.. list-table::
   :header-rows: 1
   :widths: 18 26 28 28

   * - Problem
     - Method
     - Time per solution (s)
     - Runtime (s)
   * - Billiards
     - Diverse LGP
     - 7.5 ± 0.9
     - 7.5 ± 0.9
   * - Billiards
     - PDDLStream
     - 5.7 ± 0.8
     - 5.7 ± 0.8
   * - Billiards
     - STAMP
     - 0.068 ± 0.007
     - 6.94 ± 0.06
   * - Pusher
     - Diverse LGP
     - 22.6 ± 7.6
     - 22.6 ± 7.6
   * - Pusher
     - PDDLStream
     - 22.2 ± 0.1
     - 110.9 ± 0.7
   * - Pusher
     - STAMP
     - 0.0157 ± 0.0004
     - 12.92 ± 0.04

A STAMP run costs about the same wall-clock time as one baseline run, and the
difference is in how many plans come out. The paper's histograms report 104
billiards solutions in 6.94 s and 825 pushing solutions in 12.92 s, spread
over several task plans. To get a comparable histogram the baselines were
invoked 104 and 150 times.

Scaling, from Tables II and III:

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * - Particles
     - Billiards (s)
     - Pusher (s)
   * - 700
     - 6.30 ± 0.07
     - 12.53 ± 0.05
   * - 900
     - 6.55 ± 0.04
     - 12.74 ± 0.03
   * - 1100
     - 6.94 ± 0.06
     - 12.92 ± 0.04
   * - 1300
     - 7.71 ± 0.12
     - 13.22 ± 0.06

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * - Max pushes
     - Particle dimension
     - Pusher runtime (s)
   * - 2
     - 16
     - 12.92 ± 0.04
   * - 3
     - 24
     - 12.93 ± 0.04
   * - 4
     - 32
     - 13.26 ± 0.03
   * - 5
     - 40
     - 13.57 ± 0.03

Nearly doubling the particle count (700 to 1300) adds 22% to the billiards
runtime and about 5% to the pusher runtime. Going from 16 to 40 dimensions adds 5%.

On the SGD phase, the paper's loss curves compare SVGD followed by SGD against
SVGD alone for the same number of iterations. SVGD alone converges slowly or
poorly.

On the real robot, block poses came from AprilTags and the arm tracked
STAMP's trajectories directly, over three cube and target layouts. Several
returned trajectories involved rotations that did not work under real
friction. The lowest-loss plan from each of the 3 to 5 most common task plans
did solve the problem.

Limitations and open questions
------------------------------

Stated in the paper:

- Gradients through a differentiable simulator can explode over long
  horizons. The phase-by-phase optimisation is a workaround that depends on
  the cost being a sum over phases.
- Some plans that work in simulation fail on the robot because real friction
  differs.
- The number of phases :math:`K` is assumed before planning.

My own notes from reading:

- Every problem needed hand-written differentiable losses for its conditions,
  a custom kernel, and loss weights (:math:`\beta`, :math:`\gamma`,
  :math:`\alpha`). Block pushing and pick-and-place also needed motion
  primitives trained from demonstrations. The method removes the search but
  moves effort into this modelling.
- The runtime tables cover billiards and block pushing. Pick-and-place, the
  problem with real preconditions and the longest horizon, has example
  solutions shown and no timing or baseline comparison.
- With 1100 particles the billiards run yields 104 solutions. If Table I and
  the histogram figure describe the same runs, about one particle in ten ends as a valid
  shot. The paper does not say what happens to the rest.
- Table III gives 8 dimensions per push, while the text's particle has
  :math:`a_k \in \mathbb{R}^4` and :math:`g_k \in \mathbb{R}^3`, which is 7.
  I could not find the eighth.
- The size of :math:`u_{0:KT-1}` is written as both :math:`\mathbb{R}^{KT}`
  and :math:`\mathbb{R}^{KT-1}`, and the holding indicator :math:`\omega_c`
  in Appendix E has :math:`+d_{\text{ee-}c}` where the matching
  :math:`L_\texttt{eeFree}` formula has :math:`-d_{\text{ee-}c}`. These look
  like typos but I have not confirmed which form the code uses.
- The baselines were adapted by the authors to produce varied plans (forcing
  PDDLStream onto different task plans, blocking found plans in Diverse LGP),
  so the comparison is against those adaptations.

References
----------

- Q. Liu and D. Wang, "Stein variational gradient descent: a general purpose
  Bayesian inference algorithm", 2016. https://arxiv.org/abs/1608.04471
- J. Han, F. Ding, X. Liu, L. Torresani, J. Peng, and Q. Liu, "Stein
  variational inference for discrete distributions", 2020.
  https://arxiv.org/abs/2003.00605
