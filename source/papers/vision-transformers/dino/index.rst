DINO: Emerging Properties in Self-Supervised Vision Transformers
================================================================

:Authors: Mathilde Caron, Hugo Touvron, Ishan Misra, Hervé Jégou, Julien Mairal, Piotr Bojanowski, Armand Joulin
:Year: 2021 (ICCV; on arXiv since April 2021)
:Link: https://arxiv.org/abs/2104.14294
:Code: https://github.com/facebookresearch/dino
:Read: 2026-12-09

TL;DR
-----

DINO trains a Vision Transformer without any labels. Two copies of the same
network look at different crops of one image. One copy, the student, is
trained to give the same output as the other copy, the teacher. The teacher
is not trained by gradients; its weights are a slow moving average of the
student's weights. Two small operations on the teacher's output, centering
and sharpening, stop both networks from giving the same answer for every
image. The paper's name for this is self-**di**\ stillation with **no**
labels. A ViT trained this way has two properties that a supervised ViT does
not show as clearly. Its attention maps outline the objects in the image, and
its features are good enough that a nearest-neighbour classifier with no
training reaches 78.3% on ImageNet.

This page builds on :doc:`the ViT walkthrough <../vit/index>`: patches,
tokens, the ``[class]`` token and attention are explained there.

Problem
-------

.. sidebar:: Self-supervised learning

   Training on a task that is made from the data itself, with no human
   labels. The task is a means: the goal is a network whose features are
   useful for other tasks.

.. sidebar:: Features

   The vector a network computes for an image before any task-specific
   layer. For a ViT it is usually the output of the ``[class]`` token.

.. sidebar:: Collapse

   The failure in which a self-supervised network gives the same output for
   every input. The training loss can be perfect and the features useless.

:doc:`ViT <../vit/index>` showed that a Transformer can match the best CNNs
on images, but only with very large labelled datasets, and without bringing
clear new benefits over CNNs. In language, Transformers became strong
through self-supervised pre-training (BERT, GPT), where the training signal
is richer than one label per sentence. The paper makes the same argument for
images: supervised training reduces everything in a picture to a single
class chosen from a fixed list.

So the paper asks whether self-supervision gives a ViT properties that
supervision does not. To answer it, the authors need a self-supervised
method that works well with ViTs. Methods of that time compared an image
with many other images (contrastive learning), or needed extra parts such as
a predictor network or batch normalisation to avoid collapse. DINO is a
simpler recipe, and the paper then studies what the resulting ViT has
learned.

Key idea
--------

.. sidebar:: Knowledge distillation

   Training a student network to copy the outputs of a teacher network. In
   the usual setting the teacher is a larger model that was trained
   beforehand with labels. In DINO the teacher is built from the student
   during training, and there are no labels.

Show two different crops of one image to two networks, and train one
network to predict what the other says (:numref:`dino-fig-student-teacher`).

.. figure:: figures/student_teacher.png
   :name: dino-fig-student-teacher
   :alt: Two rows. Top, a large crop of an image goes into a box named teacher and comes out as a bar chart with one tall bar. Bottom, a small crop of the same image goes into a box named student and comes out as a flatter bar chart. A red arrow pulls the student's bars towards the teacher's. A grey arrow carries the student's weights slowly up into the teacher.
   :width: 100%

   DINO in one picture. Both networks have the same architecture. Each turns
   a crop into :math:`K` numbers that sum to 1. The loss makes the student's
   numbers match the teacher's. Only the student receives gradients. The
   teacher's weights follow the student's slowly.

The parts of the method are:

1. Many crops of each image, some large and some small.
2. A student and a teacher that each turn a crop into a probability
   distribution over :math:`K` dimensions. The dimensions have no meaning
   given by a person.
3. A cross-entropy loss that makes the student's distribution for one crop
   match the teacher's distribution for another crop of the same image.
4. A teacher whose weights are an exponential moving average of the
   student's.
5. Centering and sharpening of the teacher output, to avoid collapse.

Method
------

Each symbol has a footnote where it first appears, and the footnotes are
listed at the end of that step. Hover over a mark to read the note.

Step 1: many views of one image
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

From one image :math:`x` [#x]_, DINO makes a set :math:`V` [#v]_ of views by
random cropping and resizing, followed by colour changes, blur and
solarisation. There are two kinds of view:

- two **global** views :math:`x_1^g, x_2^g` [#xg]_, each covering a large
  part of the image (for example more than 50%) and resized to 224 x 224;
- several **local** views, each covering a small part (less than 50%) and
  resized to 96 x 96.

This is the multi-crop strategy of an earlier method, SwAV.

.. figure:: figures/multicrop.png
   :name: dino-fig-multicrop
   :alt: Left, a toy image with two large blue boxes and six small orange boxes. Middle, the two large crops and the six small crops as tiles of two sizes. Right, a two-row grid whose cells are green except where the teacher view and the student view are the same crop.
   :width: 100%

   Left: crops taken from one image. Middle: the crops after resizing, at
   their relative sizes. Right: the teacher sees only the two global views.
   The student sees every view. Each green cell is one term of the loss.

A ViT accepts both sizes, because a smaller image only gives a shorter
sequence: with 16-pixel patches, 224 x 224 is 196 patches and 96 x 96 is 36.
The position embeddings are interpolated to the smaller grid, as in the ViT
paper's fine-tuning at another resolution.

**Why two sizes?** The rule "all views to the student, only global views to
the teacher" means the student often has to predict, from a small piece,
what the teacher says about the large picture. The paper calls this
local-to-global correspondence. A patch of roof must be enough to say
"house scene". Small crops are also cheap. A 96 x 96 view has about 5 times
fewer tokens than a 224 x 224 view.

The paper's appendix describes a setup with 6 local views, and its
ablation table also tries 2 and 10. The split between
"large" and "small" is a scale :math:`s`: global crops cover a fraction of
the image between :math:`s` and 1, local crops between 0.05 and :math:`s`.
The paper finds the best :math:`s` around 0.3.

.. [#x] :math:`x`: one training image.
.. [#v] :math:`V`: the set of all views (crops) made from :math:`x`.
.. [#xg] :math:`x_1^g, x_2^g`: the two global views. The teacher sees only
   these.

Step 2: two networks that output a distribution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. sidebar:: Softmax with temperature

   :math:`\operatorname{softmax}(z / \tau)_i = e^{z_i / \tau} / \sum_k
   e^{z_k / \tau}`. It turns any list of numbers into positive numbers that
   sum to 1. A small temperature :math:`\tau` makes the largest entry take
   almost everything. A large one makes the result flat.

The student :math:`g_{\theta_s}` [#g]_ and the teacher :math:`g_{\theta_t}`
have the same architecture and different weights :math:`\theta_s`,
:math:`\theta_t` [#theta]_. A network is a backbone (the ViT) followed by a
projection head, described in Step 6. For a view :math:`x` it returns
:math:`K` [#k]_ numbers. A softmax with temperature :math:`\tau_s` [#tau]_
turns them into a probability distribution :math:`P_s` [#p]_:

.. math::
   :label: dino-softmax

   P_s(x)^{(i)} = \frac{\exp\bigl(g_{\theta_s}(x)^{(i)} / \tau_s\bigr)}
   {\sum_{k=1}^{K} \exp\bigl(g_{\theta_s}(x)^{(k)} / \tau_s\bigr)} .

The teacher's :math:`P_t` is computed the same way with its own temperature
:math:`\tau_t`.

**What do the K dimensions mean?** Nothing is assigned to them. There are
no classes. Each dimension can be read as a soft group that the networks
invent during training, and a distribution says how much a view belongs to
each group. The paper uses :math:`K = 65{,}536`.

**What does the temperature do?** Take six raw outputs :math:`(0.30, 0.10,
0.25, -0.20, 0.05, -0.10)`. With :math:`\tau = 0.1`, the student's value,
the largest entry gets a probability of 0.54 and the second largest 0.33.
With :math:`\tau = 0.04`, the teacher's starting value, they get 0.77 and
0.22, and the other four entries get almost nothing
(:numref:`dino-fig-temperature`). The teacher is always given the lower
temperature, so its distribution is the more decided one.

.. figure:: figures/temperature.png
   :name: dino-fig-temperature
   :alt: Four bar charts of the same six numbers after softmax at temperatures 1, 0.1, 0.07 and 0.04. The bars go from almost equal to one dominant bar.
   :width: 100%

   The same six numbers after a softmax at four temperatures. DINO uses 0.1
   for the student (green) and 0.04 rising to 0.07 for the teacher (purple).

.. [#g] :math:`g_\theta`: a whole network, backbone and projection head.
   :math:`g_\theta(x)` is its output for the view :math:`x`, a vector of
   :math:`K` numbers.
.. [#theta] :math:`\theta_s, \theta_t`: the weights of the student and of
   the teacher.
.. [#k] :math:`K`: the number of output dimensions. 65,536 in the paper.
.. [#tau] :math:`\tau_s, \tau_t`: the temperatures of the student's and the
   teacher's softmax. :math:`\tau_s = 0.1`. :math:`\tau_t` rises from 0.04
   to 0.07 in the first 30 epochs.
.. [#p] :math:`P_s(x), P_t(x)`: the student's and the teacher's output
   distributions for the view :math:`x`. Each is :math:`K` positive numbers
   that sum to 1.

Step 3: the loss
~~~~~~~~~~~~~~~~

.. sidebar:: Cross-entropy

   :math:`H(a, b) = -\sum_i a_i \log b_i` for two distributions. With
   :math:`a` fixed, it is smallest when :math:`b = a`. It is the usual
   classification loss, where :math:`a` is the label.

For a fixed teacher, the student is trained to match the teacher's
distribution. The measure of mismatch is the cross-entropy :math:`H` [#h]_:

.. math::
   :label: dino-loss-one

   \min_{\theta_s} H\bigl(P_t(x), P_s(x)\bigr), \qquad
   H(a, b) = -a \log b .

A small example with two dimensions. The teacher says :math:`P_t = (0.9,
0.1)`.

.. math::

   \text{student says } (0.6, 0.4):\quad & H = -(0.9 \ln 0.6 + 0.1 \ln 0.4) = 0.460 + 0.092 = 0.551 \\
   \text{student says } (0.9, 0.1):\quad & H = -(0.9 \ln 0.9 + 0.1 \ln 0.1) = 0.095 + 0.230 = 0.325

The loss is lowest when the student agrees with the teacher. It does not
reach zero, because 0.325 is the teacher's own uncertainty (its entropy).

With multi-crop, the loss adds one such term for every pair of a global
view given to the teacher and a different view given to the student:

.. math::
   :label: dino-loss

   \min_{\theta_s} \sum_{x \in \{x_1^g,\, x_2^g\}}\;
   \sum_{\substack{x' \in V \\ x' \neq x}} H\bigl(P_t(x), P_s(x')\bigr).

With two global and six local views that is :math:`2 \times 7 = 14` terms,
the green cells of :numref:`dino-fig-multicrop`. The teacher's output is
treated as a constant. This is the stop-gradient: the loss changes
:math:`\theta_s` [#theta]_ only.

**Where is the learning signal, if nobody knows the right answer?** The two
views show the same scene, so a good description of the scene must be the
same for both. The loss asks for that agreement and for nothing else. The
weakness is clear: both networks can agree perfectly by giving one fixed
answer for every image. Steps 4 and 5 are there to prevent this.

.. [#h] :math:`H(a, b)`: the cross-entropy between distributions :math:`a`
   (the target) and :math:`b` (the prediction).

Step 4: the teacher is a slow copy of the student
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In ordinary distillation the teacher is trained first and then frozen. DINO
has no trained teacher. It builds one from past versions of the student.
After every training step the teacher's weights move a little towards the
student's, with a momentum :math:`\lambda` [#lambda]_:

.. math::
   :label: dino-ema

   \theta_t \leftarrow \lambda\, \theta_t + (1 - \lambda)\, \theta_s .

With :math:`\lambda = 0.996`, the teacher keeps 99.6% of its old weights and
takes 0.4% from the student. It is an exponential moving average (EMA) of
the student over roughly the last :math:`1 / (1 - \lambda) = 250` steps.
:math:`\lambda` follows a cosine schedule from 0.996 to 1, so the teacher
changes more and more slowly and is frozen at the very end.

.. figure:: figures/ema.png
   :name: dino-fig-ema
   :alt: Left, a jagged green path and a smooth purple path that both travel from a starting dot to a star on a contour plot. Right, a curve rising from 0.996 to 1.
   :width: 100%

   Left: a toy model with two weights, trained with noisy gradient steps.
   The student's path is jagged. The teacher, a moving average of it, takes
   a smoother path to the same place. This toy uses :math:`\lambda = 0.97`
   so that the effect is visible in 400 steps. Right: the schedule DINO uses
   for :math:`\lambda`.

**Why not use the student itself as the teacher?** The paper tries the
alternatives (ViT-S/16, k-NN accuracy on ImageNet):

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - Teacher
     - k-NN top-1
   * - Copy of the current student
     - 0.1
   * - Student from the previous iteration
     - 0.1
   * - Student from the previous epoch
     - 66.6
   * - Momentum (EMA), the default
     - 72.8

A teacher that is the same as the student, or one step behind, fails
completely: 0.1% is chance level for 1000 classes. A target that moves as
fast as the learner gives nothing stable to learn from. A teacher frozen for
one epoch already works. The moving average works best.

**Why can a copy of the student teach the student anything?** The paper
observes that the teacher "has better performance than the student
throughout the training". An average of many recent students is a kind of
ensemble, and an ensemble is usually better than its members. The paper
compares this to Polyak-Ruppert averaging, an old technique in which the
average of the weights along a training run is used as the final model. So
the student is always chasing a slightly better version of itself.

.. [#lambda] :math:`\lambda`: the teacher momentum. It follows a cosine
   schedule from 0.996 to 1 during training.

Step 5: centering and sharpening against collapse
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**What does collapse look like here?** There are two ways for the networks
to agree without looking at the image:

- every image gets the same single dimension, so all distributions are the
  same spike;
- every image gets the uniform distribution, :math:`1/K` everywhere.

DINO uses one operation against each, and both act on the teacher output
only.

**Centering** keeps a running mean :math:`c` [#c]_ of the teacher's raw
outputs over batches,

.. math::
   :label: dino-centre

   c \leftarrow m\, c + (1 - m)\, \frac{1}{B} \sum_{i=1}^{B} g_{\theta_t}(x_i),

with rate :math:`m` [#m]_ and batch size :math:`B` [#b]_, and removes it
from the teacher output before the softmax. A dimension that is large for
every image is large in :math:`c`, so after centering it is no longer
favoured. This stops the single-spike collapse.

**Sharpening** is the low teacher temperature :math:`\tau_t` [#tau]_ of
Step 2. It makes each teacher distribution peaked, which stops the uniform
collapse.

The paper's sentence on how they work together: centering "prevents one
dimension to dominate but encourages collapse to the uniform distribution,
while the sharpening has the opposite effect". Each one alone pushes towards
one of the two failures. Together they balance.
:numref:`dino-fig-centre` shows the two operations on a made-up batch.

.. figure:: figures/center_sharpen.png
   :name: dino-fig-centre
   :alt: Four heatmaps of six images by eight output dimensions, each with a bar chart of the batch mean below. With neither operation one column is dark in every row. With centering only the rows are pale and flat. With sharpening only one column is fully dark. With both, each row has a dark cell in a different column.
   :width: 100%

   Teacher distributions for a batch of six images and :math:`K = 8`. In
   the raw outputs every image has a large value on dimension 4, and a
   smaller value on a dimension of its own. Neither operation: dimension 4
   wins for every image. Centering only: the shared part is gone but the
   rows are nearly flat (the maximum entropy is :math:`\ln 8 = 2.08`).
   Sharpening only: the spike on dimension 4 becomes total. Both: every
   image gets a decided answer, the answers differ between images, and the
   batch mean is spread over the dimensions.

The paper checks this during real training by splitting the loss into two
parts,

.. math::
   :label: dino-decomp

   H(P_t, P_s) = h(P_t) + D_{KL}(P_t \,\|\, P_s),

the entropy of the teacher and the remaining disagreement between teacher
and student. If the disagreement goes to zero, the student has nothing left
to learn, which is collapse. In the paper's figure it goes to zero when
either operation is removed. Without centering the teacher entropy falls to
0 (one spike). Without sharpening it rises to :math:`\log K` (uniform). With
both, the entropy stays between these values and the disagreement stays
above zero.

The rate :math:`m` is not critical until it is very close to 1 (k-NN
accuracy from the paper's appendix):

.. list-table::
   :header-rows: 1
   :widths: 20 20 20 20 20

   * - :math:`m`
     - 0
     - 0.9
     - 0.99
     - 0.999
   * - k-NN top-1
     - 69.1
     - 69.7
     - 69.4
     - 0.1

.. [#c] :math:`c`: the centre, a vector of :math:`K` numbers. It is a
   running mean of the teacher's raw outputs.
.. [#m] :math:`m`: the rate of the running mean for the centre. 0.9 is
   among the working values; the paper's pseudocode calls it ``m``.
.. [#b] :math:`B`: the batch size.

Step 6: the network
~~~~~~~~~~~~~~~~~~~

The backbone is a ViT (or a ResNet-50 for comparison). The paper uses ViT-S
and ViT-B with 16-pixel or 8-pixel patches. The feature that later
experiments use is the backbone's ``[class]`` token output. For training,
a projection head is put on top:

- a 3-layer MLP with hidden size 2048,
- an :math:`\ell_2` normalisation of its 256-dimensional output,
- one weight-normalised linear layer to :math:`K` [#k]_ dimensions.

.. figure:: figures/head_shapes.png
   :name: dino-fig-head
   :alt: Five squares in a row joined by arrows. Their areas are 384, 2048, 2048, 256 and 65536. The last square is far larger than the rest and the fourth is the smallest.
   :width: 90%

   The sizes of the vectors from the backbone to the output, for ViT-S. The
   area of each square is the number of dimensions. The head squeezes the
   feature through a 256-dimensional bottleneck and then expands it to
   65,536 outputs.

There is no batch normalisation anywhere in the ViT version of DINO. The
paper notes that this makes the system "entirely BN-free", unlike several
earlier self-supervised methods that depend on it. The head is thrown away
after training.

A minimal training step
~~~~~~~~~~~~~~~~~~~~~~~

The code below was written for these notes after the paper's Algorithm 1,
which also uses two views and no multi-crop. The networks are tiny MLPs on
random vectors, so it shows the mechanics and does not learn anything
useful. It runs and prints a loss for five steps. The last layer is a plain
linear layer here; the paper's is weight-normalised.

.. literalinclude:: dino_minimal.py
   :language: python
   :lines: 9-

One detail differs between the paper's text and its pseudocode. The text
describes centering as adding a bias, :math:`g_t(x) \leftarrow g_t(x) + c`.
The pseudocode computes ``softmax((t - C) / tpt)``, which subtracts the
running mean. The subtraction is what removes a shared component, and the
code above follows it.

Training settings
~~~~~~~~~~~~~~~~~

Training is on ImageNet without labels. The optimiser is AdamW with batch
size 1024. The learning rate is warmed up for 10 epochs to
:math:`0.0005 \times \text{batch size} / 256` and then follows a cosine
decay. Weight decay follows a cosine schedule from 0.04 to 0.4. The paper
states that a ViT-S/16 reaches 76.1% linear accuracy with "just two 8-GPU
servers over 3 days".

Results
-------

How the features are tested
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. sidebar:: Frozen features

   The backbone is not changed after self-supervised training. Whatever is
   put on top must work with the features as they are.

**What are linear and k-NN evaluation?** Both test frozen features on
ImageNet classification. The linear test trains one linear layer on top of
the features, with labels. The k-NN test trains nothing: the features of
all labelled training images are stored, and a new image gets the majority
label of its 20 nearest stored neighbours (:numref:`dino-fig-knn`).

.. figure:: figures/knn.png
   :name: dino-fig-knn
   :alt: Left, three clouds of coloured dots and a black star between two of them, joined by lines to its twenty nearest dots. Right, a bar chart of how many of those neighbours belong to each class.
   :width: 85%

   k-NN evaluation with made-up 2-D features. The new image (star) is given
   the class that most of its 20 nearest neighbours have.

k-NN is the harder test for the features. It works only if images of one
class already lie close together, with no layer that could rearrange them.

ImageNet
~~~~~~~~

From the paper's Tables 1 and 2 (top-1 accuracy in %; speed measured as
images per second at inference):

.. list-table::
   :header-rows: 1
   :widths: 28 18 18 18 18

   * - Model
     - Linear
     - k-NN
     - Images/s
     - Tokens at 224 x 224
   * - ResNet-50
     - 75.3
     - 67.5
     -
     -
   * - ViT-S/16
     - 77.0
     - 74.5
     - 1007
     - 196
   * - ViT-S/8
     - 79.7
     - 78.3
     - 180
     - 784
   * - ViT-B/16
     - 78.2
     - 76.1
     - 312
     - 196
   * - ViT-B/8
     - 80.1
     - 77.4
     - 63
     - 784

.. figure:: figures/results.png
   :name: dino-fig-results
   :alt: A scatter plot of accuracy against images per second on a log axis. Each of four ViT models has a purple point for linear accuracy and a green point for k-NN accuracy. The two models with 8-pixel patches are higher and further left.
   :width: 75%

   The ViT rows of the table. Smaller patches give better features and a
   much slower model: 8-pixel patches mean four times as many tokens.

Two things stand out. For ViTs the k-NN accuracy is close to the linear
accuracy (78.3 against 79.7 for ViT-S/8), while for the ResNet-50 it is 8
points lower. And going from 16-pixel to 8-pixel patches helps more than
going from ViT-S to ViT-B, at a cost of about 5 times in speed.

What emerges
~~~~~~~~~~~~

The paper's title refers to properties that nobody trained for.

- **Attention maps show the objects.** Take the last layer and look at how
  much the ``[class]`` token attends to each patch. In a DINO ViT these maps
  follow the outline of the main objects, and different heads attend to
  different objects or parts. The abstract's words: the features "contain
  explicit information about the semantic segmentation of an image", and
  this "does not emerge as clearly with supervised ViTs, nor with convnets".
  Measured as overlap between a thresholded attention map and the true
  object mask on PASCAL VOC12, a supervised ViT-S/16 scores 27.3 and the
  DINO ViT-S/16 scores 45.9. The pictures are in Figures 1 and 3 of
  `the paper <https://arxiv.org/abs/2104.14294>`_; they are not copied here.
- **Patch features can track objects in video.** On DAVIS 2017, an object
  mask is passed from frame to frame by nearest neighbours between patch
  features, with no training. ViT-B/8 reaches a score of 71.4.
- **k-NN classification works**, as shown above.
- **Image retrieval and copy detection** also work with frozen features.
  For example, on the Copydays "strong" set a DINO ViT-B/8 reaches 85.5 mAP.

Which parts matter
~~~~~~~~~~~~~~~~~~

From the paper's ablation (ViT-S/16, 300 epochs):

.. list-table::
   :header-rows: 1
   :widths: 60 20 20

   * - Variant
     - k-NN
     - Linear
   * - DINO
     - 72.8
     - 76.1
   * - Without the momentum teacher
     - 0.1
     - 0.1
   * - Without multi-crop
     - 67.9
     - 72.5
   * - MSE loss in place of cross-entropy
     - 52.6
     - 62.4
   * - With an extra predictor network on the student
     - 71.8
     - 75.6
   * - Sinkhorn-Knopp in place of centering
     - 72.2
     - 76.0

The momentum teacher is necessary. Multi-crop adds about 5 points of k-NN
accuracy. A predictor, which the earlier method BYOL needs, does not help.
In the same framework and under the same settings, BYOL reaches 66.6 / 71.4,
MoCo-v2 62.0 / 71.6 and SwAV 64.7 / 71.8 (k-NN / linear).

The abstract names the same points: "the importance of momentum encoder,
multi-crop training, and the use of small patches with ViTs".

Limitations and open questions
------------------------------

Stated in the paper:

- Small patches are expensive. ViT-B/8 processes 63 images per second
  against 312 for ViT-B/16.
- All models are trained on ImageNet, a curated dataset with one main
  object per image. The conclusion names training "a large ViT model with
  DINO on random uncurated images" as future work.
  :doc:`DINOv2 <../dinov2/index>` takes this up.

My own notes from reading:

- Why the two specific operations balance so well is shown by experiment,
  not derived. The paper gives the decomposition :eq:`dino-decomp` and the
  observed curves.
- The text and the pseudocode disagree on the sign of the centre, as noted
  above.
- The threshold for the attention masks is given as 60% of the attention
  mass in the main text and 80% in the appendix for the same table.
- The main text says only "several" local views. The count of 6 is in
  the appendix.
- I tried to reproduce the collapse curves with a small network on random
  clustered vectors and did not get the paper's clean picture: the toy
  never collapsed to uniform. :numref:`dino-fig-centre` therefore shows the
  two operations on a fixed batch, not a training run.
