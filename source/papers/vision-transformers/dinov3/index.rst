DINOv3
======

:Authors: Oriane Siméoni, Huy V. Vo, Maximilian Seitzer, Federico Baldassarre, Maxime Oquab, Cijo Jose, Vasil Khalidov, Marc Szafraniec, Seungeun Yi, Michaël Ramamonjisoa, Francisco Massa, Daniel Haziza, Luca Wehrstedt, Jianyuan Wang, Timothée Darcet, Théo Moutakanni, Leonel Sentana, Claire Roberts, Andrea Vedaldi, Jamie Tolan, John Brandt, Camille Couprie, Julien Mairal, Hervé Jégou, Patrick Labatut, Piotr Bojanowski
:Year: 2025
:Link: https://arxiv.org/abs/2508.10104
:Read: 2026-12-09

TL;DR
-----

DINOv3 scales the :doc:`DINOv2 <../dinov2/index>` recipe again: a ViT with
6.7 billion parameters, trained on 1.7 billion images chosen from about 17
billion. At this scale and training length the authors meet a new problem.
The longer the model trains, the better its image-level features get, and
the worse its patch-level features get. Their fix is a new loss called
**Gram anchoring**. It asks the patch features of the student to have the
same pairwise similarities as those of an earlier version of the teacher,
from the time when the patch features were still good. With this loss, a
high-resolution phase, and distillation into smaller models, the frozen
model gives 55.9 mIoU on ADE20k with one linear layer, against 49.5 for
DINOv2. On ImageNet classification it reaches 88.4%, close to the best
text-supervised models and a little below them.

This page builds on the :doc:`DINO <../dino/index>` and
:doc:`DINOv2 <../dinov2/index>` walkthroughs.

Problem
-------

.. sidebar:: Dense task

   A task with one answer per pixel or per patch, such as segmentation or
   depth estimation. It reads the patch tokens, not the class token.

.. sidebar:: Global and local features

   The global feature is the class token, one vector for the image. The
   local features are the patch tokens, one vector per patch.

The promise of self-supervised learning is that more data and a larger
model should keep helping, because no labels are needed. DINOv3 tries this
with a model about 6 times larger than DINOv2's and about 12 times more
training images (:numref:`dinov3-fig-scale`).

.. figure:: figures/scale.png
   :name: dinov3-fig-scale
   :alt: Three pairs of squares, a small blue one for DINOv2 and a large purple one for DINOv3, for model parameters, training images and the image pool.
   :width: 100%

   DINOv2 against DINOv3. The area of each square is the quantity.

**What goes wrong?** The paper trains the ViT-7B for a long time and
measures two kinds of task along the way.

- ImageNet classification, which uses the class token, "monotonically
  improves throughout training".
- Segmentation on VOC, which uses the patch tokens, gets worse "after
  approximately 200k iterations, falling below its early levels in the case
  of the ViT-7B".

The upper part of :numref:`dinov3-fig-timeline` sketches this.

**What does the damage look like?** Take one patch and compute its cosine
similarity with every other patch of the image. At 200k iterations this map
is clean: the patches of the same object are similar and the rest are not.
By 600k iterations the paper sees "an increasing number of irrelevant
patches with high similarity". It also measures that the cosine similarity
between the class token and the patch tokens "gradually increases during
training". The patch tokens come to look more like the global summary and
less like their own location. In the paper's words, "the balance is
unstable, with global representation dominating as training progresses".

This is a different problem from the high-norm outlier tokens that register
tokens fix. DINOv3 already uses 4 registers. The paper reports that the
loss of patch quality appears for models larger than ViT-Large.

Key idea
--------

The good patch features existed early in training. So keep a copy of the
teacher from that time, call it the Gram teacher, and make the student's
patch features keep the same *structure* as the Gram teacher's.

"Structure" means the table of similarities between all pairs of patches,
the Gram matrix. The loss does not force each feature back to its old
value. It forces the pattern of which patch is similar to which. The
features themselves can keep changing, so the global features can keep
improving.

Method
------

Each symbol has a footnote where it first appears, and the footnotes are
listed at the end of that step. Hover over a mark to read the note.

Step 1: the data (LVD-1689M)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The pool is about 17 billion images from public Instagram posts. The
training set, LVD-1689M, mixes three parts:

1. **Clustering.** The pool is clustered with a hierarchical k-means in 5
   levels (200M, 8M, 800k, 100k and 25k clusters), and images are sampled
   evenly over the clusters. This gives broad, balanced coverage without
   any seed dataset.
2. **Retrieval**, as in DINOv2: images similar to those of chosen curated
   datasets.
3. **Raw public datasets**: ImageNet-1k, ImageNet-22k and Mapillary Street
   Level Sequences.

In addition, 10% of the training batches contain ImageNet-1k images only.

**Does the mix matter?** The paper trains on each part alone:

.. list-table::
   :header-rows: 1
   :widths: 28 14 14 14 14 14

   * - Training data
     - IN-1k k-NN
     - IN-1k linear
     - ObjectNet
     - iNat2021
     - Paris
   * - Raw (no curation)
     - 80.1
     - 84.8
     - 70.3
     - 70.1
     - 63.3
   * - Clustering
     - 79.4
     - 85.4
     - 72.3
     - 81.3
     - 85.2
   * - Retrieval
     - 84.0
     - 86.7
     - 70.7
     - 86.0
     - 82.7
   * - LVD-1689M (the mix)
     - 84.6
     - 87.2
     - 72.8
     - 87.0
     - 85.9

No single part is best everywhere. The mix is best in every column.

Step 2: the model (ViT-7B)
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. sidebar:: Register tokens

   Extra learned tokens added to the sequence, used by the model as
   scratch space. They are thrown away at the output. They remove
   high-norm artefact tokens from the patch grid.

.. sidebar:: RoPE

   Rotary position embedding. Position is not added to the token. Inside
   attention, pairs of feature dimensions are rotated by an angle that
   depends on the token's position, so the attention score depends on the
   relative position of two tokens.

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * -
     - DINOv2 ViT-g
     - DINOv3 ViT-7B
   * - Parameters
     - 1.1B
     - 6.7B
   * - Blocks
     - 40
     - 40
   * - Patch size
     - 14
     - 16
   * - Embedding dimension
     - 1536
     - 4096
   * - Attention heads (dimension per head)
     - 24 (64)
     - 32 (128)
   * - Feed-forward hidden size
     - 4096
     - 8192
   * - Position embedding
     - learned
     - RoPE
   * - Register tokens
     - 4
     - 4

The model is not deeper. It is wider: the embedding is 2.7 times larger.

**Why RoPE with jitter?** The model should work at many resolutions and
aspect ratios. With RoPE, patch coordinates are placed in a normalised box
:math:`[-1, 1]`. During training the box is randomly rescaled to
:math:`[-s, s]` with :math:`s` [#s]_ between 0.5 and 2
(:numref:`dinov3-fig-rope`). The model then cannot rely on one fixed
spacing between patches, which makes it more robust when the resolution
changes at test time.

.. figure:: figures/rope.png
   :name: dinov3-fig-rope
   :alt: Left, five arrows from one origin, each turned a little further than the one before, labelled with positions 0 to 4. Right, three 6 by 6 grids of points inside boxes of half, equal and double the size of a dashed reference box.
   :width: 100%

   Left: the idea of RoPE for one pair of dimensions and one axis. A token
   further along is rotated further. Two tokens' attention score depends on
   the angle between them, which is their distance. Right: box jittering.
   The same 6 x 6 patch grid gets coordinates in a box of a random size.
   The dashed square is :math:`[-1, 1]`.

.. [#s] :math:`s`: the random scale of the coordinate box, drawn from
   :math:`[0.5, 2]` during training.

Step 3: pretraining
~~~~~~~~~~~~~~~~~~~

The first stage is DINOv2's recipe with small changes:

.. math::
   :label: dinov3-pre

   \mathcal{L}_{Pre} = \mathcal{L}_{DINO} + \mathcal{L}_{iBOT}
   + 0.1\, \mathcal{L}_{DKoleo} .

:math:`\mathcal{L}_{DINO}` is the image-level loss on class tokens,
:math:`\mathcal{L}_{iBOT}` the patch-level loss on masked patches, and
:math:`\mathcal{L}_{DKoleo}` the KoLeo term, computed in small groups of 16
class tokens. All three are explained in the
:doc:`DINOv2 walkthrough <../dinov2/index>`. Each image gives 2 global
crops at 256 pixels and 8 local crops at 112 pixels. The batch size is
4096, on 256 GPUs, for 1 million iterations.

**Why constant schedules?** DINO and DINOv2 use cosine schedules for the
learning rate, the weight decay and the teacher momentum. A cosine schedule
needs the total number of steps in advance. The authors write that for a
model and dataset this large "it is impossible to guess the right
optimization horizon". So after a warmup everything is constant: learning
rate 0.0004, weight decay 0.04, teacher momentum 0.999. Training can then
be continued for as long as it helps.

Step 4: Gram anchoring
~~~~~~~~~~~~~~~~~~~~~~

.. sidebar:: Gram matrix

   For a set of vectors, the table of all their pairwise dot products. For
   vectors of length 1 the entries are cosine similarities.

Take one image with :math:`P` [#p]_ patches. Put the student's patch
features, each scaled to length 1, in the rows of a matrix
:math:`\mathbf{X}_S` [#xs]_ of size :math:`P \times d` [#d]_. Do the same
for the Gram teacher to get :math:`\mathbf{X}_G`. The loss is

.. math::
   :label: dinov3-gram

   \mathcal{L}_{Gram} = \bigl\lVert \mathbf{X}_S \mathbf{X}_S^{\top}
   - \mathbf{X}_G \mathbf{X}_G^{\top} \bigr\rVert_F^{2} .

:math:`\mathbf{X} \mathbf{X}^{\top}` is a :math:`P \times P` table. Its
entry :math:`(i, j)` is the cosine similarity of patch :math:`i` and patch
:math:`j`. The loss is the sum of squared differences between the student's
table and the Gram teacher's table [#frob]_.

**Why match the similarities, and not the features?** A loss on the
features themselves would pull the student back to the old model and stop
all learning. The Gram matrix says less. If all features are rotated
together, every pairwise similarity stays the same, so the Gram matrix does
not change (:numref:`dinov3-fig-rotation`). The paper's wording: the local
features are "free to move, provided the structure of similarities remains
the same".

.. figure:: figures/rotation.png
   :name: dinov3-fig-rotation
   :alt: Four coloured arrows on a circle and a 4 by 4 table of their dot products. Then the same four arrows all turned by 75 degrees, and a table with the same numbers.
   :width: 100%

   Four features in 2-D and their Gram matrix. After a rotation of all four
   by 75 degrees, every feature has changed and the Gram matrix is the
   same.

:numref:`dinov3-fig-gram` shows the loss at work on made-up features.

.. figure:: figures/gram.png
   :name: dinov3-fig-gram
   :alt: Top row, a toy image of a house with one patch marked, then three similarity maps. The first is bright on the house and dark elsewhere. The second is bright almost everywhere. The third looks like the first again. Bottom row, a falling loss curve and three Gram matrices. The first and third have clean blocks. The second is washed out.
   :width: 100%

   A toy experiment, not the paper's data. Each of the 14 x 14 patches of
   the toy image gets an 8-dimensional feature that depends on what the
   patch shows. "Early teacher": the clean features. "Late in training": I
   added the same vector to every patch feature, plus noise, and rotated
   the space. This imitates patch features that drift towards one global
   direction. Similarity to the reference patch is now high almost
   everywhere. "After Gram anchoring": gradient descent on
   :eq:`dinov3-gram` alone, starting from the damaged features. The
   similarity map and the Gram matrix return to the clean ones. The
   features themselves do not return to the early values (the mean
   absolute difference stays at 0.40), because the rotation is kept.

**How is it used in training?**

- Gram anchoring starts after the 1 million iterations of pretraining. It
  is a refinement stage.
- The Gram teacher is a copy of the teacher from an earlier point. It is
  updated every 10k iterations.
- The loss is computed on the global crops only.
- The full loss of this stage is

  .. math::
     :label: dinov3-ref

     \mathcal{L}_{Ref} = w_D \mathcal{L}_{DINO} + \mathcal{L}_{iBOT}
     + w_{DK} \mathcal{L}_{DKoleo} + w_{Gram} \mathcal{L}_{Gram},

  with :math:`w_{Gram} = 2` [#w]_.

:numref:`dinov3-fig-architecture` shows the three networks of this
stage and where each loss is computed.

.. figure:: figures/architecture.png
   :name: dinov3-fig-architecture
   :alt: Three rows: Gram teacher, teacher and student. In each row a crop of a toy image becomes a column of tokens with a class token, four hatched register tokens and patch tokens, and goes through a large box for the ViT-7B/16. The teacher and the student each have a DINO head and an iBOT head that give bar charts, joined between the two rows by red double arrows. The Gram teacher's patch tokens and the student's patch tokens each give a square table of similarities, and a long red double arrow joins the two tables. Grey arrows go from the student's ViT to the teacher's and from the teacher's to the Gram teacher's.
   :width: 100%

   The DINOv3 model in the refinement stage. The star is the class token
   and the hatched cells are the 4 register tokens. The lower two rows are
   the DINOv2 model. The top row is new: the Gram teacher sees the crop at
   twice the resolution (Step 5), and only its patch tokens are used. The
   bar charts and the similarity tables are made up. The drawing is mine,
   put together from the text. I took the two heads from DINOv2 and did
   not check them against the DINOv3 paper.

The paper notes that "the impact of the new loss is almost immediate":
dense-task scores improve within the first 10k iterations. So the good
patch structure is recovered late. The model does not have to be trained
with the loss from the start.

.. figure:: figures/timeline.png
   :name: dinov3-fig-timeline
   :alt: Top, two sketched curves over training. The blue one rises steadily. The red one rises fast, peaks near 200k iterations and then falls. Bottom, a bar divided into a long blue pretraining stage up to 1 million iterations, a purple Gram anchoring stage and a short green high-resolution stage.
   :width: 100%

   Top: a sketch of the trend the paper describes for the ViT-7B, drawn by
   hand. It is not the paper's measured curve. Bottom: the training stages
   in order. The width of the Gram stage is arbitrary; I did not find its
   length.

.. [#p] :math:`P`: the number of patches of one image.
.. [#xs] :math:`\mathbf{X}_S, \mathbf{X}_G`: the patch features of the
   student and of the Gram teacher for one image, one patch per row, each
   row scaled to length 1.
.. [#d] :math:`d`: the dimension of a patch feature.
.. [#frob] :math:`\lVert \cdot \rVert_F`: the Frobenius norm. Its square is
   the sum of the squares of all entries of a matrix.
.. [#w] :math:`w_D, w_{DK}, w_{Gram}`: the weights of the loss terms in the
   refinement stage. The paper gives :math:`w_{Gram} = 2`. I did not find
   the other two values.

Step 5: a Gram teacher at higher resolution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Patch features computed from a larger input are smoother and more precise.
The paper uses this to make the Gram teacher better than it was. The Gram
teacher is given the image at twice the resolution, so it produces four
times as many patch features. Its feature map is then downsampled by 2 with
bicubic interpolation, to the size of the student's map
(:numref:`dinov3-fig-highres`).

.. figure:: figures/highres_teacher.png
   :name: dinov3-fig-highres
   :alt: The toy image three times: with an 8 by 8 grid, with a 16 by 16 grid, and as an 8 by 8 mosaic of averaged colours.
   :width: 100%

   Left: the student's patches. Middle: the Gram teacher sees the same crop
   at twice the resolution, so each student patch is covered by four
   teacher patches. Right: the teacher's feature map is downsampled to the
   student's grid. Colours stand in for features here, and the grid sizes
   are for the drawing only.

Effect, from the paper's ablation (ViT-7B, frozen features):

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * - Gram teacher input
     - ImageNet linear
     - ADE20k mIoU
     - NYU RMSE (lower is better)
   * - Same resolution
     - 88.0
     - 53.6
     - 0.285
   * - Twice the resolution
     - 88.0
     - 55.7
     - 0.281

Classification is unchanged and segmentation gains about 2 points.

Step 6: after training
~~~~~~~~~~~~~~~~~~~~~~

- **High-resolution adaptation.** 10k more iterations with mixed crop
  sizes: global crops of 512 or 768 pixels and local crops of 112 to 336.
  Gram anchoring stays on. After this the paper reports stable feature maps
  at resolutions above 4k.
- **Distillation.** The ViT-7B is a fixed teacher for a family of smaller
  models (:numref:`dinov3-fig-family`). Several students are trained at
  once and share the teacher's forward pass, which is the expensive part.
  Students are trained without Gram anchoring. The paper reports the
  patch problem only for models larger than ViT-Large.
- **Text alignment.** A text encoder is trained to match the frozen image
  model, so that the model can be used with text prompts.

.. figure:: figures/family.png
   :name: dinov3-fig-family
   :alt: A row of squares. A very large purple square for ViT-7B, then five much smaller blue squares for the distilled ViTs, then four small orange squares for the distilled ConvNeXts.
   :width: 100%

   The DINOv3 family. The area of each square is the number of parameters.
   The ViT-L has 4.5% of the teacher's parameters.

Results
-------

All numbers are with the backbone frozen.

Against DINOv2
~~~~~~~~~~~~~~

.. figure:: figures/results.png
   :name: dinov3-fig-results
   :alt: Eight horizontal bars of relative improvement. ImageNet is the shortest at about 1 percent. Met retrieval is the longest at about 24 percent, then NYU depth at 17 and ADE20k at 13.
   :width: 85%

   DINOv2 ViT-g/14 against DINOv3 ViT-7B/16, with the two values next to
   each bar. The bar length is the relative change. The numbers for DINOv2
   are those reported in the DINOv3 paper.

The gain on ImageNet classification is small (87.3 to 88.4). The gains on
dense tasks are large: ADE20k 49.5 to 55.9 mIoU with a linear layer, NYUv2
depth error 0.372 to 0.309. This is the pattern the method was built for.

Against other kinds of model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Dense tasks with a linear layer on frozen features:

.. list-table::
   :header-rows: 1
   :widths: 34 16 18 14 18

   * - Model
     - ADE20k
     - Cityscapes
     - VOC
     - NYUv2 RMSE
   * - SigLIP 2 (text-supervised)
     - 42.7
     - 64.8
     - 72.7
     - 0.494
   * - PE spatial
     - 49.3
     - 73.2
     - 82.7
     - 0.362
   * - AM-RADIOv2.5 (distilled from several models)
     - 53.0
     - 78.4
     - 85.4
     - 0.340
   * - DINOv2 ViT-g/14
     - 49.5
     - 75.6
     - 83.1
     - 0.372
   * - DINOv3 ViT-7B/16
     - 55.9
     - 81.1
     - 86.6
     - 0.309

On ImageNet linear classification the order is different: PE core 89.3,
SigLIP 2 89.1, DINOv3 88.4, AM-RADIO 88.0, DINOv2 87.3. Text-supervised
models are still a little ahead on this benchmark. On shifted test sets
DINOv3 improves strongly over DINOv2: ObjectNet 66.4 to 79.0, ImageNet-R
81.1 to 91.1.

With a decoder on top
~~~~~~~~~~~~~~~~~~~~~

The backbone stays frozen and a task decoder is trained on it:

- object detection on COCO: 65.6 mAP, 66.1 with test-time augmentation;
- segmentation on ADE20k: 62.6 mIoU, 63.0 with test-time augmentation.

The abstract's claim is that DINOv3 "outperforms the specialized state of
the art across a broad range of settings, without fine-tuning".

Distilled models
~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 23 23 24

   * - Model
     - ADE20k, DINOv2
     - ADE20k, DINOv3
     - NYU RMSE, v2 / v3
   * - ViT-S
     - 45.5
     - 47.0
     - 0.446 / 0.403
   * - ViT-B
     - 48.4
     - 51.8
     - 0.416 / 0.373
   * - ViT-L
     - 48.8
     - 54.9
     - 0.394 / 0.352

The distilled ViT-L reaches 54.9 on ADE20k, one point below its teacher.
The distilled ConvNeXts reach 42.7 to 47.8 on ADE20k, against 22.6 to 33.3
for the same architectures trained with supervision.

Limitations and open questions
------------------------------

Stated in the paper:

- **Text in images.** The model is weak on tasks that need reading
  (OCR-heavy tasks). The authors "leave closing this gap for future work".
- **Fairness.** Accuracy drops by 23% between high-income and low-income
  households in the paper's fairness test.
- **Cost.** One ViT-7B pretraining run used 61,440 GPU-hours on H100 GPUs,
  an estimated 47 MWh. The paper estimates the whole project at roughly
  2600 tonnes of CO2 equivalent.

My own notes from reading:

- The paper shows that the patch features degrade and that Gram anchoring
  repairs them. It gives an interpretation (the global loss dominates) but
  not a proof of the cause.
- Gram anchoring relies on an early checkpoint with good patch features.
  The method fixes the model by looking back at itself. It is not shown
  what would happen for a model that never had a good early stage.
- I did not find the values of :math:`w_D` and :math:`w_{DK}`, or the
  length of the refinement stage. I did not read the appendix past section
  D.9, so they may be there.
- I did not find a code link in the paper text I read.
- The Gram figure on this page is my own toy experiment. It shows that the
  loss can restore a similarity structure while leaving the features
  rotated. It is not evidence about the real model.
