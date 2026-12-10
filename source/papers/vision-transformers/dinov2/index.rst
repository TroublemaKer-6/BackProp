DINOv2: Learning Robust Visual Features without Supervision
===========================================================

:Authors: Maxime Oquab, Timothée Darcet, Théo Moutakanni, Huy Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel Haziza, Francisco Massa, Alaaeldin El-Nouby, Mahmoud Assran, Nicolas Ballas, Wojciech Galuba, Russell Howes, Po-Yao Huang, Shang-Wen Li, Ishan Misra, Michael Rabbat, Vasu Sharma, Gabriel Synnaeve, Hu Xu, Hervé Jegou, Julien Mairal, Patrick Labatut, Armand Joulin, Piotr Bojanowski
:Year: 2023
:Link: https://arxiv.org/abs/2304.07193
:Code: https://github.com/facebookresearch/dinov2
:Read: 2026-12-09

TL;DR
-----

DINOv2 asks whether self-supervised training can give one frozen image
model that works for many tasks, in the way that large language models do
for text. The paper does not propose a new training idea. It combines
existing ones and makes them work at a larger scale. There are three parts.
First, a pipeline builds a balanced set of 142 million images out of 1.2
billion crawled ones, with no labels and no text. Second, the training loss
adds a patch-level term (from iBOT) and a feature-spreading term (KoLeo) to
the image-level loss of :doc:`DINO <../dino/index>`. Third, engineering work
makes training about twice as fast with a third of the memory. A ViT-g with
1.1 billion parameters is trained, then distilled into smaller models. With
frozen features and a linear layer it reaches 86.5% on ImageNet, and it is
strong on segmentation and depth estimation, where text-supervised models
such as CLIP are weaker.

This page builds on :doc:`the DINO walkthrough <../dino/index>`: student,
teacher, moving average, centering and multi-crop are explained there.

Problem
-------

.. sidebar:: Foundation model

   A model trained once on broad data and then used for many tasks with
   little or no further training.

.. sidebar:: Text-guided pretraining

   Training an image model to match each image with its caption, as CLIP
   does. The caption is the supervision.

The paper wants features "that work across image distributions and tasks
without finetuning". Two routes existed.

- **Text-guided models** (CLIP and its successors) were the strongest
  general features. The paper's objection is that a caption describes only
  part of an image. It rarely says where things are or how far away they
  are, so information at the level of pixels can be lost.
- **Self-supervised models** such as DINO and iBOT learn from the image
  alone, so nothing limits them to what a caption says. But they had mostly
  been trained on ImageNet, 1.3 million images. When earlier work trained
  them on large uncurated image collections, the features got worse.

So the paper has two things to fix: the data, and the stability and cost of
training at a much larger scale.

Key idea
--------

Keep the DINO recipe and scale every part of it.

1. **Data.** Build a large dataset automatically. Start from small curated
   datasets, and pull the images that look similar out of a large
   uncurated pool.
2. **Loss.** Use an image-level loss and a patch-level loss together, plus
   a term that spreads the features apart.
3. **Speed.** Make the implementation fast and small enough to train a
   1.1-billion-parameter ViT.
4. **Distillation.** Train the largest model once and distill it into
   smaller ones.

The abstract says this directly: "Most of the technical contributions aim
at accelerating and stabilizing the training at scale."

Method
------

Each symbol has a footnote where it first appears, and the footnotes are
listed at the end of that step. Hover over a mark to read the note.

Step 1: the data (LVD-142M)
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. sidebar:: Curated and uncurated

   A curated dataset was assembled by people for a purpose, for example
   ImageNet. An uncurated one is whatever a web crawl returns.

.. sidebar:: Embedding

   The feature vector of an image from an existing model. Two images with
   similar content have embeddings that point in similar directions.

**Why not train on all the crawled images?** Web images are very
unbalanced. A few kinds of picture are extremely common and most concepts
are rare. The paper's words: "A major difficulty when dealing with images in
the wild is to rebalance concepts and avoid overfitting on a few dominant
modes." A model trained on such data spends most of its capacity on the
common kinds.

The pipeline uses no labels and no captions, only image similarity. Every
image gets an embedding from a self-supervised ViT-H/16 trained on
ImageNet-22k, and similarity is the cosine between embeddings. Then:

1. **Remove near-duplicates** inside the pool. 1.2 billion images become
   1.1 billion.
2. **Remove images that are close to any test or validation image** of the
   benchmarks used later, so that the evaluation stays fair. 744 million
   remain.
3. **Retrieve.** For each image of a list of curated datasets (ImageNet-22k,
   ImageNet-1k, Google Landmarks, several fine-grained sets, and
   segmentation and depth datasets), take its nearest neighbours in the
   pool. For a small curated dataset the paper clusters the pool and
   samples from the clusters that the dataset falls into.

The result is LVD-142M, with 142 million images (:numref:`dinov2-fig-funnel`).

.. figure:: figures/funnel.png
   :name: dinov2-fig-funnel
   :alt: Four horizontal bars of lengths 1.2 billion, 1.1 billion, 744 million and 142 million.
   :width: 85%

   The size of the image set after each stage, to scale. About one image in
   eight of the starting pool is used for training.

.. figure:: figures/curation.png
   :name: dinov2-fig-curation
   :alt: Left, a scatter of grey points in five clouds of very different sizes, with ten black stars in each cloud. Middle, the same picture with only the points near the stars coloured. Right, bars that compare the share of each cloud in the pool and in the kept set.
   :width: 100%

   Retrieval in a made-up 2-D embedding space. The pool (grey) is
   unbalanced: 69% of it is concept 1. The curated seeds (stars) are
   balanced, ten per concept. Keeping the nearest neighbours of every seed
   gives a set in which concept 1 is 32% and the rarest concept has risen
   from 3% to 9%. The curated data decides which concepts are wanted. The
   pool supplies many more images of them.

**Does the curation matter?** The paper trains the same ViT-g on four
datasets (frozen features; higher is better):

.. list-table::
   :header-rows: 1
   :widths: 34 13 13 13 13 14

   * - Training data
     - ImageNet-1k
     - ImageNet-A
     - ADE20k
     - Oxford-M
     - iNat2018
   * - ImageNet-22k
     - 85.9
     - 73.5
     - 46.6
     - 62.5
     - 81.1
   * - Uncurated, 142M images
     - 83.3
     - 59.4
     - 48.5
     - 54.3
     - 68.0
   * - LVD-142M
     - 85.8
     - 73.9
     - 47.7
     - 64.6
     - 82.3

The uncurated set has the same number of images as LVD-142M and is clearly
worse on most benchmarks. LVD-142M is as good as ImageNet-22k on ImageNet
and better on the others. The one column where uncurated data wins is ADE20k
segmentation.

Step 2: an image-level loss and a patch-level loss
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. sidebar:: Masked image modelling

   Hiding some patches of the input and training the network to predict
   something about them. iBOT predicts the teacher's output at the hidden
   positions.

.. sidebar:: Prototype

   One of the :math:`K` output dimensions of the head. The paper calls the
   outputs "prototype scores".

The setting is DINO's: a student, a teacher that is a moving average of the
student, and several crops of each image.

The **image-level loss** is the DINO loss. The class token of the student
for one crop must give the same distribution over prototypes as the class
token of the teacher for another crop. With :math:`p_s` and :math:`p_t`
[#p]_ the two distributions:

.. math::
   :label: dinov2-dino

   \mathcal{L}_{DINO} = -\sum p_t \log p_s .

The **patch-level loss** is from iBOT. Some patches of the student's input
are replaced by a mask token. The teacher sees the same crop with nothing
hidden. At each masked position :math:`i` [#i]_, the student's patch token
must give the distribution that the teacher's patch token gives:

.. math::
   :label: dinov2-ibot

   \mathcal{L}_{iBOT} = -\sum_{i} p_{ti} \log p_{si} .

.. figure:: figures/two_losses.png
   :name: dinov2-fig-losses
   :alt: Three images cut into grids. In the centre the teacher sees a whole crop. On the left the student sees a different, smaller crop, and a blue arrow joins the two class tokens. On the right the student sees the teacher's crop with about a third of the patches blacked out, and red arrows go from blacked-out patches to the same positions in the teacher's image.
   :width: 100%

   The two losses. Blue: the class token of one crop is matched to the
   teacher's class token of another crop. Red: at every hidden patch, the
   student must predict what the teacher, who sees the patch, outputs
   there. The 8 x 8 grid and the hidden fraction are for the drawing only.

**Why both?** The image-level loss only trains the class token, a summary
of the whole crop. Nothing in it says what a single patch token should
contain. The patch-level loss trains every patch token to describe its own
place, using its surroundings. Tasks such as segmentation and depth read
the patch tokens, so they need this.

**One head or two?** Each loss has a projection head that maps a token to
prototype scores. iBOT found that sharing one head between the two losses
is better. The DINOv2 authors report: "At scale, we observed that the
opposite is true", so they use two separate heads.

.. [#p] :math:`p_s, p_t`: the student's and the teacher's distributions
   over the prototypes for a class token. Each sums to 1.
.. [#i] :math:`i`: the index of a masked patch. :math:`p_{si}` and
   :math:`p_{ti}` are the distributions of the student's and the teacher's
   patch token at that position.

Step 3: Sinkhorn-Knopp centering
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

DINO stops collapse by subtracting a running mean from the teacher's scores
and using a low temperature. DINOv2 replaces this step with the
Sinkhorn-Knopp normalisation from SwAV. It works on a whole batch at once.

Put the teacher's scores for a batch in a table, one row per image and one
column per prototype. The algorithm repeats two steps:

1. rescale every column so that all prototypes get the same total;
2. rescale every row so that each image's numbers sum to 1.

The paper runs 3 iterations. The student still uses a plain softmax.

.. figure:: figures/sinkhorn.png
   :name: dinov2-fig-sinkhorn
   :alt: Two heatmaps of twelve images by eight prototypes, with bars above each showing the column totals. On the left one column is dark for many rows and its bar is much taller. On the right the bars are level and the dark cells are spread over the columns.
   :width: 85%

   Made-up teacher scores for 12 images and 8 prototypes. Left: a softmax
   alone. Prototype 3 is liked by most images and receives 4.7 of the 12
   images. Right: after 3 Sinkhorn-Knopp iterations every prototype
   receives close to :math:`12 / 8 = 1.5` images, and each row still sums to
   1.

**Why does this prevent collapse?** Collapse means all images choose the
same prototype. Step 1 of the algorithm makes that impossible within a
batch: the batch must use all prototypes equally. DINO's centre does a
similar thing on average over many batches. Sinkhorn-Knopp does it exactly
on each batch.

Step 4: KoLeo spreads the features
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The third loss term works on the class-token features of a batch. For
:math:`n` [#n]_ features :math:`x_1, \dots, x_n` [#xi]_, it is

.. math::
   :label: dinov2-koleo

   \mathcal{L}_{koleo} = -\frac{1}{n} \sum_{i=1}^{n} \log d_{n,i},
   \qquad d_{n,i} = \min_{j \neq i} \lVert x_i - x_j \rVert ,

where :math:`d_{n,i}` [#d]_ is the distance from feature :math:`i` to its
nearest neighbour in the batch. The features are :math:`\ell_2`-normalised
first, so they lie on a sphere.

**What does it do?** The loss is large when any feature has a very close
neighbour, because :math:`-\log d` grows without limit as :math:`d` goes to
zero. Minimising it pushes each feature away from its nearest neighbour.
The paper says it "encourages a uniform span of the features within a
batch".

.. figure:: figures/koleo.png
   :name: dinov2-fig-koleo
   :alt: Two circles with 24 dots on each. On the first the dots sit in three tight groups. On the second they are spaced almost evenly around the circle. A histogram shows that nearest-neighbour distances moved from near zero to between 0.2 and 0.3.
   :width: 100%

   A toy version with 24 features on a circle. Gradient descent on
   :eq:`dinov2-koleo` alone moves three tight groups into an even spread.
   The smallest nearest-neighbour distance rises from 0.004 to 0.22. In
   real training the other losses pull similar images together at the same
   time; this term stops them from piling up.

**Why does it help?** In the ablation below it gives the largest single
gain in k-NN accuracy, 2.3 points. Features that are spread out make
nearest-neighbour search more informative. The paper reports the largest
effect on image retrieval.

.. [#n] :math:`n`: the number of features in the batch.
.. [#xi] :math:`x_i`: the class-token feature of image :math:`i`, scaled to
   length 1.
.. [#d] :math:`d_{n,i}`: the distance from :math:`x_i` to the closest other
   feature in the batch.

The whole model
~~~~~~~~~~~~~~~

:numref:`dinov2-fig-architecture` puts Steps 2 to 4 together.

.. figure:: figures/architecture.png
   :name: dinov2-fig-architecture
   :alt: Two rows, teacher above and student below. In each row a crop of a toy image becomes a column of tokens, goes through a large box for the ViT-g/14, and comes out as a column of tokens. The class token goes to a DINO head and gives a bar chart. The patch tokens go to an iBOT head and give a second bar chart. The student's crop has three patches blacked out. Red double arrows join the two class bar charts and the two patch bar charts. A grey arrow goes from the student's ViT to the teacher's.
   :width: 100%

   The DINOv2 model with its three losses. The star is the class token.
   The teacher's scores go through Sinkhorn-Knopp; the student's through a
   softmax. For the image-level loss the two networks see different crops
   of the image, which the drawing does not show. The bar charts are made
   up. The drawing is mine, put together from the text.

Step 5: a short high-resolution phase
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Segmentation and detection need fine detail, and small objects disappear at
low resolution. Training at high resolution all the time is expensive: the
paper measures that training at 416 pixels costs about 3 times as much as
at 224. So the model is trained at 224 and the resolution is raised to
518 x 518 "during a short period at the end of pretraining". The paper finds
that 10,000 iterations at high resolution are almost as good as training at
high resolution throughout.

.. figure:: figures/resolution.png
   :name: dinov2-fig-resolution
   :alt: The same toy image twice. The first has a 16 by 16 grid over it and the second a much finer 37 by 37 grid.
   :width: 85%

   The patch grid for 14-pixel patches at the two resolutions. At 518
   pixels there are 1369 patches, about 5 times as many as the 256 at 224
   pixels. Attention cost grows with the square of that.

Step 6: making it fast
~~~~~~~~~~~~~~~~~~~~~~

These changes do not alter what is learned. They make a ViT-g trainable.

- **Fast attention.** The authors wrote their own version of FlashAttention.
  It works best when the embedding size per head is a multiple of 64, so
  the ViT-g has 1536 dimensions and 24 heads (64 per head).
- **Sequence packing.** The crops have two sizes, so they give sequences of
  two lengths. Normally each length is a separate forward pass. DINOv2 puts
  all crops into one long sequence and masks the attention so that a token
  only attends inside its own crop (:numref:`dinov2-fig-packing`).
- **Efficient stochastic depth.** Stochastic depth skips a block for some
  samples. The usual code computes the block and then multiplies the result
  by zero. DINOv2 leaves the skipped samples out of the computation. With a
  drop rate of 40%, this saves about that share of the work.
- **Sharded training (FSDP)** splits the model copies across GPUs to reduce
  memory.

.. figure:: figures/packing.png
   :name: dinov2-fig-packing
   :alt: A square matrix that is pale except for blocks along its diagonal: two large blue blocks and eight small orange ones.
   :width: 50%

   The attention mask for one packed sequence. A global crop at 224 pixels
   is 257 tokens (256 patches and a class token). A local crop at 98 pixels
   is 50 tokens. The count of 8 local crops is my choice for the drawing;
   I did not find the number in the paper.

Together, the paper states, "the DINOv2 code runs around 2x faster using
only 1/3 of the memory" compared with iBOT's.

Step 7: distillation into small models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ViT-g/14 is trained from scratch. The smaller models are not: they are
distilled from it. The training loop is the same, with these changes. The
teacher is the frozen ViT-g. The student is the small model. There is no
masking and no stochastic depth, and the patch loss is applied on the two
global crops. A moving average of the student is kept on the side and is
the model that is released.

.. figure:: figures/family.png
   :name: dinov2-fig-family
   :alt: Four squares of decreasing size named ViT-g, ViT-L, ViT-B and ViT-S, with their parameter counts and linear accuracies below.
   :width: 80%

   The DINOv2 models. The area of each square is its number of parameters.
   The ViT-L has about a quarter of the ViT-g's parameters and loses 0.2
   points. Parameter counts for L, B and S are the usual ones for these
   architectures.

The paper shows that a ViT-L distilled from the ViT-g is better than a ViT-L
trained from scratch with the same method.

Training settings
~~~~~~~~~~~~~~~~~

AdamW, 625,000 iterations, batch size 3072 for the ViT-g. Learning rate
:math:`3.5 \times 10^{-4}` with a 100,000-iteration warmup. Weight decay on
a cosine schedule from 0.04 to 0.2. Teacher momentum on a cosine schedule
from 0.994 to 1. Crops of 224 and 98 pixels. The ViT-g uses 14-pixel
patches, SwiGLU feed-forward layers and LayerScale. Training the ViT-g took
22,016 GPU-hours on A100 GPUs.

Results
-------

Which changes matter
~~~~~~~~~~~~~~~~~~~~

The paper starts from iBOT and adds one change at a time (ViT-L trained on
ImageNet-22k; :numref:`dinov2-fig-ablation`).

.. figure:: figures/ablation.png
   :name: dinov2-fig-ablation
   :alt: Two lines over twelve steps. The k-NN line climbs from 72.9 to 82.0 with its largest jump at the KoLeo step. The linear line dips from 83.2 to 81.9 and then climbs to 84.5.
   :width: 100%

   The paper's Table 1 as a chart. Each point adds one change to all the
   changes on its left.

k-NN accuracy goes from 72.9 to 82.0. No single change explains it. The
largest steps are KoLeo (+2.3), the larger batch (+1.2) and the warmup
changes (+1.1). Some steps lower the linear accuracy a little and are kept
because they help in other ways. The last step, separate heads, lowers the
linear accuracy by 0.2 on this table and raises k-NN by 0.3.

ImageNet with frozen features
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. figure:: figures/results.png
   :name: dinov2-fig-results
   :alt: Six rows of paired points. Grey rows for MAE, DINO and iBOT are to the left. Orange rows for OpenCLIP and EVA-CLIP and a purple row for DINOv2 are level with each other near 86 percent linear accuracy.
   :width: 85%

   Linear (filled) and k-NN (open) accuracy on ImageNet-1k with frozen
   features. Grey: earlier self-supervised models. Orange: text-supervised
   models. Purple: DINOv2.

DINOv2 ViT-g/14 reaches 86.5% linear and 83.5% k-NN. The best earlier
self-supervised result in the table is iBOT ViT-L/16 with 82.3% linear. The
text-supervised OpenCLIP ViT-G/14 and EVA-CLIP ViT-g/14 reach 86.2% and
86.4%. So on classification DINOv2 closes the gap with text supervision,
and does not pass it by a clear margin.

Dense tasks and robustness
~~~~~~~~~~~~~~~~~~~~~~~~~~

All with the frozen ViT-g/14:

- **Segmentation**, ADE20k: 49.0 mIoU with one linear layer on the patch
  tokens, and 53.0 with multi-scale inputs.
- **Depth**, NYU Depth v2: RMSE of 0.344 with one linear layer on the last
  layer, 0.298 with four layers, and 0.279 with a DPT decoder.
- **Robustness.** ImageNet-A 75.9 and ImageNet-Sketch 62.5, against 41.5 and
  38.5 for iBOT. OpenCLIP ViT-G is better on ImageNet-R (87.8 against 78.8)
  and Sketch (66.4).
- **Video**, with a linear layer on frame features: Kinetics-400 78.4,
  UCF-101 91.2, Something-Something v2 38.3.

Patch features without any training
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The paper runs a principal component analysis on the patch features of an
image. Keeping the patches where the first component is positive separates
the main object from the background. A second PCA on the remaining patches,
computed over several images of one category, gives components that mark
the same parts across images, for example the head of every animal in one
colour. The paper notes: "our model was not trained to parse parts of
objects." The pictures are in Figure 1 of
`the paper <https://arxiv.org/abs/2304.07193>`_; they are not copied here.

Limitations and open questions
------------------------------

Stated in the paper:

- **Fairness.** On Dollar Street, accuracy is 67.4% for low-income
  households against 90.5% for high-income ones, and 74.0% for Africa
  against 89.7% for Europe. The authors write that they "still observe
  significant biases in our models toward wealthy households from Western
  countries".
- **Cost.** One ViT-g training run used an estimated 9.7 MWh.
- **The curation depends on curated data.** The retrieval step is seeded
  with existing datasets, many of which are also the evaluation benchmarks.
  The pipeline removes near-copies of test images, but the training set is
  built to resemble those domains.

My own notes from reading:

- The size of the starting pool is 1.2 billion in the main text and 1.3
  billion in the appendix.
- I did not find these values in the paper: the teacher temperature, the
  number of local crops, the masking ratio, and the exact number of
  prototypes of the final model. The ablation mentions 128k prototypes.
- Registers, a later fix for artefacts in the attention maps of these
  models, are not part of this paper. :doc:`DINOv3 <../dinov3/index>` uses
  them.
- The Sinkhorn-Knopp and KoLeo figures on this page are small simulations
  that I wrote. They show what each operation does to a batch, not what
  happens in the real training run.
