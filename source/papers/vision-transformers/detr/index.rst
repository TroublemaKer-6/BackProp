DETR
====

:Authors: Nicolas Carion, Francisco Massa, Gabriel Synnaeve, Nicolas Usunier, Alexander Kirillov, Sergey Zagoruyko
:Year: 2020
:Link: https://arxiv.org/abs/2005.12872
:Read: 2026-12-10

TL;DR
-----

DETR (DEtection TRansformer) treats object detection as the prediction of
a set. The network has a fixed number of output slots, 100. Each slot
gives one box and one class, or says "no object". During training, the
predictions are matched one-to-one with the labelled objects, and the loss
is computed on the matched pairs. Because each object can be matched with
only one slot, the network learns not to output the same object twice. So
the usual hand-made parts of a detector, anchor boxes and the removal of
duplicate boxes, are not needed. The model is a CNN backbone, a
transformer encoder and decoder, and two small output layers. On COCO it
reaches 42.0 AP with a ResNet-50, the same as a tuned Faster R-CNN. It is
much better on large objects and worse on small ones, and it needs 500
epochs of training.

Code: https://github.com/facebookresearch/detr

Problem
-------

.. sidebar:: Anchor

   One of many fixed boxes laid over the image in a grid, in several sizes
   and shapes. The network predicts, for each anchor, whether it holds an
   object and how to correct it.

.. sidebar:: Non-maximum suppression (NMS)

   A rule applied after the network. Sort the boxes by score. Keep the
   best one, delete all boxes that overlap it by more than a threshold,
   and repeat.

The answer to a detection problem is a set: some boxes with class labels,
in no order, and a different number for each image. The paper says that
detectors before it solve this "in an indirect way". They start from
thousands of candidate boxes (anchors, proposals, or window centres),
classify and correct each one, and then delete the duplicates
(:numref:`detr-fig-problem`).

.. figure:: figures/problem.png
   :name: detr-fig-problem
   :alt: Four copies of a toy image with a red ball, a blue crate and a green tent. The first is covered by a dense grid of grey boxes. The second has several nearly equal boxes around each object. The third has one box per object. The fourth also has one box per object and three small signs for empty slots.
   :width: 100%

   The indirect route on a toy image, computed for these notes. Panel 2
   shows the anchors that overlap an object well, each moved onto its
   object. Panel 3 is the result of NMS. Last panel: what DETR outputs
   directly.

**Why are there duplicates at all?** Because of how the training targets
are made. Every anchor that overlaps an object well enough is told to
predict that object. Several anchors overlap the same object, so several
outputs learn to fire for it. The duplicates are then removed by NMS, a
rule outside the network.

**What is wrong with that?** It works, but the result depends on choices
made by hand. The paper lists them: the performance of these detectors is
"significantly influenced by postprocessing steps to collapse
near-duplicate predictions, by the design of the anchor sets and by the
heuristics that assign target boxes to anchors".

Key idea
--------

Two parts, which the paper calls the two ingredients.

1. **A loss on sets.** Find the one-to-one assignment between predictions
   and labelled objects that costs least, and train each prediction
   towards its partner. A second prediction on the same object has no
   partner, so its target is "no object".
2. **An architecture that can use this.** To leave an object to another
   slot, a slot must know what the other slots are doing. In a transformer
   decoder every slot attends to every other slot, and all slots are
   computed at the same time.

Method
------

:numref:`detr-fig-architecture` is the whole model. Steps 1 to 4 explain
the loss, which is the new part. Steps 5 to 8 go through the model from
left to right.

.. figure:: figures/architecture.png
   :name: detr-fig-architecture
   :alt: A row of parts joined by arrows. A toy image, a grey CNN, a coarse grid of coloured cells, a column of tokens with a positional encoding added, a stack of six blue encoder layers, a column of memory tokens, a stack of six orange decoder layers that six hatched object queries enter from below, six small boxes named FFN, and six results: ball, no object, crate, no object, tent, no object.
   :width: 100%

   The DETR model, redrawn from the paper's Figure 2 on the toy image.
   :math:`C` is the number of channels that come out of the CNN, and
   :math:`d` the smaller number after the 1 x 1 convolution (Step 5). Six
   slots are drawn; the model has 100.

Each symbol has a footnote where it first appears, and the footnotes are
listed at the end of that step. Hover over a mark to read the note.

Step 1: a fixed number of slots
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The network always outputs :math:`N` [#n]_ predictions, with :math:`N =
100`. This is "significantly larger than the typical number of objects in
an image": COCO images have 7 objects on average and at most 63. A slot
with nothing to report predicts the extra class :math:`\varnothing`, "no
object".

Write :math:`y` [#y]_ for the set of labelled objects and :math:`\hat{y} =
\{\hat{y}_i\}_{i=1}^{N}` for the predictions. To make both sets the same
size, :math:`y` is filled up to :math:`N` elements with
:math:`\varnothing`. Each labelled object is :math:`y_i = (c_i, b_i)`
[#cb]_: a class and a box. The box is four numbers between 0 and 1: the
centre, the width and the height, as fractions of the image size.

.. [#n] :math:`N`: the number of prediction slots, 100 in all the paper's
   models.
.. [#y] :math:`y`: the labelled objects of one image, filled up with
   :math:`\varnothing` to :math:`N` elements. :math:`\hat{y}`: the
   :math:`N` predictions.
.. [#cb] :math:`c_i`: the class of labelled object :math:`i`, which may be
   :math:`\varnothing`. :math:`b_i \in [0, 1]^4`: its box.

Step 2: match predictions with objects
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. sidebar:: Bipartite matching

   Two groups, and pairs that each take one member of each group. No
   member is used twice.

.. sidebar:: Hungarian algorithm

   An exact method for the assignment problem: given the cost of every
   pair, find the one-to-one pairing with the lowest total cost. It does
   not try all pairings.

The slots have no fixed meaning: slot 17 is not "the dog slot". So before
any loss can be computed, it must be decided which prediction is compared
with which labelled object. DETR takes the assignment with the lowest
total cost:

.. math::
   :label: detr-match

   \hat{\sigma} = \underset{\sigma \in \mathfrak{S}_N}{\arg\min}
   \sum_{i}^{N} \mathcal{L}_{match}\bigl(y_i, \hat{y}_{\sigma(i)}\bigr) .

Picture the two sets as two columns of :math:`N` cards
(:numref:`detr-fig-bipartite`). On the left, the :math:`N` predictions.
On the right, the labels, filled up with :math:`\varnothing` cards until
there are :math:`N` of them too. An assignment is a set of :math:`N`
lines, one from each card on the left to its own card on the right. No
card has two lines. This is what the fixed number of slots is for: both
columns always have the same length, so such an assignment always exists,
however many objects the image has.

.. figure:: figures/bipartite.png
   :name: detr-fig-bipartite
   :alt: Three panels. Each has a column of six small pictures on the left, one per prediction with its dashed box, and a column of six cards on the right: the ball, the crate, the tent and three empty cards. In the first panel thin grey lines join every left card with every right card. In the second, three coloured lines with costs 1.3, 4.7 and 0.5 join predictions 3, 5 and 2 to the ball, the crate and the tent, for a total of 6.5. In the third, the lines with costs 0.2, 0.4 and 0.5 join predictions 1, 4 and 2 to the three objects, for a total of 1.1. Dotted lines join the other predictions to the empty cards.
   :width: 100%

   The matching as a graph with two sides, on a toy image with 6 slots
   and 3 objects. Under each prediction is its most probable class. Left:
   all the pairs that could be compared. Middle: one assignment, with the
   cost of each line. Right: the assignment with the lowest total. A
   dotted line goes to a "no object" card and costs nothing.

:math:`\sigma` [#sigma]_ is one such set of lines: a permutation that
gives each label :math:`i` its own prediction :math:`\sigma(i)`. In the
figure there are 120 ways to give the 3 objects their own prediction out
of 6. With 100 slots and 7 objects there are about :math:`8 \times
10^{13}` (my count). The Hungarian algorithm finds the cheapest one
without trying them all. The cost of one line is

.. math::
   :label: detr-cost

   \mathcal{L}_{match}\bigl(y_i, \hat{y}_{\sigma(i)}\bigr) =
   -\mathbb{1}_{\{c_i \neq \varnothing\}}\, \hat{p}_{\sigma(i)}(c_i)
   + \mathbb{1}_{\{c_i \neq \varnothing\}}\,
   \mathcal{L}_{box}\bigl(b_i, \hat{b}_{\sigma(i)}\bigr) .

A pair is cheap when the prediction gives a high probability
:math:`\hat{p}` [#p]_ to the right class, and when its box is close to the
labelled box (:math:`\mathcal{L}_{box}` is in Step 4). Both terms are
switched off for the :math:`\varnothing` entries of :math:`y`. So pairing
a prediction with "no object" costs nothing, whatever the prediction is.
Only the real objects decide the matching.

:numref:`detr-fig-matching` shows the same example as a table of costs.

.. figure:: figures/matching.png
   :name: detr-fig-matching
   :alt: Left, the toy image with six dashed, numbered boxes. Boxes 1 and 3 are both on the ball, 4 is on the crate, 2 on the tent, 5 covers the crate and the tent, 6 is on empty ground. Middle, a table of costs with 3 rows for the objects and 6 columns for the predictions. The cells ball and 1, crate and 4, tent and 2 are outlined and hold the values 0.2, 0.4 and 0.5. Right, the image with the three matched pairs in colour and the other three boxes dotted and marked as empty.
   :width: 100%

   Matching 6 predictions with 3 objects, computed with :eq:`detr-cost`
   and the paper's weights. The class probabilities of the predictions are
   my choice. Predictions 1 and 3 are both on the ball. Prediction 1 is
   cheaper (0.2 against 1.3), so it is matched, and prediction 3 is told
   to output "no object".

**Why does this remove duplicates?** Look at prediction 3 in the figure.
With anchor-style targets it would be a positive example for the ball,
because it overlaps the ball well. Here its target is
:math:`\varnothing`, and the loss pushes its "no object" probability up.
Repeated over training, the network learns that one object gets one box.
The paper: the matching plays "the same role as the heuristic assignment
rules" of other detectors, and "the main difference is that we need to
find one-to-one matching for direct set prediction without duplicates".

**Why probabilities in the cost, and not log-probabilities?** The paper
gives two reasons: this makes the class term "commensurable" with the box
term (both stay in a small range, where a log can become very large), and
"we observed better empirical performances".

.. [#sigma] :math:`\sigma`: a permutation of :math:`N` elements.
   :math:`\mathfrak{S}_N`: the set of all such permutations.
   :math:`\hat{\sigma}`: the one with the lowest total cost.
.. [#p] :math:`\hat{p}_{\sigma(i)}(c_i)`: the probability that prediction
   :math:`\sigma(i)` gives to class :math:`c_i`.
   :math:`\hat{b}_{\sigma(i)}`: its box. :math:`\mathbb{1}_{\{\cdot\}}`: 1
   if the condition holds, 0 if not.

Step 3: the loss on the matched pairs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With the matching :math:`\hat{\sigma}` fixed, the loss is

.. math::
   :label: detr-hungarian

   \mathcal{L}_{Hungarian}(y, \hat{y}) = \sum_{i=1}^{N} \Bigl[
   -\log \hat{p}_{\hat{\sigma}(i)}(c_i)
   + \mathbb{1}_{\{c_i \neq \varnothing\}}\,
   \mathcal{L}_{box}\bigl(b_i, \hat{b}_{\hat{\sigma}(i)}\bigr) \Bigr] .

- The class term is the usual cross-entropy, and it is computed for all
  :math:`N` slots. The matched slots must predict their object's class.
  All other slots must predict :math:`\varnothing`.
- The box term is computed for the matched slots only. An empty slot's
  box is ignored.

**The empty slots are the majority.** With 7 objects and 100 slots, 93
targets are :math:`\varnothing`. The paper divides the class term of these
slots by 10 "to account for class imbalance".

The matching itself is not differentiated. It is computed, then treated
as fixed, and the gradient flows through :eq:`detr-hungarian` only.

Step 4: the box loss
~~~~~~~~~~~~~~~~~~~~

.. sidebar:: IoU

   Intersection over union of two boxes: the area they share, divided by
   the area they cover together. 1 for equal boxes, 0 for boxes that do
   not touch.

DETR predicts the four box numbers directly, where other detectors predict
a correction to an anchor. That raises a problem of scale. The box loss
has two parts:

.. math::
   :label: detr-box

   \mathcal{L}_{box}\bigl(b_i, \hat{b}_{\sigma(i)}\bigr) =
   \lambda_{iou}\, \mathcal{L}_{iou}\bigl(b_i, \hat{b}_{\sigma(i)}\bigr)
   + \lambda_{L1}\, \bigl\lVert b_i - \hat{b}_{\sigma(i)} \bigr\rVert_1 ,

with :math:`\lambda_{L1} = 5` and :math:`\lambda_{iou} = 2` [#lam]_.

**Why is the L1 distance alone not enough?** It is larger for large boxes.
In :numref:`detr-fig-boxloss`, both predictions are wrong by 20% of the
box size. The L1 distance of the large box is five times that of the small
one. A loss with L1 only would care little about small objects.

**What does the second part add?** :math:`\mathcal{L}_{iou}` is the
generalised IoU loss, which depends on the overlap of the two boxes and
not on their size. With :math:`B` [#hull]_ the smallest box that contains
both boxes,

.. math::
   :label: detr-giou

   \mathcal{L}_{iou}(b, \hat{b}) = 1 - \biggl(
   \frac{|b \cap \hat{b}|}{|b \cup \hat{b}|}
   - \frac{|B \setminus (b \cup \hat{b})|}{|B|} \biggr) .

The first fraction is the IoU. The second is the share of the enclosing
box that neither box covers. It matters when the boxes do not overlap:
the IoU is then 0 wherever the prediction is, and gives no direction to
move in. The second fraction still grows as the boxes move apart (right
panel of :numref:`detr-fig-boxloss`).

.. figure:: figures/boxloss.png
   :name: detr-fig-boxloss
   :alt: Left and middle, a large and a small black box, each with a red dashed box shifted by a fifth of its size. The L1 values are 0.253 and 0.051. The GIoU loss is 0.58 for both. Right, two curves against the shift of a box. Both rise from 0 to 1 at a shift of one box width. After that the grey curve stays at 1 and the red curve keeps rising towards 1.5.
   :width: 100%

   Computed for these notes. Left and middle: the same relative error at
   two sizes. Right: a box moved sideways away from its target. After the
   boxes separate, 1 - IoU is constant and the GIoU loss is not.

The paper's ablation of the two parts (ResNet-50, short schedule):

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - Box loss
     - AP
     - AP small
     - AP medium
     - AP large
   * - L1 only
     - 35.8
     - 13.7
     - 39.8
     - 57.9
   * - GIoU only
     - 39.9
     - 19.9
     - 43.2
     - 57.9
   * - L1 and GIoU
     - 40.6
     - 19.9
     - 44.3
     - 60.2

Without GIoU, small objects lose 6 points. GIoU gives most of the result,
and L1 adds a little on medium and large objects.

.. [#lam] :math:`\lambda_{iou}, \lambda_{L1}`: the weights of the two box
   losses.
.. [#hull] :math:`B`: the smallest box that contains both :math:`b` and
   :math:`\hat{b}`. :math:`|\cdot|`: area.

Step 5: from image to tokens
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The backbone is a ResNet-50, pretrained on ImageNet. It turns the image
:math:`x_{img}` of size :math:`3 \times H_0 \times W_0` [#h0]_ into a
feature map :math:`f` of size :math:`C \times H \times W` with :math:`C =
2048` and :math:`H, W = H_0 / 32, W_0 / 32`. A 1 x 1 convolution reduces
the 2048 channels to :math:`d = 256` [#d]_.

**How does a feature map become a sequence?** A transformer takes a list
of vectors, and the feature map is a block of :math:`d \times H \times
W` numbers. Think of the block as :math:`d` sheets, each of :math:`H
\times W` cells (:numref:`detr-fig-flatten`). Take one cell and collect
its value on every sheet: that is one vector of :math:`d` numbers, one
token. Do this for all cells, row by row, and the block becomes a table
with :math:`d` rows and :math:`HW` columns. No number changes. In the
paper's words, "we collapse the spatial dimensions" into one.

.. figure:: figures/flatten.png
   :name: detr-fig-flatten
   :alt: Left, a pile of eight sheets, each a grid of 4 by 6 coloured cells. The cells of the front sheet are numbered 1 to 24 row by row, and cell 9 is outlined. Right, a table of 8 rows and 24 numbered columns with column 9 outlined. The top row of the table has the colours of the front sheet, read row by row.
   :width: 100%

   Flattening, drawn with :math:`d = 8`, :math:`H = 4` and :math:`W = 6`.
   The real sizes are 256, 25 and 38. Column 9 of the table holds the 8
   values of cell 9, with the front sheet on top. The top row of the table
   is the front sheet read row by row.

**What is lost?** The table does not say that cell 9 is below cell 3 and
next to cell 10. The columns are a list, and attention treats a list as a
set. This is why a positional encoding is needed in Step 6.

:numref:`detr-fig-shapes` gives the real sizes.

.. figure:: figures/shapes.png
   :name: detr-fig-shapes
   :alt: Left, a rectangle for an 800 by 1200 image under a grid of 25 by 38 cells, with one cell in orange. Middle, a tall grey bar of height 2048 and a short blue bar of height 256. Right, three horizontal bars: a long blue one for 950 image tokens, and two short ones, orange and green, for the 100 object queries and the 100 outputs.
   :width: 100%

   Sizes for an image of 800 x 1200 pixels, the size in the paper's code
   listing. The 950 is my count: 1200 / 32 is rounded up to 38. The 92
   class scores are the listing's 91 class numbers and "no object".

**Why a CNN first, and not patches as in ViT?** The paper does not
discuss it. :doc:`ViT <../vit/index>` was published five months later. A
practical reason is visible in the sizes: the ResNet reduces 960,000
pixels to 950 tokens, and its ImageNet weights already hold good image
features.

.. [#h0] :math:`H_0, W_0`: height and width of the image. :math:`C`: the
   channels of the backbone output. :math:`H, W`: the height and width of
   the feature map.
.. [#d] :math:`d`: the width of the transformer, 256.

Step 6: the encoder
~~~~~~~~~~~~~~~~~~~

The encoder is a standard transformer encoder with 6 layers. Each layer
has self-attention over the :math:`HW` image tokens and a feed-forward
network. Attention is explained in the
:doc:`ViT walkthrough <../vit/index>`. Each token can read every other
token in one step, so a token on one end of a long object can read a token
on the other end.

.. figure:: figures/layers.png
   :name: detr-fig-layers
   :alt: Left, one encoder layer from bottom to top. A small grid of tokens plus a striped positional encoding. Then a large grid in which one red token on the crate is joined by lines to every other cell, with thick blue lines to the other crate cells. Then a row of eight cells, each with its own arrow to a new cell. Right, one decoder layer. Six hatched object queries. Then six slots joined to each other by orange arcs. Then a column of six slots next to the grid of image tokens: the red slot is joined to the ball cells, the blue slot to the crate cells and the green slot to the tent cells. Then a row of six slots.
   :width: 100%

   One encoder layer and one decoder layer, read from bottom to top. The
   attention lines are drawn by hand to show the idea; they are not
   measured. Encoder: a token (red dot) reads all tokens, and most from
   those of its own object. Decoder: the slots first read each other, then
   each slot reads the image tokens it needs. The feed-forward step
   changes each token alone. Not drawn: after each of these steps the
   input is added back and the result is normalised. The paper's Figure 10
   is the block diagram of the same two layers.

**How does a token know where it is?** A fixed positional encoding is
added. It has 128 channels made from the token's row and 128 from its
column, each a sine or cosine wave of a different frequency
(:numref:`detr-fig-posenc`). DETR adds it at the input of every attention
layer, to the queries and the keys, and not once at the start as in the
first transformer. The ablation gives 1.4 AP for this choice.

.. figure:: figures/posenc.png
   :name: detr-fig-posenc
   :alt: Five small maps of 25 by 38 cells. The first two change from top to bottom only, as a wave and as a slow gradient. The next two change from left to right only. The last is bright around one marked cell and gets darker with distance from it.
   :width: 100%

   The sine encoding on the 25 x 38 grid. Four of its 256 channels, and
   the cosine similarity between the encoding of one cell and that of all
   cells. Two tokens that are close have similar encodings. The paper
   states the general form only; the frequencies here are those of the
   first transformer.

**How much does the encoder do?** With no encoder layers, AP falls by 3.9
points and AP on large objects by 6.0 (right panel of
:numref:`detr-fig-results`). The paper's reading of its attention maps is
that "the encoder seems to separate instances already".

Step 7: the decoder and the object queries
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. sidebar:: Autoregressive

   Producing outputs one after another, each one computed from those
   before it. The first transformer writes a translated sentence this
   way.

The decoder has 6 layers. It works on :math:`N = 100` vectors of size
:math:`d`, one per slot. Each layer does three things (right half of
:numref:`detr-fig-layers`):

1. **self-attention** between the 100 slot vectors;
2. **attention to the image**: each slot vector reads the 950 encoder
   outputs;
3. a feed-forward network.

All 100 slots are computed at the same time. This is the difference from
the first transformer, which is autoregressive.

**What goes into the decoder?** Nothing from the image. The inputs are
100 learned vectors, the **object queries**. They do not change with the
image. Like the positional encoding in the encoder, they are added at
every attention layer.

**Why must the queries differ from each other?** The decoder treats all
its inputs in the same way. If two slots started with the same vector,
they would read the same things and output the same box. The paper: "the
:math:`N` input embeddings must be different to produce different
results". The queries are what makes slot 3 different from slot 4.

**What does a query learn?** Not a class. The paper plots where each slot
puts its boxes over all validation images and finds that "each slot learns
to specialize on certain areas and box sizes". I repeated the idea on a
very small problem (:numref:`detr-fig-slots`).

.. figure:: figures/slots.png
   :name: detr-fig-slots
   :alt: Left, six small pictures with one to three grey blobs, or none. Each blob has a coloured ring with a slot number. Right, a square filled with dots in six colours. Four colours each fill one quarter of the square. Two colours are rare and spread out.
   :width: 100%

   A toy experiment, not DETR. A small network with 6 output slots sees a
   16 x 16 picture with 0 to 3 blobs. Each slot gives a point and an
   "object" probability. It is trained with the matching loss of Step 2
   and 3. Nothing tells a slot where to look. After training, four slots
   have each taken one quarter of the picture, and two are spares, used in
   about 5% of pictures. The network gives the right number of points in
   95% of test pictures.

**Which part removes the duplicates?** The self-attention between slots.
The paper measures the predictions after each decoder layer, with and
without NMS. After the first layer NMS helps, because "a single decoding
layer of the transformer is not able to compute any cross-correlations
between the output elements". From the second layer on the gain from NMS
gets smaller, and after the last layers NMS makes AP slightly worse,
because it deletes correct boxes. Between the first and the last layer AP
rises by 8.2 points.

Step 8: the output layers
~~~~~~~~~~~~~~~~~~~~~~~~~

Each of the 100 output vectors goes through two small networks, shared by
all slots:

- a linear layer and a softmax give the class, with :math:`\varnothing` as
  one more class;
- a perceptron with 3 layers gives the 4 box numbers.

**Auxiliary losses.** During training the same output layers are also
applied after every decoder layer, and each of the 6 sets of predictions
gets its own matching and its own loss :eq:`detr-hungarian`. The paper
found this helpful "especially to help the model output the correct
number of objects of each class".

Step 9: training
~~~~~~~~~~~~~~~~

- AdamW. Learning rate :math:`10^{-4}` for the transformer and
  :math:`10^{-5}` for the backbone. The paper notes that the smaller rate
  for the backbone "is important to stabilize training".
- 300 epochs for the ablations: 3 days on 16 V100 GPUs. 500 epochs for
  the main results, which adds 1.5 AP.
- Augmentation: resize so that the short side is between 480 and 800
  pixels, and random crops (about +1 AP).
- At test time, a slot whose best class is :math:`\varnothing` is still
  reported, with its second-best class and that class's score. This adds 2
  AP. My explanation: the AP metric counts a correct box with a low score,
  and loses little from a wrong one with a low score.

A minimal model and loss
~~~~~~~~~~~~~~~~~~~~~~~~

The model below follows the paper's Listing 1. It uses learned positional
encodings, added once at the input. I wrote the loss after
:eq:`detr-match` to :eq:`detr-box`; it has no auxiliary losses and takes
one image.

.. literalinclude:: detr_minimal.py
   :language: python
   :lines: 10-

Results
-------

Against Faster R-CNN
~~~~~~~~~~~~~~~~~~~~

COCO validation set. The "+" baselines are Faster R-CNN models that the
authors retrained with the GIoU loss, random crops and a schedule of 109
epochs.

.. list-table::
   :header-rows: 1
   :widths: 30 14 10 9 9 9 9

   * - Model
     - GFLOPS / FPS
     - Params
     - AP
     - AP small
     - AP medium
     - AP large
   * - Faster R-CNN-FPN
     - 180 / 26
     - 42M
     - 40.2
     - 24.2
     - 43.5
     - 52.0
   * - Faster R-CNN-FPN+
     - 180 / 26
     - 42M
     - 42.0
     - 26.6
     - 45.4
     - 53.4
   * - Faster R-CNN-R101-FPN+
     - 246 / 20
     - 60M
     - 44.0
     - 27.2
     - 48.1
     - 56.0
   * - DETR
     - 86 / 28
     - 41M
     - 42.0
     - 20.5
     - 45.8
     - 61.1
   * - DETR-DC5
     - 187 / 12
     - 41M
     - 43.3
     - 22.5
     - 47.3
     - 61.1
   * - DETR-R101
     - 152 / 20
     - 60M
     - 43.5
     - 21.9
     - 48.0
     - 61.8
   * - DETR-DC5-R101
     - 253 / 10
     - 60M
     - 44.9
     - 23.7
     - 49.5
     - 62.3

.. figure:: figures/results.png
   :name: detr-fig-results
   :alt: Left, pairs of bars for Faster R-CNN-FPN+ and DETR. Both have 42 AP. On small objects 26.6 against 20.5, on medium 45.4 against 45.8, on large 53.4 against 61.1. Right, four lines against the number of encoder layers, 0, 3, 6 and 12. All rise a little, and the line for large objects rises most, from 54.2 to 61.9.
   :width: 100%

   Left: the same total AP, made of different parts (the paper's Table 1).
   Right: the paper's Table 2, with the decoder fixed at 6 layers.

The total is equal and the parts are not. DETR gains on large objects and
loses on small ones. The paper's explanation of the gain is the
"non-local computations of the transformer": one attention step covers
the whole image.

**Why are small objects worse?** The tokens come from a feature map at
1/32 of the image size, so a small object covers one token or less. The
DC5 models double the resolution of the map and gain about 2 points on
small objects. The price: four times as many tokens, so 16 times as many
token pairs in the encoder's attention, and about twice the total
computation.

Positional encodings
~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 32 32 18 18

   * - Spatial encoding in encoder
     - Spatial encoding in decoder
     - AP
     - Change
   * - none
     - none
     - 32.8
     - -7.8
   * - sine, at the input
     - sine, at the input
     - 39.2
     - -1.4
   * - learned, at each attention
     - learned, at each attention
     - 39.6
     - -1.0
   * - none
     - sine, at each attention
     - 39.3
     - -1.3
   * - sine, at each attention
     - sine, at each attention
     - 40.6
     - –

With no spatial encoding at all the model still reaches 32.8 AP. The
object queries are learned in every row.

Other ablations
~~~~~~~~~~~~~~~

- Without the feed-forward networks inside the transformer layers: -2.3
  AP.
- A synthetic image with 24 giraffes is detected correctly, and no
  training image has more than 13. So a slot is not tied to one class.
- The limit of 100 slots is real. On a grid of copies of one object, the
  model finds all of them up to about 50. With 100 visible it finds about
  30 on average.

Panoptic segmentation
~~~~~~~~~~~~~~~~~~~~~

The paper adds a mask head to a trained DETR. For each slot, the head
computes attention maps of the slot's output vector over the encoder
output, and a small CNN upsamples them into a mask. Every pixel then goes
to the slot with the highest mask score, so masks cannot overlap. With a
ResNet-101, DETR reaches 45.1 PQ, against 44.1 for the retrained
PanopticFPN baseline. The gain is in "stuff" classes such as sky and
grass (37.0 against 33.6).

Limitations and open questions
------------------------------

Stated in the paper:

- **Small objects.** About 6 AP below Faster R-CNN with the same
  backbone.
- **Long training.** 500 epochs, against 109 for the retrained baselines
  (the 9x schedule) and a third of that for the standard ones (3x). The conclusion
  names "training, optimization and performances on small objects" as the
  open problems.
- **At most 100 objects**, and fewer in practice when the image is
  crowded.

My own notes from reading:

- The text gives the differences to Faster R-CNN as +7.8 on large and
  -5.5 on small objects. From Table 1, against Faster R-CNN-FPN+, I get
  +7.7 and -6.1. I did not find the row that gives the text's numbers.
- The matching runs outside the gradient. Early in training the
  predictions are close to random, so the assignment of a slot to an
  object can change from step to step. The paper does not study this. It
  may be one reason for the long training, but that is my guess.
- The explanation of the slow training and of the small-object gap is
  left to future work. The paper shows that higher resolution helps small
  objects and that it is expensive in the encoder.
- The step that reports :math:`\varnothing` slots with their second-best
  class is a choice made for the AP metric. A user who wants a list of
  objects would keep only the confident slots.
- My toy experiment on slots uses a small fully connected network, not a
  transformer, and points, not boxes. It shows that a matching loss alone
  can make output slots divide the space between them. It is not evidence
  about DETR's queries.
- The :doc:`SoccerMaster <../soccermaster/index>` page uses a decoder of
  this family as its athlete detection head.
