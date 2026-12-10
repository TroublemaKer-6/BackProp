An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale
==========================================================================

:Authors: Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, Neil Houlsby
:Year: 2021 (ICLR; on arXiv since October 2020)
:Link: https://arxiv.org/abs/2010.11929
:Code: https://github.com/google-research/vision_transformer
:Read: 2026-12-08

TL;DR
-----

A Transformer compares every input token with every other token, so its cost
grows with the square of the sequence length. An image has too many pixels
for that. The Vision Transformer (ViT) cuts the image into square patches,
for example 16 x 16 pixels each, turns every patch into one vector, and gives
the resulting short sequence to a standard Transformer encoder. Almost
nothing in the model is specific to images. Because of that, ViT has to learn
from data what a CNN gets by design, and on mid-sized datasets it is a few
points worse than a ResNet of similar size. When it is first trained on very
large datasets (14 to 300 million images) it matches or beats the best CNNs
of the time, and it needs less compute to train. The paper sums this up as
"large scale training trumps inductive bias".

Problem
-------

.. sidebar:: Token

   One element of the sequence a Transformer works on. In language it is a
   word or word piece. In ViT it is one image patch.

.. sidebar:: Self-attention

   A layer in which every token looks at every token of the same sequence,
   decides how much each one matters to it, and takes a weighted average of
   them. :ref:`Step 5 <vit-step-encoder>` has a worked example.

Attention connects every pair
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Transformer was the standard model for language by 2020. Its main
operation, self-attention, computes one score for every pair of tokens. With
:math:`n` tokens there are :math:`n^2` scores in each attention head of each
layer. :numref:`vit-fig-pairs` shows how fast that grows.

.. figure:: figures/all_pairs.png
   :name: vit-fig-pairs
   :alt: Top, five circles joined by ten arcs and twelve circles joined by sixty-six arcs. Bottom, a five by five and a twelve by twelve grid of attention scores.
   :width: 90%

   Top: one arc for each pair of tokens. Bottom: the scores as a matrix. Row
   :math:`i` holds the weights that token :math:`i` gives to every token,
   itself included, so the matrix has :math:`n^2` entries. The values here
   are random.

Pixels are too many tokens
~~~~~~~~~~~~~~~~~~~~~~~~~~

The direct way to use a Transformer on an image is to make each pixel a
token. A 250 x 250 image has :math:`250^2 = 62{,}500` pixels, so one score
matrix has

.. math::

   (250^2)^2 = 62{,}500^2 \approx 3.9 \times 10^{9}

entries. Stored as 4-byte numbers that is about 15.6 GB for one head in one
layer, and a model has many heads and layers. At the 224 x 224 resolution the
paper trains at, the count is :math:`50{,}176^2 \approx 2.5 \times 10^{9}`.
The paper states the problem in one line: with pixels as tokens, the cost is
quadratic in the number of pixels and "does not scale to realistic input
sizes".

With 16 x 16 patches on a 224 x 224 image there are :math:`196 + 1 = 197`
tokens and :math:`197^2 = 38{,}809` scores, about 155 kB. The saving comes
from two places. The number of tokens falls by :math:`16^2 = 256`, and the
cost falls by the square of that.

.. figure:: figures/pixel_cost.png
   :name: vit-fig-cost
   :alt: Left, a large square for the pixel attention matrix with a barely visible red dot in its corner for the patch attention matrix. Right, a log-scale bar chart of the number of attention scores for pixel tokens and patch tokens.
   :width: 100%

   Left: the score matrix for a 250 x 250 image with pixels as tokens. The
   red dot in the top-left corner is the matrix ViT-Base/16 uses for a
   224 x 224 image, at the same scale. Right: the same comparison as numbers.
   Between those two cases the count drops by a factor of about 100,000.

What was tried before
~~~~~~~~~~~~~~~~~~~~~

Earlier work kept pixels as tokens and limited which pairs are compared. The
paper's related-work section lists several versions:

- Attention only inside a local neighbourhood of each pixel (Parmar et al.,
  2018). This borrows the idea of a small window from CNNs.
- Sparse approximations of global attention, attention inside blocks, and
  attention along one axis at a time.
- Attention layers added to a CNN, or replacing some of its parts.

The paper's objection is practical. Many of these special attention patterns
"require complex engineering to be implemented efficiently on hardware
accelerators", and in large-scale image recognition ResNet-like CNNs were
still the best. A standard Transformer already had efficient implementations.

There is a second reason. A local window puts the locality assumption of a
CNN back into the model. The paper wants to find out how far a standard
Transformer goes on images with as few changes as possible, so that progress
on scaling Transformers in language carries over directly. So the authors do
the opposite of the earlier work: they leave the Transformer as it is and
change what a token is.

.. figure:: figures/local_vs_patches.png
   :name: vit-fig-local
   :alt: Left, a pixel grid with one red pixel and a small red window around it, the rest of the image faded. Right, the same image cut into nine patches with red lines from the centre patch to every other patch.
   :width: 90%

   Two ways to make attention affordable. Left: keep pixels and let each one
   see only a small window. Right, the choice ViT makes: use far fewer and
   larger tokens, and let each one see all the others.

Key idea
--------

Cut the image into patches, treat each patch as a word, and run a standard
Transformer encoder on the sequence. :numref:`vit-fig-overview` shows the
whole model on a toy image.

.. figure:: figures/overview.png
   :name: vit-fig-overview
   :alt: An image cut into nine patches, the patches stacked into a column with an extra class slot on top, a matrix with one row per token, an encoder in which rows are joined by arcs, an output matrix with only the top row kept, and a bar chart of class scores.
   :width: 100%

   ViT from left to right. The image is cut into :math:`N` [#n]_ patches. An extra
   learned token (marked \*) is put in front. Each token becomes a row of
   :math:`D` [#d]_ numbers. The encoder keeps the shape :math:`(N+1) \times D` and
   lets all rows exchange information. Only the output row of the extra token
   is used to predict the class.

The steps that are particular to ViT are:

1. Cut the image into fixed-size patches and unroll them into a sequence.
2. Map each patch to a vector with one linear layer.
3. Put a learned ``[class]`` token in front. Its output is the image
   representation.
4. Add a learned position embedding to every token, because the Transformer
   itself does not know the order of its inputs.

After that, the model is the encoder of Vaswani et al. (2017) with no changes
made for images.

Method
------

The running example in every step is ViT-Base/16 on a 224 x 224 RGB image:
16-pixel patches, tokens of 768 numbers, 12 layers and 12 attention heads.

Each symbol has a footnote where it first appears, and the footnotes are
listed at the end of that step. Later uses carry the same footnote mark.
Hover over a mark to read the note without leaving the line.

Step 1: cut the image into patches
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The image :math:`\mathbf{x} \in \mathbb{R}^{H \times W \times C}` [#hwc]_ is
cut into a grid of non-overlapping :math:`P \times P` [#p]_ patches. The
patches are read row by row, left to right, and each is unrolled into a flat
vector :math:`\mathbf{x}_p^i` [#xp]_. The result is a matrix
:math:`\mathbf{x}_p \in \mathbb{R}^{N \times (P^2 C)}` with one row for each
of the :math:`N` [#n]_ patches.

For the running example:

.. math::

   N = \frac{224 \times 224}{16^2} = 14 \times 14 = 196, \qquad
   P^2 C = 16 \times 16 \times 3 = 768.

So the image becomes 196 "words", each a list of 768 numbers. The title of
the paper refers to this: an image is worth 16 x 16 words. (The title counts
patches per side; with 224 x 224 input and 16-pixel patches the grid is
14 x 14.)

.. figure:: figures/patchify.png
   :name: vit-fig-patchify
   :alt: A toy image with a three by three grid and numbers one to nine in reading order. To the right, each of the nine patches, below it a tall strip of its 256 pixels in order, and below that a short column of twelve coloured cells.
   :width: 100%

   A 48 x 48 toy image with 16 x 16 patches, so :math:`N = 9`. Top row: the
   patches in reading order. Middle row: each patch unrolled, one stripe per
   pixel (256 pixels, 3 numbers each). Bottom row: the patch after the linear
   projection of Step 2, here with :math:`D = 12` and a random
   :math:`\mathbf{E}`. Patches 1 and 2 look almost the same, so their
   embeddings are almost the same.

The patch size sets the cost. The sequence length is inversely proportional
to :math:`P^2`, so halving the patch side gives four times as many tokens and
about sixteen times as many attention scores. The paper's model names carry
the patch size for this reason: ViT-L/16 is the Large model with 16 x 16
patches, and ViT-H/14 uses 14 x 14 patches and is more expensive per image.
At 224 x 224, a /32 model has 49 patches, a /16 model has 196 and a /14 model
has 256.

.. [#hwc] :math:`H, W, C`: image height, width and number of channels.
   :math:`C = 3` for RGB.
.. [#p] :math:`P`: side of a square patch, in pixels.
.. [#xp] :math:`\mathbf{x}_p^i`: patch :math:`i` unrolled into a vector of
   :math:`P^2 C` numbers.
.. [#n] :math:`N`: number of patches, :math:`N = HW / P^2`. It is the
   sequence length before the class token is added.

Step 2: turn each patch into a vector
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each flat patch is multiplied by the same learned matrix
:math:`\mathbf{E} \in \mathbb{R}^{(P^2 C) \times D}` [#e]_, which gives a
vector of :math:`D` [#d]_ numbers:

.. math::

   \text{patch embedding } i = \mathbf{x}_p^i \mathbf{E} \in \mathbb{R}^{D}.

This is one linear layer with no non-linearity. In the running example
:math:`\mathbf{E}` is 768 x 768, a coincidence of :math:`P^2 C = D` for the
Base model.

**Is this a convolution?** Yes. Cutting out a patch, unrolling it and
multiplying by :math:`\mathbf{E}` gives the same numbers as a convolution
with :math:`D` filters of size :math:`P \times P` that moves in steps of
:math:`P`. Each column of :math:`\mathbf{E}` is one filter. Most code writes
it that way:

.. code-block:: python

   embed = torch.nn.Conv2d(3, D, kernel_size=P, stride=P)

The filters do not overlap and there is only this one layer, so the paper can
still say that the model has very little structure that is specific to
images.

The paper also describes a **hybrid** version. There the tokens do not come
from raw patches but from the feature map of a CNN, and :math:`\mathbf{E}` is
applied to patches of that feature map. In the special case of 1 x 1 patches
the feature map is just flattened into a sequence. The CNN supplies the
locality that pure ViT lacks.

.. [#e] :math:`\mathbf{E}`: the patch embedding matrix, size
   :math:`(P^2 C) \times D`. Learned.
.. [#d] :math:`D`: width of the Transformer. Every token is a vector of
   :math:`D` numbers in every layer.

Step 3: add the class token
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. sidebar:: Where the idea comes from

   BERT, a language model, puts a ``[CLS]`` token in front of each sentence
   and uses its output for sentence-level predictions. ViT copies this.

The encoder returns one output vector per token. A classifier needs one
vector for the whole image. ViT puts one extra learned vector,
:math:`\mathbf{x}_\text{class}` [#xclass]_, in front of the patch embeddings. The
sequence now has :math:`N + 1 = 197` tokens.

**How can a token with no image content represent the image?** Before the
first layer the class token is the same learned vector for every image. In
each attention layer it makes a query, compares it with the keys of all 196
patches, and adds a weighted average of their values to itself
(:ref:`Step 5 <vit-step-encoder>` shows this operation). After 12 layers it
has read from the patches 12 times, and between those reads the patches have
also read from each other.

Its state after the last layer, :math:`\mathbf{z}_L^0` [#z]_, is used as the
image representation. All other output rows are thrown away. The training
loss is computed from this one row only, so the network learns to send into
it whatever the class decision needs. The patch tokens are free to keep
local information.

**Is the class token necessary?** No. The appendix of the paper tests the
obvious alternative: no class token, and the average of all patch outputs as
the image representation. The first attempt was much worse, and the paper
traces that to the learning rate: "the difference in performance is fully
explained by the requirement for a different learning-rate". With a suitable
learning rate both work similarly well. The class token was kept to stay as
close as possible to the original Transformer.

.. [#xclass] :math:`\mathbf{x}_\text{class}`: the class token, one learned
   vector of size :math:`D`. It is the same for every image.

Step 4: add position embeddings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Self-attention treats its input as a set. If the patches are shuffled, each
token gets the same output as before. The model would not know that patch 1
is in the top-left corner. To fix this, ViT keeps a learned lookup table
:math:`\mathbf{E}_{pos}` [#epos]_ with one row of :math:`D` [#d]_ numbers for
each of the :math:`N + 1` positions, and adds row :math:`i` to token
:math:`i`.

Together, Steps 1 to 4 are the paper's first equation. Its result
:math:`\mathbf{z}_0` [#z]_ is the input of the encoder. It combines the class
token [#xclass]_, the projected patches [#xp]_ [#e]_ and the position table
[#epos]_:

.. math::
   :label: vit-z0

   \mathbf{z}_0 = [\mathbf{x}_\text{class};\; \mathbf{x}_p^1 \mathbf{E};\;
   \mathbf{x}_p^2 \mathbf{E};\; \cdots;\; \mathbf{x}_p^N \mathbf{E}]
   + \mathbf{E}_{pos},
   \qquad \mathbf{E} \in \mathbb{R}^{(P^2 C) \times D},\;
   \mathbf{E}_{pos} \in \mathbb{R}^{(N+1) \times D}.

.. figure:: figures/tokens.png
   :name: vit-fig-tokens
   :alt: Three heatmaps with ten columns each, joined by a plus sign and an equals sign: the class token and nine patch embeddings, the position embeddings, and their sum.
   :width: 100%

   :eq:`vit-z0` for the toy image. Each column is one token, each cell one
   number. The outlined column is the class token and its position. The
   position embeddings are added to the token embeddings, not appended, so
   the size stays :math:`(N+1) \times D`. The values are random, as they
   would be before training.

**Why add and not append?** Adding keeps the token width at :math:`D` and
follows the original Transformer. Appending would give position its own
dimensions but make every later layer wider. Adding looks as if it mixes
content and position so that they cannot be separated again. With 768
dimensions the model can learn to put position information in directions
that the patch content uses little, and the query and key maps of each
attention head can read whichever part they need.

The position embeddings are **1-D**: position 5 is just "the fifth token".
Nothing tells the model that patch 5 lies under patch 2 in the 3 x 3 grid.
The model has to learn the two-dimensional layout from data. The paper
tested position embeddings that know about 2-D structure and found no gain
(ViT-B/16, 5-shot linear accuracy on ImageNet, from the appendix):

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - Position embedding
     - Accuracy
   * - None
     - 0.61382
   * - 1-D (the default)
     - 0.64206
   * - 2-D
     - 0.64001
   * - Relative
     - 0.64032

Having position information matters, about 3 points. Which kind does not.
The authors' guess is that the grid is small (14 x 14 positions, not
224 x 224), so the spatial relations are easy to learn in any encoding.

**How can a 1-D table describe a 2-D grid?** Each position has its own free
vector. Nothing forces the vectors of positions 2 and 5 to be related, and
nothing prevents it. If the task is easier when patches that are vertical
neighbours have similar position vectors, gradient descent makes them
similar. The Results section shows that this is what happens: the trained
table has clear row and column structure. The price is data. A CNN does not
have to learn the layout of the image; ViT does.

.. [#epos] :math:`\mathbf{E}_{pos}`: the position embedding table, size
   :math:`(N+1) \times D`. Learned. Row :math:`i` is added to token :math:`i`.
.. [#z] :math:`\mathbf{z}_\ell`: the token matrix after layer :math:`\ell`,
   size :math:`(N+1) \times D`. :math:`\mathbf{z}_0` is the encoder input.
   :math:`\mathbf{z}_\ell^0` is the first row, the class token.

.. _vit-step-encoder:

Step 5: the Transformer encoder
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. sidebar:: Layer normalisation (LN)

   Rescales the :math:`D` numbers of each token so they have zero mean and
   unit variance, then applies a learned scale and shift. ViT applies it
   before each sub-layer.

.. sidebar:: Residual connection

   The output of a sub-layer is added to its input: :math:`x + f(x)`. The
   sub-layer only has to learn a correction, and gradients pass through the
   addition unchanged.

.. sidebar:: GELU

   A smooth activation function, close to ReLU: about zero for large
   negative inputs and about the identity for large positive ones.

The encoder is :math:`L` [#l]_ identical layers. Each layer takes the token
matrix :math:`\mathbf{z}_{\ell-1}` [#z]_ and returns :math:`\mathbf{z}_\ell`.
It has two parts, MSA and MLP [#blocks]_, and each part is added back to its
input:

.. math::
   :label: vit-msa

   \mathbf{z}'_\ell = \operatorname{MSA}(\operatorname{LN}(\mathbf{z}_{\ell-1}))
   + \mathbf{z}_{\ell-1}, \qquad \ell = 1 \dots L

.. math::
   :label: vit-mlp

   \mathbf{z}_\ell = \operatorname{MLP}(\operatorname{LN}(\mathbf{z}'_\ell))
   + \mathbf{z}'_\ell, \qquad \ell = 1 \dots L

.. figure:: figures/encoder_block.png
   :name: vit-fig-block
   :alt: A grey band running left to right with three token matrices on it. Two branches leave the band and come back at plus signs. The first goes through LN and a box in which every input token is wired to every output token. The second goes through LN and a box in which each token has its own arrow.
   :width: 100%

   One encoder layer. The token matrix moves along the grey band and keeps
   its shape. The attention branch is the only place where tokens exchange
   information. The MLP branch changes every token separately, with the same
   weights for all tokens.

**Why is LN applied before each part?** The original Transformer normalised
after the addition: :math:`\operatorname{LN}(x + f(x))`. ViT uses
:math:`x + f(\operatorname{LN}(x))`, which is called pre-norm. With pre-norm
the grey band in :numref:`vit-fig-block` runs from the input to the output
with no normalisation on it. Gradients pass along it unchanged, and that
makes a deep stack easier to train. Because the band itself is never
normalised inside the layers, one more LN is applied at the very end
(:eq:`vit-y`).

**Self-attention, one head.** Three learned linear maps turn each token into
a query :math:`q`, a key :math:`k` and a value :math:`v`, each of size
:math:`D_h` [#heads]_. For all tokens at once, with :math:`\mathbf{q}, \mathbf{k},
\mathbf{v}` as matrices with one row per token:

.. math::
   :label: vit-attention

   A = \operatorname{softmax}\!\left(\frac{\mathbf{q}\mathbf{k}^\top}{\sqrt{D_h}}\right),
   \qquad \operatorname{SA}(\mathbf{z}) = A\,\mathbf{v}.

:math:`A` is the :math:`(N+1) \times (N+1)` score matrix of
:numref:`vit-fig-pairs`. Each of its rows sums to 1. Row :math:`i` says how
much token :math:`i` takes from each token.

A small example with one query, three tokens and :math:`D_h = 2`. Take
:math:`q = (2, 1)`, keys :math:`k_1 = (1, 0)`, :math:`k_2 = (0, 1)`,
:math:`k_3 = (-1, 0)` and values :math:`v_1 = (1, 2)`, :math:`v_2 = (3, 0)`,
:math:`v_3 = (0, -2)`.

.. math::

   \text{dot products}:\quad & q \cdot k_1 = 2, \quad q \cdot k_2 = 1, \quad q \cdot k_3 = -2 \\
   \text{divide by } \sqrt{2}:\quad & 1.414, \quad 0.707, \quad -1.414 \\
   \text{softmax}:\quad & 0.644, \quad 0.318, \quad 0.038 \\
   \text{output}:\quad & 0.644\,(1, 2) + 0.318\,(3, 0) + 0.038\,(0, -2) = (1.60,\; 1.21)

The key that points the same way as the query gets the largest weight. The
key that points the opposite way gets almost none. The output is a weighted
average of the values, so it lies inside the triangle they form
(:numref:`vit-fig-attention`).

.. figure:: figures/attention_step.png
   :name: vit-fig-attention
   :alt: Three panels. A query arrow with three key arrows. A bar chart of weights 0.64, 0.32 and 0.04. Three value points joined to an output star by lines whose thickness follows the weights.
   :width: 100%

   The worked example. Line thickness in the right panel is the attention
   weight.

**Multi-head.** The layer runs :math:`k` [#heads]_ such heads side by side,
each with its own query, key and value maps and with :math:`D_h = D / k`. Their outputs
are joined end to end and passed through one more linear map. For ViT-Base,
12 heads of size 64 give back :math:`12 \times 64 = 768` numbers per token.
Different heads can look for different things. The Results section shows
that some look near and some look far.

**MLP.** Two linear layers with a GELU between them. The hidden layer is four
times wider than :math:`D` [#d]_ (3072 for ViT-Base). It is applied to each
token on its own.

.. [#l] :math:`L`: number of encoder layers. 12 for ViT-Base.
.. [#blocks] MSA: multi-head self-attention. MLP: a fully connected network
   with two layers. LN: layer normalisation.
.. [#heads] :math:`k`: number of attention heads. :math:`D_h = D / k`: size
   of the query, key and value vectors in one head. In the attention
   equations a lower-case :math:`k_1, k_2, \dots` is a key vector.

Step 6: read out the class
~~~~~~~~~~~~~~~~~~~~~~~~~~

After the last layer, take the class token :math:`\mathbf{z}_L^0` [#z]_ and
normalise it. The result :math:`\mathbf{y}` [#y]_ stands for the whole image:

.. math::
   :label: vit-y

   \mathbf{y} = \operatorname{LN}(\mathbf{z}_L^0).

A classification head maps :math:`\mathbf{y}` to one score per class. During
pre-training the head is an MLP with one hidden layer. During fine-tuning it
is a single linear layer.

.. [#y] :math:`\mathbf{y}`: the image representation that goes to the
   classification head. A vector of size :math:`D`.

Shapes and parameters for ViT-Base/16
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:numref:`vit-fig-shapes` follows one 224 x 224 image through the model. All
rectangles use the same scale, one unit of length per number, so their sizes
can be compared directly.

.. figure:: figures/shapes.png
   :name: vit-fig-shapes
   :alt: A small square image with three colour planes becomes a wide rectangle of 196 rows by 768 columns, then a rectangle of the same size after the projection, then gains one purple row on top, keeps that size through the position embeddings and a stack of twelve layers, and ends as one purple strip of 768 numbers and one orange strip of 1000 class scores.
   :width: 100%

   The shape of the data at each stage of ViT-Base/16, drawn to scale. Each
   row of a rectangle is one token and each column is one of its 768 numbers.
   The white lines mark groups of 14 tokens, one group per row of patches in
   the image. The purple row is the class token; it is drawn thicker than
   1/197 of the height so that it can be seen. Grey text gives the number of
   learned parameters each stage adds.

Three things can be read from the picture. Unrolling the patches changes the
arrangement of the numbers but not how many there are:
:math:`224 \times 224 \times 3 = 196 \times 768 = 150{,}528`. From the class
token to the last layer the shape stays :math:`197 \times 768`; the encoder
never shrinks the data the way a CNN does with pooling. And the prediction
uses a single row of the final matrix.

.. figure:: figures/parameters.png
   :name: vit-fig-params
   :alt: One long horizontal bar of 86.6 million parameters. Almost all of it is twelve repeated pairs of a blue attention segment and a green MLP segment twice as long. Thin slivers at the two ends are the patch projection and the head.
   :width: 100%

   Where the 86,567,656 parameters are. The 12 encoder layers hold 98% of
   them. The class token and the final LN (2,304 parameters together) are too
   small to draw.

The count for one encoder layer, with width 768 and MLP size 3072:

.. math::

   \text{attention}:\quad & 4 \times (768 \times 768 + 768) = 2{,}362{,}368 \\
   \text{MLP}:\quad & (768 \times 3072 + 3072) + (3072 \times 768 + 768) = 4{,}722{,}432 \\
   \text{two LN}:\quad & 2 \times (768 + 768) = 3{,}072 \\
   \text{one layer}:\quad & 7{,}087{,}872

The four attention maps are query, key, value and the output map that
follows the joined heads. The number of heads does not change the count,
because more heads means smaller heads. Two thirds of each layer is the MLP.

Twelve layers give :math:`12 \times 7{,}087{,}872 = 85{,}054{,}464`. Add the
patch projection (:math:`768 \times 768 + 768 = 590{,}592`), the class token
(768), the position table (:math:`197 \times 768 = 151{,}296`) and the final
LN (1,536) for 85,798,656, which the paper rounds to 86M. A linear head for
1000 classes adds 769,000 and gives 86,567,656. The steps that are special
to ViT, patches and positions, hold less than 1% of the parameters.

A minimal forward pass
~~~~~~~~~~~~~~~~~~~~~~

The code below was written for these notes and follows :eq:`vit-z0` to
:eq:`vit-y`. It uses PyTorch's built-in attention layer. It prints
``patches: (2, 196, 768)``, ``logits: (2, 1000)`` and
``parameters: 86567656``, the total of the table above.

.. literalinclude:: vit_minimal.py
   :language: python
   :lines: 8-

What ViT does not assume about images
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. sidebar:: Inductive bias

   What a model assumes about the data before it has seen any. A good
   assumption means less data is needed. A model without it has to learn
   the same thing from examples.

.. sidebar:: Locality and translation equivariance

   Locality: nearby pixels belong together, so a layer only looks at a small
   neighbourhood. Translation equivariance: the same filter is used at every
   position, so an object is processed the same way wherever it appears.

A convolution layer has locality and translation equivariance built into
every layer. In ViT only the MLP parts are local and translation
equivariant, because they treat each token on its own with shared weights.
The attention parts are global from the first layer
(:numref:`vit-fig-receptive`).

.. figure:: figures/receptive_field.png
   :name: vit-fig-receptive
   :alt: Four 14 by 14 grids with a black centre cell. The coloured area around it grows from three by three to five by five to seven by seven for a CNN, and covers the whole grid for ViT after one layer.
   :width: 100%

   The area that can influence the black cell. A CNN with 3 x 3 filters
   widens it by one cell per layer. One ViT layer already covers the whole
   14 x 14 grid of patches.

The paper names the only two places where knowledge about the 2-D structure
of images is put in by hand:

- Cutting the image into patches at the start.
- Adjusting the position embeddings when the resolution changes (next
  section).

Everything else about spatial relations between patches has to be learned.
That is the reason for the paper's main experimental question: how much data
does this take?

**Why does a missing assumption cost data?** A convolution assumes two things
in every layer. Useful patterns are local, and a pattern means the same
wherever it is. Both are true for natural images, so a CNN starts with
correct knowledge. A ViT attention layer assumes neither: any patch can
attend to any patch, with weights that depend on content and on learned
position. The model is able to represent the same local, shared computations
as a CNN, but it has to discover from examples that they are useful. The
paper's wording is that Transformers "lack some of the inductive biases
inherent to CNNs, such as translation equivariance and locality, and
therefore do not generalize well when trained on insufficient amounts of
data". The Results section shows how much data is sufficient.

Fine-tuning at higher resolution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

ViT is pre-trained on a large dataset at 224 x 224 and then fine-tuned on
the target task, often at a higher resolution because that helps accuracy.
The patch size stays the same, so a larger image gives a longer sequence.
The weights of the attention and MLP parts do not depend on the sequence
length, so the encoder runs on 577 tokens as well as on 197. The position
table is the one component with a fixed number of rows, 196 + 1.

The fix is to arrange the 196 patch position embeddings as a 14 x 14 grid,
according to where each patch sits in the image, and interpolate that grid in
2-D to the new size. At 384 x 384 the grid is 24 x 24, so 576 rows are
needed. Each new position gets a blend of the embeddings of the old positions
around the same relative place in the image. The row of the class token is
kept as it is.

.. figure:: figures/pos_interp.png
   :name: vit-fig-interp
   :alt: Left, a 14 by 14 heatmap with a smooth pattern. Right, the same pattern on a finer 24 by 24 grid.
   :width: 80%

   One of the :math:`D` channels of a position table, laid out on the patch
   grid and stretched from 14 x 14 to 24 x 24 by bilinear interpolation. The
   values are made up; the operation is the one the paper describes.

For the main results the paper fine-tunes at 512 for ViT-L/16 and 518 for
ViT-H/14.

Results
-------

Models and data
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 20 14 16 14 14 22

   * - Model
     - Layers
     - Width :math:`D`
     - MLP size
     - Heads
     - Parameters
   * - ViT-Base
     - 12
     - 768
     - 3072
     - 12
     - 86M
   * - ViT-Large
     - 24
     - 1024
     - 4096
     - 16
     - 307M
   * - ViT-Huge
     - 32
     - 1280
     - 5120
     - 16
     - 632M

Three pre-training datasets of growing size are used: ImageNet (1k classes,
1.3M images), ImageNet-21k (21k classes, 14M images) and JFT-300M (18k
classes, 303M images; internal to Google). Pre-training uses Adam with batch
size 4096 and weight decay 0.1. Fine-tuning uses SGD with momentum and batch
size 512. The baselines are large ResNets trained the same way, called Big
Transfer (BiT), and Noisy Student, an EfficientNet trained with
semi-supervised learning.

How much data ViT needs
~~~~~~~~~~~~~~~~~~~~~~~

This is the central result, in the paper's Figures 3 and 4.

- Pre-trained on ImageNet, the smallest set, ViT-Large is worse than
  ViT-Base, even with moderate regularisation. More capacity does not help when the
  data cannot fill it.
- Pre-trained on ImageNet-21k, the two are about equal.
- "Only with JFT-300M, do we see the full benefit of larger models."

A second experiment trains on random subsets of JFT with 9M, 30M and 90M
images and on the full set, and measures few-shot linear accuracy on
ImageNet. The paper's example: "ViT-B/32 is slightly faster than ResNet50;
it performs much worse on the 9M subset, but better on 90M+ subsets." The
built-in assumptions of a CNN help when data is limited. With enough data,
learning the patterns directly is enough, and even better.

Comparison with the best CNNs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

From the paper's Table 2 (top-1 accuracy in %, fine-tuned):

.. list-table::
   :header-rows: 1
   :widths: 25 15 15 15 15 15

   * -
     - ViT-H/14 (JFT)
     - ViT-L/16 (JFT)
     - ViT-L/16 (I21k)
     - BiT-L (ResNet152x4)
     - Noisy Student
   * - ImageNet
     - 88.55
     - 87.76
     - 85.30
     - 87.54
     - 88.4 / 88.5
   * - TPUv3-core-days
     - 2.5k
     - 0.68k
     - 0.23k
     - 9.9k
     - 12.3k

ViT-H/14 also reaches 90.72 on ImageNet ReaL, 99.50 on CIFAR-10, 94.55 on
CIFAR-100, 97.56 on Oxford-IIIT Pets, 99.68 on Oxford Flowers-102 and 77.63
on the 19-task VTAB suite.

.. figure:: figures/results_compute.png
   :name: vit-fig-results
   :alt: A scatter plot of ImageNet accuracy against pre-training compute on a log axis. Three red ViT points sit to the left of two blue CNN points at similar or higher accuracy.
   :width: 80%

   The ImageNet row of the table above, plotted against pre-training compute.
   ViT-L/16 on JFT is slightly better than BiT-L, which was trained on the
   same data, and used about 15 times less compute. The lowest point is the
   same ViT-L/16 architecture with 14M images in place of 303M.

In a controlled comparison of accuracy against compute across many model
sizes, the paper reports that "ViT uses approximately 2-4x less compute to
attain the same performance (average over 5 datasets)". Hybrids are slightly
better than pure ViT at small compute budgets, and the difference disappears
for larger models.

What the trained model has learned
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The paper's Figure 7 looks inside a trained model. The figures are not
copied here; see Figure 7 of `the paper <https://arxiv.org/abs/2010.11929>`_.

- **The patch embedding** :math:`\mathbf{E}`. The main principal components
  of its filters look like plausible basis functions for the fine structure
  inside a patch: edges, colour blobs and gratings, similar to the first
  layer of a CNN.
- **The position embeddings.** Positions that are close in the image have
  similar embeddings, and patches in the same row or column have similar
  embeddings. The model has recovered the 2-D grid from the 1-D position
  numbers. This explains why hand-made 2-D embeddings gave no gain in Step 4.
- **Attention distance.** For each head, the paper measures the average
  distance in pixels between a patch and the patches it attends to. In the
  lowest layers some heads already attend to most of the image, and others
  stay local. The distance grows with depth. ViT uses its global view from
  the start, which a CNN cannot do, and it also learns local heads by itself.

For the pictures of what the class token attends to, the paper uses
Attention Rollout (Abnar and Zuidema, 2020), which combines the attention
matrices of all layers. The attended regions are the ones a person would
call relevant for the class.

Self-supervised pre-training
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Transformers in language owe much of their success to pre-training without
labels. The paper makes a first attempt for images: corrupt half of the patches
(most of them are replaced by a mask) and predict the mean colour of each
corrupted patch, as one of 512 colours.
ViT-B/16 trained this way reaches 79.9% on ImageNet. That is 2% better than
training from scratch and 4% behind supervised pre-training.

Limitations and open questions
------------------------------

- **Data.** The best results need JFT-300M, which is not public. On
  ImageNet alone, without strong regularisation, ViT is "a few percentage
  points below ResNets of comparable size".
- **Quadratic cost is still there.** Patches make the sequence short; they
  do not change the :math:`n^2` growth. A higher resolution or a smaller
  patch raises the cost quickly (:numref:`vit-fig-cost`).
- **Classification only.** The class token gives one vector per image. The
  conclusion lists detection and segmentation as open work.
- **Self-supervision.** The 4% gap to supervised pre-training is named as a
  challenge.
- **Scale.** The authors note that performance did not appear to saturate
  and expect that further scaling would help.
