SoccerMaster
============

:Authors: Haolin Yang, Jiayuan Rao, Haoning Wu, Weidi Xie
:Year: 2025
:Link: https://arxiv.org/abs/2512.11016
:Read: 2026-12-10

TL;DR
-----

SoccerMaster is one vision encoder for soccer video. It is a
:doc:`ViT <../vit/index>`-Large that starts from the SigLIP 2 weights and
is then trained, with labels, on four soccer tasks at the same time: find
and identify the athletes, find the pitch lines and keypoints, classify the
event, and match a clip to its commentary. The first two tasks need labels
on every frame, and there were few. So the authors build a pipeline of
existing models, **SoccerFactory**, that labels 2.7 million broadcast
frames automatically. With its encoder evaluated as trained, SoccerMaster
reaches 49.5 mAP on athlete detection and 77.2% on event classification.
Frozen SigLIP 2, :doc:`DINOv3 <../dinov3/index>` and the soccer model
MatchVision, with the same heads trained on top, reach at most 32.0 and
65.3. After fine-tuning the model is also close to specialised systems on
camera calibration, tracking and commentary generation.

This page read version 2 of the paper (7 May 2026). The project page is
https://haolinyang-hlyang.github.io/SoccerMaster.

Problem
-------

.. sidebar:: Vision foundation model

   An image or video encoder trained once on a large dataset and then used
   for many tasks, with a small task-specific part ("head") on top.

The paper divides soccer understanding into two kinds of task.

- **Spatial perception**: where things are in a frame. Athlete detection,
  jersey numbers, pitch lines, camera calibration, tracking. The answer
  must be precise to a few pixels.
- **Semantic reasoning**: what is happening in a clip. Event
  classification, foul recognition, commentary. The answer is a label or a
  sentence for many frames together.

Before this paper, each task had its own expert model. One earlier model,
MatchVision, joined the semantic tasks by training a video encoder with
text. The paper says that such models "often neglect dense spatial
objectives during pretraining", and names the result: models that "can
describe what is happening but struggle to pinpoint where or who is
involved".

**Why not train one model on everything?** The data is missing. Event
labels and commentaries exist for thousands of matches. Boxes, roles,
jersey numbers and pitch lines on every frame exist for only 200
thirty-second clips (SoccerNet-GSR), because a person has to draw them. In
the paper's words these labels "remain limited and costly to scale up".

Key idea
--------

Two parts.

1. **Make the spatial labels by machine.** Chain existing detectors,
   trackers and a vision-language model into a pipeline, run it on 500
   matches, and use its output as training labels.
2. **Train one encoder with all the labels at once**, and take two
   features out of it at two depths. The feature from the middle of the
   network keeps one vector per patch and feeds the spatial tasks. The
   feature from the end is one vector per frame, has seen the other
   frames, and feeds the semantic tasks.

Method
------

Each symbol has a footnote where it first appears, and the footnotes are
listed at the end of that step. Hover over a mark to read the note.

Step 1: what the model must output
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. sidebar:: Pitch registration

   Finding the pitch markings in a frame: named keypoints (for example
   the corner of the penalty area) and named lines (for example the
   middle line).

The input is a clip :math:`\mathcal{V} = \{\mathcal{I}_1, \dots,
\mathcal{I}_T\}` [#v]_ of :math:`T` RGB frames. The four pretraining tasks
are shown in :numref:`soccermaster-fig-tasks`.

.. figure:: figures/tasks.png
   :name: soccermaster-fig-tasks
   :alt: Top left, a drawn broadcast frame of a penalty area with a box around each athlete, white for players, orange for the goalkeeper, yellow for the referee, and a jersey number or the word null above each player. Top right, the same frame dimmed, with each pitch line in its own colour and yellow dots at the line crossings. Bottom, five small frames from 0 to 29 seconds with one event label and one sentence under them.
   :width: 100%

   The four pretraining tasks on a toy frame. I drew the frame by
   projecting a pitch model and stick players through a camera; it is not
   from the paper. Top: the two spatial tasks give an answer for every
   frame. Bottom: the two semantic tasks give one answer for the clip. The
   event and the sentence are invented.

**Athlete detection and identification.** For each frame, a set of
athletes. Each athlete is :math:`\mathbf{a}_i = (\mathbf{b}_i;
\mathbf{r}_i; \mathbf{n}_i)` [#a]_: a box, a role (goalkeeper, player or
referee) and a jersey number. The number is "null" for goalkeepers and
referees, and for any player whose number cannot be read in that frame.

**Pitch registration.** For each frame, a set of keypoints
:math:`\mathcal{K}_t` and a set of lines :math:`\mathcal{L}_t` [#kl]_. A
keypoint is a position and a type. A line is two end points and a type.

**Event classification.** For the clip, one label :math:`\mathbf{e}` out
of 24 classes (goal, corner, yellow card and so on).

**Vision-language alignment.** For the clip, a vector that has a high
similarity with the text embedding of the clip's commentary, and a low one
with other commentaries.

Three more tasks are not trained in pretraining. They are added afterwards
(Step 7): commentary generation, camera calibration, and multiple object
tracking.

.. [#v] :math:`\mathcal{V}`: the clip. :math:`\mathcal{I}_t`: frame
   :math:`t`, of size :math:`H \times W \times 3`. :math:`T`: the number of
   frames, 30 in the paper's model.
.. [#a] :math:`\mathbf{b}_i = (x_i, y_i, w_i, h_i)`: the box of athlete
   :math:`i`. :math:`\mathbf{r}_i`: its role. :math:`\mathbf{n}_i`: its
   jersey number, or null.
.. [#kl] :math:`\mathcal{K}_t`: the keypoints of frame :math:`t`, each
   :math:`(x, y; \text{type})`. :math:`\mathcal{L}_t`: the lines, each two
   end points and a type. The lists of types come from the PnLCalib paper.

Step 2: labels from a pipeline (SoccerFactory)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. sidebar:: Camera parameters

   The intrinsic matrix :math:`\mathbf{K}` holds the zoom (focal length)
   and image centre. The extrinsics :math:`[\mathbf{R}|\mathbf{t}]` hold
   where the camera is and where it points. Together they say which pixel
   a 3-D point lands on.

.. sidebar:: Re-identification (ReID)

   A model that turns the crop of a person into a vector, so that two
   crops of the same person give similar vectors.

SoccerFactory takes raw broadcast video and gives the labels of the two
spatial tasks. It has three stages, all built from existing models.

1. **Field registration.** Keypoint and line detectors (the weights of
   PnLCalib) find pitch markings. From them the PnL module estimates the
   camera parameters :math:`\mathbf{K}, \mathbf{R}, \mathbf{t}` [#krt]_.
2. **Tracking and identification.** A YOLOv8 detector, fine-tuned on
   soccer, finds players, goalkeepers and referees. StrongSORT links the
   boxes over time with ReID vectors. Each box is cropped and given to
   the vision-language model Qwen2.5-VL, which reads the role and the
   jersey number. A legibility classifier removes numbers that are not
   readable (score below 0.5). The two teams are separated by clustering.
3. **Refinement.** SAM2 segmentation recovers missed athletes and repairs
   identity switches. For each track, the role and the number are set by
   majority vote over its frames. Short track pieces are merged.

**Why estimate the camera, if the model only needs lines and keypoints?**
Because the camera turns a few noisy detections into a complete and
consistent label. The pitch has a known shape. Once the camera is known,
the whole standard pitch is projected into the frame, and "the visible
portion within the frame boundaries" becomes the label
(:numref:`soccermaster-fig-factory`). The paper calls these labels
"geometrically consistent": a line that the detector missed is still
labelled, and all lines agree with one camera.

.. figure:: figures/factory.png
   :name: soccermaster-fig-factory
   :alt: Left, a pitch seen from above with a yellow region over the right penalty area, dots for players and a square for the camera below the pitch. Right, a broadcast frame of that region with the pitch lines drawn in blue and a box and a foot point for each athlete. Two curved arrows join the panels, one in each direction.
   :width: 100%

   What the camera parameters give, on the toy scene. Left to right: the
   pitch model is projected into the frame and gives line and keypoint
   labels. Right to left: the bottom centre of each box is projected onto
   the ground and gives the athlete's position on the pitch, which the
   pipeline uses to separate the teams.

**How good are the labels?** The paper runs the pipeline on the test set
of the SoccerNet Game State Reconstruction challenge. The score GS-HOTA
counts an athlete as correct only if position on the pitch, role, team and
jersey number are all right.

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * - Method
     - GS-HOTA
     - GS-DetA
     - GS-AssA
   * - Playbox & MIXI
     - 58.1
     - 41.3
     - 81.6
   * - Metrica-Sports
     - 58.2
     - 44.4
     - 76.2
   * - KIST-GSR
     - 61.5
     - 48.5
     - 78.0
   * - SoccerFactory
     - 64.1
     - 51.5
     - 79.9

The pipeline is better than the challenge entries, and it is far from
perfect: about half of the detection score is missing. So the labels that
SoccerMaster learns from contain errors.

.. [#krt] :math:`\mathbf{K}`: the 3 x 3 intrinsic matrix.
   :math:`\mathbf{R}`: the 3 x 3 rotation. :math:`\mathbf{t}`: the
   translation, 3 numbers.

Step 3: the pretraining data
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The dataset has about 7.45 million frames in 248.3K clips
(:numref:`soccermaster-fig-data`).

- **Spatial labels, 2.75M frames.** SoccerNet-GSR, labelled by people
  (42.8K frames), and the output of SoccerFactory on 500 matches of
  SoccerNet-v2 (2.7M frames). Only shots labelled "main camera center"
  are used. Replays, close-ups and other angles are left out.
- **Semantic labels, 4.71M frames.** SoccerNet-v2 (event labels),
  MatchTime and SoccerReplay-1988 (event labels and commentaries).

.. figure:: figures/data.png
   :name: soccermaster-fig-data
   :alt: Left, five squares. Two blue ones for the spatial datasets, a tiny one for SoccerNet-GSR and a large one for SoccerFactory. Three orange ones for the semantic datasets, of which MatchTime is tiny. Right, two time axes of 30 seconds. On the first, 30 blue ticks are packed into the first 1.2 seconds. On the second, 30 orange ticks are spread one per second.
   :width: 100%

   Left: the datasets, with numbers from the paper's Table 2. SoccerFactory
   gives 63 times more spatial frames than the hand-labelled set. Right:
   the two kinds of training sample. Both have 30 frames.

**Why two sampling rates?** A sample is always 30 frames. For a spatial
task the frames are consecutive, at 25 frames per second, so the sample
covers 1.2 seconds. Athletes move little between two frames, and every
frame has its own labels. For a semantic task the frames are 1 second
apart, so the sample covers 30 seconds around the time of the event or the
commentary. An event such as a corner takes many seconds to see.

The event labels of the three datasets are mapped to the same 24 classes.
Only MatchTime and SoccerReplay-1988 have commentary, so the alignment
loss is computed on their samples only.

Step 4: the encoder
~~~~~~~~~~~~~~~~~~~

.. sidebar:: MAP head

   Multihead attention pooling. One learned query vector attends to all
   the tokens of a frame and returns one vector for the frame. SigLIP 2
   uses it where the first ViT used a class token.

The encoder :math:`\Phi_{enc}` turns a clip into two features:

.. math::
   :label: soccermaster-feat

   \{\mathcal{F}_{spa}, \mathcal{F}_{sem}\} = \Phi_{enc}(\mathcal{V}) .

**Tokens.** Each frame is cut into patches as in the
:doc:`ViT walkthrough <../vit/index>`. A frame of 512 x 512 pixels with
16 x 16 patches gives :math:`N = 32 \times 32 = 1024` [#n]_ tokens of
dimension :math:`d = 1024`. A learned position embedding
:math:`\mathbf{P}_{spa}` [#pspa]_ is added. A clip of 30 frames is 30,720
tokens.

**Two kinds of block.** The encoder has :math:`L_s = 16` blocks with
spatial attention, then :math:`L_{st} = 8` [#ls]_ blocks with temporal
attention followed by spatial attention. For the token
:math:`\mathbf{z}_{t,i}` [#z]_ at frame :math:`t` and place :math:`i`:

.. math::
   :label: soccermaster-temporal

   \mathbf{z}_{t,i}^{(l+\frac{1}{2})} = \mathrm{TemporalAttn}\bigl(
   \mathbf{z}_{t,i}^{(l)}, \{\mathbf{z}_{t',i}^{(l)}\}_{t'=1}^{T}\bigr),

.. math::
   :label: soccermaster-spatial

   \mathbf{z}_{t,i}^{(l+1)} = \mathrm{SpatialAttn}\bigl(
   \mathbf{z}_{t,i}^{(l+\frac{1}{2})},
   \{\mathbf{z}_{t,j}^{(l+\frac{1}{2})}\}_{j=1}^{N}\bigr) .

In :eq:`soccermaster-spatial` a token reads the :math:`N` tokens of its
own frame. This is the normal attention of a ViT, applied to each frame
alone. In :eq:`soccermaster-temporal` a token reads the :math:`T` tokens
at its own place in the other frames
(:numref:`soccermaster-fig-attention`). The first 16 blocks use only
:eq:`soccermaster-spatial`. The design is taken from TimeSformer.

.. figure:: figures/attention.png
   :name: soccermaster-fig-attention
   :alt: Left top, four 6 by 6 grids for four frames. One cell of frame 2 is red and all other cells of frame 2 are orange. Left bottom, the same four grids. The same cell is red in frame 2 and orange in the other three frames. Right, a large grey square for attention between all tokens, with a small blue square for spatial attention and a very small purple square for temporal attention in its corner.
   :width: 100%

   Left: which tokens the red token reads, on a small example of 4 frames
   of 6 x 6 tokens. Right: the number of token pairs in one block for the
   real sizes, with the area of each square as the count. I computed the
   counts; they are not in the paper.

**Why not let every token read every token?** Cost. With 30,720 tokens,
full attention has :math:`30720^2 \approx 944` million pairs per block.
Spatial attention has :math:`30 \times 1024^2 \approx 31.5` million, and
temporal attention :math:`1024 \times 30^2 \approx 0.9` million. The two
together are 29 times cheaper than full attention. The price is that a
token cannot read a different place in a different frame in one step. It
needs two: temporal, then spatial.

The two attention steps differ only in how the tokens are grouped into
sequences. A sketch of one such block, without the normalisation and the
feed-forward layers (my code, toy sizes):

.. code-block:: python

   import torch
   from torch import nn

   B, T, N, d = 2, 30, 64, 32  # clips, frames, tokens per frame, width
   z = torch.randn(B, T, N, d)
   attn_t = nn.MultiheadAttention(d, 4, batch_first=True)
   attn_s = nn.MultiheadAttention(d, 4, batch_first=True)

   # temporal attention: one sequence = one place, followed over the T frames
   h = z.permute(0, 2, 1, 3).reshape(B * N, T, d)
   h = h + attn_t(h, h, h, need_weights=False)[0]
   z = h.reshape(B, N, T, d).permute(0, 2, 1, 3)

   # spatial attention: one sequence = one frame of N tokens
   h = z.reshape(B * T, N, d)
   h = h + attn_s(h, h, h, need_weights=False)[0]
   z = h.reshape(B, T, N, d)

**Where do the two features come out?** At two depths
(:numref:`soccermaster-fig-encoder`).

- :math:`\mathcal{F}_{spa} = \mathbf{z}^{(L_s)}` [#fspa]_ is the output of
  block 16: one vector per patch, 32 x 32 per frame. No temporal attention
  has run yet, so each frame's vectors depend on that frame alone.
- :math:`\mathcal{F}_{sem} = \mathrm{MAP}(\mathbf{z}^{(L_s + L_{st})})`
  [#fsem]_ is the output of block 24, pooled over space by the MAP head:
  one vector per frame, each of which has seen the other frames.

Before block 17 a learned temporal position embedding
:math:`\mathbf{P}_{tem}` [#ptem]_ is added, so that the model knows the
order of the frames.

.. figure:: figures/encoder.png
   :name: soccermaster-fig-encoder
   :alt: A pile of frames on the left, then a row of 24 blocks. The first 16 are blue. The last 8 are purple on top and blue below. After block 16 a line goes down to two small pictures, a frame with boxes and a black map with bright spots. After block 24 a green box named MAP leads down to a small bar chart and to two circles joined by a double arrow, named clip and text.
   :width: 100%

   The encoder, one rectangle per block. Blue is spatial attention, purple
   is temporal attention. The spatial heads read the feature after block
   16. The semantic heads read the feature after block 24 and the MAP
   head. Grey text: what is added for the three later tasks of Step 7.
   This is my redrawing of the paper's Figure 3.

**Why take the spatial feature from the middle?** The paper gives the
general reason for the design: "to balance performance and efficiency",
and that :math:`\mathcal{F}_{spa}` should "preserve fine-grained spatial
details". Two things follow from :eq:`soccermaster-feat`, and they are my
reading. First, the spatial heads work on single frames, so the detector
and the pitch heads can run on one image. Second, the losses of the
spatial tasks train only the first 16 blocks. The losses of the semantic
tasks train all 24.

**Why 16 + 8?** The model starts from SigLIP 2 Large (patch 16, 512
pixels), a ViT-L with 24 blocks. 16 + 8 = 24, so every block starts from a
pretrained one. The only new parts in the encoder are the temporal
attention layers and :math:`\mathbf{P}_{tem}`. Both start at zero. At the
first training step the temporal layers add nothing, and the encoder
gives the same output as SigLIP 2 applied to each frame. The paper's
wording: this is done "to enable temporal modeling while preserving the
pretrained spatial features".

.. [#n] :math:`N`: the number of patch tokens per frame. :math:`d`: the
   dimension of a token.
.. [#pspa] :math:`\mathbf{P}_{spa}`: the learned position embedding inside
   a frame, of size :math:`N \times d`.
.. [#ls] :math:`L_s`: the number of spatial blocks. :math:`L_{st}`: the
   number of spatiotemporal blocks.
.. [#z] :math:`\mathbf{z}_{t,i}^{(l)}`: the token of frame :math:`t` and
   place :math:`i` at the input of block :math:`l + 1`. The half step
   :math:`l + \frac{1}{2}` is the state between the temporal and the
   spatial attention of one block.
.. [#fspa] :math:`\mathcal{F}_{spa}`: the spatial feature, of size
   :math:`T \times h \times w \times d`, here 30 x 32 x 32 x 1024.
.. [#fsem] :math:`\mathcal{F}_{sem}`: the semantic feature, of size
   :math:`T \times d`, here 30 x 1024.
.. [#ptem] :math:`\mathbf{P}_{tem}`: the learned position embedding over
   time, of size :math:`T \times d`.

Step 5: the heads and their losses
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. sidebar:: Query (in a DETR decoder)

   A learned vector that stands for "one possible object". The decoder
   lets each query attend to the image feature. Each query then gives one
   box, or says that it found nothing.

.. sidebar:: Focal loss

   Cross-entropy multiplied by :math:`(1 - p)^{\gamma}`, where :math:`p`
   is the probability given to the right class. Easy examples then count
   for little. It is used when one class is much more frequent than the
   others.

Each task has a small head on one of the two features.

**Athlete head** :math:`\Psi_d` [#psi]_, on :math:`\mathcal{F}_{spa}`. A
light decoder in the style of Deformable DETR, a later variant of
:doc:`DETR <../detr/index>`. Learned queries attend to
the feature, and each query gives an object vector. Three linear layers
read it and give the box, the role and the jersey number. The jersey
number is a class out of 101: the numbers 0 to 99, and null. The loss is

.. math::
   :label: soccermaster-athlete

   \mathcal{L}_a = \lambda_{cls} \mathcal{L}_{cls} + \lambda_{bbox}
   \mathcal{L}_{bbox} + \lambda_r \mathcal{L}_r + \lambda_j \mathcal{L}_j ,

with the weights 2, 5, 2 and 1 [#lam]_. :math:`\mathcal{L}_{cls}` and
:math:`\mathcal{L}_{bbox}` are the usual detection losses.
:math:`\mathcal{L}_r` (role) and :math:`\mathcal{L}_j` (jersey number) are
focal losses.

**Pitch heads** :math:`\Psi_k, \Psi_l`, on :math:`\mathcal{F}_{spa}`. Two
small convolutional networks that upsample the 32 x 32 feature in steps
(with PixelShuffle) and output heatmaps: bright where a keypoint is, or
where a line ends (:numref:`soccermaster-fig-heatmap`). The method is
that of PnLCalib. The losses :math:`\mathcal{L}_k` and
:math:`\mathcal{L}_l` are mean squared errors between the predicted and
the true maps.

.. figure:: figures/heatmap.png
   :name: soccermaster-fig-heatmap
   :alt: Three panels. The toy frame. A black map with about a dozen bright spots at the corners of the pitch markings. A black map with four bright spots, joined in pairs by dashed lines along the far side line and the front line of the penalty area.
   :width: 100%

   Pitch registration as heatmaps, on the toy frame. A keypoint is read
   off as the brightest pixel of its map. A line is read off as the two
   bright spots of its map. The widths of the spots are my choice.

**Why heatmaps, and not coordinates?** A heatmap keeps the answer on the
image grid, next to the patch features that show the marking. It can also
say "not in view" with an empty map. This is the general argument for
heatmaps; the paper only says that it inherits the method.

**Event head** :math:`\Psi_e`, on :math:`\mathcal{F}_{sem}`. A transformer
encoder with two layers over the 30 frame vectors, an average over time,
and a linear classifier with 24 outputs. The loss :math:`\mathcal{L}_e` is
cross-entropy.

**Alignment head** :math:`\Psi_a`, on :math:`\mathcal{F}_{sem}`. The 30
frame vectors are averaged into one clip vector. The commentary goes
through the SigLIP 2 text encoder :math:`\Phi_{text}` and gives one text
vector. The similarity :math:`\mathbf{s}` of the two is trained with the
SigLIP loss :math:`\mathcal{L}_{con}`. The paper does not write the loss
out. In the SigLIP paper it is, for a batch of clips :math:`\mathbf{x}_i`
and texts :math:`\mathbf{y}_j` [#xy]_,

.. math::
   :label: soccermaster-siglip

   \mathcal{L}_{con} = -\frac{1}{|\mathcal{B}|} \sum_{i} \sum_{j}
   \log \sigma\bigl( m_{ij} \, (\tau \, \mathbf{x}_i \cdot \mathbf{y}_j
   + b) \bigr), \qquad
   m_{ij} = \begin{cases} +1 & i = j \\ -1 & i \neq j \end{cases}

Every pair of one clip and one text is a yes-or-no question: do they
belong together? The left panel of :numref:`soccermaster-fig-alignment`
is the table of right answers.

.. figure:: figures/alignment.png
   :name: soccermaster-fig-alignment
   :alt: Three 8 by 8 tables of clips against commentaries. The first is red on the diagonal and blue elsewhere. The second is pale with no clear diagonal, and the largest entry of a row is on the diagonal in 3 rows. The third has a dark red diagonal, and the largest entry of a row is on the diagonal in 6 rows.
   :width: 100%

   Toy numbers, not the paper's. Each cell is the similarity of one clip
   and one commentary. A square marks the largest cell of each row: black
   if it is the right commentary, yellow if not. Top-1 accuracy is the
   share of black squares. In row 3 of the right panel I made commentary 6
   say nearly the same as commentary 3, which happens with real
   commentary ("corner taken from the left").

**The total loss** is the weighted sum

.. math::
   :label: soccermaster-total

   \mathcal{L}_{total} = \lambda_a \mathcal{L}_a + \lambda_k \mathcal{L}_k
   + \lambda_l \mathcal{L}_l + \lambda_e \mathcal{L}_e
   + \lambda_{con} \mathcal{L}_{con} ,

with all weights 1, and :math:`\lambda_{con} = 4`.

.. [#psi] :math:`\Psi_d, \Psi_k, \Psi_l, \Psi_e, \Psi_a`: the heads for
   athlete detection, keypoints, lines, events and alignment.
.. [#lam] :math:`\lambda`: a loss weight. Inside the athlete loss:
   :math:`\lambda_{cls} = 2`, :math:`\lambda_{bbox} = 5`,
   :math:`\lambda_r = 2`, :math:`\lambda_j = 1`. Between tasks:
   :math:`\lambda_a = \lambda_k = \lambda_l = \lambda_e = 1`,
   :math:`\lambda_{con} = 4`.
.. [#xy] :math:`\mathbf{x}_i`: the vector of clip :math:`i`, of length 1.
   :math:`\mathbf{y}_j`: the vector of text :math:`j`, of length 1.
   :math:`\mathcal{B}`: the batch. :math:`\tau, b`: a learned scale and a
   learned offset. :math:`\sigma`: the sigmoid function. :math:`m_{ij}`:
   +1 for a matching pair and -1 for any other pair.

Step 6: training
~~~~~~~~~~~~~~~~

- 20 epochs with AdamW, one epoch of warm-up, then a cosine schedule.
- 16 H800 GPUs for about 9 days. The batch has 16 spatial samples and 32
  semantic samples.
- Learning rates differ by part. The pretrained weights of the encoder
  get :math:`5 \times 10^{-5}`. The new temporal parts and most heads get
  :math:`10^{-4}`. The line head gets :math:`10^{-3}`.
- Augmentation: random affine and perspective changes, crop, horizontal
  flip, colour jitter, noise and blur.

**How is one task kept from taking over?** Five losses with different
sizes pull on one encoder. Besides the loss weights, the paper clips
gradients "independently to the backbone and each task-specific head",
with a maximum norm of 0.1 for each. It states the aim: "we prevent any
single task from dominating the optimization process".

Step 7: three more tasks after pretraining
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Camera calibration.** No new network. The keypoints and lines of the
  pitch heads go into the PnL module of PnLCalib, which solves for
  :math:`\mathbf{K}, \mathbf{R}, \mathbf{t}`.
- **Multiple object tracking.** The method of MOTIP: tracking as
  classification. The object vectors of the athlete head are joined with
  learned identity embeddings to form the history of each track. A
  transformer decoder then reads the history and gives each athlete of
  the new frame one of the identities.
- **Commentary generation.** A Q-Former compresses
  :math:`\mathcal{F}_{sem}` over time. A linear layer maps the result into
  the input space of the language model Llama-3-8B, which writes the
  sentence.

Results
-------

The four pretraining tasks
~~~~~~~~~~~~~~~~~~~~~~~~~~

The paper compares four encoders with the same heads. For SigLIP 2,
DINOv3 and MatchVision the encoder is frozen and only the heads are
trained on the paper's data. SoccerMaster is evaluated as it comes out of
pretraining.

.. figure:: figures/results.png
   :name: soccermaster-fig-results
   :alt: Three bar charts with four bars each, for SigLIP 2, DINOv3, MatchVision and SoccerMaster. Detection mAP: 32, 28, 17 and 49.5. Event accuracy: 49.8, 51.8, 65.3 and 77.2. Retrieval top-1: 3.4, no value, 4 and 39, with a dashed line at 2.1.
   :width: 100%

   Three columns of the paper's Table 3. For the baselines I took the row
   trained with SoccerFactory data where there is one. The chance level of
   2.1% is my own: retrieval is "computed within batches of 48", and 1 in
   48 is 2.1%.

.. list-table::
   :header-rows: 1
   :widths: 24 10 9 10 9 10 10 9 9

   * - Encoder
     - AP\@50
     - mAP
     - Jersey
     - Role
     - Keypoint acc.
     - Line acc.
     - Event
     - Top-1
   * - SigLIP 2
     - 69.1
     - 29.2
     - 78.8
     - 97.5
     - 92.5
     - 90.0
     - 49.8
     - 3.4
   * - SigLIP 2 + SoccerFactory data
     - 72.3
     - 32.0
     - 78.2
     - 97.3
     - 93.7
     - 93.6
     - –
     - –
   * - DINOv3
     - 61.8
     - 22.9
     - 75.6
     - 98.5
     - 92.5
     - 91.0
     - 51.8
     - –
   * - DINOv3 + SoccerFactory data
     - 70.2
     - 28.0
     - 76.1
     - 98.1
     - 94.0
     - 92.8
     - –
     - –
   * - MatchVision + SoccerFactory data
     - 51.9
     - 17.0
     - 74.9
     - 94.1
     - 92.0
     - 90.3
     - 65.3
     - 4.0
   * - SoccerMaster
     - 91.5
     - 49.5
     - 79.7
     - 99.1
     - 95.3
     - 95.7
     - 77.2
     - 39.0

What to read from it:

- The large gaps are in detection (+17.5 mAP over the next best) and in
  the two semantic tasks. On roles, keypoints and lines all encoders are
  within a few points of each other.
- The two general models are near the chance level on retrieval, and so
  is MatchVision. The paper explains the first by a "severe" domain gap,
  and the second by a mismatch with the SigLIP 2 text encoder.
- MatchVision, trained on soccer semantics, is second on events and last
  on detection. This is the paper's starting claim in numbers.

Camera calibration
~~~~~~~~~~~~~~~~~~

The final score FS is the Jaccard index at 5 pixels times the share of
images for which a camera was found.

.. list-table::
   :header-rows: 1
   :widths: 44 18 19 19

   * - Method
     - Input size
     - FS, SN22 centre
     - FS, SN23
   * - PnLCalib
     - 960 x 540
     - 78.6
     - 60.9
   * - PnLCalib
     - 512 x 512
     - 67.6
     - 51.8
   * - SoccerMaster, as pretrained
     - 512 x 512
     - 70.1
     - 44.8
   * - SoccerMaster, fine-tuned
     - 512 x 512
     - 75.8
     - 56.2

At the same input size the fine-tuned model is ahead of PnLCalib by 8.2
and 4.4 points. PnLCalib at its own, larger input size is still the best
row on both test sets. Without fine-tuning, SoccerMaster is below PnLCalib
on SN23, which the paper describes as having "diverse non-main camera
views". The SoccerFactory labels come from main-camera shots only, so
this fits.

Tracking
~~~~~~~~

On SoccerNet-tracking:

.. list-table::
   :header-rows: 1
   :widths: 40 12 12 12 12 12

   * - Method
     - HOTA
     - DetA
     - AssA
     - MOTA
     - IDF1
   * - YOLOv8 + OC-SORT
     - 54.6
     - 63.5
     - 47.1
     - 76.2
     - 62.5
   * - YOLOv8 + StrongSORT++
     - 56.2
     - 62.9
     - 50.3
     - 75.0
     - 66.5
   * - YOLOv8 + PRTreID
     - 59.8
     - 61.1
     - 58.6
     - 73.1
     - 74.5
   * - SoccerMaster + MOTIP
     - 59.1
     - 65.2
     - 53.9
     - 81.6
     - 74.6

SoccerMaster detects best (DetA, MOTA) and links second best (AssA). Its
total, HOTA, is 0.7 below the best pipeline. The paper's point is that it
gets there with one network, where the others chain a detector, a ReID
model and post-processing.

Commentary generation
~~~~~~~~~~~~~~~~~~~~~

On SN-Caption-test-align, with the same language model and three visual
encoders:

.. list-table::
   :header-rows: 1
   :widths: 30 14 14 14 14 14

   * - Visual encoder
     - BLEU\@1
     - BLEU\@4
     - METEOR
     - ROUGE-L
     - CIDEr
   * - SigLIP 2
     - 28.9
     - 6.9
     - 24.7
     - 25.4
     - 28.3
   * - MatchVision
     - 30.9
     - 8.7
     - 26.9
     - 27.6
     - 35.7
   * - SoccerMaster
     - 31.3
     - 8.9
     - 26.2
     - 26.6
     - 38.6

SoccerMaster is best on three of five scores and MatchVision on two. The
clear gain is over the general model.

Two ablations
~~~~~~~~~~~~~

Both use a smaller model (224 pixels, 8 + 4 blocks) to save compute.

.. figure:: figures/ablation.png
   :name: soccermaster-fig-ablation
   :alt: Two panels of arrows on a scale from 25 to 97, for five scores. Left, from single-task to multi-task training. Detection AP at 50 and mAP both fall by 6.3, jersey accuracy falls by 2, event accuracy rises by 1.4 and retrieval rises by 4.2. Right, from without to with SoccerFactory data. Detection AP at 50 rises by 4.3 and mAP by 7.3, jersey by 1.5, event falls by 1.1 and retrieval rises by 1.8.
   :width: 100%

   The paper's Tables 12 (left) and 7 (right), for the smaller model. The
   grey dot is the starting value and the arrow ends at the value of the
   full method.

**Does the SoccerFactory data help?** Yes, where it should: detection
gains 4.3 AP\@50 and 7.3 mAP. The other scores move by 2 points or less.

**Does training the tasks together help each task?** Not in the small
model. Retrieval gains 4.2 points, and detection loses 6.3. The paper
attributes the loss to "the limited capacity of the compact variant". As a
check it trains the full model on detection alone, and reports almost no
difference from the multi-task model (0.3 AP\@50 and 0.5 mAP lower, and
0.8 higher on jersey numbers). So the claim that the paper supports is
this: with enough capacity, one model does all the tasks about as well as
separate models would. The data does not show that the tasks help each
other, except for retrieval.

Limitations and open questions
------------------------------

Stated in the paper:

- **Jersey numbers.** The null class dominates the 101 classes, because
  most numbers are hidden in most frames. The model also reads the number
  from the feature of the whole frame. Dedicated methods read a
  high-resolution crop of the player.
- **Goalkeepers** are sometimes classified as players. There are few of
  them, and their kit colour changes from match to match. To decide, one
  must compare the colours of all athletes in the frame, and the head
  classifies each athlete alone.
- **No ball.** The model does not detect or track the ball.

My own notes from reading:

- The main comparison (Table 3) is not between equals. The baselines'
  encoders are frozen. SoccerMaster's encoder was trained on these tasks
  and this data. The table shows that supervised training in the domain
  beats frozen general features. It does not show how a general model
  would do if it were fine-tuned the same way.
- Retrieval accuracy is measured inside batches of 48, so the 39.0% is
  "the right one out of 48", with a chance level of 2.1%. It cannot be
  compared with retrieval over a whole test set.
- The spatial labels are the output of a pipeline that scores 64.1
  GS-HOTA. SoccerMaster is, in part, one network trained to imitate a
  chain of models (YOLOv8, StrongSORT, Qwen2.5-VL up to 72B, SAM2). The
  paper measures the label quality only with the combined GSR score. I
  did not find the error rates of each label kind, for example of the
  jersey numbers.
- The full-model check of single-task against multi-task training is
  given as differences in the text. There is no table for it.
- The caption of Table 1 says that "SoccerMaster" beats the challenge
  winner. From the text, the row is the SoccerFactory pipeline.
- Table 2 lists 7.1K frames for MatchTime, and Table 8 lists 24,027
  training samples for it. I could not make the two agree.
- Not stated, as far as I found: whether the SigLIP 2 text encoder is
  frozen (the learning-rate table has no entry for it, which suggests
  so), the number of detection queries, how predicted athletes are
  matched to labelled ones in the loss, and how spatial and semantic
  samples are mixed in a training step.
- The abstract says that data, code and model "will be publicly
  available". I did not check the project page for a release.
- All frame pictures on this page are my toy drawings. The numbers in the
  tables and bar charts are the paper's.
