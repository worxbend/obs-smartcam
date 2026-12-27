# Third-party notices

The [MIT License](LICENSE) covers the obs-smartcam source code. It does **not** cover the pretrained
models and libraries below, which keep their own terms.

> **Not cleared for commercial use.** The default face model is limited by its authors to
> non-commercial research, and every release binary embeds it, even if you select another model.

## Pretrained models (`models/`, embedded in release binaries)

| Files | Source | Terms |
|---|---|---|
| `scrfd_10g_kps`, `scrfd_2.5g_kps` | [InsightFace SCRFD](https://github.com/deepinsight/insightface/tree/master/detection/scrfd), via [ncnn-android-scrfd](https://github.com/nihui/ncnn-android-scrfd) | InsightFace's code is MIT, but its [model zoo](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md) makes **all models available for non-commercial research purposes only** |
| `RetinaFace_mobile320` | [Pytorch_Retinaface](https://github.com/biubug6/Pytorch_Retinaface) | Code is MIT. Terms of this converted weight file: **not confirmed** |
| `palm_full`, `hand_full` | [MediaPipe Hands](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker), via [ncnn-Android-mediapipe_hand](https://github.com/FeiGeChuanShu/ncnn-Android-mediapipe_hand) | MediaPipe is Apache-2.0. Terms of these converted files: **not confirmed** |
| `enet_b0_8_best_vgaf`, `mbf_va_mtl` | [EmotiEffLib](https://github.com/sb-ai-lab/EmotiEffLib) | Library is Apache-2.0. Trained on AffectNet, whose terms may also apply to the weights: **not confirmed** |
| `pphumanseg` | [PP-HumanSeg](https://github.com/PaddlePaddle/PaddleSeg/tree/release/2.9/contrib/PP-HumanSeg), via [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/human_segmentation_pphumanseg), converted to ncnn | Apache-2.0 |

### Optional, not included

`scripts/fetch-rvm.sh` downloads [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting) for
`--remove-background`, [converted to ncnn](https://github.com/JiPaix/webcam-blur/releases/tag/ncnn-models-1). It is **GPL-3.0**
and therefore not part of the source code or the release binaries. Those terms apply if you pass it on.

## Libraries

| Library | Use | License |
|---|---|---|
| [ncnn](https://github.com/Tencent/ncnn) and its bundled glslang | Inference | BSD-3-Clause and others, see its `LICENSE.txt` |
| [libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo) | JPEG | IJG, BSD-3-Clause and zlib |
| [AMD FidelityFX FSR 1](https://github.com/GPUOpen-Effects/FidelityFX-FSR) | The `--enhance` sharpening filter is adapted from its RCAS pass | MIT, © Advanced Micro Devices, Inc. |

## Watermark art (`src/overlay/watermark_outlines.hpp`)

| Part | Source | License |
|---|---|---|
| Letters | Outlines of [DejaVu Sans Bold](https://dejavu-fonts.github.io/) 2.37, printable ASCII only | Bitstream Vera and Arev font licenses, below |
| Logo | ["Linux" from the Logo Set on SVG Repo](https://www.svgrepo.com/svg/7095/linux), drawn as outlines | [SVG Repo License](https://www.svgrepo.com/page/licensing/#SVG%20Repo): free to use, no attribution required |

<details>
<summary>DejaVu font license</summary>

```text
Fonts are (c) Bitstream (see below). DejaVu changes are in public domain. Glyphs imported from Arev fonts are (c) Tavmjung Bah (see below)

Bitstream Vera Fonts Copyright
------------------------------

Copyright (c) 2003 by Bitstream, Inc. All Rights Reserved. Bitstream Vera is
a trademark of Bitstream, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of the fonts accompanying this license ("Fonts") and associated
documentation files (the "Font Software"), to reproduce and distribute the
Font Software, including without limitation the rights to use, copy, merge,
publish, distribute, and/or sell copies of the Font Software, and to permit
persons to whom the Font Software is furnished to do so, subject to the
following conditions:

The above copyright and trademark notices and this permission notice shall
be included in all copies of one or more of the Font Software typefaces.

The Font Software may be modified, altered, or added to, and in particular
the designs of glyphs or characters in the Fonts may be modified and
additional glyphs or characters may be added to the Fonts, only if the fonts
are renamed to names not containing either the words "Bitstream" or the word
"Vera".

This License becomes null and void to the extent applicable to Fonts or Font
Software that has been modified and is distributed under the "Bitstream
Vera" names.

The Font Software may be sold as part of a larger software package but no
copy of one or more of the Font Software typefaces may be sold by itself.

THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF COPYRIGHT, PATENT,
TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL BITSTREAM OR THE GNOME
FOUNDATION BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, INCLUDING
ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL DAMAGES,
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF
THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM OTHER DEALINGS IN THE
FONT SOFTWARE.

Except as contained in this notice, the names of Gnome, the Gnome
Foundation, and Bitstream Inc., shall not be used in advertising or
otherwise to promote the sale, use or other dealings in this Font Software
without prior written authorization from the Gnome Foundation or Bitstream
Inc., respectively. For further information, contact: fonts at gnome dot
org.

Arev Fonts Copyright
------------------------------

Copyright (c) 2006 by Tavmjong Bah. All Rights Reserved.

Permission is hereby granted, free of charge, to any person obtaining
a copy of the fonts accompanying this license ("Fonts") and
associated documentation files (the "Font Software"), to reproduce
and distribute the modifications to the Bitstream Vera Font Software,
including without limitation the rights to use, copy, merge, publish,
distribute, and/or sell copies of the Font Software, and to permit
persons to whom the Font Software is furnished to do so, subject to
the following conditions:

The above copyright and trademark notices and this permission notice
shall be included in all copies of one or more of the Font Software
typefaces.

The Font Software may be modified, altered, or added to, and in
particular the designs of glyphs or characters in the Fonts may be
modified and additional glyphs or characters may be added to the
Fonts, only if the fonts are renamed to names not containing either
the words "Tavmjong Bah" or the word "Arev".

This License becomes null and void to the extent applicable to Fonts
or Font Software that has been modified and is distributed under the
"Tavmjong Bah Arev" names.

The Font Software may be sold as part of a larger software package but
no copy of one or more of the Font Software typefaces may be sold by
itself.

THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL
TAVMJONG BAH BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
OTHER DEALINGS IN THE FONT SOFTWARE.

Except as contained in this notice, the name of Tavmjong Bah shall not
be used in advertising or otherwise to promote the sale, use or other
dealings in this Font Software without prior written authorization
from Tavmjong Bah. For further information, contact: tavmjong @ free
. fr.
```

</details>
