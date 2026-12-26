# Third-Party Notices

BloodCV is a native Blood port of OpenCV. It contains software derived from OpenCV and links to or
depends on packages listed below. All required copyright and license notices are retained.

## OpenCV

OpenCV is distributed under the Apache License, Version 2.0 (see `LICENSE` in this repository).

```
For Open Source Computer Vision Library
Copyright (C) 2000-2008, Intel Corporation, all rights reserved.
Copyright (C) 2009, Willow Garage Inc., all rights reserved.
Copyright (C) 2013, OpenCV Foundation, all rights reserved.
Copyright (C) 2014, Itseez Inc., all rights reserved.
Copyright (C) 2015-2026 OpenCV Foundation and OpenCV contributors.
Third party copyrights are property of their respective owners.
```

Portions of OpenCV headers/sources ported into BloodCV carry their original upstream copyright
headers where present; additional per-file notices live under `licenses/` as they are ported.

Upstream revision: OpenCV `4.14.0`, commit `0654a42e19215ef25b1d367d822f3c630447e7c7`
(https://github.com/opencv/opencv).

## Blood and Blood first-party packages

BloodCV is written in Blood and depends (via pinned Git revision `f3fc22cb0beab5bef698feaf274a7d472deb61af`,
tag `v0.0.23`, recorded with BLAKE3 content hashes in `package.lock`) on first-party Blood packages
`image` and `blas` where behavior is verified to match (see `docs/EXISTING_PACKAGES_AUDIT.md` and
`PORTING.md` for exact usage and non-equivalence notes). Blood's standard library (`std`) is provided
by the pinned Blood `0.0.23` toolchain.

```
MIT License

Copyright (c) 2026 Anomaly

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Codec and third-party libraries (reference oracle build and imgcodecs notes)

The native OpenCV reference oracle on this machine links system codecs (zlib, libjpeg/libjpeg-turbo,
libpng, libtiff, libwebp, OpenJPEG, OpenEXR, AVIF) with their own upstream licenses (IJG/libjpeg-turbo
BSD-like, libpng/zlib licenses, BSD/MIT licenses). Pure-Blood codecs used by BloodCV are either
implemented natively in BloodCV or provided by Blood's pure-Blood `image` package (MIT, notice above).
Bundled 3rd-party libraries in upstream OpenCV's `3rdparty/` directory (used only when built as part of
the reference oracle, e.g. protobuf for DNN FileStorage, ittnotify for OpenCV tracing) retain their
licenses in the upstream tree (`3rdparty/*/LICENSE*`, `3rdparty/readme.txt`). BloodCV never links
OpenCV itself.
