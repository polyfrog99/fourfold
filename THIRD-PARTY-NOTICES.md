# Third-party notices

Fourfold's own code is MIT-licensed. The Windows installer bundles these components, each under its own
licence. Their licence texts are included in the installed program folder.

| Component | Licence | Source |
|---|---|---|
| Qt 6 / PySide6 | LGPL-3.0 (dynamically linked, replaceable) | https://www.qt.io/download-open-source · https://code.qt.io/cgit/pyside/pyside-setup.git |
| FFmpeg (via imageio-ffmpeg) | GPL-3.0 build, which includes libx264/libx265 | https://ffmpeg.org/download.html · https://github.com/imageio/imageio-binaries |
| OpenCV (opencv-python-headless) | Apache-2.0 | https://github.com/opencv/opencv-python |
| NumPy | BSD-3-Clause | https://github.com/numpy/numpy |
| Pillow | MIT-CMU (HPND) | https://github.com/python-pillow/Pillow |
| imageio-ffmpeg | BSD-2-Clause | https://github.com/imageio/imageio-ffmpeg |
| pillow-jxl-plugin | See the package | https://github.com/Isotr0py/pillow-jpegxl-plugin |
| Python | PSF License | https://www.python.org/ |

Downloaded on request, not bundled:

| Component | Licence | Source |
|---|---|---|
| libjxl tools (cjxl/djxl) | BSD-3-Clause | https://github.com/libjxl/libjxl |
| rife-ncnn-vulkan | MIT | https://github.com/nihui/rife-ncnn-vulkan |

FFmpeg is a separate program that Fourfold runs; it is not linked into Fourfold. The exact FFmpeg build and
its corresponding source are available from the imageio-binaries link above.
