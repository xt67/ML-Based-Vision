<h1 align="center">Monocular Depth Explorer</h1>
<p align="center"><strong>Depth Anything V2 · Python · 3D point clouds</strong></p>
<p align="center"><a href="https://ml-based-vision.streamlit.app/"><b>Explore in 3D ↗</b></a></p>

![Depth map and point cloud explorer](https://github.com/user-attachments/assets/0bcf7539-50c3-454d-99d5-e8356b1afa80)

Turn one RGB image into a depth map and a colored point cloud. Rotate the scene to see how the foreground separates from the background, then export the cloud as a PLY file.

**Reading the result** · Depth is relative. Measuring distances in meters requires a known scale. The synthetic example runs without downloading weights.

## What one image can tell you

Start with the included example. Look for a sharp depth change where a foreground object meets the background, then rotate the point cloud. Gaps behind nearby objects show which surfaces the camera could never see.

| Output | How to use it |
| --- | --- |
| Depth map | Compare the relative distance of visible surfaces. |
| Colored point cloud | Inspect how image pixels project into 3D under the chosen camera assumptions. |
| PLY download | Open the result in a 3D viewer for a closer look. |

For video, sample frames at an interval to control processing time. The example below processes up to 120 frames, taking every tenth frame.

## Run locally

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Use your own footage

```sh
python -m monocular_vision.pipeline input/street.jpg
python -m monocular_vision.pipeline input/dashcam.mp4 --every 10 --max-frames 120
```

First model inference downloads [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf).

[Original project](https://github.com/tubakhxn/MLbasedvision) ·
[Detailed setup and technical notes](https://github.com/xt67/ML-Based-Vision/blob/5b416b4f02a74e87bd830836bb9aaa6043b3d7b3/README.md)

