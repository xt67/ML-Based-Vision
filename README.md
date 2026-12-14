<h1 align="center">Monocular Depth Explorer</h1>
<p align="center"><a href="https://ml-based-vision.streamlit.app/"><b>Explore in 3D ↗</b></a></p>

![Depth map and point cloud explorer](https://github.com/user-attachments/assets/0bcf7539-50c3-454d-99d5-e8356b1afa80)

Turn one RGB image into a depth map and a colored point cloud. Rotate the scene to see how the foreground separates from the background, then export the cloud as a PLY file.

**Reading the result** · Depth is relative. Measuring distances in meters requires a known scale. The synthetic example runs without downloading weights.

### Run locally

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

First model inference downloads [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf).

[Original project](https://github.com/tubakhxn/MLbasedvision) ·
[Detailed setup and technical notes](https://github.com/xt67/ML-Based-Vision/blob/5b416b4f02a74e87bd830836bb9aaa6043b3d7b3/README.md)
