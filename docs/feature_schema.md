# Landmark feature schema

This is the shared model-input contract for the sign-language project. Each
frame produces exactly 258 `float32` values. A 30-frame sample therefore has
shape `(30, 258)`.

## Feature ordering

All MediaPipe landmark indices retain their native order. Coordinates for each
landmark are contiguous in the order shown below.

| Feature indices | Source | Landmark order | Values per landmark | Count |
| --- | --- | --- | --- | ---: |
| `0–62` | Left hand | MediaPipe hand indices `0–20` | `x, y, z` | 63 |
| `63–125` | Right hand | MediaPipe hand indices `0–20` | `x, y, z` | 63 |
| `126–257` | Pose | MediaPipe pose indices `0–32` | `x, y, z, visibility` | 132 |

The pose index names, in order, are:

0. nose
1. left eye inner
2. left eye
3. left eye outer
4. right eye inner
5. right eye
6. right eye outer
7. left ear
8. right ear
9. mouth left
10. mouth right
11. left shoulder
12. right shoulder
13. left elbow
14. right elbow
15. left wrist
16. right wrist
17. left pinky
18. right pinky
19. left index
20. right index
21. left thumb
22. right thumb
23. left hip
24. right hip
25. left knee
26. right knee
27. left ankle
28. right ankle
29. left heel
30. right heel
31. left foot index
32. right foot index

Thus, pose landmark `i` occupies indices `126 + 4*i` through `129 + 4*i`,
in the order `x, y, z, visibility`.

## Coordinate representation

The extraction module emits MediaPipe Holistic image-space landmark values
without applying the relative-coordinate normalization. Hand `x` and `y` are
normalized image coordinates; hand `z` is MediaPipe's relative depth value.
Pose `x`, `y`, and `z` follow the same MediaPipe image-landmark representation.
Pose `visibility` is retained as the fourth value and is not a coordinate.

## Normalization

`normalize_feature_vector` accepts one raw `(258,)` frame and returns one
normalized `(258,)` `float32` frame. It changes only spatial coordinates and
preserves the feature ordering above.

Let pose landmarks 11 and 12 be the left and right shoulders, respectively.
For a frame with visible shoulders, the shared scale is

```text
s = sqrt((right_shoulder.x - left_shoulder.x)^2
       + (right_shoulder.y - left_shoulder.y)^2)
```

The pose origin is the XYZ midpoint of those shoulders:

```text
o = (left_shoulder.xyz + right_shoulder.xyz) / 2
normalized_pose[i].xyz = (pose[i].xyz - o) / s
```

Each detected hand is centered on its own wrist (hand landmark 0), using the
same shoulder scale:

```text
normalized_hand[i].xyz = (hand[i].xyz - hand[0].xyz) / s
```

The single 2D shoulder-distance scale is applied to X, Y, and Z for both hands
and pose. Pose visibility values are copied unchanged; they are neither
normalized nor used to weight coordinates. For the two shoulder landmarks, a
visibility value greater than zero is required to use the scale. The scale must
also be greater than `1e-6`.

Missing hand detections are zero-filled by extraction and remain zero after
normalization. If the pose/shoulders are missing, either shoulder has zero
visibility, or the shoulder scale is at most `1e-6`, no reliable shared scale
exists. In that case all hand and pose XYZ values are zeroed and all pose
visibility values are preserved. No alternative scale is substituted. Inputs
with the wrong shape or non-finite values are rejected; normalization never
returns NaN or infinity.
