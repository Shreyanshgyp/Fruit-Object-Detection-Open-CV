# 🍎 Fruit Object Detection Using Classical Computer Vision

A lightweight fruit detection and classification project built using **Python, OpenCV, and NumPy**, without using YOLO or any pre-trained object detection model.

The project detects and labels individual apples and oranges in an image using traditional computer vision techniques such as image segmentation, morphological operations, connected components, contour analysis, distance transform, and rule-based classification.

---

## 📌 1. Project Overview

Imagine a new product arrives on a factory production line, and we need to detect every instance using a camera.

There is:
- No labelled training dataset.
- No time to train a deep learning model.
- No permission to use pre-trained object detectors.

The objective of this project is to solve this problem using **Classical Computer Vision instead of Deep Learning**.

For this demonstration, an image containing 5 apples and 5 oranges is processed. The system identifies individual fruits, classifies them, draws bounding boxes, and displays the final count.

## 🎯 2. Project Objectives

- Detect multiple objects in a single image.
- Identify apples and oranges using visual features.
- Separate foreground objects from the background.
- Handle fruits that are touching or close to each other.
- Draw individual bounding boxes and labels.
- Count the detected objects.
- Keep the solution lightweight and suitable for resource-constrained devices.

## 🛠️ 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Image processing and computer vision |
| NumPy | Numerical and array operations |
| HSV / LAB Color Spaces | Color analysis and segmentation |
| Otsu Thresholding | Foreground segmentation |
| Morphological Operations | Noise removal and mask refinement |
| Connected Components | Region identification |
| Distance Transform | Separating touching objects |
| Rule-Based Classification | Apple and orange identification |

**No YOLO, SSD, Faster R-CNN, DETR, SAM, Grounding DINO, OWL-ViT, VLM, or other pre-trained object detector is used.**

## ⚙️ 4. How the System Works

The detection pipeline consists of three main stages.

### Stage 1: Search the Image (Object Segmentation)

First, the system separates potential objects from the background.

The process includes:

1. Estimate the background color using image borders in LAB color space.
2. Calculate the difference between image pixels and the estimated background.
3. Apply Otsu thresholding to create a foreground mask.
4. Reduce unwanted low-saturation regions.
5. Apply morphological opening and closing.
6. Fill holes and remove small unwanted regions.

**Output:** A binary mask containing potential fruit regions.

### Stage 2: Describe a Region (Feature Extraction)

After segmentation, the system identifies individual regions and extracts visual features.

Features include:

- **Color:** Median hue, saturation, and brightness.
- **Area:** Number of pixels occupied by the object.
- **Circularity:** How closely the object's shape resembles a circle.
- **Solidity:** How filled the object's shape is.
- **Aspect Ratio:** Relationship between bounding-box width and height.

For touching fruits, the system uses a smoothed distance transform, peak detection, non-maximum suppression, and pixel assignment to separate individual instances.

### Stage 3: Decide What Counts as a Match (Classification)

The extracted features are compared against manually defined rules.

The classification logic uses:

- Color ranges.
- Shape properties.
- Object size and proportions.

For this demonstration:

| Object | Classification Rule |
|---|---|
| Red Apple | Shifted hue range: 0–18 |
| Orange | Shifted hue range: 18–35 |
| Green Apple | Shifted hue range: 45–95 |

The system also checks shape properties, including circularity and aspect ratio, before assigning a label.

These are hand-defined rules, not learned model parameters.

## 🔄 5. Detection Pipeline

```text
              Input Image
                   |
                   v
          Background Estimation
                   |
                   v
           Foreground Segmentation
                   |
                   v
        Morphological Operations
                   |
                   v
          Connected Components
                   |
                   v
       Separate Touching Objects
                   |
                   v
           Feature Extraction
                   |
                   v
        Rule-Based Classification
                   |
                   v
       Bounding Boxes and Labels
                   |
                   v
          Final Detection Output
```

## 📂 6. Project Structure

```text
Fruit-Object-Detection-OpenCV/
│
├── find_fruit.py
├── requirements.txt
├── README.md
│
├── input/
│   ├── fruits.png
│   └── fruits_labeled.jpg
│
└── output/
    ├── fruits_labeled.jpg
    ├── fruits_mask.png
    ├── run_log.txt
    ├── var_dim.png
    ├── var_dim_labeled.jpg
    ├── var_darkbg.png
    └── var_darkbg_labeled.jpg
```

**Folder descriptions:**

- `find_fruit.py`: Main object detection and classification implementation.
- `requirements.txt`: Required Python libraries.
- `input/`: Original test image and its associated labeled image.
- `output/`: Final detection results, segmentation mask, logs, and test variations.
- `README.md`: Project documentation.


**Note:** Run these commands from the project root directory. The input image path should point to an existing image.

## 📊 7. Results

The provided test image contains 10 fruits.

| Object | Actual Count | Detected Count |
|---|---:|---:|
| Apples | 5 | 5 |
| Oranges | 5 | 5 |
| **Total** | **10** | **10** |

According to the project's recorded test results:

- Correctly detected apples: 5/5.
- Correctly detected oranges: 5/5.
- False positives: 0.
- Missed objects: 0.

The recorded execution log reports approximately 183.9 ms for the original test image on the cloud sandbox CPU.

These are results from the supplied test image and recorded execution log, not a guarantee of performance on every image or device.

## 🧪 8. Additional Testing

The project also includes two image variations to test the detection pipeline under different visual conditions.

### Dim-Light Test

The input image brightness is reduced to check whether the system can still identify fruit regions.

Files:
- `var_dim.png`
- `var_dim_labeled.jpg`

Recorded result: 5 apples and 5 oranges.

### Dark-Background Test

The background is changed to evaluate how foreground segmentation performs under a different background condition.

Files:
- `var_darkbg.png`
- `var_darkbg_labeled.jpg`

Recorded result: 5 apples and 5 oranges.

## ⚠️ 9. Limitations

Although the approach works on the provided demonstration images, it has some limitations:

1. **Lighting Conditions:** Significant lighting changes can affect color-based classification.
2. **Background Contrast:** Objects that look similar to the background may be difficult to segment.
3. **Color Similarity:** Objects with similar colors can be confused.
4. **Occlusion:** Heavy overlap between objects can cause missed or merged detections.
5. **Manual Thresholds:** Color and shape thresholds need adjustment for new products.
6. **Object Boundaries:** Objects touching image edges may not be detected reliably.

This is a rule-based demonstration, not a general-purpose object detector.

## 🔧 10. Adapting the System to a New Product

One advantage of this approach is that it does not require training a deep learning model.

To adapt the system:

1. Capture a few representative images of the new product.
2. Run the feature extraction option.
3. Inspect the product's color, area, circularity, and aspect ratio.
4. Define suitable classification rules.
5. Adjust segmentation and shape thresholds.
6. Test the system under different lighting and background conditions.

The classification rules can be extended for additional object categories.

## 💡 11. Why Classical Computer Vision?

This project demonstrates that object detection does not always require a deep learning model.

Classical computer vision can be useful when:

- Training data is unavailable.
- Model training time is limited.
- Processing resources are constrained.
- The objects have distinguishable visual features.
- A lightweight and explainable solution is preferred.

The trade-off is that manually defined rules may not generalize as well as trained models to complex real-world conditions.

## 👨‍💻 12. Author

**Shreyansh Gupta**

---

**Key Takeaway:** This project demonstrates a complete classical computer vision pipeline that searches an image, extracts object features, classifies individual regions, and labels detected instances without using any pre-trained object detector.
