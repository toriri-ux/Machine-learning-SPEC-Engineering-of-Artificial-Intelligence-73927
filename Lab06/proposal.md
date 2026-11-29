# AI Virtual Clothing Try-On System for Online Clothing Stores
## Merged Project Proposal

### Project Title
**AI Virtual Clothing Try-On System for an Online Clothing Store**

---

## 1. Project Overview

The AI Virtual Clothing Try-On System is an AI-powered feature for an online clothing store that allows customers to visualize how selected garments might look on themselves before purchasing. The system will support two ways of choosing clothing:

1. **Store catalogue:** Customers select a garment from the store's catalogue of product images.
2. **Customer-captured garment photograph:** Customers take a photograph of a garment they own, have found elsewhere, or want to try, and upload or capture it in the application.

After selecting or photographing a garment, the customer takes or uploads a photograph of themselves. The system processes the person image and the selected garment image, estimates body pose and relevant body regions, prepares and aligns the garment, and uses a pretrained virtual try-on model to generate an image of the customer wearing the selected item.

The project will initially focus on upper-body garments such as T-shirts, shirts, blouses, and jackets to keep development achievable within the project timeframe. The catalogue-based feature and user-captured garment feature will share the same virtual try-on pipeline, with appropriate preprocessing for the different garment-image sources. Support for dresses and lower-body clothing may be considered as an extension.

The main objective is to develop a functional virtual try-on prototype for an online clothing-store experience using pretrained deep learning models, with emphasis on garment selection, user image capture, garment preprocessing, image generation, usability, and inference optimization.

### Intended User Workflow

**Option A: Try on a catalogue garment**
1. The customer opens the online clothing store.
2. The customer browses or searches the catalogue.
3. The customer selects a clothing item.
4. The customer takes or uploads a photograph of themselves.
5. The system prepares the person and catalogue garment images.
6. The virtual try-on model generates a preview.
7. The customer views the generated image and may try other catalogue items.

**Option B: Try on a photographed garment**
1. The customer opens the virtual try-on feature.
2. The customer takes a photograph of a garment or uploads an existing photograph.
3. The application provides basic capture guidance, such as placing the garment flat, using adequate lighting, and keeping the garment fully visible.
4. The customer takes or uploads a photograph of themselves.
5. The system preprocesses the garment photograph, including cropping and background handling or segmentation where supported.
6. The system prepares the person image using pose estimation and human parsing.
7. The virtual try-on model generates a preview.
8. The customer views the generated image and may retake or replace either input.

The catalogue and customer-photographed garment workflows are intended to provide a unified experience: the customer can try store items or supply their own garment image, using the same core visualization pipeline.

---

## 2. Problem Statement

Online clothing shopping can make it difficult for customers to visualize how garments may look on them before purchasing. Product images usually show clothing on models or mannequins and may not represent the appearance of an item on a different person.

Customers may also want to visualize garments that are not in the store's catalogue, such as clothing they already own, have seen elsewhere, or have photographed. A virtual try-on experience that only supports predefined catalogue images may limit these use cases.

The proposed system addresses these limitations by providing an online-store virtual try-on feature with two garment-input options: customers can select a product image from the store catalogue or capture/upload a garment photograph. The system combines image preprocessing, human pose estimation, human parsing, garment alignment, and pretrained image-generation techniques to produce a personalized visual approximation of the selected garment on the customer.

---

## 3. Main Objectives

- Integrate a virtual try-on feature into an online clothing-store prototype.
- Allow customers to browse and select garments from a store catalogue.
- Allow customers to photograph or upload a garment image not necessarily present in the catalogue.
- Allow customers to take or upload a photograph of themselves.
- Provide guidance for capturing person and garment photographs.
- Preprocess catalogue images and user-captured garment images into formats compatible with the selected model.
- Detect human body pose and relevant body regions.
- Extract or isolate garment regions where feasible.
- Align garments with the person's body and pose.
- Generate an image showing the customer wearing the selected garment.
- Allow customers to compare generated previews across different catalogue items or uploaded garments.
- Optimize selected model components for efficient inference.

**Important limitation:** The generated image is a visual approximation. It does not guarantee actual garment size, fit, fabric behavior, color accuracy, or physical comfort, and it should not be treated as a definitive sizing recommendation.

---

## 4. Dataset Selection

Public virtual try-on datasets will be used to develop and evaluate the system. These datasets provide paired person and garment images, and may provide annotations such as masks, pose maps, or human parsing maps. They are primarily intended to support model development and evaluation; they are not necessarily photographs captured by customers, nor do they necessarily represent the store's catalogue.

### Recommended Datasets

| Dataset | Description | Purpose |
|---|---|---|
| VITON-HD | High-resolution paired person and garment images | Primary dataset for development and evaluation |
| Dress Code | Dataset covering several clothing categories | Possible extension to more garment categories |
| MPV | Multi-pose virtual try-on dataset | Testing robustness to different poses |

VITON-HD is the recommended primary dataset for the initial prototype, especially if the chosen pretrained model and preprocessing pipeline support it. The initial prototype will focus on upper-body garments.

### Dataset Components

The system and preprocessing pipeline may use:
- Person images.
- Garment images.
- Human segmentation or parsing maps.
- Human pose keypoints or pose maps.
- Garment masks.
- Ground-truth try-on images.

### Data Preprocessing

The following preprocessing steps will be performed on the training/evaluation data as required by the selected model:
1. Resize images to the required input resolution.
2. Normalize image pixel values.
3. Load or generate human segmentation maps.
4. Extract or load human pose keypoints.
5. Load or generate garment masks.
6. Organize compatible person-garment pairs.
7. Divide data into training, validation, and testing sets where training or fine-tuning is undertaken.

A separate preprocessing pipeline will be developed for garments entering through the store catalogue or customer capture/upload workflow. Depending on the selected model, preprocessing may include:
1. Image orientation correction and resizing.
2. Cropping or detection of the garment region.
3. Background removal or segmentation, if supported and useful.
4. Handling of shadows, clutter, and partially occluded garments as far as practical.
5. Conversion into the format expected by the virtual try-on model.

Catalogue images may already be standardized or may include garments photographed on models. The prototype will establish the image format expected by the chosen model and prepare catalogue images accordingly. For the initial demonstration, catalogue images should ideally show individual garments clearly against simple backgrounds or use model-compatible product images.

Customer-captured garment photographs are inference-time inputs and should not be confused with the paired benchmark dataset used to train or evaluate the model.

### Dataset Split

If model training or fine-tuning is performed, a proposed split is:
- Training: 70%
- Validation: 15%
- Testing: 15%

The split will be performed carefully to avoid data leakage. Dataset licenses and usage restrictions must be reviewed before downloading or using datasets.

---

## 5. Proposed System Architecture

The system will consist of six major components.

### 5.1 Clothing Catalogue and Garment Selection

The online-store interface will display a catalogue of clothing items, including product images and basic product information. Customers will be able to browse and select a garment for virtual try-on.

The catalogue component will provide the selected garment image to the try-on pipeline. The prototype may use a small sample catalogue of garments to demonstrate the feature. Catalogue images will be prepared in the format expected by the selected model.

### 5.2 User Image Capture and Upload

The interface will allow the customer to capture or upload a photograph of themselves. The application will provide basic photo guidance, such as adequate lighting, a clear pose, and visibility of the relevant body region. The prototype will also support uploading a previously captured image.

### 5.3 Customer Garment Capture and Preprocessing

The interface will allow the customer to photograph a garment or upload an image. The garment should ideally be laid flat or photographed against a simple background, with the entire item visible and without heavy occlusion.

The preprocessing component will prepare the garment image for the try-on model. Depending on the chosen model, it may:
- Correct image orientation and resize the image.
- Crop the image around the garment.
- Segment the garment from its background.
- Produce or refine a garment mask.
- Convert the image to the model's required format.

The system will accept customer-captured photographs rather than relying exclusively on catalogue images. However, the quality of the input photograph and the model's compatibility with real-world garment images may affect the result.

### 5.4 Human Pose Estimation

The pose estimation component identifies important human body landmarks, including:
- Shoulders.
- Elbows.
- Wrists.
- Hips.
- Knees.
- Ankles.

These landmarks help the system determine the position and orientation of the garment.

Possible technologies:
- OpenPose.
- MediaPipe Pose.
- Other pretrained human pose estimation models.

### 5.5 Human Parsing

Human parsing identifies relevant body and clothing regions, such as:
- Face and hair.
- Upper body.
- Arms.
- Lower body.
- Existing clothing.

This component helps determine which areas should be preserved, modified, or covered by the selected garment.

### 5.6 Garment Alignment and Image Generation

The garment alignment and image-generation pipeline uses the prepared garment image (from either the catalogue or customer capture), person image, pose information, and parsing information to synthesize the try-on result.

The generated image should attempt to preserve:
- The customer's facial appearance and identity.
- Body structure and pose.
- Background and regions not affected by the garment.
- Natural garment boundaries and visual texture.

A pretrained virtual try-on architecture will be selected based on compatibility with catalogue and customer-captured garment images, dataset format, computational requirements, and licensing.

---

## 6. Model Selection

Rather than training a complete virtual try-on model from scratch, the project will initially use a pretrained model. This reduces training time and computational requirements.

### Proposed Technologies

| Component | Possible Technology |
|---|---|
| Programming language | Python |
| Deep learning framework | PyTorch |
| Pose estimation | OpenPose / MediaPipe |
| Human parsing | Pretrained segmentation model |
| Garment preprocessing | OpenCV / image segmentation model |
| Image generation | Pretrained virtual try-on model |
| Image processing | OpenCV / Pillow |
| Store and try-on interface | Streamlit, or another web framework |
| Model optimization | ONNX / TensorFlow Lite, where supported |

The final selection will depend on dataset compatibility, model quality, catalogue image formats, camera and upload support, hardware availability, and licensing. A key selection criterion will be the model's ability to accept both standardized catalogue garment images and customer-captured garment photographs, or the feasibility of preprocessing those images into the model's expected format.

---

## 7. Performance Evaluation

The system will be evaluated using image-quality metrics, functional tests, and inference-performance measurements.

### Proposed Evaluation Metrics

| Metric | Proposed Target | Purpose |
|---|---:|---|
| SSIM | ≥ 0.85 | Measures structural similarity |
| LPIPS | ≤ 0.20 | Measures perceptual image similarity |
| FID | ≤ 30 | Evaluates generated image distribution |
| Inference latency | ≤ 50 ms | Target for a designated lightweight component |
| Model size | ≤ 5 MB | Target for a designated lightweight component |

These values are proposed targets, not verified performance results. They must be measured experimentally. SSIM and LPIPS depend on the evaluation protocol and image resolution. FID is a dataset-level metric rather than a per-image measurement. The complete try-on pipeline may not achieve the latency and size targets; the targets apply to a designated lightweight component unless experiments show otherwise.

### Additional Evaluation

The project will also examine:
- Garment alignment accuracy.
- Preservation of the customer's identity.
- Visual realism.
- Performance across different body poses.
- Performance across supported garment types.
- Robustness to backgrounds in customer-captured garment photographs.
- Sensitivity to garment-photo lighting, cropping, and occlusion.
- Success rate for catalogue selection and garment capture/upload workflows.
- Consistency of results for the same garment from different input sources, where feasible.
- Inference time for the complete pipeline.

---

## 8. Model Optimization and Deployment

A major project objective is to investigate how deep learning models can be optimized for efficient inference.

### 8.1 Knowledge Distillation

Knowledge distillation transfers knowledge from a larger pretrained model (teacher) to a smaller model (student).

Potential benefits:
- Reduced model size.
- Lower computational requirements.
- Faster inference.
- Improved suitability for resource-constrained environments.

### 8.2 Quantization

Quantization reduces the numerical precision used by model weights and operations.

The project will investigate:
- FP32 baseline inference.
- FP16 inference, where supported.
- INT8 quantization.
- Post-training quantization.
- Quantization-aware training, if necessary.

### 8.3 Deployment Considerations

The proposed deployment target is a lightweight inference environment. The project will:
1. Benchmark the complete pipeline separately.
2. Identify the most computationally expensive components.
3. Optimize a selected component.
4. Measure the trade-off between image quality, speed, and model size.
5. Investigate ONNX or TensorFlow Lite deployment where the selected operations are supported.

The complete pipeline may include image segmentation, pose estimation, and high-resolution image generation, so it may be too computationally demanding for ordinary mobile or CPU hardware. The application may therefore use a web interface with inference running on a GPU-equipped machine or server during the prototype stage.

---

## 9. Proposed System Workflow

1. The customer opens the online clothing-store application.
2. The customer chooses a garment from the store catalogue or photographs/uploads a garment.
3. The customer captures or uploads a photograph of themselves.
4. The application previews both inputs and allows retaking or replacing them.
5. The garment image is preprocessed, including cropping and segmentation where supported.
6. The person image is processed for pose estimation and human parsing.
7. The system prepares the inputs for the selected try-on model.
8. The pretrained virtual try-on model generates the result.
9. The application displays the generated image.
10. The customer can select another catalogue item or replace the uploaded garment and generate another preview.
11. The customer may save the generated preview if this feature is implemented.
12. The system records inference time and evaluation measurements for testing.

### High-Level Architecture

```text
               Online Clothing Store
                       |
                       v
             Catalogue / Garment Input
                 +-----------+
                 |           |
                 v           v
           Catalogue     Capture / Upload
           Selection     Garment Photograph
                 |           |
                 +-----+-----+
                       |
                       v
             Garment Preprocessing
                       |
                       +------------------+
                                          |
              Capture / Upload            |
              Person Photograph           |
                       |                  |
                       v                  |
              Person Preprocessing        |
                       |                  |
                       v                  |
                Pose Estimation           |
                       |                  |
                 Human Parsing            |
                       |                  |
                       +--------+---------+
                                |
                                v
                    Virtual Try-On Model
                                |
                                v
                     Generated Try-On Image
                                |
                                v
                    Display / Compare Results
```

---

## 10. Development Timeline

The estimated project duration is six weeks.

| Week | Tasks | Expected Deliverable |
|---|---|---|
| Week 1 | Research, dataset/model selection, environment setup, sample catalogue preparation | Research report and development environment |
| Week 2 | Dataset preprocessing, catalogue input tests, garment-photo preprocessing, pose estimation | Preprocessing pipeline and input tests |
| Week 3 | Human parsing, garment preprocessing and alignment | Garment preparation/alignment module |
| Week 4 | Integrate pretrained virtual try-on model, catalogue selection and capture/upload workflows | Working try-on prototype |
| Week 5 | Model optimization, robustness tests and performance evaluation | Benchmark and evaluation results |
| Week 6 | Interface refinement, catalogue integration, testing and documentation | Final application and project report |

---

## 11. Expected Deliverables

At the end of the project, the following deliverables are expected:
1. A working AI virtual clothing try-on prototype integrated into an online-store-style interface.
2. A small clothing catalogue for selecting garments.
3. A user interface that allows customers to select catalogue garments.
4. A user interface that allows customers to photograph or upload a garment.
5. A user interface that allows customers to capture or upload a person photograph.
6. A garment-photo preprocessing pipeline.
7. A dataset preprocessing pipeline.
8. A human pose estimation component.
9. A human parsing component.
10. Garment alignment and image generation integration.
11. A simple web interface for viewing and comparing generated try-on images.
12. Model optimization experiments.
13. Performance evaluation results.
14. Technical documentation and final project report.

---

## 12. Hardware and Software Requirements

### Hardware

Recommended hardware:
- A computer with at least 16 GB RAM.
- NVIDIA GPU with CUDA support, preferably with 8 GB or more VRAM.
- Sufficient storage for datasets and model checkpoints.
- Camera-equipped phone, laptop, or webcam for capturing photographs.
- Internet connection for downloading datasets and pretrained models.

GPU availability is strongly recommended, although some components can be tested on a CPU.

### Software

- Python 3.x.
- PyTorch.
- OpenCV.
- NumPy.
- Pillow.
- MediaPipe or OpenPose.
- Streamlit or another web framework.
- ONNX Runtime, where appropriate.
- Git.

---

## 13. Potential Challenges and Risks

### Challenge 1: Garment Photograph Quality
Photographs may contain cluttered backgrounds, shadows, wrinkles, partial occlusion, or poor lighting.

**Proposed solution:** Provide capture instructions and preview/retake functionality. Test background segmentation and garment extraction. Start with garments photographed flat against a simple background.

### Challenge 2: Compatibility with User-Captured Garments
A pretrained model may expect standardized garment images and masks, while real customer photos may have different framing, backgrounds, or orientations.

**Proposed solution:** Select a model with a compatible inference pipeline and develop preprocessing to crop and segment garments. Evaluate on a small collection of test photographs captured specifically for the project.

### Challenge 3: Catalogue Image Compatibility
Catalogue images may use different backgrounds, formats, model poses, or product presentation styles.

**Proposed solution:** Select a small catalogue of compatible images for the prototype, standardize image dimensions and formats, and develop preprocessing for catalogue images as necessary. Prioritize product images that clearly show the garment.

### Challenge 4: Garment Alignment
Garments may not align correctly with the person's body.

**Proposed solution:** Use pose estimation, human parsing, and pretrained geometric matching methods where available.

### Challenge 5: Image Realism
Generated images may contain distorted clothing, incorrect textures, or unnatural boundaries.

**Proposed solution:** Use high-quality pretrained models and evaluate different image-generation approaches.

### Challenge 6: Dataset Limitations
Datasets may contain limited poses, clothing categories, or body types, and may not reflect real-world garment photographs or store catalogue images.

**Proposed solution:** Use the benchmark dataset for structured development and evaluation, and separately test the inference workflow with a small, consented set of catalogue and customer-captured garment images.

### Challenge 7: Computational Requirements
High-resolution image generation can require substantial GPU memory and processing time.

**Proposed solution:** Use pretrained models, lower-resolution experiments, mixed precision, and model optimization.

### Challenge 8: Deployment Compatibility
Some deep learning operations may not be supported by lightweight deployment frameworks.

**Proposed solution:** Benchmark individual components and select deployment formats based on actual operator support.

---

## 14. Privacy and Ethical Considerations

The application will process photographs of customers and clothing, so privacy and responsible data handling are important.

The project should:
- Obtain user consent before processing photographs.
- Avoid retaining personal photographs unnecessarily.
- Protect uploaded images from unauthorized access.
- Use datasets according to their licenses and terms.
- Avoid making unsupported claims about clothing fit or body measurements.
- Test performance across diverse users and body types.
- Clearly communicate that generated images are approximate and may not accurately reflect real fit, fabric, or garment appearance.
- Provide a clear approach to deleting uploaded images and generated results, where storage is used.

---

## 15. Project Complexity

**Estimated Complexity: 9/10**

This project has high technical complexity because it combines:
- Computer vision.
- Online-store catalogue integration.
- Camera and image-upload interfaces.
- Garment image preprocessing and segmentation.
- Human pose estimation.
- Human parsing.
- Geometric transformations.
- Deep learning.
- Image generation.
- Model compression.
- Deployment optimization.

The integration of multiple models and the requirement to handle both catalogue images and customer-captured clothing photographs make this a challenging project.

### Recommended Scope

To make the project achievable within six weeks, it is recommended to:
1. Start with upper-body garments and a pretrained virtual try-on model.
2. Use an established dataset such as VITON-HD for structured development and evaluation, if compatible with the selected model.
3. Implement a small sample catalogue with standardized garment images.
4. Use established pose estimation and human parsing models.
5. Implement garment capture/upload and basic garment preprocessing.
6. Test the system on a small, carefully captured set of real garment photographs.
7. Focus development effort on integration, preprocessing, and quality evaluation.
8. Investigate quantization or knowledge distillation on one selected component.
9. Build a simple online-store-style interface for demonstrating both catalogue selection and customer-captured garments.

Training an entire high-resolution virtual try-on architecture from scratch is not recommended within the proposed timeframe.

---

## 16. Conclusion

The AI Virtual Clothing Try-On System aims to improve the online clothing shopping experience by allowing customers to visualize garments on themselves before purchasing. The proposed online-store prototype will offer two ways to select clothing: browsing a store catalogue or capturing/uploading a photograph of a garment.

By combining garment image preprocessing, human pose estimation, human parsing, garment alignment, and deep learning-based image generation, the project will produce a personalized visual approximation of a selected clothing item on the customer.

The system will provide a unified try-on experience for catalogue garments and customer-provided photographs. The project also provides an opportunity to investigate model optimization techniques such as knowledge distillation and quantization, as well as the challenges of processing real-world garment photographs.

The final result will be a functional online-store-style prototype demonstrating garment selection, image capture/upload, virtual try-on generation, and performance evaluation.

---

## 17. Student Information

**Student Name:** Victoria Macpepple  
**Student ID:** 73927

---

## 18. Project Commitment

I intend to develop the AI Virtual Clothing Try-On System as an academic project. I understand that the project involves advanced computer vision and deep learning techniques, that the system will need to handle both catalogue and customer-captured garment images, and that some performance targets may require adjustment based on available hardware, model compatibility, and experimental results.
