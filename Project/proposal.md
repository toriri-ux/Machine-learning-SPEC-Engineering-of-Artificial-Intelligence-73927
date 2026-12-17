# AI Virtual Clothing Try-On System: Revised Project Proposal

Dec 15, 2026

This proposal describes a six-week prototype that lets a customer see a catalogue garment on their own photograph, using a pretrained try-on model and no training.

## 1. Project overview

The system is an AI feature for an online clothing store. The customer picks a garment from a small catalogue, uploads a photograph of themselves, and receives an image of themselves wearing that garment.

The prototype is deliberately narrow so it is achievable in six weeks:

- **Garment source:** store catalogue only.
- **Garment types:** upper-body items (T-shirts, shirts, blouses, jackets).
- **Model:** a pretrained virtual try-on model used for inference only. No training or fine-tuning.
- **Interface:** one web page (Streamlit or Gradio).
- **Optimization:** one FP32 vs FP16 benchmark, with optional INT8 post-training quantization.

### User workflow

1. The customer opens the store page and browses the catalogue.
2. The customer selects a garment.
3. The customer uploads a photograph of themselves, guided by a short note on lighting and pose.
4. The system prepares the person and garment images.
5. The pretrained try-on model generates the preview.
6. The customer views the result and may select a different garment.

The generated image is a visual approximation. It does not guarantee garment size, fit, fabric behaviour, or colour accuracy, and it is not a sizing recommendation.

## 2. Problem statement and objectives

Online shoppers cannot easily judge how a garment will look on them. Product photos show clothing on models or mannequins, which may not represent a different person. The prototype addresses this by combining image preprocessing, pose estimation, human parsing, and a pretrained image-generation model to produce a personalised preview.

### Objectives

- Build a simple store page with a small garment catalogue.
- Let the customer upload a photograph of themselves, with brief capture guidance.
- Prepare person and garment inputs in the format the chosen model expects.
- Generate an image of the customer wearing the selected upper-body garment.
- Evaluate output quality with SSIM and LPIPS on VITON-HD test pairs, plus a qualitative review.
- Benchmark inference speed and memory in FP32 and FP16, and optionally INT8.

## 3. Dataset and preprocessing

The project uses one public dataset, VITON-HD, which provides high-resolution paired person and garment images together with parsing maps, pose keypoints, and garment masks. Its licence and usage terms will be reviewed before download. The dataset is for evaluation only; because the model is pretrained, no training split is needed.

### Preprocessing steps

1. Resize images to the model's required resolution.
2. Normalize pixel values.
3. Load the provided parsing maps, pose keypoints, and garment masks for VITON-HD test pairs.
4. For the customer's own photograph, generate pose and parsing maps with the preprocessing bundled with the chosen model, using MediaPipe only if needed.

### Catalogue

The catalogue holds 10 to 20 upper-body garment images that are clean, single-item, and shot against simple backgrounds, in the same format as VITON-HD garment images. No search or filtering is required.

## 4. System architecture and model selection

The system has four components. Pose estimation, human parsing, and garment alignment are not built as separate modules; they come from the pretrained model's own pipeline.

| Component | Role | Technology |
| --- | --- | --- |
| Catalogue and interface | Browse garments, upload a photo, view the result | Streamlit or Gradio |
| Person preprocessing | Resize, pose keypoints, parsing map | Pipeline bundled with the model; MediaPipe if needed |
| Garment preparation | Load the catalogue image and mask in the model's format | OpenCV, Pillow |
| Try-on generation | Align the garment and synthesize the result | Pretrained virtual try-on model (PyTorch) |

Data flows in one direction: the selected catalogue garment and the uploaded person photo are each preprocessed, both feed the pretrained model, and the generated image is shown to the customer.

The model will be chosen in week 1 on four criteria: compatibility with VITON-HD, output quality, GPU memory needs, and licence. The generated image should preserve the customer's face, body pose, and the background outside the garment area.

## 5. Evaluation and optimization

The targets below are proposed, not verified results. They must be measured experimentally.

| Metric | Proposed target | Notes |
| --- | --- | --- |
| SSIM | 0.85 or higher | On VITON-HD test pairs; depends on resolution and protocol |
| LPIPS | 0.20 or lower | Same test pairs |
| FID | Optional | Dataset-level metric; report if time allows |
| Latency and memory | Measured, no fixed target | Full pipeline and per component, FP32 vs FP16 |

### Qualitative review

About 20 generated outputs will be reviewed for garment alignment, visual realism, and preservation of the customer's identity. They will include a few different body poses.

### Optimization

The project benchmarks the full pipeline, identifies the slowest component, and compares FP32 against FP16 on it. INT8 post-training quantization is optional. The result is a short report on the trade-off between image quality, speed, and memory. Knowledge distillation and ONNX or TensorFlow Lite export are out of scope.

The full pipeline is likely too heavy for ordinary CPU or mobile hardware, so inference runs on a GPU machine behind the web interface.

## 6. Timeline and deliverables

The project runs for six weeks.

| Week | Focus | Deliverable |
| --- | --- | --- |
| 1 | Research, choose the pretrained model, set up the environment, build the sample catalogue | Model choice and working environment |
| 2 | Run the model on VITON-HD and get preprocessing working | Preprocessing pipeline and baseline outputs |
| 3 | Integrate your own person uploads and the catalogue items | End-to-end inference pipeline |
| 4 | Build the web interface | Working try-on prototype |
| 5 | Evaluate (SSIM, LPIPS, qualitative review) and run the FP16 and INT8 benchmark | Evaluation and benchmark results |
| 6 | Testing, documentation, report | Final application and project report |

### Deliverables

1. A working catalogue-based try-on prototype with a simple web interface.
2. A small catalogue of 10 to 20 garments.
3. A preprocessing and inference pipeline.
4. Evaluation results (SSIM, LPIPS, qualitative review).
5. A quantization benchmark (FP32 vs FP16, optional INT8).
6. Technical documentation and the final project report.

## 7. Requirements, risks, and privacy

### Hardware and software

- A computer with at least 16 GB RAM and an NVIDIA CUDA GPU, preferably with 8 GB or more VRAM.
- Storage for VITON-HD and model checkpoints.
- Python 3, PyTorch, OpenCV, NumPy, Pillow, MediaPipe (if needed), Streamlit or Gradio, and Git.

### Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Catalogue images do not match the model's expected format | Use clean, standardized, VITON-HD-style garment images and test early in week 2 |
| Poor alignment or unrealistic textures | Choose a high-quality pretrained model and compare candidates in week 1 |
| Customer photos differ from dataset photos | Provide capture guidance and test with a small, consented set of photos |
| High GPU memory and slow inference | Use a pretrained model, lower-resolution tests, and FP16 |
| Dataset limited in poses and body types | Report this limitation and include a few varied poses in the review |

### Privacy and ethics

- Obtain the user's consent before processing a photograph.
- Avoid keeping personal photographs longer than needed, and delete uploads and results when storage is used.
- Protect uploaded images from unauthorized access.
- Use datasets according to their licences.
- Make no claims about fit or body measurements, and state clearly that results are approximate.

## 8. Scope, complexity, and conclusion

The estimated complexity is 5 to 6 out of 10, down from 9 out of 10 in the original proposal. The reduction comes from these removals:

- Customer-photographed garments, with their segmentation and robustness testing.
- Knowledge distillation and ONNX or TensorFlow Lite deployment.
- The Dress Code and MPV datasets, and any training or fine-tuning.
- Dresses and lower-body garments.
- Live camera capture, and the compare and save features.
- Separate pose, parsing, and alignment modules.

If time remains in week 6, customer garment upload can be added as a stretch goal. It is not part of the committed scope.

The prototype lets a customer choose a catalogue garment, upload a photo, and see a generated preview, and it measures output quality and the speed gains from reduced precision. It gives a realistic, achievable demonstration of virtual try-on in an online store.

### Student information

**Student name:** Victoria Macpepple

**Student ID:** 73927

### Project commitment

I intend to develop the AI Virtual Clothing Try-On System as an academic project. It involves computer vision and deep learning techniques, and  some performance targets may need adjusting based on available hardware, model compatibility, and experimental results.