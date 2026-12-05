# 0013 — PyTorch is optional

Status: accepted

SPEC §9 lists PyTorch. The core package does not depend on it: the simulated models and the fine-tuned blob head
use numpy/OpenCV, which keeps the runner and export images small. Real torch-based models come in through optional
extras (`yolo` → ultralytics, which pulls in torch). Their registry entries declare `requires`, so they are offered
to agents only when installed.
