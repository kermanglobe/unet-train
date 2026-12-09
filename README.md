# unet-train
GitHub repository for UNet training scripts

* inference.py --- WIP, takes directory with input images and processes them with given model
* metrics.py --- losses core functions
* model_utility.py --- miscellaneous functions for models
* registry.py --- base class for registry pattern
* resize.py --- prepares dataset for training by cropping and resizing images
* run.py --- launches training script with provided YAML config
* dataset.py --- dataset class
* train.py --- core logic for training and validation loops
* transforms.py --- miscellaneous channel transforms
* unet.py --- PyTorch implementation of U-Net-like models
* utility.py --- miscellaneous functions for image processing

TODO:
* update README.md to reflect current structure of the project.
* refurbish adaptive Fourier filter.