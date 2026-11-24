from collections import deque

import albumentations as A
import cv2
import numpy as np
from registry import Registry

channel_transforms = Registry[type["ChannelTransform"]]("channel_transforms")

class ChannelTransform:
    def __init__(self, **kwargs):
        pass

    def __call__(self, image):
        raise NotImplementedError

@channel_transforms.register("LeeFilter")
class LeeFilter(ChannelTransform):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def __call__(self, image):
        image_float = image.astype(np.float32)
        
        image_mean = cv2.blur(image_float, (self.k, self.k))
        image_sqr_mean = cv2.blur(image_float * image_float, (self.k, self.k))
        image_var = np.maximum(0.0, image_sqr_mean - image_mean * image_mean)
        image_std = np.sqrt(image_var)
    
        ci = image_std / (image_mean + 1e-7)
        cu = np.quantile(ci, 0.05, axis=(0, 1))
    
        image_weights = np.maximum(0.0, 1 - cu * cu / (ci * ci + 1e-7))
    
        image_lee = image_mean + image_weights * (image_float - image_mean)
    
        return image_lee

@channel_transforms.register("Laplacian")
class Laplacian(ChannelTransform):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def __call__(self, image):
        image_float = image.astype(np.float32)
        return cv2.Laplacian(image_float, cv2.CV_32F, ksize=self.k)

@channel_transforms.register("LaplacianOfGauss")
class LaplacianOfGauss(ChannelTransform):
    def __init__(self, k_laplace, sigma):
        super().__init__()
        self.k_laplace = k_laplace
        self.sigma = sigma

    def __call__(self, image):
        image_float = image.astype(np.float32)
        image_float = cv2.GaussianBlur(image_float, ksize=(0, 0), 
                                       sigmaX=self.sigma, sigmaY=self.sigma)
        return cv2.Laplacian(image_float, cv2.CV_32F, ksize=self.k_laplace)

@channel_transforms.register("LeeAndGamma")
class LeeAndGamma(ChannelTransform):
    def __init__(self, gamma, k):
        super().__init__()
        self.gamma = gamma
        self.k = k

    def __call__(self, image):
        image_float = image.astype(np.float32)

        image_mean = cv2.blur(image_float, (self.k,self.k))
        image_sqr_mean = cv2.blur(image_float * image_float, (self.k,self.k))
        image_var = np.maximum(0.0, image_sqr_mean - image_mean * image_mean)
        image_std = np.sqrt(image_var)
        ci = image_std / (image_mean + 1e-7)
        cu = np.quantile(ci, 0.05, axis=(0,1))
        image_weights = np.maximum(0.0, 1 - cu * cu / (ci * ci + 1e-7))

        image_float = image_mean + image_weights * (image_float - image_mean)

        image_gamma = np.power(image_float, self.gamma)
        return np.clip(image_gamma, 0.0, 1.0)

# No Compose, reserved for final build inside create_transform_pipeline
CONTAINERS = {'OneOf', 'SomeOf', 'Sequential', 'OneOrOther'}

def get_transform(name : str):
    if name.startswith("_"):
        raise ValueError(f"Got a non-transform object: {name}")

    cls = getattr(A, name, None)
    if cls is None or not issubclass(cls, (A.BasicTransform, A.BaseCompose)):
        raise ValueError(f"Got invalid transform: {name}")
    if issubclass(cls, A.Compose):
        raise ValueError("Usage of Compose is forbidden")
    return cls

def build_albumentations_transform(t_cfg : dict):
    traversal_order = deque([(0, t_cfg)])
    init_order = deque()
    instantiated = {}
    next_id = 1

    while traversal_order:
        node_id, node = traversal_order.popleft()

        if not isinstance(node, dict) or len(node) != 1:
            raise ValueError(f"Expected single-key dict for transform, got {node!r}")

        name, raw_params = next(iter(node.items()))
        raw_params = dict(raw_params or {})
        cls = get_transform(name)

        children_ids = []

        if name in CONTAINERS:
            children = raw_params.pop('transforms', None) or []

            if isinstance(children, dict):
                children = [{k: v} for k, v in children.items()]

            for child_node in children:
                child_id = next_id
                next_id += 1
                children_ids.append(child_id)
                traversal_order.append((child_id, child_node))

        init_order.appendleft((node_id, name, raw_params, children_ids))

    for node_id, name, kwargs, children_ids in init_order:
        cls = get_transform(name)
        try:
            if name in CONTAINERS:
                child_transforms = [instantiated[cid] for cid in children_ids]
                instantiated[node_id] = cls(child_transforms, **kwargs)
            else:
                instantiated[node_id] = cls(**kwargs)

        except TypeError as e:
            raise ValueError(f"Failed to create {name}: {e}") from e

    return instantiated[0]