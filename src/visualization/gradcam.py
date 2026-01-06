"""
Grad-CAM (Gradient-weighted Class Activation Mapping) implementation.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import cv2


class GradCAM:
    """
    Grad-CAM visualization for CNN models.
    """
    
    def __init__(self, model, layer_name=None):
        """
        Initialize Grad-CAM.
        
        Args:
            model: Keras model
            layer_name (str, optional): Name of last convolutional layer.
                                       If None, automatically detect.
        """
        self.model = model
        
        # Find last convolutional layer if not specified
        if layer_name is None:
            for layer in reversed(model.layers):
                # Check if layer has output_shape attribute and it's 4D (Conv layer)
                if hasattr(layer, 'output_shape'):
                    output_shape = layer.output_shape
                    if isinstance(output_shape, tuple) and len(output_shape) == 4:
                        layer_name = layer.name
                        break
                # Alternative: check layer type
                elif 'conv' in layer.__class__.__name__.lower():
                    layer_name = layer.name
                    break
        
        if layer_name is None:
            raise ValueError("Could not find a convolutional layer in the model")
        
        self.layer_name = layer_name
        print(f"Using layer: {layer_name} for Grad-CAM")
        
        # Create gradient model
        self.grad_model = keras.Model(
            inputs=[model.input],
            outputs=[model.get_layer(layer_name).output, model.output]
        )
    
    def compute_heatmap(self, image, class_idx=None, eps=1e-8):
        """
        Compute Grad-CAM heatmap.
        
        Args:
            image (np.array): Input image (preprocessed)
            class_idx (int, optional): Class index for visualization.
                                      If None, use predicted class.
            eps (float): Small epsilon for numerical stability
        
        Returns:
            np.array: Heatmap (values in [0, 1])
        """
        # Ensure image has batch dimension
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        # Compute gradients
        with tf.GradientTape() as tape:
            # Get conv outputs and predictions
            conv_outputs, predictions = self.grad_model(image)
            
            # If class_idx not specified, use predicted class
            if class_idx is None:
                class_idx = tf.argmax(predictions[0])
            
            # Get loss for specific class
            class_channel = predictions[:, class_idx]
        
        # Compute gradients of class output w.r.t. feature map
        grads = tape.gradient(class_channel, conv_outputs)
        
        # Global average pooling of gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight feature maps by gradients
        conv_outputs = conv_outputs[0]
        pooled_grads = pooled_grads.numpy()
        conv_outputs = conv_outputs.numpy()
        
        for i in range(pooled_grads.shape[-1]):
            conv_outputs[:, :, i] *= pooled_grads[i]
        
        # Create heatmap
        heatmap = np.mean(conv_outputs, axis=-1)
        
        # ReLU on heatmap
        heatmap = np.maximum(heatmap, 0)
        
        # Normalize to [0, 1]
        heatmap = heatmap / (np.max(heatmap) + eps)
        
        return heatmap
    
    def overlay_heatmap(self, heatmap, original_image, alpha=0.4, colormap=cv2.COLORMAP_JET):
        """
        Overlay heatmap on original image.
        
        Args:
            heatmap (np.array): Grad-CAM heatmap
            original_image (np.array): Original image (0-255 or 0-1)
            alpha (float): Transparency for overlay
            colormap: OpenCV colormap
        
        Returns:
            np.array: Overlaid image
        """
        # Resize heatmap to match image size
        heatmap = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
        
        # Convert heatmap to RGB
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, colormap)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Ensure original image is in correct format
        if original_image.max() <= 1.0:
            original_image = np.uint8(255 * original_image)
        
        # Overlay
        overlaid = cv2.addWeighted(heatmap, alpha, original_image, 1 - alpha, 0)
        
        return overlaid


if __name__ == '__main__':
    print("Grad-CAM module loaded successfully!")
    print("Use this for model interpretability and generating Figure 14.")
