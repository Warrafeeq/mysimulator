"""
Model registry and profiles for ML, DL, and Transformer-based object detection models.
"""

from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass
from simulator.core.types import ModelType, GPUType, OptimizationMode


@dataclass
class MLModelProfile:
    """Profile for traditional ML-based detectors."""
    model_name: str
    input_resolution: Tuple[int, int]
    map_coco: float
    fps_cpu_only: float
    ram_mb: float
    model_size_mb: float
    preprocessing_ms: float
    inference_ms_per_frame: float
    postprocessing_ms: float


@dataclass
class DLModelProfile:
    """Profile for Deep Learning (CNN) detectors."""
    model_name: str
    backbone: str
    input_resolution: Tuple[int, int]
    parameters_m: float
    map_coco_val: float
    gflops: float
    fps_cpu: float
    fps_gpu: float
    ram_mb: float
    model_size_mb: float
    quantized_int8_size_mb: float
    trt_optimized: bool
    onnx_exportable: bool
    inference_latency_ms: Dict[str, float]  # keyed by device type (e.g., "nano", "jetson_orin")


@dataclass
class TransformerModelProfile:
    """Profile for Transformer-based detectors."""
    model_name: str
    architecture: str  # DETR, DAB-DETR, DINO, RT-DETR, ViT-Det, Co-DETR
    num_attention_heads: int
    num_encoder_layers: int
    num_decoder_layers: int
    num_queries: int
    parameters_m: float
    map_coco_val: float
    map50_coco: float
    map50_95_coco: float
    attention_flops: float
    total_gflops: float
    fps_v100: float
    fps_edge_gpu: float
    warmup_required_frames: int
    kv_cache_size_mb: float


class ModelRegistry:
    """Central registry for all available models."""
    
    def __init__(self):
        """Initialize model registry."""
        self.ml_models: Dict[str, MLModelProfile] = {}
        self.dl_models: Dict[str, DLModelProfile] = {}
        self.transformer_models: Dict[str, TransformerModelProfile] = {}
        self._populate_default_models()
    
    def _populate_default_models(self) -> None:
        """Populate registry with default model profiles."""
        
        # ML Models
        self.ml_models["hog_svm"] = MLModelProfile(
            model_name="HOG+SVM",
            input_resolution=(64, 64),
            map_coco=0.05,
            fps_cpu_only=20.0,
            ram_mb=50,
            model_size_mb=0.5,
            preprocessing_ms=1.0,
            inference_ms_per_frame=50.0,
            postprocessing_ms=2.0,
        )
        
        self.ml_models["haar_cascade"] = MLModelProfile(
            model_name="Haar Cascade",
            input_resolution=(640, 480),
            map_coco=0.10,
            fps_cpu_only=15.0,
            ram_mb=30,
            model_size_mb=0.3,
            preprocessing_ms=0.5,
            inference_ms_per_frame=66.0,
            postprocessing_ms=1.0,
        )
        
        # DL Models
        self.dl_models["yolov5n"] = DLModelProfile(
            model_name="YOLOv5n",
            backbone="CSPNet",
            input_resolution=(640, 640),
            parameters_m=1.9,
            map_coco_val=0.280,
            gflops=4.2,
            fps_cpu=45.0,
            fps_gpu=600.0,
            ram_mb=200,
            model_size_mb=3.8,
            quantized_int8_size_mb=1.2,
            trt_optimized=True,
            onnx_exportable=True,
            inference_latency_ms={
                "nano": 200.0,
                "micro": 150.0,
                "standard": 50.0,
                "jetson_orin": 8.0,
            },
        )
        
        self.dl_models["yolov8n"] = DLModelProfile(
            model_name="YOLOv8n",
            backbone="C2f-CSP",
            input_resolution=(640, 640),
            parameters_m=3.2,
            map_coco_val=0.373,
            gflops=8.7,
            fps_cpu=80.0,
            fps_gpu=800.0,
            ram_mb=256,
            model_size_mb=6.2,
            quantized_int8_size_mb=1.8,
            trt_optimized=True,
            onnx_exportable=True,
            inference_latency_ms={
                "nano": 250.0,
                "micro": 180.0,
                "standard": 40.0,
                "jetson_orin": 6.0,
            },
        )
        
        self.dl_models["yolov8s"] = DLModelProfile(
            model_name="YOLOv8s",
            backbone="C2f-CSP",
            input_resolution=(640, 640),
            parameters_m=11.2,
            map_coco_val=0.449,
            gflops=28.5,
            fps_cpu=128.0,
            fps_gpu=1200.0,
            ram_mb=512,
            model_size_mb=21.5,
            quantized_int8_size_mb=6.0,
            trt_optimized=True,
            onnx_exportable=True,
            inference_latency_ms={
                "nano": 600.0,
                "micro": 400.0,
                "standard": 20.0,
                "jetson_orin": 4.0,
            },
        )
        
        self.dl_models["mobilenetv2_ssd"] = DLModelProfile(
            model_name="SSD MobileNetV2",
            backbone="MobileNetV2",
            input_resolution=(300, 300),
            parameters_m=16.1,
            map_coco_val=0.221,
            gflops=1.3,
            fps_cpu=60.0,
            fps_gpu=400.0,
            ram_mb=256,
            model_size_mb=27.0,
            quantized_int8_size_mb=7.0,
            trt_optimized=True,
            onnx_exportable=True,
            inference_latency_ms={
                "nano": 100.0,
                "micro": 70.0,
                "standard": 15.0,
                "jetson_orin": 3.0,
            },
        )
        
        self.dl_models["efficientdet_d0"] = DLModelProfile(
            model_name="EfficientDet-D0",
            backbone="EfficientNet-B0",
            input_resolution=(512, 512),
            parameters_m=3.9,
            map_coco_val=0.338,
            gflops=2.5,
            fps_cpu=98.0,
            fps_gpu=800.0,
            ram_mb=300,
            model_size_mb=15.0,
            quantized_int8_size_mb=4.0,
            trt_optimized=True,
            onnx_exportable=True,
            inference_latency_ms={
                "nano": 150.0,
                "micro": 100.0,
                "standard": 25.0,
                "jetson_orin": 5.0,
            },
        )
        
        # Transformer Models
        self.transformer_models["detr_r50"] = TransformerModelProfile(
            model_name="DETR",
            architecture="DETR",
            num_attention_heads=8,
            num_encoder_layers=6,
            num_decoder_layers=6,
            num_queries=100,
            parameters_m=41.0,
            map_coco_val=0.420,
            map50_coco=0.620,
            map50_95_coco=0.420,
            attention_flops=250.0,
            total_gflops=150.0,
            fps_v100=28.0,
            fps_edge_gpu=5.0,
            warmup_required_frames=10,
            kv_cache_size_mb=128.0,
        )
        
        self.transformer_models["dino_r50"] = TransformerModelProfile(
            model_name="DINO",
            architecture="DINO",
            num_attention_heads=8,
            num_encoder_layers=6,
            num_decoder_layers=6,
            num_queries=300,
            parameters_m=47.0,
            map_coco_val=0.490,
            map50_coco=0.670,
            map50_95_coco=0.490,
            attention_flops=300.0,
            total_gflops=180.0,
            fps_v100=18.0,
            fps_edge_gpu=3.0,
            warmup_required_frames=15,
            kv_cache_size_mb=200.0,
        )
        
        self.transformer_models["rtdetr_r50"] = TransformerModelProfile(
            model_name="RT-DETR-R50",
            architecture="RT-DETR",
            num_attention_heads=8,
            num_encoder_layers=4,
            num_decoder_layers=3,
            num_queries=300,
            parameters_m=42.0,
            map_coco_val=0.531,
            map50_coco=0.730,
            map50_95_coco=0.531,
            attention_flops=150.0,
            total_gflops=120.0,
            fps_v100=108.0,
            fps_edge_gpu=25.0,
            warmup_required_frames=5,
            kv_cache_size_mb=96.0,
        )
    
    def register_ml_model(self, profile: MLModelProfile) -> None:
        """Register a ML model."""
        self.ml_models[profile.model_name] = profile
    
    def register_dl_model(self, profile: DLModelProfile) -> None:
        """Register a DL model."""
        self.dl_models[profile.model_name] = profile
    
    def register_transformer_model(self, profile: TransformerModelProfile) -> None:
        """Register a Transformer model."""
        self.transformer_models[profile.model_name] = profile
    
    def get_model(self, model_name: str, model_type: ModelType) -> Optional[object]:
        """Get model profile by name and type."""
        if model_type == ModelType.ML:
            return self.ml_models.get(model_name)
        elif model_type == ModelType.DL:
            return self.dl_models.get(model_name)
        elif model_type == ModelType.TRANSFORMER:
            return self.transformer_models.get(model_name)
        return None
    
    def list_models(self, model_type: Optional[ModelType] = None) -> List[str]:
        """List all available models, optionally filtered by type."""
        models = []
        
        if model_type is None or model_type == ModelType.ML:
            models.extend(self.ml_models.keys())
        
        if model_type is None or model_type == ModelType.DL:
            models.extend(self.dl_models.keys())
        
        if model_type is None or model_type == ModelType.TRANSFORMER:
            models.extend(self.transformer_models.keys())
        
        return models
    
    def get_inference_latency(
        self,
        model_name: str,
        device_type: str,
        optimization: OptimizationMode = OptimizationMode.FP32
    ) -> float:
        """
        Get estimated inference latency for a model on a device.
        
        Args:
            model_name: Model identifier
            device_type: Device type (nano, micro, standard, jetson_orin, etc.)
            optimization: Optimization mode
        
        Returns:
            Latency in milliseconds
        """
        # Try DL model first
        if model_name in self.dl_models:
            profile = self.dl_models[model_name]
            base_latency = profile.inference_latency_ms.get(device_type, 100.0)
            
            # Apply optimization factor
            if optimization == OptimizationMode.FP16:
                return base_latency * 0.7  # 30% speedup
            elif optimization == OptimizationMode.INT8:
                return base_latency * 0.5  # 50% speedup
            elif optimization == OptimizationMode.TRT_OPTIMIZED:
                return base_latency * 0.4  # 60% speedup
            
            return base_latency
        
        # Try Transformer model
        elif model_name in self.transformer_models:
            profile = self.transformer_models[model_name]
            
            if device_type == "jetson_orin":
                base_latency = profile.fps_edge_gpu * 1000.0 / 30.0  # Rough conversion
            else:
                base_latency = profile.fps_v100 * 1000.0 / 30.0
            
            if optimization == OptimizationMode.FP16:
                return base_latency * 0.75
            elif optimization == OptimizationMode.INT8:
                return base_latency * 0.6
            
            return base_latency
        
        # Try ML model
        elif model_name in self.ml_models:
            profile = self.ml_models[model_name]
            return profile.inference_ms_per_frame
        
        return 100.0  # Default fallback
    
    def get_model_accuracy(
        self,
        model_name: str,
        optimization: OptimizationMode = OptimizationMode.FP32
    ) -> float:
        """
        Get model accuracy (mAP).
        
        Args:
            model_name: Model identifier
            optimization: Optimization mode
        
        Returns:
            mAP score (0-1)
        """
        accuracy = 0.0
        
        if model_name in self.dl_models:
            accuracy = self.dl_models[model_name].map_coco_val
        elif model_name in self.transformer_models:
            accuracy = self.transformer_models[model_name].map_coco_val
        elif model_name in self.ml_models:
            accuracy = self.ml_models[model_name].map_coco
        
        # Apply accuracy penalty for quantization
        if optimization == OptimizationMode.INT8:
            accuracy *= 0.985  # 1.5% reduction
        elif optimization == OptimizationMode.PRUNED:
            accuracy *= 0.95   # 5% reduction
        
        return accuracy
