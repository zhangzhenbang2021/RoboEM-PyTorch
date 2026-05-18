from setuptools import setup


setup(
    name="roboem-torch-model",
    version="0.1.0",
    py_modules=[
        "convert_tf_checkpoint",
        "model",
        "smoke_test",
        "torch_opred",
        "torch_ray_model",
        "validate_against_tf",
    ],
)
