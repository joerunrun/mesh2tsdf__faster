import os
from setuptools import setup, find_packages

from pybind11.setup_helpers import Pybind11Extension, build_ext

ext_modules = [
    Pybind11Extension(
        "mesh2tsdf.core",
        ["csrc/pybind.cpp", "csrc/tsdf_core.cpp"],
        include_dirs=["csrc"],
        cxx_std=17,
    ),
]

cmdclass = {"build_ext": build_ext}

# Optionally build CUDA extension if torch and CUDA are available
try:
    from torch.utils.cpp_extension import CUDAExtension, BuildExtension
    import pybind11

    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home is not None:
        ext_modules.append(
            CUDAExtension(
                "mesh2tsdf.core_cuda",
                ["csrc/pybind_cuda.cpp", "csrc/tsdf_cuda.cu"],
                include_dirs=["csrc", pybind11.get_include()],
                extra_compile_args={
                    "cxx": ["-O2"],
                    "nvcc": ["-O2", "--use_fast_math"],
                },
            )
        )
        cmdclass["build_ext"] = BuildExtension
except ImportError:
    pass

setup(
    name="mesh2tsdf",
    version="0.1.0",
    description="Fast TSDF/SDF computation from triangle meshes",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    packages=find_packages(),
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    python_requires=">=3.9",
    install_requires=[
        "numpy",
    ],
    extras_require={
        "full": ["trimesh", "scikit-image", "matplotlib"],
        "cuda": ["torch"],
        "dev": ["pytest", "trimesh"],
    },
    zip_safe=False,
)
