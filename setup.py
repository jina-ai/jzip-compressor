from setuptools import setup, Extension
import numpy as np

_jzip = Extension(
    '_jzip',
    sources=['_jzip.c'],
    include_dirs=[np.get_include()],
    extra_compile_args=['-O3', '-std=c99', '-ffast-math'],
    libraries=['m'],
)

setup(
    name='jzip',
    version='0.1.0',
    description='Fast coordinate transformations for vector compression',
    ext_modules=[_jzip],
    py_modules=['jzip'],
    install_requires=['numpy'],
    python_requires='>=3.8',
)
