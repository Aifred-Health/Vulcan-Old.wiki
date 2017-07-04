# Installing dependencies
Before we can begin using all of the tools, one must first install all of the required tools using:
`<sudo> pip install -r requirements.txt`

This will install the following libraries:
* [Theano](http://deeplearning.net/software/theano/introduction.html) (development version)
* [Lasagne](http://lasagne.readthedocs.io/en/latest/) (development version)
* [Numpy](http://www.numpy.org/) (v1.12.0)
* [Scipy](https://docs.scipy.org/doc/scipy/reference/) (v0.17.1)
* [Matplotlib](https://matplotlib.org/) (v1.5.3)
* [Pandas](http://pandas.pydata.org/) (v0.19.2)
* [Scikit-learn](http://scikit-learn.org/stable/) (v0.18)

# File storage
All of the core features are implemented in src. Training scripts are found in the home folder

# theano-cpu
***

This is what the .theanorc file (in home directory) should look like when running with the cpu
```
[global]
floatX = float32
device = cpu
verbosity='high'

[experimental]
unpickle_gpu_on_cpu = True
```
If you have a BLAS library installed, make sure to include that in there such as:
```
[blas]
ldflags = -lopenblas
```

# theano-gpu
***

This is what the .theanorc file (in home directory) should look like when running with the gpu
```
[global]
device=cuda0
contexts=dev1->cuda1;dev2->cuda2;dev3->cuda3
floatX = float32

[lib]
cnmem=1

[nvcc]
flags=-D_FORCE_INLINES

[dnn]
include_path=/usr/local/cuda/include
library_path=/usr/local/cuda/lib64
```