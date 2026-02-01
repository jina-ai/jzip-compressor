#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <numpy/arrayobject.h>
#include <math.h>
#include <stdint.h>

// Core transformation functions (from jzip.c)

static void cartesian_to_spherical_core(const float * restrict x, float * restrict ang, uint32_t n, uint32_t d) {
    double *r2 = malloc(d * sizeof(double));

    for (uint32_t row = 0; row < n; row++) {
        const float *v = x + row * d;
        float *a = ang + row * (d - 1);

        // Backward pass: compute cumulative sum of squares from end
        r2[d - 1] = (double)v[d - 1] * v[d - 1];
        for (int i = d - 2; i >= 0; i--) {
            double vi = v[i];
            r2[i] = r2[i + 1] + vi * vi;
        }

        // Forward pass: compute angles using precomputed partial norms
        for (uint32_t i = 0; i < d - 2; i++) {
            double r = sqrt(r2[i]);
            double val = v[i] / r;
            if (val > 1.0) val = 1.0;
            if (val < -1.0) val = -1.0;
            a[i] = (float)acos(val);
        }
        a[d - 2] = (float)atan2((double)v[d - 1], (double)v[d - 2]);
    }

    free(r2);
}

static void spherical_to_cartesian_core(const float * restrict ang, float * restrict x, uint32_t n, uint32_t d) {
    for (uint32_t row = 0; row < n; row++) {
        const float *a = ang + row * (d - 1);
        float *v = x + row * d;
        double s = 1.0;
        for (uint32_t i = 0; i < d - 2; i++) {
            double angle = (double)a[i];
            v[i] = (float)(s * cos(angle));
            s *= sin(angle);
        }
        double last_angle = (double)a[d - 2];
        v[d - 2] = (float)(s * cos(last_angle));
        v[d - 1] = (float)(s * sin(last_angle));
    }
}

// Python wrapper for cartesian_to_spherical
static PyObject* py_cartesian_to_spherical(PyObject *self, PyObject *args) {
    PyArrayObject *input_array;

    if (!PyArg_ParseTuple(args, "O!", &PyArray_Type, &input_array)) {
        return NULL;
    }

    // Validate input
    if (PyArray_NDIM(input_array) != 2) {
        PyErr_SetString(PyExc_ValueError, "Input must be a 2D array");
        return NULL;
    }

    if (PyArray_TYPE(input_array) != NPY_FLOAT32) {
        PyErr_SetString(PyExc_TypeError, "Input must be a float32 array");
        return NULL;
    }

    if (!PyArray_IS_C_CONTIGUOUS(input_array)) {
        PyErr_SetString(PyExc_ValueError, "Input must be C-contiguous");
        return NULL;
    }

    npy_intp *dims = PyArray_DIMS(input_array);
    uint32_t n = (uint32_t)dims[0];
    uint32_t d = (uint32_t)dims[1];

    if (d < 2) {
        PyErr_SetString(PyExc_ValueError, "Dimension must be at least 2");
        return NULL;
    }

    // Create output array with shape (n, d-1)
    npy_intp out_dims[2] = {n, d - 1};
    PyArrayObject *output_array = (PyArrayObject *)PyArray_SimpleNew(2, out_dims, NPY_FLOAT32);
    if (output_array == NULL) {
        return NULL;
    }

    // Get data pointers
    float *x = (float *)PyArray_DATA(input_array);
    float *ang = (float *)PyArray_DATA(output_array);

    // Perform transformation
    Py_BEGIN_ALLOW_THREADS
    cartesian_to_spherical_core(x, ang, n, d);
    Py_END_ALLOW_THREADS

    return (PyObject *)output_array;
}

// Python wrapper for spherical_to_cartesian
static PyObject* py_spherical_to_cartesian(PyObject *self, PyObject *args, PyObject *kwargs) {
    PyArrayObject *input_array;
    int d = -1;
    static char *kwlist[] = {"angles", "d", NULL};

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O!|i", kwlist,
                                      &PyArray_Type, &input_array, &d)) {
        return NULL;
    }

    // Validate input
    if (PyArray_NDIM(input_array) != 2) {
        PyErr_SetString(PyExc_ValueError, "Input must be a 2D array");
        return NULL;
    }

    if (PyArray_TYPE(input_array) != NPY_FLOAT32) {
        PyErr_SetString(PyExc_TypeError, "Input must be a float32 array");
        return NULL;
    }

    if (!PyArray_IS_C_CONTIGUOUS(input_array)) {
        PyErr_SetString(PyExc_ValueError, "Input must be C-contiguous");
        return NULL;
    }

    npy_intp *dims = PyArray_DIMS(input_array);
    uint32_t n = (uint32_t)dims[0];
    uint32_t d_minus_1 = (uint32_t)dims[1];

    // Infer d from input shape if not provided
    if (d == -1) {
        d = d_minus_1 + 1;
    } else if ((uint32_t)(d - 1) != d_minus_1) {
        PyErr_Format(PyExc_ValueError,
                     "Dimension mismatch: input has %u angle columns but d=%d requires %d",
                     d_minus_1, d, d - 1);
        return NULL;
    }

    if (d < 2) {
        PyErr_SetString(PyExc_ValueError, "Dimension must be at least 2");
        return NULL;
    }

    // Create output array with shape (n, d)
    npy_intp out_dims[2] = {n, d};
    PyArrayObject *output_array = (PyArrayObject *)PyArray_SimpleNew(2, out_dims, NPY_FLOAT32);
    if (output_array == NULL) {
        return NULL;
    }

    // Get data pointers
    float *ang = (float *)PyArray_DATA(input_array);
    float *x = (float *)PyArray_DATA(output_array);

    // Perform transformation
    Py_BEGIN_ALLOW_THREADS
    spherical_to_cartesian_core(ang, x, n, (uint32_t)d);
    Py_END_ALLOW_THREADS

    return (PyObject *)output_array;
}

// Method definitions
static PyMethodDef JzipMethods[] = {
    {"cartesian_to_spherical", py_cartesian_to_spherical, METH_VARARGS,
     "Convert Cartesian coordinates to hyperspherical angles.\n\n"
     "Parameters\n"
     "----------\n"
     "x : ndarray, shape (n, d), dtype float32\n"
     "    Input Cartesian coordinates. Should be unit-normalized vectors.\n\n"
     "Returns\n"
     "-------\n"
     "angles : ndarray, shape (n, d-1), dtype float32\n"
     "    Hyperspherical angles.\n"},

    {"spherical_to_cartesian", (PyCFunction)py_spherical_to_cartesian, METH_VARARGS | METH_KEYWORDS,
     "Convert hyperspherical angles to Cartesian coordinates.\n\n"
     "Parameters\n"
     "----------\n"
     "angles : ndarray, shape (n, d-1), dtype float32\n"
     "    Input hyperspherical angles.\n"
     "d : int, optional\n"
     "    Output dimension. If not provided, inferred as angles.shape[1] + 1.\n\n"
     "Returns\n"
     "-------\n"
     "x : ndarray, shape (n, d), dtype float32\n"
     "    Unit-normalized Cartesian coordinates.\n"},

    {NULL, NULL, 0, NULL}
};

// Module definition
static struct PyModuleDef jzipmodule = {
    PyModuleDef_HEAD_INIT,
    "_jzip",
    "Low-level C extension for jzip coordinate transformations.\n\n"
    "Provides efficient implementations of Cartesian to hyperspherical\n"
    "coordinate transformations for unit-normalized vectors.",
    -1,
    JzipMethods
};

// Module initialization
PyMODINIT_FUNC PyInit__jzip(void) {
    import_array();
    if (PyErr_Occurred()) {
        return NULL;
    }
    return PyModule_Create(&jzipmodule);
}
