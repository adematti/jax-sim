// Python extension jaxsim._cuda: the XLA FFI handlers of the CUDA kernels (pp.cu, resample.cu), as capsules that
// jaxsim registers with jax.ffi.register_ffi_target under the names of registrations().

#include <pybind11/pybind11.h>

#include "xla/ffi/api/ffi.h"

namespace py = pybind11;

XLA_FFI_DECLARE_HANDLER_SYMBOL(PPForceF32);
XLA_FFI_DECLARE_HANDLER_SYMBOL(PPForceF64);
XLA_FFI_DECLARE_HANDLER_SYMBOL(PaintF32);
XLA_FFI_DECLARE_HANDLER_SYMBOL(PaintF64);
XLA_FFI_DECLARE_HANDLER_SYMBOL(ReadF32);
XLA_FFI_DECLARE_HANDLER_SYMBOL(ReadF64);
XLA_FFI_DECLARE_HANDLER_SYMBOL(ReadKickF32);
XLA_FFI_DECLARE_HANDLER_SYMBOL(ReadKickF64);


template <typename T>
py::capsule encapsulate(T *fn) {
    static_assert(std::is_invocable_r_v<XLA_FFI_Error *, T, XLA_FFI_CallFrame *>, "an XLA FFI handler is expected");
    return py::capsule(reinterpret_cast<void *>(fn));
}


PYBIND11_MODULE(_cuda, m) {
    m.doc() = "CUDA kernels of jaxsim, as XLA FFI handlers.";
    m.def("registrations", []() {
        py::dict handlers;
        handlers["jaxsim_pp_force_f32"] = encapsulate(PPForceF32);
        handlers["jaxsim_pp_force_f64"] = encapsulate(PPForceF64);
        handlers["jaxsim_paint_f32"] = encapsulate(PaintF32);
        handlers["jaxsim_paint_f64"] = encapsulate(PaintF64);
        handlers["jaxsim_read_f32"] = encapsulate(ReadF32);
        handlers["jaxsim_read_f64"] = encapsulate(ReadF64);
        handlers["jaxsim_readkick_f32"] = encapsulate(ReadKickF32);
        handlers["jaxsim_readkick_f64"] = encapsulate(ReadKickF64);
        return handlers;
    }, "Return the FFI handlers, a dict of target name to capsule, all for the CUDA platform.");
}
