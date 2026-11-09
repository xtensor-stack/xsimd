.. Copyright (c) 2016, Johan Mabille and Sylvain Corlay

   Distributed under the terms of the BSD 3-Clause License.

   The full license is in the file LICENSE, distributed with this software.

Interoperability with std::simd
===============================

`xsimd` can convert its batch types to and from the standard SIMD types
``std::simd::vec`` and ``std::simd::mask`` of C++26, and
``std::experimental::simd`` and ``std::experimental::simd_mask``. The
conversions are implicit, so a kernel written against the standard API and
a driver written with `xsimd` can call each other without casts. An operator
with a batch on one side and a standard vector on the other needs a cast.

The conversions
---------------

``xsimd::batch<T, A>`` converts implicitly to and from the standard vector type
with the same element type and the same lane count. ``xsimd::batch_bool<T, A>``
converts implicitly to and from the mask type of that vector. A vector with
another element type or lane count does not convert. ``std::simd::mask`` knows
only the size of its elements, so ``std::simd::mask<int, 4>`` also converts to a
``batch_bool<float>`` of four lanes. Batches of complex numbers have no
conversion, and neither do the experimental masks of libc++, which lacks
``where``.

A batch also converts to its raw register. A call with a batch is therefore
ambiguous if one overload takes the raw register and another one takes the
standard type.

No macro turns the conversions on. Include the standard header before or after
``xsimd.hpp``. `xsimd` itself does not include it: `xsimd` finds the standard
types by their members (``value_type``, ``abi_type``, ``mask_type`` and
``size()``). A type of another library with the same members also converts.

A vector goes through its SIMD register. A width without a standard register,
such as an emulated one, goes through memory.

Example
-------

The example below shows the interop in practice. The ``soft_threshold``
kernel is pure std::simd code: it uses only the standard API and knows
nothing of xsimd. The driver loop in ``main`` uses ``xsimd::batch`` for
the loads and the arithmetic. The call
``soft_threshold(b, threshold)`` passes a batch where a std vector is
expected, so the batch converts to the std type on entry and the result
converts back to a batch on return, without any explicit cast.

.. literalinclude:: ../../../examples/std_simd.cpp
   :start-at: // Soft-threshold denoising

The example closes with a scalar reference pass and checks the relative
error against a tolerance, so it doubles as a correctness test.
